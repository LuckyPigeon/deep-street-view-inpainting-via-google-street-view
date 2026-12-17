# Milestone — streetview_inpaint

設計決策、數學推導、模組討論的完整記錄（規格正本）。
供後續對話、Codex 交接、簡報製作或新協作者 onboarding 使用。

> 2026-11-05 改版：加入決策紀錄（D1–D15）、修正座標約定（§2–§6）、
> 更正 Essential Matrix vs Homography 的理由、新增多位置幾何（§8）。
> 2026-12-16 改版：重排為階段 1–6（D16），核心開發前先做可行性驗證（§10）；D7、D8、D15 改為暫定。
> 標「⚠ 程式尚未改」的段落代表規格已定、程式待階段 2 修正。

---

## 專案目標

從沿街連續拍攝的**街景影像**（Mapillary 開放授權影像與自拍照片，D23；沿街道前後相鄰、相機位置不同）中，
移除目標影像（target frame）的障礙物（車輛），
並以相鄰位置看到的背景資訊填補空洞，殘餘空洞再以 AI inpainting 補全。

關鍵前提：**reference 必須與 target 有平移（不同相機位置）**。
同一點只轉 heading 是純旋轉、共用光心，穿過車子的射線在任何 heading 下都還是打到車子，
看不到車後的背景（見 §8.1）。

---

## 決策紀錄

| # | 日期 | 決策 | 理由 / 參照 |
|---|---|---|---|
| D1 | 2026-04 | ~~Cache key = `(lat, lng, heading, pitch, fov, size)` 的 MD5~~ **2026-12-17 由 D23 取代**：Mapillary 以 image id＋尺寸為 key | Google 專屬設計，資料來源已更換 |
| D2 | 2026-11-03 | 測試不得打真的外部 API，全部 mock（2026-12-17 起適用於 Mapillary） | 費用、配額與帳號安全 |
| D3 | 2026-11-03 | 核心模組（projection / matching / pixel_transfer / depth 的 scale_align 與遮擋）由 Claude 負責；Codex 只加測試，失敗標 xfail | 分工 |
| D4 | 2026-04 | 對外角度單位為度；影像 BGR uint8 (H, W, 3)；遮罩 uint8 0/255 | OpenCV 慣例 |
| D5 | 2026-04 | ~~Static API 影像最大邊 640；FOV ∈ (0, 120]~~ **2026-12-17 廢止**（D23）；`build_camera_matrix` 的 FOV 範圍照舊 | 不再使用 Google Static API |
| D6 | 2026-11-03 | reference 來自街道前後相鄰的 pano（有平移 t）；同 pano 不同 heading 不再當主要 reference | §8.1 |
| D7 | 2026-11-03 | **（暫定，D20 取代優先順序）** 位姿：Essential Matrix 求 R 與 t 方向；t 尺度用相鄰 pano 的 GPS 距離；ZoeDepth 微調尺度放 future_work | §8.3 |
| D8 | 2026-11-03 | **（暫定，待階段 3，D19）** pixel transfer v2：ref → target 前向 warp，使用 ref 的公制深度 + z-buffer | §8.4 |
| D9 | 2026-11-03 | 保留現有模組介面；純旋轉版本保留（改用 Homography / 解析 R，僅用於同 pano 補畫面外），v2 另加函式 | 不破壞已完成工作 |
| D10 | 2026-11-03 | projection 座標約定修正：heading 0 = North、pitch 繞相機自身 x 軸、影像 v 向下 | §3 |
| D11 | 2026-11-03 | 分支：`main` ← 開發項目（`p5-infra`）← 小項目（`p5-infra-1`），依序合併，PR 由使用者合併 | CLAUDE.md §6 |
| D12 | 2026-11-05 | Inpainting：給 LaMa **硬遮罩**（可小幅 dilate），在本專案端用羽化 alpha 做軟混合；LaMa 腳本為 `bin/predict.py` | §9 |
| D13 | 2026-11-05 | `src/` 為 Python package；模組間相對 import；從 repo 根目錄 `python -m src.<module>` 執行 | 目錄結構 |
| D14 | 2026-11-05 | 平台為 GitHub（`github.com/LuckyPigeon/deep-street-view-inpainting-via-google-street-view`，private）：Pull Request、`gh`；GitLab repo 已刪除。換行統一 LF（`.gitattributes`） | 可用 GitHub connector 讓 Claude 直接推 docs 分支 |
| D15 | 2026-11-05 | **（暫定，待階段 3，D19）** v2 前向 warp 只接受公制深度；MiDaS 結果未經稀疏點尺度對齊前不得進 v2 | §8.4，MiDaS 為相對逆深度 |
| D16 | 2026-12-16 | 重排為**階段 1–6**（取代舊 Phase 5–7）：1 基礎建設 → 2 幾何基礎修正 → **3 可行性驗證 spike** → 4 位姿精修（視需要）→ 5 像素轉移 v2 → 6 pipeline 與評估。核心演算法在階段 3 有結論後才開發 | 前面的錯誤都是假設錯誤，先用真實資料驗證方法 |
| D17 | 2026-12-16 | API key 不得出現在任何例外訊息、traceback 或 log：錯誤訊息只用狀態碼與 endpoint 名稱組成，包裝 `requests` 例外時用 `raise ... from None`，不使用 `str(exc)`；不記錄完整請求 URL | Static API 的 key 在 URL query；`raise_for_status()` 與連線錯誤的訊息都含完整 URL |
| D18 | 2026-12-16 | reference 也要做障礙物分割；reference 上的障礙物像素不得轉移到 target | 舊設計只靠深度判斷遮擋，擋不住 reference 自己的車 |
| D19 | 2026-12-16 | 幾何模型（平面誘導 homography vs 深度前向 warp）與深度模型選擇，由階段 3 的評估結果決定 | §10 |
| D20 | 2026-12-16 | 位姿先用 metadata 推出（R 由 heading/pitch、t 由 GPS，`pose_from_metadata`，階段 2）；只有階段 3 顯示不夠準時才做 Essential Matrix 精修（階段 4） | 先用零成本、可解釋的來源 |
| D21 | 2026-12-16 | 第三方依賴鎖版本：git 安裝的套件鎖 commit、`torch.hub` 指定 tag、PyPI 套件鎖版本 | 供應鏈風險；`torch.hub` 與 pickle 權重載入會執行遠端程式碼 |
| D22 | 2026-12-16 | spike 程式放 `spike/`，`src/` 不得 import 它；影像與輸出放 `spike/outputs/`（gitignore，不進版控） | 與正式程式隔離；Street View 影像不進 repo |
| D23 | 2026-12-17 | **資料來源改為混合式：Mapillary（CC BY-SA 4.0）＋自拍照片；不使用 Google 街景**。取代 D1、D5；future_work F11 結案 | Google 品牌規範禁止街景截圖、用於簡報與修改影像；Maps Platform 條款只允許快取 `pano_ID`，影像不能保存，且沒有研究豁免（§11） |
| D24 | 2026-12-17 | Mapillary token 只放 `Authorization: OAuth <token>` header、只送往 `graph.mapillary.com`，永不放進 URL；下載影像的 CDN 網址不帶 token。D17 的清理規則照舊 | token 不進 URL，就不會出現在例外訊息與 log |
| D25 | 2026-12-17 | 授權義務：每張影像帶 `attribution`；所有輸出保留來源標示；由 Mapillary 影像產生的衍生影像依 CC BY-SA 4.0 以相同授權釋出；自拍照片公開前模糊人臉與車牌（F12）。商業化前重新評估 SA 條款 | CC BY-SA 的署名與相同方式分享 |
| D26 | 2026-12-17 | 位姿來源依資料而定：Mapillary 用 SfM 計算的 `computed_compass_angle`、`computed_geometry`、`computed_rotation`，轉成本專案約定（Claude，階段 2b）；自拍照片用特徵點估計（homography / Essential Matrix），手機 GPS 只作參考。修訂 D20 | 手機 GPS 誤差數公尺，與 5 m 拍攝間距同等級；原型已驗證特徵點法可行（§11.3） |

---

## 前身：eval_model.py 的問題分析

原始版本（`legacy/eval_model_original.py`）存在以下問題，促使決定以新架構重構：

### 致命 Bugs
- `__main__` 呼叫了不存在的函數 `edge_detection_and_cropping`
- `depth_estimation` 內引用了外部 scope 的 `results`（YOLO 變數），會 `NameError`
- `format_converter` 的 `to_ultralytics` 分支：參數名為 `image`，函數體內用 `img`，會 `NameError`
- `find_central_car` 的 `min()` 在 for 迴圈內每次都執行，應移至迴圈結束後

### 架構問題
- 用單一 homography 對齊**不同位置**拍的影像：有平移時，homography 只對單一平面成立，非平面場景（車、建築、路面）會對不準。
  （更正：舊文件寫「純旋轉下 homography 不正確」是錯的，見「關鍵技術決策」。）
- YOLO 和 MiDaS 每次呼叫都重新載入，缺乏 singleton 快取
- 最核心的像素填補步驟（如何把 reference frame 的像素 warp 回 target frame）完全未實作
- 功能之間耦合，難以擴充

### 決策：以新架構重構，eval_model.py 僅作演算法邏輯參考

---

## 架構設計

### 模組依賴關係

```
src/data_loader.py
    └── StreetViewFrame（所有模組的輸入單元）
            │
            ├── projection.py     ← Phase 1，幾何基礎（階段 2 修正約定）
            │
            ├── segmentation.py   ← Phase 2
            ├── matching.py       ← Phase 2（階段 4 視需要加入平移位姿）
            ├── depth.py          ← Phase 2
            │
            └── pixel_transfer.py ← Phase 3（v1 純旋轉）／階段 5（v2）
                    └── inpainting.py  ← Phase 4，處理殘餘空洞
                            └── pipeline.py  ← 階段 6，端到端串接
```

### 資料流（D6 之後）

```
StreetViewClient
    ├── fetch_frame(lat, lng, heading)                → target
    └── fetch_neighbor_frames(lat, lng, heading, ±d)  → references（不同位置）

target ──► segmentation → hole mask
       ──► depth        → target depth（遮擋判斷用的背景深度）
ref_i  ──► depth        → ref depth（公制，前向 warp 用）
(ref_i, target) ──► matching → R, t̂ ；data_loader metadata → GPS 基線長度 → t
ref_i ──► pixel_transfer v2 → TransferResult
                 └── merge → inpainting → final output
```

---

## 數學基礎（projection.py）

### 1. 相機內參矩陣 K

從影像尺寸與水平 FOV 推導：

```
tan(fov/2) = (W/2) / f   →   f = W / (2 · tan(fov/2))

    K = | f  0  cx |      K⁻¹ = | 1/f   0   -cx/f |
        | 0  f  cy |             |  0   1/f  -cy/f |
        | 0  0   1 |             |  0    0     1   |
```

**K 的作用**：相機座標 3D ray → 2D 像素（縮放 + 原點平移）
**K⁻¹ 的作用**：2D 像素 → 相機座標 3D ray

具體驗證（640×640, fov=90°, f=320）：
- 中心像素 (320,320) → K⁻¹ → (0, 0, 1)，正前方 ✓
- 右邊緣像素 (640,320) → K⁻¹ → (1, 0, 1)，偏右 45° = fov/2 ✓

**相機座標系（OpenCV 慣例）**：x 向右、**y 向下**、z 向前。
K⁻¹ 得到的 ray 就在這個座標系裡；v 增加 = y 增加 = 往下。

---

### 2. 世界座標系定義

```
+X  East（東）
+Y  Up（上）
+Z  South（南）  → North = -Z
```

水平面是 XZ 平面，垂直軸是 Y。右手系檢查：X × Y = E × Up = South = +Z ✓

heading 約定：0 = North、90 = East（順時針），與 Mapillary 的 compass angle 相同；pitch 正 = 往上。

---

### 3. 旋轉矩陣 R_cam（相機 → 世界）（D10）

**⚠ 程式尚未改**：目前 `build_rotation_matrix` 是 `Rx(pitch) · Ry(heading)`，數值檢查有三個錯誤：

| 測試 | 預期 | 目前實作 |
|---|---|---|
| heading=0 前方 | (0, 0, −1) North | (0, 0, +1) South |
| heading=90, pitch=30 前方 | 往東且上仰（Y > 0） | (1, 0, 0)，pitch 沒作用 |
| 影像 v 向下 | 世界 −Y | 世界 +Y（crop 上下顛倒） |

原因：
1. `Ry(heading)` 把相機 +z 轉到 (sin h, 0, cos h)，h=0 時是 +Z（South）。
2. `Rx(pitch)` 乘在左邊 = 繞**世界** X 軸轉；正確應繞**相機自己的** x 軸（右方）。舊文件「先 Ry 再 Rx」的說明把矩陣乘法順序講反了：`A·B·d` 是先套 B。
3. 相機 y 向下、世界 Y 向上，中間缺一次翻轉。

**修正後推導**：直接用三個基底向量建矩陣。R_cam 的三個 column = 相機 x、y、z 軸在世界座標中的方向。

```
前方 f（相機 +z）：水平方位 h、仰角 p
    f = ( sin h · cos p,   sin p,   −cos h · cos p )
    檢查：h=0,p=0 → (0,0,−1) North ✓；h=90 → (1,0,0) East ✓；p>0 → Y>0 上仰 ✓

右方 r（相機 +x）：水平、與 f 垂直、h=0 時指 East
    r = ( cos h,   0,   sin h )
    檢查：h=0 → (1,0,0) East ✓；h=90 → (0,0,1) South ✓（面東時右手邊是南）
          r · f = sin h cos h cos p − sin h cos h cos p = 0 ✓

下方 d（相機 +y）：右手系要求 r × d = f  ⇒  d = f × r
    h=0,p=0：f × r = (0,0,−1) × (1,0,0) = (0,−1,0)，世界向下 ✓

R_cam = [ r | d | f ]   （3×3，column 依序為 r, d, f）
d_world = R_cam · d_cam
```

數值驗證（2026-11-03）：
- det(R_cam) = 1（h, p 任意）✓
- h=0,p=30：f = (0, 0.5, −0.866) 北方上仰 30° ✓
- h=90,p=30：f = (0.866, 0.5, 0) 東方上仰 30° ✓
- 向右轉 30°：原中心點在新視角出現在 u = 135 < 320（往左移）✓

---

### 4. 兩視角之間的旋轉矩陣

**目標**：把 camera-1 座標系的 ray 轉換到 camera-2 座標系。

```
d_world = R_cam1 · d_cam1     （camera-1 → 世界）
d_world = R_cam2 · d_cam2     （camera-2 → 世界）

→ d_cam2 = R_cam2ᵀ · R_cam1 · d_cam1
→ R = R_cam2ᵀ · R_cam1
```

這個推導與 §3 的修正無關（只要 R_cam 正確即可）。
只要每張影像的 heading / pitch 都以真北與水平為基準（Mapillary 的 SfM 計算值即是），即使兩張影像位置不同，
**R 仍可直接從 heading / pitch 解析算出**，作為 `matching.py` 估計值的驗證基準（偏差 > 2° 警告）。

---

### 5. Equirectangular → Perspective 的流程

**關鍵設計：Backward Mapping**

從 perspective 的每個像素，問它的顏色從全景圖哪裡來。
Backward mapping 保證每個輸出像素恰好被填一次，`cv2.remap` 也是基於此設計。

```
perspective 像素 (u, v)
  Step 1: d = normalize(K⁻¹ · [u, v, 1]ᵀ)      反投影至相機 ray
  Step 2: d_w = R_cam · d                         旋轉至世界座標（§3 修正版）
  Step 3: lat = arcsin(Y),  lon = atan2(X, −Z)   world ray → 角度（⚠ 程式目前是 atan2(X, Z)）
  Step 4: u_eq = (lon/2π + 0.5) · W_eq            角度 → equirect 像素
          v_eq = (0.5 − lat/π) · H_eq
  → cv2.remap 從全景圖取色，填回 (u, v)
```

Mapillary 有不少 360° 全景（`camera_type = spherical`），這條路徑因此重新用得到：
全景可以切出任意 heading 的透視圖，讓 reference 直接朝向車後那一點（§10.2）。
全景的水平中心通常是拍攝方向而不是北，需要依 `computed_compass_angle` 或 `computed_rotation` 加偏移（future_work F4，階段 2b 處理）。

---

### 6. lat/lon 的推導

**lat = arcsin(Y)**（d_w 為單位向量）
範圍：Y ∈ [−1, 1] → lat ∈ [−π/2, +π/2]

**lon = atan2(X, −Z)**（D10 修正）
從 North（−Z）往 East（+X）量的角度，與 heading 同方向：

```
          −Z (North, lon=0)
           │
 −X ───────┼─────── +X (East, lon=+π/2)
 (West,    │
 lon=−π/2) +Z (South, lon=±π)
```

驗證：North (0,0,−1) → atan2(0, 1) = 0 ✓；East (1,0,0) → atan2(1, 0) = π/2 ✓。
所以 lon 等於 heading（換成弧度、映射到 [−π, π]）。

舊版 `atan2(X, Z)` 以 South 為 0，與 heading 差 180°，搭配舊 R_cam 剛好互相抵消一部分錯誤，
所以只有中心點 round-trip 的 sanity check 會通過。

**為什麼用 atan2**：arctan(X/Z) 在 Z=0 時爆掉，且只有 (−π/2, π/2)，無法分象限。

---

### 7. Equirectangular 像素座標推導

```
u_eq = (lon/2π + 0.5) · W_eq       lon=−π → 0，lon=0 → W/2，lon=+π → W（繞回）
v_eq = (0.5 − lat/π) · H_eq        lat=+π/2 → 0（上），lat=−π/2 → H（下）
```

v 翻轉的原因：影像 v=0 在上方往下增加，lat 往上增加。

---

## 8. 多位置幾何（階段 2–5，D6–D8、D15、D18–D20）

### 8.1 為什麼純旋轉看不到車後

同一光心 C 出發，穿過車子的射線 C + λd 打到車子表面。
相機只轉向時，任何 heading 看到的那條射線還是同一條，終點還是車子。
→ reference 必須在不同位置 C_r ≠ C_t，射線才會從側面繞過車子看到背景。

### 8.2 lat/lng → 世界座標（局部 ENU，平面近似）

以 target 位置 (lat₀, lng₀) 為原點，R_e = 6378137 m：

```
ΔE = R_e · cos(lat₀) · Δlng   （Δlng 為弧度）
ΔN = R_e · Δlat
世界座標：C = ( ΔE,  0,  −ΔN )      ← +Z = South，所以 N 取負
```

高度差假設為 0（同一條拍攝序列的相機高度大致固定；Mapillary 的 `computed_altitude` 可作參考，自拍照片約為手持高度）。
10–20 m 尺度下平面近似誤差遠小於 GPS 誤差（約 1–3 m）。

### 8.3 相對位姿（D7）

```
R_rel = R_tᵀ · R_r                      （ref 相機 → target 相機）
t_rel = R_tᵀ · (C_r − C_t)              （ref 光心在 target 相機座標中的位置）
X_t   = R_rel · X_r + t_rel             （同一 3D 點在兩個相機座標系）
E     = [t_rel]× · R_rel                 對極約束 x_tᵀ E x_r = 0（x 為正規化座標）
```

- `cv2.findEssentialMat` + `cv2.recoverPose`（points1 = ref, points2 = target）回傳 R 與單位向量 t̂，與上式同方向約定。
- 尺度：t = ‖C_r − C_t‖ · t̂（GPS 基線長度）。
- 驗證：R 與解析 R_rel 的角度差 > 2° 警告；t̂ 與 GPS 推出的 t_rel 方向夾角 > 15°（暫定）警告。
- 純旋轉（基線 < 1 m 或匹配點視差太小）時 E 退化，改走 D9 的純旋轉路徑。

數值證據（合成 200 點、純 yaw 30°）：homography 重投影誤差 1e−4 px；
Essential Matrix 奇異值 [0.707, 0.707, 0]，t 方向任意、解不唯一。

### 8.4 前向 warp（D8、D15，暫定）— 是否採用待階段 3 決定

對 ref 每個像素 p_r 與公制深度 Z_r（沿光軸的 z-depth）：

```
X_r = Z_r · K⁻¹ · [u_r, v_r, 1]ᵀ
X_t = R_rel · X_r + t_rel
p_t = K · X_t / X_t.z            （X_t.z ≤ 0 → 丟棄：在 target 相機後方）
```

- 只保留落在 target hole 內的 p_t。
- z-buffer：同一個 target 像素取 X_t.z 最小者（最近的點）。
- 遮擋規則：只接受 X_t.z ≥ (1 − τ) · 背景深度（車後的背景），比背景近的是車或其他障礙物。
- 前向 warp 會有裂縫，處理方式（splat 半徑 / 小核 inpaint / 反向 refine）待推導。
- 為什麼不能用 MiDaS（D15）：相對逆深度沒有公制尺度，與 GPS 基線混用會讓 p_t 系統性偏移。

---

## 9. Inpainting（D12）

- LaMa 的 predict 流程會把 mask 二值化（> 0 即為洞），所以把**模糊過的 mask** 傳給 LaMa 不會產生軟邊，
  只會把洞往外擴：`feather_px=8` 時 1×1 的洞擴成 89 px、5×5 擴成 293 px，
  把 pixel transfer 已補好的真實背景也重畫掉。
- 修正：
  1. 給 LaMa 硬遮罩 `dilate(residual, lama_dilate_px)`（預設 3 px，吃掉 transfer 邊緣的接縫）。
  2. 本專案端混合：`alpha = max(GaussianBlur(binary), binary)`，原洞內 alpha = 1，往外漸淡；
     `out = alpha · inpainted + (1 − alpha) · image`。
  3. Telea 走同一套混合。
- LaMa 呼叫（依官方 repo 結構，使用者需在桌機確認）：`python bin/predict.py model.path=<ckpt> indir=<in> outdir=<out>`，
  `PYTHONPATH=<lama repo>`；config 在 `configs/prediction/default.yaml`；輸出檔名沿用 mask 檔名（`frame_mask.png`）。

---

## 關鍵技術決策

### Essential Matrix vs Homography（更正版）

| | Homography | Essential Matrix |
|---|---|---|
| 精確成立條件 | 純旋轉（**任意角度**），或場景為單一平面 | 有平移（t ≠ 0）的一般場景 |
| 純旋轉時 | H = K R K⁻¹，精確 | E = [t]× R = 0，退化，t 任意 |
| 本專案用途 | 同 pano 不同 heading（D9） | 相鄰 pano（D6、D7） |
| OpenCV | `findHomography` | `findEssentialMat` + `recoverPose` |

舊文件「Homography 超過 30° 失真、Essential Matrix 適合純旋轉」兩點都是錯的，已更正。

### ZoeDepth vs MiDaS

| | MiDaS | ZoeDepth |
|---|---|---|
| 輸出 | 相對逆深度（無單位） | 公制深度（公尺） |
| 跨幀比較 | 需要 scale_align() | 可直接比較 |
| v2 前向 warp | 不可用（D15） | 必要 |

### 相機參數來源

依 D26：Mapillary 影像的方向與位置來自其 SfM 計算欄位，內參由 `camera_parameters` 推得（暫定 `f = focal · max(W, H)`，階段 3 驗證）；
自拍照片沒有可靠位姿，用特徵點估計，EXIF 的 35 mm 等效焦距只用來建立 K。
解析 R 與 GPS 推出的 t 是 `matching.py` 估計值的驗證基準與備援。

### Reference 選擇（取代舊「heading delta 20°–45°」）

舊建議以 heading 差選 reference，前提是純旋轉，已不適用。
改以**前後相鄰位置的基線長度**選擇：暫定 5–15 m（太短視差不夠、太長場景變化與匹配品質下降），
實際範圍在階段 3（§10）以實驗決定。

### Disk Cache 策略

Mapillary 影像以 image id＋尺寸為 key，存成 `.streetview_cache/mapillary/<id>_<size>.jpg`＋`.json`（metadata 與來源標示）。
CC BY-SA 允許保存，沒有保存期限。本機照片不快取，以檔案內容的 SHA-256 當 id。（取代 D1）

---

## 10. 階段 3 可行性驗證 spike（D16、D19）

### 10.1 要回答的問題

| # | 問題 | 判斷依據 |
|---|---|---|
| Q1 | 相鄰 pano 真的看得到車後背景嗎？距離多遠最好？ | 5 / 10 / 15 m 的 reference 各自的 coverage 與品質 |
| Q2 | metadata 位姿（階段 2）夠準嗎？ | 特徵匹配點在 metadata 位姿下的點到極線距離（中位數） |
| Q3 | 平面法還是深度法？ | 人工洞評估的 PSNR / SSIM 比較 |
| Q4 | 多視角比單純 LaMa 好多少？ | 與 **LaMa-only baseline** 比較；贏不了 baseline 就要重新檢討方向 |

### 10.2 資料

- **Mapillary**：5–10 個地點，由使用者在 Mapillary 網站挑選有連續序列的路段，涵蓋直路路邊停車、雙向車道有行進中車輛、彎道或坡道各至少一個；同一序列前後 ±5、±10、±15 m 的影像當 reference（`fetch_neighbor_frames`）。全景序列優先：可以切出朝向車後那一點的透視圖。
- **自拍照片**：同樣的拍法（目標正對車子，前後 5、10 m 轉向車子），保留原始檔的 EXIF。2026-12-17 已有一組 5 張（原型結果見 §11.3）。
- 抓資料由使用者在本機執行（需要 Mapillary token，Claude 不持有 token）；影像存在 `spike/outputs/`，不進版控（D22），對外展示依 D25 標示來源。

### 10.3 兩種幾何模型

**(a) 平面誘導 homography**（不需要深度）

ref 相機座標中，平面上的點滿足 nᵀX_r = d（n 為單位法向量，d 為光心到平面距離）：

```
X_t = R·X_r + t = (R + t·nᵀ/d)·X_r
H   = K · (R + t·nᵀ / d) · K⁻¹          （ref 像素 → target 像素）
```

- 路面：世界座標路面為 Y = −h（h 為相機高度，暫定 2.5 m，spike 時用匹配點校正）。
  `n = −R_rᵀ · (0, 1, 0)`，`d = h`。
  數值驗證（2026-12-16）：兩相機相距 8 m、俯角 10°，200 個路面點，最大誤差 3e−13 px ✓
- 建築立面：法向量取垂直街道的水平方向，d 未知 → 在 3–30 m 範圍做 plane sweep，取光度一致性最好者。
- 每個 hole 像素選「路面」或「立面」：以 target 影像中該像素在地平線上下判斷（暫定，spike 時評估）。

**(b) 深度前向 warp**：§8.4。深度模型候選於 spike 開始時評估（ZoeDepth 為 2023 年模型，比較較新的公制深度模型），以人工洞評估結果選擇。

兩者都要做 reference 障礙物排除（D18）。

### 10.4 人工洞評估（之後也是階段 6 的 benchmark）

1. 在 target 沒有車的區域，貼上另一張影像中的真實車輛 mask 形狀當作洞（只挖洞，不貼車）。
2. 修補後只在洞內與洞外 8 px 環帶計算 PSNR / SSIM，對照原始影像。
3. 同一組洞比較：LaMa-only、平面法 + LaMa、深度法 + LaMa。
4. 真實車輛的地點另做目視比較（沒有標準答案）。

### 10.5 通過條件（暫定，spike 開始前可再調）

- Q2：metadata 位姿的點到極線距離中位數 < 3 px → 不做階段 4。
- Q4：至少一種多視角方法在 ≥ 70% 地點的洞內 PSNR 比 LaMa-only 高 ≥ 2 dB → 繼續階段 5，採用較好的模型。
- 都不通過 → 回報結果，與使用者重新討論方向。

### 10.6 產出

`spike/REPORT.md`：每個問題的結論與數據、選定的幾何模型與 reference 距離、建議的階段 4 / 5 範圍。數據與圖只引用本機路徑，不 commit 影像。

---

## 11. 資料來源與授權（D23–D26）

### 11.1 為什麼不用 Google 街景

- Google 地圖品牌使用規範：街景影像不得截圖、不得用於印刷，商業文件（含簡報）的許可只涵蓋 Google 地圖與 Google 地球，且不得大幅改變街景的樣貌。去車本身就是修改。
- Google Maps Platform 服務條款 3.2.3：禁止未經許可的快取與資料擷取；Street View Static API 可快取的只有 `pano_ID`，影像本身不在許可範圍。
- 兩份文件都沒有研究或非商業豁免。學界常見做法是只公開 pano ID、示範圖少量並標註來源，風險主要是違約而非侵權，但仍不適合本專案「保存、修改、展示」的需求。

### 11.2 Mapillary

- 影像授權 CC BY-SA 4.0：可保存、修改、商業使用，條件是署名與衍生影像以相同授權釋出（D25）。
- Graph API v4：`graph.mapillary.com`，token 以 `Authorization: OAuth <token>` 傳遞（D24）。
- 可用欄位：`computed_geometry`、`computed_compass_angle`、`computed_rotation`（SfM 結果）、`camera_type`（perspective / fisheye / spherical）、`camera_parameters`（`[focal, k1, k2]`）、`sequence`、`thumb_*_url` 等。
- 待驗證（階段 3）：`camera_parameters` 的 focal 正規化方式、`computed_rotation` 的座標約定、台灣路段的覆蓋率與序列間距。

### 11.3 自拍照片原型（2026-12-17）

- 同一台休旅車，0 m 正側面為 target，前後 5、10 m 轉向車子各一張（距離以步伐估計）。
- 流程：GrabCut 遮罩（凸包＋外擴）→ SIFT（排除車子、只取牆面高度帶）→ RANSAC homography（±10 m 先對 ±5 m 再串接）→ 由近到遠搬像素（排除 reference 自己的車、限制局部變形、只在地面線以上）。
- 結果：洞的 42% 用真實像素補回，只算地面線以上為 64%。車子幾乎貼牆停，中間那段任何角度都看不到 → 需要 inpainting。
- 觀察：入口的斜面牆不在圍牆平面上，搬過來會變形 → 支持多平面或深度法（D19）。
- 照片 EXIF 在上傳流程中被移除；正式實驗要保留原始檔。

---

## 實作進度

| 階段 | 內容 | 狀態 | 負責 |
|---|---|---|---|
| — | 舊 Phase 0–4（projection、segmentation、matching、depth、pixel_transfer v1、inpainting） | ✅ 已實作，部分假設錯誤（見各節） | — |
| 1 | 基礎建設：P5-1 測試與 lint、P5-2 data_loader、P5-3 inpainting 修正、P5-4 測試與鎖版本 | 🚧 P5-1 已完成（PR #2 待合併） | Codex |
| 2 | 幾何基礎修正：projection 約定、ENU、`pose_from_metadata` | 📝 規格中 | Claude |
| 3 | 可行性驗證 spike（§10） | ⏳ 需要階段 1 的 P5-2 與階段 2 | Claude 主導、使用者判斷 |
| 4 | 位姿精修（Essential Matrix + GPS 尺度） | ⏳ 視階段 3 結果 | Claude |
| 5 | 像素轉移 v2（依 D19 選定的模型）、reference 障礙物排除 | ⏳ | Claude 核心、Codex 測試 |
| 6 | pipeline、CLI、批次、benchmark | ⏳ | Codex 為主 |

### Phase 1 sanity check 結果（舊；未涵蓋方向約定）

```
[PASS] Centre pixel round-trip  u_err=0.0000px  v_err=0.0000px
[PASS] Rotation matrix validity  orth_err=7.44e-18  det_err=0.00e+00
[PASS] Identity (same view)       err=1.11e-16
[PASS] Inverse consistency        err=0.00e+00
```

---

## 下一步

- 使用者：合併 PR #2（P5-1）與本次文件 PR。
- Codex：`p5-infra` 先 `git merge origin/main`，再做 P5-2 → P5-3 → P5-4。
- Claude（與 P5-2 平行）：階段 2 規格與程式（MILESTONE §3、§8.2、`pose_from_metadata`）。
- P5-2 與階段 2 都完成後：使用者挑選地點、在本機抓資料 → 階段 3 spike。

# Milestone — streetview_inpaint

設計決策、數學推導、模組討論的完整記錄。
供後續對話、簡報製作或新協作者 onboarding 使用。

---

## 專案目標

從 Google Street View 的連續街景（不同 heading 角度）中，
移除目標影像（target frame）的障礙物（車輛），
並以其他視角取得的背景資訊填補空洞，殘餘空洞再以 AI inpainting 補全。

---

## 前身：eval_model.py 的問題分析

原始版本（`legacy/eval_model_original.py`）存在以下問題，促使決定以新架構重構：

### 致命 Bugs
- `__main__` 呼叫了不存在的函數 `edge_detection_and_cropping`
- `depth_estimation` 內引用了外部 scope 的 `results`（YOLO 變數），會 `NameError`
- `format_converter` 的 `to_ultralytics` 分支：參數名為 `image`，函數體內用 `img`，會 `NameError`
- `find_central_car` 的 `min()` 在 for 迴圈內每次都執行，應移至迴圈結束後

### 架構問題
- 使用 `cv2.findHomography`（單應性矩陣）對齊影像，對 Street View 純旋轉模型不正確，視角差 > 30° 時誤差明顯
- YOLO 和 MiDaS 每次呼叫都重新載入，缺乏 singleton 快取
- 最核心的像素填補步驟（如何把 reference frame 的像素 warp 回 target frame）完全未實作
- 功能之間耦合，難以擴充

### 決策：以新架構重構，eval_model.py 僅作演算法邏輯參考

---

## 架構設計

### 模組依賴關係

```
data_loader.py
    └── StreetViewFrame（所有模組的輸入單元）
            │
            ├── projection.py     ← Phase 1，幾何基礎，其他模組的前置
            │       ├── build_camera_matrix()
            │       ├── build_rotation_matrix()
            │       ├── rotation_matrix_between_views()
            │       ├── equirect_to_perspective()
            │       └── perspective_to_equirect_coords()
            │
            ├── segmentation.py   ← Phase 2
            ├── matching.py       ← Phase 2（依賴 projection.py 的 K）
            ├── depth.py          ← Phase 2
            │
            └── pixel_transfer.py ← Phase 3，核心模組（★）
                    └── inpainting.py  ← Phase 4，處理殘餘空洞
                            └── pipeline.py  ← Phase 5，端到端串接
```

### 資料流

```
StreetViewClient
    └── MultiViewScene
            ├── target:     StreetViewFrame ──► segmentation → hole mask
            │                               ──► matching     → R matrix
            │                               ──► depth        → DepthResult
            └── references: StreetViewFrame[]──► pixel_transfer → TransferResult
                                                     └── inpainting → final output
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

**K 的作用**：3D ray → 2D 像素（縮放 + 原點平移）
**K⁻¹ 的作用**：2D 像素 → 3D ray（逆操作）

K⁻¹ 分兩步：
1. 減去 (cx, cy)：把「左上角為原點」改為「光學中心為原點」
2. 除以 f：把「像素單位」還原為無單位的角度比例

具體驗證（640×640, fov=90°, f=320）：
- 中心像素 (320,320) → K⁻¹ → (0, 0, 1)，正前方 ✓
- 右邊緣像素 (640,320) → K⁻¹ → (1, 0, 1)，偏右 45° = fov/2 ✓

---

### 2. 世界座標系定義

```
+X  East（東）
+Y  Up（上）
+Z  South（南，heading=0 指向 -Z）
```

水平面是 XZ 平面，垂直軸是 Y。

---

### 3. 旋轉矩陣

```
R_y(heading) = 繞 Y 軸旋轉   ← 水平面旋轉，決定朝向
R_x(pitch)   = 繞 X 軸旋轉   ← 仰俯角

R_cam = Rx(pitch) · Ry(heading)
```

**為什麼 heading 用 Ry 不用 Rz？**
因為座標系定義 +Y 朝上，水平旋轉就是繞 Y 軸。若改用 +Z 朝上的座標系，heading 就會用 Rz。兩者都正確，選擇取決於座標系定義。

**組合順序**：先 Ry（轉到正確方位），再 Rx（仰角調整）。
若順序反過來，pitch 的作用軸會跟著 heading 一起轉，結果錯誤。

**theta（heading, pitch）的來源**：
直接從 Google Street View API metadata 取得，不需要計算。
打 API 時指定的 heading/pitch，metadata 原樣回傳，
存入 `StreetViewFrame.heading` 和 `StreetViewFrame.pitch`。

---

### 4. 兩視角之間的旋轉矩陣

**目標**：把 camera-1 座標系的 ray 轉換到 camera-2 座標系。

推導：
```
d_world = R_cam1 · d_cam1     （camera-1 → 世界）
d_world = R_cam2 · d_cam2     （camera-2 → 世界）

→ d_cam2 = R_cam2⁻¹ · d_world
         = R_cam2ᵀ  · R_cam1 · d_cam1

→ R = R_cam2ᵀ · R_cam1
```

**R_cam1 的作用**：「離開 camera-1」，把 ray 帶到世界座標
**R_cam2 的作用**：「進入 camera-2」，把世界座標的 ray 轉進 camera-2 視角

缺少 R_cam2，ray 會停在世界座標，無法投影到 camera-2 的影像平面。

**在此專案中**：
這個解析解 R 由 `rotation_matrix_between_views()` 直接從 heading/pitch 計算，
是 `matching.py` feature-based R 的驗證基準（偏差 > 2° 觸發警告）。

---

### 5. Equirectangular → Perspective 的流程

**關鍵設計：Backward Mapping**

流程是「從 perspective 的每個像素，問它的顏色從全景圖哪裡來」，而不是反過來。

原因：Forward mapping（從全景圖出發）會造成輸出圖有空洞（某些像素沒被填到）
和重疊（多個全景像素落在同一個輸出像素）。
Backward mapping 保證每個輸出像素恰好被填一次，`cv2.remap` 也是基於此設計。

**完整流程（向量化）**：
```
perspective 像素 (u, v)
  Step 1: d = normalize(K⁻¹ · [u, v, 1]ᵀ)    反投影至 camera ray
  Step 2: d_w = R_cam · d                       旋轉至世界座標
  Step 3: lat = arcsin(Y),  lon = atan2(X, Z)   world ray → 角度
  Step 4: u_eq = (lon/2π + 0.5) · W_eq          角度 → equirect 像素
          v_eq = (0.5 - lat/π) · H_eq
  → cv2.remap 從全景圖取色，填回 (u, v)
```

---

### 6. lat/lon 的推導

**前提**：rays_world 是 unit vector，終點在半徑為 1 的球面上。

**lat = arcsin(Y)**
```
sin(lat) = Y / ‖d‖ = Y / 1 = Y    （單位向量，分母為 1）
→ lat = arcsin(Y)
範圍：Y ∈ [-1, 1] → lat ∈ [-π/2, +π/2]（南極到北極）
```

**lon = atan2(X, Z)**
```
把 d 投影到水平面（XZ 平面），量從 +Z 到 +X 的角度。
注意：atan2(X, Z) 而非 atan2(Y, X)，因為 Z 是「前方」（South），X 是「右方」（East）。

水平面：
    -Z (North, heading=0°)
     │
-X ──┼── +X (East, heading=90°)
     │
    +Z (South, heading=180°)

範圍：lon ∈ [-π, +π]
```

**為什麼用 atan2 不用 arctan**：
- arctan(X/Z) 在 Z=0 時爆掉
- arctan 只有 (-π/2, +π/2)，無法區分 (X=1,Z=1) 和 (X=-1,Z=-1)
- atan2 用兩參數正負號判斷象限，覆蓋完整 [-π, +π]

---

### 7. Equirectangular 像素座標推導

**u_eq**：把 lon ∈ [-π, +π] 線性映射到 [0, W_eq]
```
lon / 2π      ∈ [-0.5, +0.5]
lon / 2π + 0.5 ∈ [0, 1]
u_eq = (lon/2π + 0.5) · W_eq

驗證：lon=-π → u_eq=0（最左，West）
      lon= 0 → u_eq=W/2（正中）
      lon=+π → u_eq=W（最右，繞回來）
```

**v_eq**：把 lat ∈ [-π/2, +π/2] 線性映射到 [0, H_eq]，**注意方向相反**
```
影像 v=0 在上方，但 lat 越大（北極）也在上方 → 需要翻轉

v_eq = (0.5 - lat/π) · H_eq

驗證：lat=+π/2 → v_eq=0（最上，北極）
      lat= 0   → v_eq=H/2（正中，赤道）
      lat=-π/2 → v_eq=H（最下，南極）
```

v 翻轉的原因：影像座標系 v=0 在左上角往下增加，lat 往上增加，兩者方向相反。

---

## 關鍵技術決策

### Essential Matrix vs Homography

| | Homography | Essential Matrix |
|---|---|---|
| 適用條件 | 平面場景或純旋轉（小角度） | 純旋轉（任意角度） |
| Street View 適用性 | 視角差 > 30° 誤差明顯 | 正確的幾何模型 |
| OpenCV 函數 | `findHomography` | `findEssentialMat` + `recoverPose` |

Street View 相鄰幀共享同一相機原點，本質是純旋轉，Essential Matrix 是正確選擇。

### ZoeDepth vs MiDaS

| | MiDaS | ZoeDepth |
|---|---|---|
| 輸出 | 相對逆深度（無單位） | 公制深度（公尺） |
| 跨幀比較 | 需要 scale_align() 才能比較 | 可直接比較 |
| 用於遮擋檢查 | 不可靠 | 可靠 |

pixel_transfer.py 需要比較不同幀的深度值，ZoeDepth 是必要選擇。

### 相機參數來源

Street View 的 heading、pitch、fov 全部由 API 直接提供，不需要從影像估計。
`rotation_matrix_between_views()` 可以從 metadata 直接算出解析解 R，
`matching.py` 的 feature-based R 主要作為驗證，而非唯一來源。

### 推薦 heading delta 範圍

- < 10°：reference 幾乎看不到障礙物後方的新背景，意義不大
- 20°–45°：sweet spot，matching 品質好，pixel transfer 覆蓋率高
- > 60°：matching 品質下降，建議改用解析解 R

### Disk Cache 策略

Google 的 `pano_id` 會隨時間改變（影像更新時），
因此 cache key 使用 `(lat, lng, heading, pitch, fov, size)` 的 MD5 hash，
永遠不以 `pano_id` 為主鍵。

---

## 實作進度

| Phase | 模組 | 狀態 | 說明 |
|---|---|---|---|
| 0 | 目錄結構 | ✅ done | 所有 stub + import 驗證通過 |
| 1 | projection.py | ✅ done | 4 項 sanity check 全 PASS |
| 2 | segmentation.py | stub | YOLOv8-seg，待實作 |
| 2 | matching.py | stub | 設計已定，待 paste 完整實作 |
| 2 | depth.py | stub | ZoeDepth / MiDaS，待實作 |
| 3 | pixel_transfer.py | stub | 核心模組，待實作 |
| 4 | inpainting.py | stub | LaMa，待實作 |
| 5 | pipeline.py | stub | 端到端串接，待實作 |

### Phase 1 sanity check 結果

```
[PASS] Centre pixel round-trip  u_err=0.0000px  v_err=0.0000px
[PASS] Rotation matrix validity  orth_err=7.44e-18  det_err=0.00e+00
[PASS] Identity (same view)       err=1.11e-16
[PASS] Inverse consistency        err=0.00e+00
```

---

## 下一步

Phase 2：`segmentation.py` → `matching.py`（paste 設計稿）→ `depth.py`

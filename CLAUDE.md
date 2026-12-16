1. 基本溝通準則
語言規範： 所有技術討論、需求確認、規格定義及文件撰寫，一律使用繁體中文。

代碼註釋： 代碼內部的註釋建議使用英文（符合國際開發慣例），但關鍵邏輯說明需在對話中以繁體中文詳細解釋。

2. 技術架構與開發偏好
核心領域： 本專案涉及全景圖處理（Equirectangular）、透視投影（Perspective Projection）、影像修補（Inpainting）。

數學嚴謹性： 涉及座標轉換（如 Lat/Lon 轉 Pixel, 或 UV 轉 3D Vector）時，必須先輸出數學推導過程，確認公式無誤後再撰寫代碼。

模組化要求： 採用「功能解耦」原則。影像讀取、幾何運算、AI 模型推論、結果儲存應分屬於獨立模組。

防錯機制： 所有的影像處理函數必須包含邊界檢查（Boundary Check），防止數值溢位或座標越界。

---

3. 文件位置

| 文件 | 內容 |
|---|---|
| `MILESTONE.md` | 規格正本：數學推導、座標約定、決策紀錄（D 編號） |
| `Implementation_Plan.md` | 各 Phase 計畫、介面、實作狀態 |
| `future_work.md` | 延後項目 |
| `handoff/YYYY-MM-DD_階段_主題.md` | 給 Codex 的交接 prompt |
| `AGENTS.md` | Codex 的規則（Codex 只讀這份，不讀 CLAUDE.md） |
| `README.md` | 安裝、執行、狀態表 |

- 程式碼在 `src/`（Python package），工具在 `utils/`，測試在 `tests/`。
- 規則改動一律先改 `MILESTONE.md` 的決策紀錄，再同步 `Implementation_Plan.md` 與進行中的 handoff。

---

4. 與 Codex 分工

本專案採 Claude × Codex 混合開發。Claude 負責想清楚、定案、寫文件與核心邏輯；Codex 照規格實作；使用者拍板、review、合併 PR。

Claude 負責
- 架構與「要做什麼」：提方案讓使用者選，定案後以 D 編號寫回 `MILESTONE.md`。
- 核心邏輯（錯了會讓結果幾何錯誤或無法驗證）：
  - `src/projection.py`：座標系約定、旋轉矩陣、equirect ↔ perspective、lat/lng → ENU
  - `src/matching.py`：位姿估計（R、t、尺度）、品質門檻
  - `src/pixel_transfer.py`：warp 公式、遮擋 / z-buffer 規則、merge 策略
  - `src/depth.py`：`scale_align` 與遮擋判斷
  - 評估指標的定義（coverage、R / t 角度誤差、SSIM / PSNR 的計算範圍）
  - 座標轉換一律先寫數學推導並數值驗證，再寫程式或寫成規格
- 核心邏輯可以自己寫，或寫成非常具體的規格（公式、邊界、測試案例）交給 Codex，依額度與風險判斷。
- 交接 prompt：拆小項目，列已拍板決策、要接的現有程式、已知陷阱、**測試案例清單（邊界條件由 Claude 列）**、建議模型、回報格式。
- Review：只看 Codex 回報與相關 diff，不重讀整包程式；重點看核心模組、`data_loader` 的 cache / metadata、`inpainting` 的 mask 處理。

Codex 負責
- `src/data_loader.py` 的 I/O、`src/pipeline.py` 的串接與 CLI、結果儲存
- 照 Claude 列的案例寫 pytest；ruff / 相依 / `.gitignore` 設定；README 狀態表與安裝步驟
- 依 Claude 規格修改非核心模組（例：`src/inpainting.py`）
- 小修（文字、單一 bug）由使用者直接交給 Codex，不經過 Claude

界線（Codex 不可以做）
- 不改規格文件與核心模組演算法；規格沒寫或與程式矛盾的行為列「待決定」
- 不勾驗收清單、不碰 `.env` / API key、不打真的付費 API
- 不直接 commit 到 `main` 或開發項目分支、不 merge PR

---

5. 流程

1. Claude 與使用者定案 → 寫回文件 → 產出 `handoff/YYYY-MM-DD_階段_主題.md` → Claude 開 `docs-<主題>` 分支並開 PR 到 `main`，使用者合併。**文件要在開開發項目分支之前進 `main`**，Codex 才看得到。
2. 使用者從 `main` 開開發項目分支（例 `p5-infra`），每個小項目開一個 Codex session（〈共用前言〉＋〈任務〉），或把整份 handoff 交給 Codex 當協調者。
3. Codex 在小項目分支（例 `p5-infra-1`）實作，開 PR 回開發項目分支，PR 說明附回報。
4. 使用者 review、合併；需要時把回報或 PR 連結帶回 Claude。
5. 所有小項目合併後，使用者在開發項目分支統一驗收；Codex 開 開發項目分支 → `main` 的 PR。
6. 合併 `main` 前 Claude 提醒要補做的事（套件、模型權重、`.env`、快取清除、LaMa 路徑）。

---

6. 分支（GitHub）

```
main               正式（開發項目驗收完才由使用者合併）
└─ p5-infra        開發項目，一個 handoff 一條，從 main 開
   └─ p5-infra-1   小項目，一個一條，從開發項目分支開
```
- Remote：`github.com/LuckyPigeon/deep-street-view-inpainting-via-google-street-view`（private，2026-11-05 由 GitLab 搬來，GitLab 已刪除）。用 Pull Request（PR），CLI 為 `gh`。
- 換行一律 LF（`.gitattributes`：`* text=auto eol=lf`）。
- 名稱用連字號、不用斜線；開發項目名 `s<階段>-<主題>`（例 `s2-geometry`；`p5-infra` 為改階段制前的舊名，等同階段 1），小項目加 `-<序號>`。
- 合併順序：小項目 → 開發項目 → `main`。PR 一律由使用者合併，Claude 與 Codex 都不 merge。
- Claude 的文件改動：開 `docs-<主題>` 分支 → PR 到 `main`，由使用者合併（不直接 push `main`）。
- 開發項目進行中 Claude 改了規格（已進 `main`）→ 下一個小項目 prompt 要求 Codex 先 `git merge origin/main` 進開發項目分支；不 rebase 已推送歷史。

---

7. 交接 prompt 格式

存成 `handoff/YYYY-MM-DD_階段_主題.md`：

```
# 〈階段〉Codex 交接 prompt — 〈主題〉
> 建立日期｜規格正本：〈文件與章節〉（改規格先改文件，再同步這份）
> 用法：每個小項目開一次 Codex session =〈共用前言〉＋該小項目〈任務〉；或整份交給 Codex 當協調者，依 AGENTS.md 一次開一個子 session。
> 建議模型：協調者〈輕度〉；X-1〈高〉、X-2〈中度〉…
> 順序：X-1 → X-2 → …；哪些步驟是使用者手動。
> 分支：開發項目分支名稱；小項目分支與 PR 目標。
> 前提：開工前要先完成的事。

## 〈共用前言〉（每次都貼）
- repo 與開發項目分支，先讀 AGENTS.md 並遵守
- 本階段要做什麼、現在的狀態、已拍板的決策 D…（不要改）、已知陷阱
- 「規格沒寫到或與程式矛盾 → 列待決定；只做指定小項目，做完停下來，依 AGENTS.md 格式回報」

## 〈任務〉X-1 〈名稱〉（建議模型：〈強度〉）
任務 X-1（分支 xxx-1 → PR 到 xxx）：
1. 編號步驟（檔案、函式、文字都寫具體）
驗收：要通過的指令與行為（含測試案例表）
不要做：範圍外的事
```

拆法：
- 依「核心 / 資料層 → I/O → 串接 → 收尾」拆，每個小項目可單獨驗收。
- 核心邏輯放第一個，測試案例清單寫在同一個小項目裡。
- 未定案的文字標「暫定」。
- 最後一個小項目彙整「實作推出來的規則」「暫定文字」「待決定」，並開 開發項目分支 → `main` 的 PR。

選模型（2026/11，Codex 用 GPT-6.1 Sol；強度：輕度 → 中度 → 高 → 超高 → Ultra）：

| 用途 | 建議 |
|---|---|
| 協調者、讀檔、小修 | Sol 輕度 |
| 照案例寫測試、lint、文件、I/O | Sol 中度 |
| 非核心但有數值細節（mask 混合、cache 正規化、重試） | Sol 高 |
| 核心幾何若交給 Codex | Sol 高或超高 |

模型名稱與選項會變，產 prompt 前不確定就先查。

---

8. AGENTS.md 同步規則

改了本檔第 3–7 節，或 `MILESTONE.md` 中影響 Codex 的決策（程式風格、目錄結構、分支、測試規則），**同一次 commit 內**同步改 `AGENTS.md`。

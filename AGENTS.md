# AGENTS.md — streetview_inpaint

這份檔案是給 Codex 的工作規則。每個 session 開始前先讀完並遵守。
所有回報、PR 說明、文件一律使用**繁體中文**；程式碼註解使用英文。

---

## 1. 專案簡介與文件位置

從街景影像（Mapillary 開放授權影像與自拍照片）移除障礙物（車輛）：分割出車輛 → 從其他影像取得被遮擋的背景 → 把像素轉回目標影像 → 殘餘空洞用 LaMa inpainting 補。

| 文件 | 內容 | 誰可以改 |
|---|---|---|
| `README.md` | 模組總覽、實作狀態表、安裝方式 | 你可以更新**狀態表與安裝步驟**；技術決策段落不可改 |
| `MILESTONE.md` | 數學推導、設計決策（規格正本） | **只能讀** |
| `Implementation_Plan.md` | 各 Phase 計畫（規格正本） | **只能讀** |
| `future_work.md` | 延後項目 | **只能讀**；想到新項目列在回報「待決定」 |
| `.gitignore`、`pyproject.toml`、`requirements*.txt` | 工具設定 | 只在 prompt 指定時改 |
| `handoff/*.md` | 交接 prompt，你的任務來源 | **只能讀** |
| `CLAUDE.md` | Claude 的規則 | **只能讀** |

目錄（每個檔案一個職責，不要跨模組混寫）：
```
src/                    Python package（有 __init__.py）
  data_loader.py        影像取得與快取（I/O）
  projection.py         幾何運算（核心，不可改）
  segmentation.py       YOLOv8-seg 推論
  matching.py           特徵匹配與位姿估計（核心，不可改）
  depth.py              深度推論（scale_align 為核心）
  pixel_transfer.py     像素轉移（核心，不可改）
  inpainting.py         LaMa / Telea
  pipeline.py           串接與評估
utils/                  格式轉換等工具
tests/                  pytest
handoff/                交接 prompt
spike/                  階段 3 可行性驗證（Claude 主導；src/ 不得 import；spike/outputs/ 不進版控）
```

Import 規則（D13）：
- `src/` 內模組互相引用用**相對 import**：`from .projection import build_camera_matrix`。
- 測試與外部程式用 `from src.projection import ...`。
- 一律從 **repo 根目錄**執行：`python -m src.projection`（不要 `cd src` 再執行，也不要 `python src/projection.py`）。

## 2. 你的角色

- 只做交接 prompt 指定的**那一個子任務**，做完、開 PR、回報，然後停下來。
- 規格沒寫到、或規格與程式碼矛盾 → **不要自己決定**，列在回報「待決定」並附建議。
- 不確定某段程式屬不屬於這次範圍 → 不做，列「待決定」。

## 3. 不可以做的事

1. **不改核心邏輯**：`src/projection.py`、`src/matching.py`、`src/pixel_transfer.py` 的演算法與數學，以及 `src/depth.py` 的 `scale_align`、遮擋判斷。只有 prompt 明確寫「修改 X 函式」時才能動，而且只動那個函式。發現 bug → 寫測試重現、標 `@pytest.mark.xfail(reason="...")`，列在回報，不要修。
2. **不改規格文件**（MILESTONE、Implementation_Plan、future_work、CLAUDE.md、handoff）。
3. **不勾驗收清單**，使用者驗收後才勾。
4. **不碰 API key 與正式設定**：不建立、不讀出、不印出 `.env` 內容；不把任何 key 寫進程式、測試、log 或 commit。測試一律不打真的 Google API（見 §8）。
5. **不直接 commit 到 `main` 或開發項目分支**（只在小項目分支 commit），**不 merge 任何 PR**（包含自己開的）。
6. 不 rebase 或 force push 已推送的分支。
7. 不自己加新的大型相依套件（新模型、新框架）；需要時列「待決定」。

## 4. 分支與 PR（GitHub）

```
main               正式（開發項目驗收完才由使用者合併）
└─ p5-infra        開發項目，一個交接 prompt 一條，從 main 開
   └─ p5-infra-1   小項目（子任務），一個一條，從開發項目分支開
```

- Remote 在 GitHub（`github.com/LuckyPigeon/deep-street-view-inpainting-via-google-street-view`，private），用 **Pull Request（PR）**，CLI 用 `gh`。開 PR：`gh pr create --base p5-infra --head p5-infra-1 --title "..." --body-file report.md`。`gh` 不可用或未登入 → 推分支後在回報寫明，讓使用者手動開 PR。
- 分支名稱用**連字號**，不用斜線（`p5-infra` 與 `p5-infra-1` 才能並存）。
- 小項目分支從**開發項目分支**開，PR 目標是**開發項目分支**。開發項目的最後一個小項目另開 PR：開發項目分支 → `main`。
- 合併順序：`p5-infra-1` → `p5-infra`，全部小項目合併後使用者在 `p5-infra` 驗收，再 `p5-infra` → `main`。
- 開工前：
  1. `git fetch origin`
  2. 確認前一個小項目的 PR **已合併**進開發項目分支；沒合併就停下來回報，不要開工。
  3. `git checkout <開發項目分支> && git pull`，再開小項目分支。
  4. prompt 若要求「先把 main 合併進開發項目分支」（Claude 中途改了規格時），用 `git merge origin/main`（不要 rebase）。
- PR 標題：`[p5-infra-1] 測試與 lint 基礎建設`；PR 說明 = 依 §12 格式的完整回報。
- 為什麼不能碰 `main`：`main` 代表已驗收的版本；`.env` 裡的 Mapillary token 屬於使用者個人帳號，外洩或被濫用會被停權，任何會打 API 的程式或測試都不能跑在 CI / 正式設定上。

## 5. 決策規則

- 文件沒寫、但實作一定會決定的行為（覆蓋舊快取、座標越界時的處理、重試次數、API 回傳錯誤、空結果、重複呼叫、檔案已存在），照最保守的做法實作，並全部列在回報「實作推出來的規則」。
- 與文件不同的取捨（例如文件寫 A，你因為某原因做 B）→ 列「與文件不一樣的取捨」，附理由。
- log / 錯誤訊息的文字可以自己寫（英文），但使用者會看到的 README 段落若 prompt 標「暫定」，列在「暫定文字」。

## 6. 用語與慣例

| 用語 | 意思 |
|---|---|
| target / target frame | 有障礙物、要被修補的影像 |
| reference / ref | 提供背景像素的其他影像 |
| hole / hole mask | 障礙物遮罩，`uint8`，255 = 洞，0 = 正常 |
| residual mask | pixel transfer 後仍未補到的洞 |
| coverage | 補到的洞像素比例，[0, 1] |
| heading | 指南針方位角，度，0 = 北、90 = 東，順時針 |
| pitch | 仰角，度，正 = 往上 |

- 影像一律 **BGR、`uint8`、shape (H, W, 3)**（OpenCV 慣例）；遮罩 `(H, W) uint8`，只有 0 與 255。
- 像素座標一律 `(u, v)` = `(x, y)` = `(column, row)`；陣列索引是 `img[v, u]`。`np.where` 回傳 `(rows, cols)` = `(v, u)`，注意順序。
- 角度：對外介面用**度**，函式內部轉弧度。
- 時間戳記（cache metadata）：ISO 8601，**UTC**，例如 `2026-11-03T02:00:00Z`。
- 回傳結果用 `@dataclass`（照現有 `SegmentationResult`、`MatchResult` 的寫法）。
- 模型一律走 singleton / registry 載入（照 `ModelRegistry`），不在函式內重複載入。

## 7. 程式風格

自動修正先跑：`ruff format . && ruff check --fix .`

- Python ≥ 3.10，檔案開頭 `from __future__ import annotations`。
- 換行：一律 LF，由 `.gitattributes`（`* text=auto eol=lf`）控制；不要整檔轉換換行符號（會讓 diff 變成整檔）。
- 縮排 4 空格；行寬 100；字串用**雙引號**。
- 型別標註：所有公開函式的參數與回傳值都要標。
- 公開函式要有 NumPy 風格 docstring（`Parameters` / `Returns` / `Raises`），並寫出陣列 shape 與 dtype：
  ```python
  # 正確
  def foo(mask: np.ndarray) -> float:
      """
      Parameters
      ----------
      mask : (H, W) uint8
          255 = hole.
      """
  # 錯誤：沒有 shape / dtype
  def foo(mask):
      """mask: the mask"""
  ```
- **邊界檢查必做**：每個影像處理函式開頭驗證 shape、dtype、ndim，錯誤時 `raise ValueError`，訊息寫出實際收到的 shape/dtype。座標取值前 `np.clip` 或先過濾越界。
  ```python
  # 正確
  u = np.clip(u, 0, W - 1)
  # 錯誤：可能 IndexError 或負索引取到另一端
  value = img[v, u]
  ```
- 向量化：不准用 Python for 迴圈逐像素處理；逐 instance（例如逐個 mask）的迴圈可以。
- 用 `logging.getLogger(__name__)`，不用 `print`（`__main__` 區塊除外）。
- 不用可變預設參數（`def f(x: list = [])` → 改 `x: list | None = None`）。現有程式碼的同類問題列「待決定」，不要順手改核心模組。

## 8. 後端／資料規則

- **資料來源（D23）**：Mapillary（CC BY-SA 4.0）與本機照片。**不使用 Google 街景**：程式、測試、文件都不得新增 Google Maps API 的呼叫。
- **Mapillary API（D24）**：
  - token 只從環境變數 `MAPILLARY_ACCESS_TOKEN` 讀（`python-dotenv`），缺少時 `raise RuntimeError`，訊息不得包含 token。
  - token 只放 `Authorization: OAuth <token>` header，只送給 `graph.mapillary.com`；**永遠不放進 URL**；下載影像的 CDN 網址不帶 token。
  - **D17**：例外訊息、traceback、log 都不得出現 token 或完整請求 URL。不呼叫 `raise_for_status()`；錯誤訊息只用 endpoint 名稱、狀態碼、例外類別名稱組成；包裝 `requests` 例外一律 `raise ... from None`；不用 `str(exc)` / `repr(exc)` / `response.url`；不對 urllib3 開 DEBUG。
  - **測試一律 mock HTTP**（`responses`），不得打真的 API。真 API 的整合測試標 `@pytest.mark.network`，預設不跑。
- **授權標示（D25）**：每張影像都帶 `attribution`；任何輸出（影像、報告、README 範例）都保留來源標示。
- **Disk cache**：Mapillary 影像以 image id 與尺寸為 key（`.streetview_cache/mapillary/<id>_<size>.jpg`＋`.json`）；目錄要在 `.gitignore`。本機照片不快取。
- **模型權重**（`.pt`、LaMa checkpoint）不 commit；路徑由參數或環境變數給。
- **依賴鎖版本（D21）**：PyPI 套件用 `==`；git 安裝的套件鎖完整 commit hash；`torch.hub.load` 指定 `repo:tag`。新增依賴同樣要鎖，且列在回報。
- **測試**：放 `tests/test_<module>.py`；需要 GPU 或模型權重的測試標 `@pytest.mark.model`，預設不跑。新測試一定要能被 `pytest` 預設指令收集到。
- Python 常見陷阱：`cv2.resize` 參數是 `(W, H)`；`cv2.remap` 的 map 必須 `float32`；uint8 相加會溢位，先轉 `float64`；`np.where(mask)` 回 `(v, u)`。

## 9. 交付前檢查指令

```bash
ruff format --check .
ruff check .
pytest -m "not network and not model"
python -m src.projection      # 舊的 sanity check 仍要能跑
```
跑不了（例如環境缺套件）就在回報「檢查結果」寫明原因與錯誤訊息，不要跳過不說。

## 10. Commit

- 作者：沿用 repo 既有設定（`LuckyPigeon <lucky90322@gmail.com>`）；不要改 global git config。
- 訊息格式：`[p5-infra-1] 動詞開頭的簡述`，例：`[p5-infra-1] Add pytest config and convert projection sanity checks`。
- 一個 commit 做一件事；不要把格式化與邏輯改動混在同一個 commit（先 commit 格式化）。

## 11. 協調者模式（使用者把整份 `handoff/*.md` 交給你時）

- 一次只開**一個**子任務的 session，照 prompt 的順序。子任務彼此相依，**不要平行開**（平行會各自從舊的開發項目分支出發、互相衝突，也跳過使用者 review）。
- 給子 session 的內容 =〈共用前言〉＋該子任務〈任務〉**原文**，不改寫、不摘要，並要求它先讀 `AGENTS.md`。
- 子任務開出 PR 後**停下來**，等使用者合併並說「繼續」才開下一個。
- 協調者自己不寫程式、不 merge、不改規格；子 session 的回報原樣轉給使用者。
- 標「使用者手動」的步驟不代做，輪到時提醒使用者。
- 全部完成後彙整所有子任務的「實作推出來的規則」「暫定文字」「待決定」。
- 協調者建議用 Sol 輕度。

## 12. 回報格式（固定）

```
## 1. 分支與 PR
分支：p5-infra-1 → p5-infra（最後一個小項目另附 p5-infra → main 的 PR）｜PR：<連結>｜commit：<hash 列表>

## 2. 做了什麼
（逐條對照子任務步驟編號）

## 3. 檢查結果
（§9 每個指令的結果；失敗附錯誤訊息）

## 4. 部署步驟
（使用者要手動做的事：安裝套件、設定 .env、下載權重；合併 main 前要補做的事）

## 5. 實作推出來的規則
## 6. 暫定文字
## 7. 待決定（附建議）
## 8. 與文件不一樣的取捨
```
沒有內容的段落寫「無」，不要刪掉段落。

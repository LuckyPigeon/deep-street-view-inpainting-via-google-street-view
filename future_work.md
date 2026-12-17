# Future work — streetview_inpaint

延後項目。新增項目請附來源（決策編號或討論日期）與觸發條件（什麼情況下要做）。
Codex 不修改本檔；想到新項目列在回報「待決定」。

| # | 項目 | 來源 | 何時做 |
|---|---|---|---|
| F1 | 精確遮擋判斷：以逐像素背景深度取代 hole 周圍 ring-median | Phase 3 | v2 完成、coverage 實驗顯示 ring-median 誤判多時 |
| F2 | `lama_python`：直接 import LaMa 模型，免 subprocess 與暫存檔 | Phase 4 | 批次處理速度成為瓶頸時 |
| F3 | ZoeDepth 尺度微調：用三角化的稀疏匹配點校正深度尺度（同時讓 MiDaS 可進 v2） | D7、D15 | GPS 基線誤差造成 warp 偏移明顯時 |
| F4 | 全景路徑：equirect 需依拍攝方向加偏移（Mapillary spherical 影像） | MILESTONE §5、D26 | 階段 2b（使用 Mapillary 全景時） |
| F5 | 偵測類別擴充：truck (7)、motorcycle (3)、person (0) | Implementation_Plan Phase 2 | 台灣街景機車多，階段 3 spike 評估時決定 |
| F6 | 前向 warp 裂縫處理的進階做法（splat 權重、反向 refine） | D8 | 6-3 的基本版不足時 |
| F7 | Reference 基線範圍實驗（暫定 5–15 m） | MILESTONE「Reference 選擇」 | 已併入階段 3（MILESTONE §10），保留追蹤 |
| F8 | CI（GitHub Actions：ruff + pytest，不含 network / model） | P5-1 | P5 合併後 |
| F9 | 高度差：metadata 無高度，坡道場景假設 ΔY = 0 會有誤差 | MILESTONE §8.2 | 坡道場景失敗時 |
| F10 | 深度模型重新選型（ZoeDepth 為 2023 年模型） | D19 | 階段 3 若選深度法 |
| F11 | ~~Google Maps Platform 條款的快取限制~~ **結案（2026-12-17）**：改用 Mapillary＋自拍照片（D23） | 2026-12-16 資安檢查 | — |
| F12 | 輸出影像含路人臉部與車牌，公開前需模糊化 | 2026-12-16 資安檢查 | 任何對外展示前 |
| F13 | 分支保護：免費方案 private repo 無法啟用；改用 Pro 或定期檢查 `main` 歷史 | 2026-12-16 資安檢查 | 有協作者加入時 |
| F14 | 鏡頭畸變校正：Mapillary `camera_parameters` 的 k1、k2，手機照片的畸變 | D23、P5-2 | 階段 3 發現邊緣對不準時 |
| F15 | repo 名稱仍含 `google-street-view`，考慮改名（GitHub 會自動轉址） | D23 | 對外公開前 |
| F16 | 其他開放授權街景來源（例如 KartaView），補 Mapillary 覆蓋不足的地點 | D23 | 階段 3 發現覆蓋不足時 |

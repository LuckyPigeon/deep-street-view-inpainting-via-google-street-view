# Future work — streetview_inpaint

延後項目。新增項目請附來源（決策編號或討論日期）與觸發條件（什麼情況下要做）。
Codex 不修改本檔；想到新項目列在回報「待決定」。

| # | 項目 | 來源 | 何時做 |
|---|---|---|---|
| F1 | 精確遮擋判斷：以逐像素背景深度取代 hole 周圍 ring-median | Phase 3 | v2 完成、coverage 實驗顯示 ring-median 誤判多時 |
| F2 | `lama_python`：直接 import LaMa 模型，免 subprocess 與暫存檔 | Phase 4 | 批次處理速度成為瓶頸時 |
| F3 | ZoeDepth 尺度微調：用三角化的稀疏匹配點校正深度尺度（同時讓 MiDaS 可進 v2） | D7、D15 | GPS 基線誤差造成 warp 偏移明顯時 |
| F4 | 全景 tiles 路徑：equirect 需加 pano `center_heading` 偏移 | MILESTONE §5 | 改用全景圖而非 Static API crop 時 |
| F5 | 偵測類別擴充：truck (7)、motorcycle (3)、person (0) | Implementation_Plan Phase 2 | 台灣街景機車多，Phase 7 評估時決定 |
| F6 | 前向 warp 裂縫處理的進階做法（splat 權重、反向 refine） | D8 | 6-3 的基本版不足時 |
| F7 | Reference 基線範圍實驗（暫定 5–15 m） | MILESTONE「Reference 選擇」 | Phase 7 |
| F8 | CI（GitHub Actions：ruff + pytest，不含 network / model） | P5-1 | P5 合併後 |
| F9 | 高度差：metadata 無高度，坡道場景假設 ΔY = 0 會有誤差 | MILESTONE §8.2 | 坡道場景失敗時 |

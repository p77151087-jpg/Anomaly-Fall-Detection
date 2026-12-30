# 2026-12-22 進度增補 · 同影格骨架還原

原 docs/current-progress.md 與 docs/acceptance-results.md 均已由歷史實驗雜湊鎖定，這次進度及驗收採同名增補，保持原件不變。

已完成 [Sample 與現行 AlphaPose 同影格對照](../../ur-sample-pose-20261222.md)。五條事前固定路徑、6 支 Validation、791 原幀。正式品質下的合法窗口 510/620 → 549/620，fall-19 為 23/71 → 22/71。現行與還原版共有的背包誤框、人物局部出框及追蹤更新缺口均已留圖。fall-18 的窗口增益發生在人工落地上限之後。六個可見錯點三進三退，另一批七個左肘平均距離增加。

下一步可單獨控制邊界追蹤提案的截短及補邊。先保留現有課堂版，無新模型採用。未重新評分、訓練、校準或訪問 Test 資料。沒有公開上傳。

[離線對照頁](../../../outputs/ur-sample-pose-20261222-001/comparison/index.html) · [驗收紀錄](acceptance-results.md)

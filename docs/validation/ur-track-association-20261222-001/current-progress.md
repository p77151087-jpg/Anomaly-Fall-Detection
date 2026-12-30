# 2026-12-22　重複追蹤與軌跡關聯進度

本輪 `ur-track-association-20261222-001` 已完成，停在六片 Validation 的追蹤與骨架輸入對照。根目錄下的 `docs/current-progress.md` 與 `docs/acceptance-results.md` 已被先前雙分支 AE 的 [lock](../../../runs/ur-dual-branch-ae-20261222-001/lock.json) 納入保護，所以進度與驗收採本輪獨立文件。舊版雜湊和展示流程保持不變。

[尺度保護前輪](../../ur-track-scale-20261222.md) → [事前設計](../../ur-track-association-20261222-plan.md) → [結果](../../ur-track-association-20261222.md) → [驗收](acceptance-results.md)

- 從原始 RGB 重現尺度保護基準，鎖定兩個實驗配方。343 幀試跑後完成六片 791 原幀、兩個候選各自完整回饋。未讀 Test 媒體或特徵，未訓練、校準、評估 Test 或更改 AE＋雙肩。
- fall-09 兩組都消除 7 幀重複確認，主軌從確認至片尾沒有缺幀。只抑制建軌恢復 8/12 窗。重新關聯恢復 12/12 窗，133/156 合法，127/156 合法且當下良好。第 166 幀仍短暫新增一條未確認軌。
- 相對原流程，重新關聯在第 146 個 tick 增加當下良好，第 150 個 tick 失去當下良好。原有的 154–174 仍各只有 23/30 良好。這次未通過事前逐端點要求。fall-18 及 fall-30 分別保留新增的 3、13 個合法窗。其餘三片沒有變動。
- 未追加調整。若繼續研究，優先分離短暫失去品質時的搜尋框尺度效應。維持原門檻，先查原始姿態與影像證據，避免依單一片段選規則。

可從[離線對照頁](../../../outputs/ur-track-association-20261222-001/review/index.html)先看 fall-09 第 150、151、153、166、175 幀。[全片逐幀對照影片](../../../outputs/ur-track-association-20261222-001/review/association.mp4)是 15 fps 慢放診斷，與正式展示影片分開。

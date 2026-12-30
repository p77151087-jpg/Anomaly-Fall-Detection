# 專案進度附錄 · 2026-12-22

[雙分支純 AE 報告](../../ur-dual-branch-ae-20261222.md) · [逐片比較](../../../outputs/ur-dual-branch-ae-20261222-001/comparison.csv) · [驗收](acceptance-results.md)

原 24 支正常 Train 影片訓練一組新模型，8 支正常 Validation 選第 18 輪，28 輪早停。23 支 Validation 得 21/23，F1 0.9286，13 TP、8 TN、0 FP、2 FN、0 unknown。與 Wide、612 維各 22/23 相比，原漏報 fall-19 未改善，另漏 fall-08。相較 612 維共同檢出的 13 支，7 支較早確認，畫面可見跌倒影片卻由 12 支降至 11 支。不採用，不追加參數或候選。正式 Wide AE＋雙肩展示維持原樣，雙分支 Test 未評估。

[既有進度](../../current-progress.md)與[既有驗收](../../acceptance-results.md)都在先前成果的 SHA-256 清單中。本輪更新另存於此處以保留舊成果。

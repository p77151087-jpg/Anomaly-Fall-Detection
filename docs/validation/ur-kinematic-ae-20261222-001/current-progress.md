# 專案進度附錄 · 2026-12-22

[完整方法及逐片報告](../../ur-kinematic-ae-20261222.md) · [驗收結果](acceptance-results.md) · [逐片表](../../../outputs/ur-kinematic-ae-20261222-001/comparison.csv)

已完成一個純重建 AE 對照。637 維輸入由原 512 維 ST-GCN 和 125 維全身動態組成。僅以原 24 支 Train ADL 訓練，正常驗證最低點第 17 輪，實跑 27 輪。23 支 Validation 整體 Accuracy 21/23、Fall F1 0.9333，原 Wide 為 22/23、0.9655。所有原有 TP 及窗口覆蓋率維持。fall-19 仍 FN，新增 adl-35 FP。共同 TP 中 11/14 首警示較早，畫面皆可見的跌倒片中 9/12 較早。不能把時間提前視為準確率上升或確認落地前警示。

本輪停止，不採用新模型，正式 AE＋雙肩展示維持原狀。Test 未評估，新模型 Test 未知。[原進度](../../current-progress.md) 和 [原驗收](../../acceptance-results.md) 已在 [既有展示鎖](../classroom-validation-20261220-001/input-lock.json) 以及 [前一輪實驗鎖](../../../runs/ur-predictive-ae-20261222-001/lock.json) 中，本次以同名附錄保留兩個歷史檔案的 SHA-256。

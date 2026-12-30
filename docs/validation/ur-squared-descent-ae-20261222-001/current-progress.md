# 2026-12-22　共同下降幅度平方純 AE 進度附錄

[既有進度索引](../../current-progress.md)已列入舊成果雜湊清單。本輪另存[報告](../../ur-squared-descent-ae-20261222.md)、[事前規格](../../ur-squared-descent-ae-20261222-plan.md)、[驗收](acceptance-results.md)和[逐片比較](../../../outputs/ur-squared-descent-ae-20261222-001/comparison.csv)。

- `ur-squared-descent-ae-20261222-001` 已依事前規格完成一次實際訓練。方向版共同下降欄共 24 維在標準化前平方。其餘 684 維與遮罩完全一致。只有原 24 支 Train ADL 更新 Scaler 及 AE。正常 Validation 選第 31 輪，41 輪早停。
- 23 支 Validation 結果為 15 TP、8 TN、零 FP／FN／unknown，整體 Accuracy 23/23、Fall F1 1.0000。比原版及方向版各增加 1 支判對。維持 adl-16、adl-35 正常並救回 fall-19。adl-35 恰等於門檻，無額外餘裕。
- 23 支皆完成原始 RGB 重播，與 CSV 事件及顯示條件一致。首次可見的跌倒影片增加至 14/15。fall-19 在第 49–51 格可見，fall-18 只有 1 格可見，fall-30 有事件但無可見警示。fall-06、fall-09 各有兩次事件。
- 本次三個純 AE 的 Validation 最佳候選為平方版。Test 未評估，泛化未知。未改課堂展示、Live Demo、Notebook、五分鐘影片或任何舊實驗，沒有自動部署。停止本輪實驗。

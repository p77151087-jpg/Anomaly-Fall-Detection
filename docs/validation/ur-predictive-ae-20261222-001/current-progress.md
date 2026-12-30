# 專案進度附錄 · 2026-12-22

[預測式 AE 實驗報告](../../ur-predictive-ae-20261222.md) · [驗收紀錄](acceptance-results.md) · [完整逐片表](../../../outputs/ur-predictive-ae-20261222-001/comparison.csv)

已用原 UR 24 支 Train ADL 完成單一純預測式自編碼器。從 8 個連續合法 ST-GCN 特徵預測下一窗，無雙肩分支。第 19 輪正常驗證 MSE 最低，第 29 輪停止。Validation 20/23、Fall F1 0.8966，低於原 Wide 的 22/23、0.9655。原 fall-19 仍漏報，另有 fall-08 漏報和 adl-35 誤報。兩版共同檢出的 13 支首警示中位差為 −0.067 秒，能顯示警示的跌倒片由 12 支降至 10 支。

本次不採用新模型。原正式 AE＋雙肩展示及純 Wide 基準均保留。新方法的 Test 表現未知。後續研究若要改善本次錯誤，可優先檢查正常片與跌倒片的特徵重疊、暖機後的短段覆蓋，無法只用下降門檻解決。本輪已停止，未追加候選。

現有 [專案進度](../../current-progress.md) 與 [驗收紀錄](../../acceptance-results.md) 都在 [課堂展示來源清單](../classroom-validation-20261220-001/input-lock.json) 中，故兩份文件的新增內容另存於本目錄。原始檔的 SHA-256 維持與清單相同。

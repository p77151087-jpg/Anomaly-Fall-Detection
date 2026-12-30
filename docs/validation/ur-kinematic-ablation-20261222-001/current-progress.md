# 專案進度附錄 · 2026-12-22

[四類動態 AE 消融報告](../../ur-kinematic-ablation-20261222.md) · [完整 CSV](../../../outputs/ur-kinematic-ablation-20261222-001/comparison.csv) · [驗收附錄](acceptance-results.md)

僅移除關節相對速度，保留 512 維 ST-GCN 和四類共 100 維動態量。完成原 24 支 Train ADL 單一訓練，8 支正常 Validation 選第 55 輪，65 輪停止。完整 23 支 Validation 判對 22 支，Fall F1 0.9655。相對五類版消除 adl-35 的兩次誤報，fall-19 仍漏報，與 Wide 的影片判定完全相同。相對 Wide 的共同 TP 中 9/14 首警示較早，但有 3 支跌倒片出現中斷後再次觸發。

結論為不部署，保留 Wide 純 AE 參照及正式 AE＋雙肩展示。未評估 Test。由於[歷史來源鎖](../../../runs/ur-kinematic-ae-20261222-001/lock.json)已固定[原進度](../../current-progress.md)和[驗收紀錄](../../acceptance-results.md)，本輪更新另存這兩份同名附錄，保留原始位元組。

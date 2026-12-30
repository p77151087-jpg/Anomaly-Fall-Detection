# 專案進度附錄 · 612 維純 AE 單次 Test

2026-12-22　[完整報告](../../ur-kinematic-ablation-test-20261222.md) · [驗收](acceptance-results.md) · [逐片比較](../../../outputs/ur-kinematic-ablation-test-20261222-001/comparison.csv)

使用者授權對原本 23 支 Test 做一次 612 維凍結推論。沒有重訓、改規則、校準或改正式展示。612 維純 AE 判對 20/23（86.96%），Fall F1 0.8889。相較 Wide 新檢出 fall-03、fall-27，保留先前所有 TP、TN，剩餘漏報 fall-20、fall-21、fall-23。無誤報、無 unknown。12 支 TP 中 10 支有可見警示，fall-17 及 fall-27 未達當前骨架品質條件。原正式 AE＋雙肩仍為 22/23，唯一誤報是 adl-14 下蹲。

單次評估已完成，未授權其他模型的 Test。Test 曾被查看過，沒有因本次結果改選模型。此附錄更新[原進度](../../current-progress.md)後續狀態，保留原始雜湊以及訓練時未準備 Test 的事實。

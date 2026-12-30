# 2026-12-22　708 維平方純 AE 的 Test 已結案

這是[進度主檔](../../current-progress.md)的追加紀錄。主檔及原 [Train／Validation 報告](../../ur-squared-descent-ae-20261222.md)已納入舊成果雜湊，保留當時「尚未跑 Test」的狀態。本次另建 `ur-squared-descent-test-20261222-001`，已在使用者授權下對原 23 支 Test 完成一次推論。

原 24 支 Train ADL 訓練的第 31 輪權重、Scaler、Validation 門檻與 K3 不變。平方版在 Validation 判對 23/23，在原 Test 判對 22/23。正常 8/8，跌倒 14/15，Fall F1 0.9655。唯一漏報 fall-20 的最高單窗誤差低於原門檻。fall-21 有事件，但當下只有 7 個合格關節，接著斷軌，依原顯示條件無可見警示。

與正式版相同的 22/23 掩蓋了兩種不同的錯誤。正式版在 adl-14 下蹲時誤報，但能檢出 fall-20。這次保留原展示版本，沒有用 Test 再挑選模型或門檻。切分曾由其他版本評估，僅作配對比較。

[完整比較與逐片警示](../../ur-squared-descent-test-20261222.md)　·　[驗收紀錄](acceptance-results.md)　·　[執行完成紀錄](../../../outputs/ur-squared-descent-test-20261222-001/completed.json)　·　[唯讀驗證結果](../../../outputs/ur-squared-descent-test-20261222-001/verification.json)

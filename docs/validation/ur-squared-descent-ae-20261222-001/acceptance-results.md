# 2026-12-22　平方版 708 維純 AE 驗收附錄

[實驗報告](../../ur-squared-descent-ae-20261222.md)　·　[進度附錄](current-progress.md)　·　[原驗收索引](../../acceptance-results.md)　·　[獨立驗算](verified.json)　·　[逐片核對](verification.csv)

## 事前條件與結論

| 項目 | 實際結果 | 判定 |
|---|---|---|
| 僅 24 Train ADL 擬合 | 3,638 窗，8 支正常 Validation 的 1,427 窗只選 checkpoint | 通過 |
| 單一變因 | 共同下降 d² 共 24 欄，684 其他欄及遮罩相同 | 通過 |
| 影片與覆蓋率 | 23/23，15 TP、8 TN，誤報、漏報、unknown 均為零。合法端點 2,287/2,710，K3 端點 2,237/2,710 | 通過 |
| 三支目標 | fall-19 TP，adl-16、adl-35 TN，其他 20 支均維持正確 | 通過 |
| 畫面品質 | 原 12 支可見跌倒全部保留，新增 fall-18、fall-19，零正常片可見警示 | 通過原條件 |
| 畫面限制 | fall-18 可見 1 格，fall-19 可見 3 格，fall-30 無可見警示 | 未達全片可見 |
| 評估界線 | 只校準一次，Test 23 項為 not_prepared 且無資料路徑，沒有讀 Test 影像或特徵 | 通過 |

此結果只適用於已多次比較的原 Validation。原版及方向版均有 22/23。平方版正常 Validation 最低 Loss 為 0.144612，比方向版的 0.144359 略高。實際提升依據為影片級判定及混淆矩陣。保留平方版研究成果，正式展示不變。

## synthetic

[風險測試](synthetic.xml)最終 116 項全數通過，含[新增測試](../../../tests/test_squared_descent_ae.py)。檢查精確欄位與遮罩、重複平方、快取隔離、非有限值、資料切分、時間順序、Scaler、校準、嚴格大於、K3 重置、顯示與防覆蓋。首次系統暫存路徑位於專案外，既有測試中 115 項通過，1 項因 relative_to 無法以專案為基準而失敗。改在專案內另建未用過的暫存路徑後整組通過，未改測試或資料邊界。合成資料檢查不計入實際訓練或辨識成績。

下列測試使用全新的專案內暫存目錄，避免 pytest 共用已有的 basetemp。

```powershell
$testTemp = Join-Path '.artifacts' ('squared-risk-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider --basetemp=$testTemp tests/test_squared_descent_ae.py tests/test_directional_ae.py tests/test_shoulder_input_ae.py tests/test_kinematic_ae.py tests/test_kinematic_ablation.py tests/test_predictive_ae.py tests/test_dual_branch_ae.py tests/test_events_metrics.py tests/test_dense_schedule.py tests/test_calibration_profiles.py tests/test_training_cache.py tests/test_train_validation_scope.py
```

## real_feature_smoke

[實際影像小樣本](../../../runs/ur-squared-descent-ae-20261222-001/smoke.json)先跑 Train adl-05、Validation adl-04 的前三個合法窗口。人物偵測、AlphaPose、ST-GCN 依原權重嚴格載入。取樣格 31–33 的追蹤與骨架、512 維 ST-GCN 輸出、時間及品質與原快取一致，每片輸出 3×708。兩片共同下降數值各有 1、9 處被平方改變。通過後另建[47 片新快取索引](../../../runs/ur-squared-descent-ae-20261222-001/derived-index.json)，共 6,001 窗，無 Test 內容。

## real_end_to_end

- 新模型由 Validation 原 RGB 全流程重跑 [23 片](../../../runs/ur-squared-descent-ae-20261222-001/raw-validation/clips.csv)，3,373 個原始影格，3,377 個 30 Hz 時序格，2,917 個逐軌排程，2,363 個合法特徵完全一致，含缺值位置。原始分數有 450 列浮點差異，分數與 K3 的最大絕對差為 1.90735 × 10⁻⁶。與正式 CSV 相比狀態、事件界線及可見軌跡均無改變。上游偵測程式有 CUDA 張量建構方式的相容性警告，推論完成且沒有降級。
- [獨立核對程式](../../../scripts/squared_descent_ae/audit.py)由同軌骨架重建方向與平方輸入，驗證前段特徵、時間、遮罩及來源。Train 均值、標準差及有效樣本數逐欄核對。確認抽樣與兩基準對齊，完整對照早停及最佳正常 Loss。獨立前向逐窗驗算新 AE 的 2,363 筆有效分數、分組貢獻、24 個校準候選中的最佳門檻與分母。兩個基準沿用已封存輸出，三版各自重算 K3、事件、當下關節條件及首次警示時間。
- [首次警示重建誤差](../../../outputs/ur-squared-descent-ae-20261222-001/first-alarm-attribution.csv)以平方版首次 K3 中的最低分窗口對齊三版。該表只供事後解釋，不能作為新警示規則。畫面驗收以實際重跑時同軌可見狀態為準，沒有新增逐像素瀏覽器驗收或人工時間真值。

## 保存與可追溯性

使用 codebase-memory Verify 先查 graph、trace、snippet 與 coverage，起始索引時間 2026-12-22T09:39:13Z。部分圖關係同名指向歷史來源，依實際 import 與原始碼核對。資料、快取、runs 及 outputs 等排除項或尚未追蹤的新增檔，依原始內容、獨立運算和雜湊補驗。圖本身不代表這些資料均已索引。完整性檢查涵蓋原成果 1,529 檔，包括既有兩版模型、上輪診斷及正式展示所列檔案。舊文件索引也在保護清單中，新增具名附錄。

| 項目 | SHA-256 |
|---|---|
| [實驗鎖](../../../runs/ur-squared-descent-ae-20261222-001/lock.json) | `100df319e68b3cb1fece6ca5a7ac1f4edd65a56d413bc0a674dc232f4d19c8e5` |
| 特徵 recipe | `93d8661f5bde88fcfcd6bba83e5dd5f71fe3d81119d19ec42bb6b172965e95df` |
| 方法設定 | `9ecd02eee9d41ae737e48b040ceb6bd28f110c5cbcc20b4c5b8bbb6a65a00147` |
| [模型](../../../runs/ur-squared-descent-ae-20261222-001/fit/model.pt) | `aa9360f7abd86929eeef3d56807a4929a06e129b64a1a8352eed84d77474f5bd` |
| [Scaler](../../../runs/ur-squared-descent-ae-20261222-001/fit/scaler.npz) | `39c5ad27f567e2c8aabcad4b6d96eec19182a33a4c147c3d38466e8aa3591428` |
| [校準結果](../../../outputs/ur-squared-descent-ae-20261222-001/calibration.json) | `b0425fb039021401f4ae9c3401c2cefa11c54ed745b48a121f36fb04f6250ded` |

新檔案清單為同目錄的 `delivery.json`。本輪實際順序為合成測試、lock、prepare、train、evaluate、replay、獨立驗算及封存。全部訓練或匯出入口均有防覆蓋檢查，重驗請用報告中的唯讀命令。

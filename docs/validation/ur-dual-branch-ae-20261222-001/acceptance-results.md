# 驗收附錄 · 雙分支純 AE

2026-12-22　[事前規格](../../ur-dual-branch-ae-20261222-plan.md) · [完整報告](../../ur-dual-branch-ae-20261222.md) · [核對數字](../../../outputs/ur-dual-branch-ae-20261222-001/verification.json) · [本輪交付雜湊](delivery.json)

## 證據分層

| 類別 | 結果 |
|---|---|
| synthetic | [96 項通過](synthetic.xml)，0 失敗、0 錯誤、0 跳過。其中 11 項為新案例，檢查權重與梯度獨立、分支等權、時間序、自編碼器輸入形狀、非有限值、Train／Validation 隔離、拒讀 Test、防覆蓋與配對分母。其餘涵蓋校準、快取、事件、顯示和時序。 |
| real_feature_smoke | [真實樣本](../../../runs/ur-dual-branch-ae-20261222-001/pilot.json)使用原預訓練 ST-GCN 嚴格載入，通過分類頭一致性檢查。Train adl-05、正常 Validation adl-04 各三個合法窗，原 512 維最大差 0，雙分支輸入與原 612 維逐值相同。 |
| 真實快取的模型訓練及 Validation | 只有一組新模型，RTX 5060 Laptop GPU，PyTorch 2.8.0+cu128。原 24 支正常 Train 3,638 個合法窗，正常 Validation 8 支 1,427 個合法窗選第 18 輪，28 輪停止。凍結後完整 Validation 獨立校準，21/23，F1 0.9286，不採用。 |
| real_end_to_end | 本次沒有重跑原始 RGB、偵測、Pose 或影片渲染。畫面時間是以原骨架和現有顯示規則回放。沒有執行 Test。 |

## 獨立驗證

- 由原始骨架時間戳及關節座標重建所有 6,001 筆合法觀測，對應 47 支影片。動態量的獨立浮點差異小於 5.77×10⁻⁸，重新切開後的雙分支快取與 612 維參照完全相同。專用索引中 23 支 Test 皆為未準備且無快取路徑。沒有載入 Test 特徵、影像或評估輸出。
- 由 Train ADL 重算均值及標準差，與 Scaler 完全相同，驗證兩分支參數和訓練身分。按權重獨立做線性層與 ReLU 計算，重現每個分支的最佳正常 Validation MSE 與總平均 0.11038944372657972。另核對逐輪最佳選擇和 patience。
- 三版逐窗 CUDA 重算，各 2,363 筆皆相同，合計 7,089 筆，另核對新模型兩支誤差。三版各 2,917 筆軌跡窗口、3,377 個畫面時間格都按原順序重建 K3、警示狀態、事件起訖、顯示條件與分母。Wide、612 維、雙分支依序有 14、17、15 段事件。從逐片峰值重算校準結果並比對 Accuracy、F1、Precision、Recall、混淆矩陣及配對中位差。
- 838 份既有來源與成果雜湊維持一致，包含歷史文件、模型、基準快取和正式展示。沿用原進度與驗收的受保護版本，本輪新增同名附錄。結構查詢使用 codebase-memory 及 coverage，部分同名程式指向舊快照，已核對實際匯入及相關原始碼。圖譜排除的輸出與快取以直接讀取、數值及雜湊核對。

| 內容 | SHA-256 |
|---|---|
| 事前鎖 | `89ff5d8d9202a50a55cac4f907670e27d2d35a0a00b7a28b51b610507bd48888` |
| 雙分支輸入配方 | `5503e718c920efef6bc5548c23f38bffcdd0db1ae547b073bff9008b14ca011a` |
| 模型與訓練設定 | `6b49be16a86b375a793592feef4b3072249db5847581d863e5cf66085ec25a41` |
| 最佳模型 | `8378c9be19a03ed524551f6da6e0fb52daed8350bb17c05a6d1996d8dd6985c1` |
| Train Scaler | `ccbf764100d547acc9d11280c78019f561a72549e7914fe6e2d6717930ab1095` |

## 可直接執行的驗證

```powershell
Set-Location -LiteralPath 'C:\成大專案\fall-detection-anomaly'
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.dual_branch_ae.audit
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_dual_branch_ae.py tests/test_kinematic_ablation.py tests/test_kinematic_ae.py tests/test_motion_novelty.py tests/test_calibration_profiles.py tests/test_events_metrics.py tests/test_cached_display_replay.py tests/test_skeleton_timing.py tests/test_training_cache.py tests/test_normal_methods_scope.py
```

核對程式需要相同 CUDA 環境。已完成的實驗階段依序為 `scripts.dual_branch_ae.experiment prepare`、`scripts.dual_branch_ae.experiment train`、`scripts.dual_branch_ae.evaluate`、`scripts.dual_branch_ae.audit --record` 及 `scripts.dual_branch_ae.figures`。原目錄拒絕重寫。

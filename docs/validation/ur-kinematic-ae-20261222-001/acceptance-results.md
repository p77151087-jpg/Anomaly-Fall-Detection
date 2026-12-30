# 純 AE 加入全身動態 · 驗收附錄

2026-12-22　[事前規格](../../ur-kinematic-ae-20261222-plan.md) · [實驗報告](../../ur-kinematic-ae-20261222.md) · [數值核對](../../../outputs/ur-kinematic-ae-20261222-001/verification.json) · [本輪交付 SHA-256](delivery.json)

**計算和資料界線核對通過，研究採用條件未通過。** 原有 14 支 TP 保留，漏報 1 支、誤報 1 支、unknown 0。新模型 21/23、Fall F1 0.9333，低於 Wide。正式 AE＋雙肩與既有純 AE 檔案保留。全程沒有 Test 影像、特徵或成績參與本輪。

| 證據 | 執行和結果 |
|---|---|
| synthetic | [74 項測試通過](synthetic.xml)，0 跳過、0 失敗。包括 14 項新增測試，涵蓋上下符號、水平平移、形狀變化、信心與尺度、因果性、非法輸入、單一總 MSE、拒絕越界資料、錯誤快取和寫入防護。既有測試另涵蓋原始時間窗口、品質、K3、校準與評估。 |
| real_feature_smoke | Train adl-05 及正常 Validation adl-04 各前三個合法窗。嚴格載入真實 ST-GCN，確認分類頭一致性，6 筆 512 維重算與原快取最大絕對差 0。另驗證新增 25×5 維有限值、原取樣時間與品質。[試跑紀錄](../../../runs/ur-kinematic-ae-20261222-001/pilot.json) |
| 既有真實骨架與特徵上的正式模型實驗 | 24 Train ADL 的 3,638 個原始窗和 23 Validation 的 2,363 個原始窗，沒有衍生新影片。8 支正常 Validation 的 1,427 個窗口選 checkpoint。獨立重建來源與事件，驗證結果見下。 |
| real_end_to_end | 此輪沿用原 Pose 快取，沒有從 RGB 重跑完整前端或新影片像素驗收。畫面可見性透過正式顯示邏輯回放，再直接核對取樣與 Pose 信心。 |

## 獨立核對

- 沒有改原 core 入口。在 [獨立驗證程式](../../../scripts/kinematic_ae/audit.py) 由 Pose 檔案時間戳尋找當下可用影格，取相同 track 的 30 幀。用加權位移和位移變異公式重算 6,001 個窗口的動態向量，最大絕對差 5.765×10⁻⁸。沒有跨軌或跨影片，原合法性與窗口數相同。原 Train、Validation 來源檔與 Wide 逐檔 SHA 相符。
- 從 Train 資料另算 637 維均值與標準差，與本次 Scaler 完全相同。前 512 維與 Wide Scaler 相同。獨立讀取訓練歷史、checkpoint 並重算正常 Validation MSE 0.17196752816391683。最佳第 17 輪、停止第 27 輪，與正式訓練一致。
- 逐層載入兩版權重及線性層，單窗 CUDA 各 2,363/2,363 分數和 CSV 完全一致。初查先拼接殘差再取平均時，637 維陣列記憶體排列會使部分浮點值不完全相等。核對改為逐筆先取平均，保持正式單窗運算順序，不放寬容差或修改模型及門檻。各群殘差另外按維度加總。
- 兩版各 2,917 列窗口及 3,377 個時間格，依軌跡與合法性重建連續 K3、觸發、關閉、時間、每片可見警示與混淆矩陣。Wide 14 事件，動態版 17 事件。正式首警示未通過顯示的動態版影格含 fall-09（8 個合格點）、fall-18（8）、fall-25（6）、fall-30（6）。其中 fall-09、fall-25 後續仍有可見警示。
- 程式結構先以 codebase-memory 查詢與覆蓋檢查。舊同名模組的註記有歧義，已直接核對目前 src 匯入及來源。排除的 runs、outputs、快取與未追蹤的展示啟動檔改用直接讀取、數值檢查及雜湊驗證，未宣稱圖譜涵蓋這些檔案。
- [事前鎖](../../../runs/ur-kinematic-ae-20261222-001/lock.json) 保護 545 份來源及舊成果，記錄 25 份規格、程式與測試。新 [特徵](../../../runs/ur-kinematic-ae-20261222-001/cache-hashes.json)、[訓練](../../../runs/ur-kinematic-ae-20261222-001/fit-hashes.json) 與 [輸出](../../../outputs/ur-kinematic-ae-20261222-001/result-hashes.json) 各有清單。僅 47 支影片各有一個衍生 NPZ 及 JSON，原 23 筆 Test 於本次索引無任何快取路徑。新方法沒有 Test 泛化證據。

| 項目 | SHA-256 |
|---|---|
| 新特徵 recipe | `73611ada3e2eea9c45046cd4bfa7a1d9cb89e163ed2b03affa83efe8179dcc3b` |
| 方法 | `b8a6049cfa2b806743ddd0b853eda01dc969bc55b0823414531c7cd96c8607f1` |
| 最佳 checkpoint | `b1c5492be335012e43441b048c2a4764668f9cc15ba0d2f992994e853286f50b` |

## 核對命令

```powershell
Set-Location -LiteralPath 'C:\成大專案\fall-detection-anomaly'
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.kinematic_ae.audit
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_kinematic_ae.py tests/test_motion_novelty.py tests/test_calibration_profiles.py tests/test_events_metrics.py tests/test_cached_display_replay.py tests/test_skeleton_timing.py tests/test_training_cache.py tests/test_normal_methods_scope.py
```

第一個命令只讀已保存資料，需原 CUDA 環境。第二個命令使用測試資料和暫存路徑。兩者皆不重訓研究候選。

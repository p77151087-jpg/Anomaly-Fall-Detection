# 四類動態 AE 消融驗收 · 2026-12-22

[事前規格](../../ur-kinematic-ablation-20261222-plan.md) · [正式結果](../../ur-kinematic-ablation-20261222.md) · [數值核對](../../../outputs/ur-kinematic-ablation-20261222-001/verification.json) · [本輪 SHA-256 清單](delivery.json)

**移除關節相對速度後，原 14 支 TP 保留，adl-35 的誤報消失。** 四類版 TP／TN／FP／FN／unknown 為 14／8／0／1／0，與 Wide 的 23 支判定相同。相對五類 14 支共同 TP 有 9 支較晚觸發、5 支持平。沒有超越 Wide，依規格不更換正式版本。Test 未評估。

| 層次 | 證據與限制 |
|---|---|
| synthetic | [85 項通過，零失敗、零跳過](synthetic.xml)。新增 11 項涵蓋逐時間點移除、被刪欄位改值不影響輸入、非有限值、形狀、拒絕 Test 路徑、正常片來源、配對分母與拒絕覆寫。沿用既有時間、事件、品質、校準和快取風險測試。 |
| real_feature_smoke | [固定樣本記錄](../../../runs/ur-kinematic-ablation-20261222-001/pilot.json)。嚴格載入真實 ST-GCN，確認分類頭一致性。Train adl-05、Validation adl-04 各前三個合法窗，512 維重算最大差為 0，保留的 612 維逐值與父特徵相同。 |
| 既有真實資料上的訓練與 Validation | 只使用原 24 支正常訓練片，選模只用正常 8 支，完整 Validation 23 支在 checkpoint 固定後校準並比較。舊 Wide、五類版均不重訓。 |
| real_end_to_end | 沒有重跑原始 RGB 偵測、Pose 或輸出新渲染影片。可見時間按原骨架與顯示條件回放，獨立以當下姿態信心核對。 |

## 獨立核對

- 從原骨架時間戳與軌跡另算 6,001 個原始合法窗，重算五類浮點最大絕對差小於 5.77×10⁻⁸。逐個時間點核對保留的四個欄位和原始快取完全相符。47 份獨立新 NPZ 和 47 份對齊資料只含 Train 與 Validation，原切分 23 筆 Test 都是未準備且無路徑。
- 由 3,638 個 Train 窗重算均值和標準差，核對三版各自保留的維度。以 1,427 個正常 Validation 窗重算所選權重 MSE 0.13609595087989276，逐輪選擇及停止吻合。
- 三個模型獨立按權重逐層執行 CUDA 單窗重建。每版 2,363 筆分數逐值一致，共 7,089 筆。逐列核對各 2,917 條排程、3,377 個顯示時間格、K3 嚴格門檻、缺口、全部事件起迄與結束原因、可見警示、判定、混淆矩陣及配對分母。Wide、五類、四類的事件數依序為 14、17、17。
- [新模型設定鎖](../../../runs/ur-kinematic-ablation-20261222-001/lock.json) 涵蓋 698 份既有來源與成果。另有 [快取清單](../../../runs/ur-kinematic-ablation-20261222-001/cache-hashes.json)、[訓練清單](../../../runs/ur-kinematic-ablation-20261222-001/fit-hashes.json) 和 [評估清單](../../../outputs/ur-kinematic-ablation-20261222-001/result-hashes.json)。未改動舊 run、基準或正式展示。
- 結構探索使用 codebase-memory 與 coverage。部分同名歷史路徑和剛格式化的新程式片段以現行原始碼及實際匯入位置確認，更新後重查。圖譜排除的快取及輸出用直接讀取及 SHA-256 核對，沒有將圖譜當作輸出正確性的證明。

| 項目 | SHA-256 |
|---|---|
| 特徵設定 | `cbad94883159ff388c194310250f6e8cd12ea76f4e5d7a38d58a0c7d1ffc1b60` |
| 方法設定 | `1d8b9ce12ab60c408602e5a520023dfec50a6306d275d819bef28995d91b2287` |
| 最佳模型 | `07bcc28bcab91983a8b870826cbe21e27780a7f3c40e4fe45e09eae2c687e658` |

## 直接執行核對

```powershell
Set-Location -LiteralPath 'C:\成大專案\fall-detection-anomaly'
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.kinematic_ablation.audit
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_kinematic_ablation.py tests/test_kinematic_ae.py tests/test_motion_novelty.py tests/test_calibration_profiles.py tests/test_events_metrics.py tests/test_cached_display_replay.py tests/test_skeleton_timing.py tests/test_training_cache.py tests/test_normal_methods_scope.py
```

不帶 `--record` 的核對命令是唯讀模式，需相同 CUDA 執行環境。合成風險測試只使用測試資料與暫存目錄。

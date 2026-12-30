# 612 維凍結評估驗收 · 2026-12-22

[事前規格](../../ur-kinematic-ablation-test-20261222-plan.md) · [結果報告](../../ur-kinematic-ablation-test-20261222.md) · [獨立驗證數字](../../../outputs/ur-kinematic-ablation-test-20261222-001/verification.json) · [交付雜湊](delivery.json)

## 分層證據

| 類別 | 已核對內容 |
|---|---|
| synthetic | [92 項通過](synthetic.xml)，失敗、錯誤及跳過均為 0。包含 17 項新案例，驗證拒絕第二次進入、切分與原資料隔離、訓練及校準身分、門檻、全維 MSE、每窗一次、K3、unknown、可見性。 |
| real_feature_smoke | [凍結清單](../../../outputs/ur-kinematic-ablation-test-20261222-001/lock.json)包含 3 支 Validation 控制。adl-35 判正常、fall-19 漏報、fall-09 首警示 5.067 秒，原存檔中 481 筆排程及 408 個合法窗的 612 維特徵、單窗分數、K3 與警示一致。 |
| 既有真實快取的正式 Test | 2026-12-22 10:23:22（台北）事前凍結，10:23:44 單次執行開始，10:23:46 完成模型推論及逐片存檔。RTX 5060 Laptop GPU、PyTorch 2.8.0+cu128、CUDA 單窗推論。8 支 ADL、15 支跌倒，沿用真實 Pose 與 ST-GCN 快取，重建 2,133 個合法窗口。無重訓、無重新校準、原展示保留。 |
| real_end_to_end | 本次未重跑原始 RGB、偵測、Pose 或影片渲染。可見時間由保存的 Pose、當前信心、顯示狀態與時間戳回放，未作新現場展示驗收。 |

## 凍結與保護

- 凍結清單 SHA-256 為 `98bcc16e828e60a54396e60ffa1ec4478a2c581513c482cd448617f40bfe50fe`，另有[獨立摘要](seal.json)。比對 1,104 份既有檔案 SHA-256，包含舊模型、設定、原 Test 快取、原評估結果、正式展示與文件。此次更新另存[進度附錄](current-progress.md)及本附錄，保留[舊驗收紀錄](../../acceptance-results.md)。
- 612 維模型 SHA-256 為 `07bcc28bcab91983a8b870826cbe21e27780a7f3c40e4fe45e09eae2c687e658`，Scaler 為 `ccbf764100d547acc9d11280c78019f561a72549e7914fe6e2d6717930ab1095`。使用原四類特徵配方 `cbad94883159ff388c194310250f6e8cd12ea76f4e5d7a38d58a0c7d1ffc1b60`，方法摘要 `1d8b9ce12ab60c408602e5a520023dfec50a6306d275d819bef28995d91b2287`。只讀原第 55 輪及 Validation 門檻 0.5594862699508667。
- [單次評估程式](../../../scripts/assess_frozen_612.py)保持原訓練索引和 Test 隔離條件，從另一份已準備的原始索引檢查真實預訓練權重來源和切分一致性。事前驗證各影片的身分、每個窗口端點及品質。Test 新衍生資料在 `data/cache/ur-kinematic-ablation-test-20261222-001/` 保存 23 份輸入與重建向量，[逐片雜湊](../../../outputs/ur-kinematic-ablation-test-20261222-001/completed.json)另包含 23 份 JSON 及開始標記。
- codebase-memory 進行 Tier 2 查詢、追蹤及 coverage。部分同名符號指向歷史快照，已核對實際匯入和來源。圖譜排除或尚未追蹤的快取及輸出均由直接讀取、來源與雜湊驗證。

## 獨立驗證

- [唯讀核對程式](../../../scripts/verify_frozen_612.py)沒有模型推論。從原始時間戳、同 track 和關節點重建合法窗口，逐值核對 512 維，獨立計算 25×4 的最大絕對差 4.74×10⁻⁸ 以下。從原 Scaler 和已存模型輸出，以 float64 重算全部 2,133 個 MSE，與 CUDA float32 結果最大差 4.06×10⁻⁷ 以下，門檻判斷差異 0。
- [正式 CSV](../../../outputs/ur-kinematic-ablation-test-20261222-001/sequence-results.csv)和逐片 JSON、2,814 筆窗口紀錄、3,298 個顯示時間格皆一致。獨立核對三版 K3、每次事件開關與起訖、顯示品質、矩陣、分母、指標和共同 TP 時間。Wide／612 維／雙肩版分別 11／17／27 次事件、9／10／15 支跌倒有可見警示。
- [檢查圖](../../../outputs/ur-kinematic-ablation-test-20261222-001/windows.png)及[比較圖](../../../outputs/ur-kinematic-ablation-test-20261222-001/comparison.png)只取存檔資料。原始 Test 已查看，沒有人工落地時間可驗證實際提前量。

## 可執行命令

前兩行是本次成果的唯讀驗證。最後一行只跑合成風險測試，不寫入封存的 XML。

```powershell
Set-Location -LiteralPath 'C:\成大專案\fall-detection-anomaly'
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.verify_frozen_612
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_frozen_612.py tests/test_frozen_shoulder_assessment.py tests/test_kinematic_ablation.py tests/test_kinematic_ae.py tests/test_events_metrics.py tests/test_cached_display_replay.py tests/test_skeleton_timing.py tests/test_training_cache.py
```

已執行的 `scripts.assess_frozen_612` 階段為 `freeze`、`evaluate`、`export`。只有 `evaluate` 在排他開始標記後執行 Test 模型，`export` 與後續查驗均從檔案進行。既有目錄拒絕覆寫。

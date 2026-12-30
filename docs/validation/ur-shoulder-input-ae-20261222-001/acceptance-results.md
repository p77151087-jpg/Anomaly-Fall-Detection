# 2026-12-22｜708 維純 AE 驗收增補

[完整報告](../../ur-shoulder-input-ae-20261222.md)　·　[事前規格](../../ur-shoulder-input-ae-20261222-plan.md)　·　[總查核](verified.json)　·　[逐片核對](verification.csv)

## synthetic

[JUnit](synthetic.xml) 78 項成功，0 失敗，含本輪 13 項。涵蓋六格雙肩與三格中點速度的方向、尺度及因果性，遮罩、抽樣邊界、訓練專用 Scaler、無效值梯度為零、無手動警報、靜態配方、跨軌中斷、K3、門檻選擇、時間及防覆蓋。排除 4 個參數化的訓練後 Test 流程案例。這些測試不列入辨識成績。

## real_feature_smoke

[試跑紀錄](../../../runs/ur-shoulder-input-ae-20261222-001/smoke.json)。以 Train adl-05、正常 Validation adl-04 各前三個合法窗先重做原始影格姿態並與快取逐值核對，ST-GCN 重算對原 512 維兩片最大絕對差均為 0，兩批 3×708 中新增觀測值各有 288/288 可用。TinyYOLO、AlphaPose、ST-GCN 使用原真實權重嚴格載入。上游 YOLO 提示 CUDA 舊式 tensor 建構方法將棄用，執行正常。

## 實際訓練與完整 Validation

只建立原 24 支 Train、23 支 Validation 新快取，47 支在不同的新目錄，Test 原 23 項保持 not_prepared、沒有特徵或姿態路徑。新快取用 NaN 與布林遮罩保留原缺失，進入網路前標準化為有限值。保留 612 維與封存陣列相同，從原骨架重新建立額外 96 維及遮罩並核對全部 6,001 列。原全身動態公式獨立運算最大數值差 5.77×10⁻⁸ 以內。

固定 seed 42 的一個 AE，實跑 33 輪。核對 Train 3,638 窗的有效元素統計、逐輪抽樣索引及 8 支正常 Validation 的 1,427 窗。以凍結權重獨立計算最低正常 Loss 為第 23 輪的 0.1570728054。全 23 支 Validation 只在權重凍結後計分及校準。以逐層線性運算重算 2,363 個窗口分數、分組殘差、完整 K3 峰值、校準門檻、事件、可見性及所有分母，結果與 CSV 相符。

## real_end_to_end

[從原始 RGB 開始的獨立前向](../../../runs/ur-shoulder-input-ae-20261222-001/raw-validation/clips.csv) 使用同一 708 維模型，雙肩位移與速度逐幀由新觀測生成。來源只允許原 Validation。3,373 原始幀、3,377 時間格、2,917 列、2,363 個合法窗口，重新產生的 708 維與遮罩逐值一致。兩條路徑的重建誤差歸約批次不同，441 列單窗有浮點差，最大 9.54 × 10⁻⁷ 以內。門檻及嚴格比較不變，0 個判定狀態改變，17 段事件與顯示軌集合相符。可見性為同軌當前良好骨架的顯示條件稽核，未進行瀏覽器或像素級測試。

TP 15、TN 7、FP 1、FN 0、unknown 0，整體及可判定分母均 23。原 Wide 與 612 維各 14 TP、8 TN、0 FP、1 FN。誤報增加，單一候選不採用。門檻僅來自完整 Validation。新模型無 Test 評估。

## 保存與覆核

- 設定 SHA-256 為 `99c596ba9357678801e47ee736e137bd14b4b9d6013be2b3ee5ebb252378db40`。新 recipe 為 `658b871084084f0eef2045749774af433d5fe243264065b452dbac53b434c79c`。
- AE 權重 SHA-256 為 `14ad4a27bc4c48c392e2d3e914144757aca2976db4c7f0f5cd7d310288c87662`，Scaler 為 `81d4f79d9c35aee309537773b6712f211fdd0ad657c0216dd533b33e30cf5043`。
- 原有 1,029 個固定參照重新驗證。原進度及驗收文件在歷史雜湊保護中，本次以同名增補另存。程式於 scripts/shoulder_input_ae。codebase-memory Tier 2 已用於結構定位與 coverage 核對。部分同名函式的 trace 連到舊目錄，新增檔案有索引延遲，快取、權重及輸出受排除。以實際 import、原始碼、檔案、CSV、真實前向及雜湊補核。圖譜不作為快取內容驗證依據。
- [交付雜湊清單](delivery.json) 包含本輪程式、輸出、資料、報告及驗收，清單本身除外。訓練與評估入口對既有目錄拒絕重用。原圖抽看用於誤報診斷，沒有改標籤、送出資料或更新展示。

以下 PowerShell 命令以專案 .venv 和原 CUDA 環境進行唯讀覆核，重算已保存的輸入、分數、校準及事件並驗證原始影格重播成果，不重訓。

```powershell
Set-Location -LiteralPath 'C:\成大專案\fall-detection-anomaly'
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.shoulder_input_ae.audit
Start-Process -FilePath '.\outputs\ur-shoulder-input-ae-20261222-001\loss.png'
Import-Csv -LiteralPath '.\outputs\ur-shoulder-input-ae-20261222-001\comparison.csv' | Format-Table sequence_id,wide,four,new,new_s,new_visible_s
```

若要只重跑測試而不寫入封存 XML，可執行下列命令。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_shoulder_input_ae.py tests/test_kinematic_ae.py tests/test_kinematic_ablation.py tests/test_predictive_ae.py tests/test_dual_branch_ae.py tests/test_events_metrics.py tests/test_calibration_profiles.py tests/test_dense_schedule.py tests/test_training_cache.py -k "not training_test_isolation_save_reload_and_frozen_evaluation"
```

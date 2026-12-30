# 2026-12-22　｜　方向版純 AE 驗收附錄

[原驗收索引](../../acceptance-results.md)已列入保護清單。本輪另建附錄，保留舊檔雜湊。[事前規格](../../ur-directional-ae-20261222-plan.md)　·　[實驗結果](../../ur-directional-ae-20261222.md)　·　[驗證摘要](verified.json)　·　[逐片核對](verification.csv)

## synthetic

[JUnit](synthetic.xml) 執行 92 項，全部通過，含本輪新增 14 項。排除 4 項含訓練後 Test 評估的參數化流程。涵蓋向上、向下與左右肩反向的中點速度、缺值及有效零值、姿態品質與時間連續性、事件嚴格大於、Train-only 擬合、Validation 校準、快取隔離與防覆蓋。Ruff 檢查通過。合成案例不列入辨識表現。

## real_feature_smoke

[試跑結果](../../../runs/ur-directional-ae-20261222-001/smoke.json)。由原始影像與已封存資料交互核對，固定 Train adl-05、正常 Validation adl-04 各前三個合法窗。3×708 兩組，姿態、時間戳、遮罩一致，真實 ST-GCN 的 512 維再提取最大絕對差均為 0。方向版分別轉換 191、186 個向上數值。嚴格載入原始真實權重。原 YOLO 使用舊 CUDA tensor 建構 API，執行時有棄用提示。

## 實際訓練與 Validation

- [切分索引](../../../runs/ur-directional-ae-20261222-001/dataset-index.json)保留 70 筆。Train 24 與 Validation 23 有資料，Test 的 23 筆保持 not_prepared 且沒有骨架或特徵路徑。[衍生索引](../../../runs/ur-directional-ae-20261222-001/derived-index.json)只記 47 支，有獨立目錄與遮罩。對 6,001 個窗口的原骨架及有號特徵獨立重建後，確認只有 72 個指定位置可能改變，總計轉換 182,023 個負值。全部時間、缺值與其他欄位保持不變。
- 24 支 Train ADL 共 3,638 窗擬合 Scaler 與 AE，無外部、增強或 Validation 樣本。核對逐維均值、母體標準差、有效數量及每輪抽樣邊界。與舊版共 33 輪的抽樣索引完全一致。正常 Validation 8 支 1,427 窗，凍結權重逐層前向重算最佳第 31 輪 Loss 0.14435867982973313，第 41 輪早停。
- 獨立重算全部 Validation 窗口的遮罩 MSE、同軌連續 K3、校準門檻、影片判定、事件起訖、首次可見時間及所有分母。方向版 TP/TN/FP/FN/unknown 為 14/8/0/1/0，原版 15/7/1/0/0。二元和整體分母各 23。共同 TP 的首次事件 9 晚、5 同，兩版皆有畫面警示的 12 支則是 8 晚、4 同。兩種比較的中位數皆延後約 33 ms。判定無提升，未通過辨識驗收。
- 對 adl-16、fall-19、adl-35 的 [三窗配對](../../../outputs/ur-directional-ae-20261222-001/paired-peaks.csv)在兩版的峰值時刻各重取同一軌道、相同三個時間格。重建誤差組成只作診斷，未再校準或調參。

## real_end_to_end

[原始 RGB 重播彙整](../../../runs/ur-directional-ae-20261222-001/raw-validation/clips.csv)　·　[嚴格權重與門檻](../../../runs/ur-directional-ae-20261222-001/raw-validation/start.json)　·　[事件](../../../outputs/ur-directional-ae-20261222-001/new-events.csv)　·　[可見警示](../../../outputs/ur-directional-ae-20261222-001/new-display.csv)

重新解碼 Validation 原始 RGB 3,373 幀，真實 TinyYOLO、AlphaPose、人物追蹤與 ST-GCN，方向特徵及凍結 AE 前向。3,377 時間格、2,917 逐軌排定列，2,363 個有效特徵與遮罩逐值相同。去重後有 2,287/2,710 個合法端點，2,237 個可判定 K3。422 個單窗分數有浮點差，單窗及 K3 最大絕對差 9.54×10⁻⁷ 以內。16 段事件起訖與每格狀態及顯示集合相符。顯示檢查依當下同軌良好骨架，未另做瀏覽器像素比對。這些輸出均為研究檔案，沒有變動正式展示。

## 雜湊及邊界

- [鎖定檔](../../../runs/ur-directional-ae-20261222-001/lock.json) SHA-256 為 `f2dc9c3ec3bc864618bc639d42897a0c2ffc77b8bfccacf15139dbbedfcc36bf`。
- 特徵 recipe 為 `a14777a863bc79050269283af5e77a615b9ace83a236c1b1d1f6a6bf49b281da`。
- 新權重 SHA-256 為 `86f6c57f577cfd79ca3a628ac0ca39700819f8f21c249e325d9a0d904862fb36`，Scaler 為 `8d132b9de3eabb850ab528e279229f4500fe3b014e09d50b75184a7a6c8134b3`。
- 舊 708 封存清單及前序受保護檔合計 1,262 個，已驗證內容。以專案圖查詢、呼叫路徑、程式片段及 coverage 確認實作，索引更新期間有檔案狀態落差，已直接讀取並複查。排除於圖索引的 run、快取、輸出及原始資料改以來源記錄、直接讀檔與雜湊核對。新檔最終清單見 [delivery.json](delivery.json)。
- 本輪未讀取 Test 影像或特徵，方向版 Test 未知。Validation 已用於多次設計與校準。

## 可直接執行的唯讀核對

使用原 .venv 與 CUDA 環境。第一個命令會檢查封存檔、重算已保存的分數，並核對原始影片重播結果，不重訓或寫入 run。

```powershell
Set-Location -LiteralPath 'C:\成大專案\fall-detection-anomaly'
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.directional_ae.audit
Import-Csv -LiteralPath '.\outputs\ur-directional-ae-20261222-001\comparison.csv' | Format-Table sequence_id,signed,new,signed_s,new_s,signed_visible_s,new_visible_s
```

可另執行風險測試，不重寫已封存的 JUnit。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_directional_ae.py tests/test_calibration_profiles.py tests/test_dense_schedule.py tests/test_dual_branch_ae.py tests/test_events_metrics.py tests/test_kinematic_ablation.py tests/test_kinematic_ae.py tests/test_predictive_ae.py tests/test_shoulder_input_ae.py tests/test_training_cache.py -k "not training_test_isolation_save_reload_and_frozen_evaluation"
```

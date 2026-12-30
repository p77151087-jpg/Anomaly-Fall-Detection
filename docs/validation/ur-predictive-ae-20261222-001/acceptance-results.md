# 預測式 AE 驗收附錄 · 2026-12-22

[實驗報告](../../ur-predictive-ae-20261222.md) · [事前規格](../../ur-predictive-ae-20261222-plan.md) · [驗證數值](../../../outputs/ur-predictive-ae-20261222-001/verification.json) · [驗收清單](delivery.json)

**研究執行與計算核對通過，辨識比較未勝出，不採用。** 完成單一候選、凍結與核對。原專案 [進度](../../current-progress.md) 和 [驗收](../../acceptance-results.md) 的檔案雜湊保留。

## 分層證據

| 層次 | 結果及範圍 |
|---|---|
| synthetic | [75 項通過、0 失敗、0 跳過](synthetic.xml)。含 11 項新測試，涵蓋未見目標、暖機與第一個可用時間、缺窗、換軌、重複或非因果資料、Train ADL 隔離、拒絕 Test 路徑與防覆寫。其他測試涵蓋既有快取、校準、事件、unknown 及畫面品質規則。合成資料測試不作辨識成績。 |
| real_feature_smoke | [固定小樣本](../../../runs/ur-predictive-ae-20261222-001/pilot.json) 使用 Train adl-05 的 148 個與正常 Validation adl-04 的 118 個原始合法特徵，形成 140 和 110 組配對。512 維、有限值、前 8 窗與第 9 窗分離、原始 row、時間、品質及排程一致。沿用嚴格載入 ST-GCN 的既有特徵與來源 hash。模型形狀探測不計成績。 |
| 真實既有特徵上的訓練與完整 Validation | 24 支 Train ADL、3,638 個原始向量、3,422 筆配對。正常驗證為 8 支、1,355 筆。完整驗證為 23 支、2,147 筆預測分數。以獨立 CPU 矩陣計算與 CUDA 單窗推論驗證，事件與每格顯示另用原始 Pose 座標信心重算。 |
| real_end_to_end | 本輪沒有從 RGB 重跑人物偵測、Pose 或 ST-GCN，沒有新影片像素驗收。沿用已保存的真實特徵與骨架證據，沒有新增原始影片端到端結果。 |

## 逐列、時間與誤差

- 兩版各 2,917 個排程列，2,710 個影片時間端點，3,377 個重採樣時刻。獨立逐列重建同一軌跡、缺失、三窗最小、嚴格大於、狀態、事件起訖、首警示、畫面可見時刻與影片混淆矩陣。正式 Wide CSV 逐列完全相符。Wide 確認 14 事件，預測式也有 14 事件，其中 adl-35 為誤報。兩者各自按原 Validation 平衡準確率校準，門檻和各片預測相符。
- 正常 Validation 的 CPU 獨立公式重算最佳 MSE 0.2019012220，正式值 0.2019015590。Train Scaler 只由原始 24 支 ADL 重算，mean 與 scale 逐維和原 Wide、新 Scaler 一致。所有配對確認同影片同 track，歷史只到目標前一個端點。
- CPU 手寫 GRU 方程式的批次數值與 CUDA 單窗有浮點差異，預測版有 1,559/2,147 筆超出初查的絕對 1e-6、相對 1e-5 容差，最大絕對差 0.000519、最大相對差 0.0311% 以下。沒有放寬正式比對。以獨立載入權重並重組 CUDA 單窗運算逐筆比對，Wide 2,363/2,363、預測式 2,147/2,147 皆完全相等。另以 CPU 各自數值重算相同校準規則，兩版所有 active 時刻與正式結果完全相同。CPU 邊界診斷沒有覆寫模型或門檻，不將兩種數值精度的分數和門檻混用。
- 按每個因果時間格核對當下姿態 13 個關節，至少 9 個信心達 0.2。預測式 fall-09 首報的 7 個合格點無法通過。fall-18 與 fall-30 兩版首報都受擋，fall-25 兩版都有延後顯示。畫面品質的判定不改寫影片級成績。正式首警示、可見時間、既有人工界限分欄保存。
- 使用 codebase-memory 先查詢、追蹤與核對相關程式及 coverage。圖譜對部分同名歷史模組有歧義，實際匯入以目前原始碼確認。runs、outputs、快取等排除路徑以檔案、來源與 SHA-256 直接驗證，沒有宣稱圖譜涵蓋這些成果。實驗原始碼另存於 [scripts/predictive_ae](../../../scripts/predictive_ae)，不改既有入口。

## 保護與可重跑核對

[事前鎖](../../../runs/ur-predictive-ae-20261222-001/lock.json) 內有 408 份來源及舊成果、17 份相關程式與兩份試跑及索引檔案。核對 [既有課堂交付清單](../classroom-validation-20261220-001/delivery.json) 及雙肩分支既有清單的檔案，沒有改動舊 run、快取、程式或正式模型。本輪的 [訓練雜湊](../../../runs/ur-predictive-ae-20261222-001/fit-hashes.json) 與 [結果雜湊](../../../outputs/ur-predictive-ae-20261222-001/result-hashes.json) 分開保存。

- 方法 SHA-256 為 `7b00a43bcfbaf5de9258aeae9facb3943f5d4af6a6a861ea70882988513199bd`。
- 最佳模型 SHA-256 為 `48328c781fe058604e097803020ca532214e064632de6db0fcb661a5d9472721`。
- 原 23 筆 Test 在本輪索引維持未準備、無快取路徑。本輪不讀取 Test 影像、特徵或評估輸出。新候選的 Test 成績未知。

```powershell
Set-Location -LiteralPath 'C:\成大專案\fall-detection-anomaly'
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.predictive_ae.audit
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_predictive_ae.py tests/test_cached_display_replay.py tests/test_calibration_profiles.py tests/test_events_metrics.py tests/test_normal_methods_scope.py tests/test_training_cache.py tests/test_normal_alternatives.py tests/test_skeleton_timing.py
```

不加 `--record` 的核對命令不寫入成果。逐值驗證需使用本機相同的 CUDA 單窗數值環境。測試使用合成資料與暫存路徑，不重訓研究候選。

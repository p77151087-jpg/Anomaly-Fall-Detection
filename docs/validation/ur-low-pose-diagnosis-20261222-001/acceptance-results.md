# 2026-12-22　低姿態與快速下降診斷驗收附錄

[報告](../../ur-low-pose-diagnosis-20261222.md)　·　[進度](current-progress.md)　·　[既有驗收索引](../../acceptance-results.md)　·　新檔案雜湊清單存於同目錄的 `delivery.json`

## 範圍與保存

- 沿用兩版凍結模型、舊窗口及門檻。驗證共 1,494 個既有檔案與 32 個指定 RGB 來源雜湊，含原版、方向版兩份交付清單、原快取、Wide 模型、課堂展示程式及兩份既有文件索引。進度與驗收另建本目錄附錄，不改動舊索引。沒有新模型、校準、媒體上傳或部署。
- 兩套 47 片衍生快取逐片檢查 split、原 Pose 雜湊、recipe、窗口／時間、前 612 維、肩部符號處理及觀測遮罩。只允許 24 支 Train ADL 及 23 支 Validation。Test 僅保留切分索引的未準備狀態，沒有讀取其模型特徵或原始影像，亦無評估。
- 結構查詢採 codebase-memory Verify。連接器傳輸關閉，改由本機同一 MCP 程式的 stdio 介面查詢。專案根目錄相符，索引時間 2026-12-22T08:03:36Z。查詢既有符號、呼叫關係、片段與 coverage。輸出目錄被排除，新檔為 not_tracked。依實際原始碼、CSV、雜湊及推論補驗，沒有將圖索引視為新檔完整覆蓋證明。
- 新資料夾與匯出使用獨占建立。圖表請看[重建誤差](../../../outputs/ur-low-pose-diagnosis-20261222-001/reconstruction.png)、[警示時間](../../../outputs/ur-low-pose-diagnosis-20261222-001/timeline.png)、[全片分布](../../../outputs/ur-low-pose-diagnosis-20261222-001/distribution.png)。本輪第一版 decomposition.png 的負號字形缺失，另存 reconstruction.png 供報告使用，兩者數字相同。

## synthetic

[最終 55 項測試](synthetic-final.xml)均通過。先前 [54 項](synthetic.xml)已包含在最終集合中。範圍含禁止非授權切分、不可跨軌與缺格、K3 最低分與門檻相等、可靠肩部及較早框高、觀測缺失與零值、單一步差分遮除、中心對照、連續末格取樣、禁止覆蓋、兩種肩部特徵及既有事件規則。未進行任何實際 AE 訓練。Ruff 檢查通過。

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_low_pose_diagnosis.py tests/test_directional_ae.py tests/test_shoulder_input_ae.py tests/test_events_metrics.py tests/test_dense_schedule.py
```

## real_feature_smoke

- [差分遮除](sensitivity.json)嚴格載入原 ST-GCN，9 個原窗的 512 維向量與快取相同，未擾動的動作分支與原分數最大差異為 0。沿用原單筆前向與逐片誤差加總方式以避免批次浮點差。2,088 筆敏感度量測都未生成新事件。
- [中心對照](centering.json)涵蓋 21 個原始窗口及兩版 AE，含 adl-05、adl-04、adl-16、adl-35、fall-19，其他窗口分數最大差異為 0。局部改值均只進入記憶體內的診斷副本，沒有回寫快取或修改原事件。兩種介入的窗口有重疊，不相加當作獨立樣本數。

## 實際凍結特徵與 CSV 重播

- [驗證摘要](verification.json)含原 Train 3,638 窗與 Validation 2,363 個逐軌窗口，兩模型各自用原 Scaler 及嚴格載入的 AE 推論。4,726 筆 Validation 分數、各自 K3 與原 CSV 逐筆相同。兩片時間軸合計 383 格，已逐格核對原展示紀錄。四組誤差分解和與全窗原始浮點分數最大絕對差 8.762 × 10⁻⁷。
- [獨立驗算](tables.json)由逐軌表另以連續佇列計算 K3，檢查嚴格門檻、事件起點及最後有效格、第一警示時間、逐軌狀態、顯示紀錄和逐片混淆矩陣。原版 15／7／1／0，方向版 14／8／0／1，均按 TP／TN／FP／FN 排序。兩版各 0 unknown，整體和可判定 Accuracy 分母均為 23，Fall F1 各為 0.9677、0.9655。有效端點 2,287/2,710，原版與方向版各有 12/15 支跌倒片顯示警示。
- [連續下降紀錄](../../../outputs/ur-low-pose-diagnosis-20261222-001/sustained-descent.csv)各取最後一格共同下降原值。限同軌連續三個合法端點均有觀測，缺值不當作靜止。再次核對原快取共 47 片，沒有搜尋新警示條件。所有已匯出的診斷表均已執行唯讀重算檢查。

## real_end_to_end

本輪未重新跑 RGB → 偵測 → Pose → 追蹤全流程。沿用舊版已存顯示紀錄及選定影像抽查，沒有新的即時 FPS、瀏覽器像素驗收、人工精確事件真值或 Test 泛化結論。單一候選構想僅列於報告，未做新訓練。

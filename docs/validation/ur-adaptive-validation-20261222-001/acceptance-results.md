# 驗收增補｜凍結自適應裁切的 Validation 對照

2026-12-22　·　[完整結果](../../ur-adaptive-validation-20261222.md)　·　[事前計畫](../../ur-adaptive-validation-20261222-plan.md)

## synthetic

[風險測試](risk.xml) 166 項通過，0 失敗。刻意排除原測試中獨立實載權重的 1 項，實際權重另以本輪真實樣本驗證。上游 scipy.misc 及 NumPy copy 介面有 22 個棄用警告。涵蓋原追蹤框、重複抑制、關聯、回饋隔離、因果時鐘、同軌窗口、缺值重設、雙肩、K3、顯示、未知分母、來源白名單、拒絕寫入既有目錄與同步順序。新程式和測試 Ruff 檢查通過。

## real_feature_smoke

- [fall-09 四組前 156 幀](../../../runs/ur-adaptive-validation-20261222-001/smoke/fall-09/complete.json)，每組 156 個取樣。原流程 123、自適應 125 個有限 512 維輸入，兩種模型在各自同一前處理下的觀測與特徵 SHA-256 相同。未計入正式 FPS 或指標。
- [實載報告](../../../runs/ur-adaptive-validation-20261222-001/weights.json) 與 [凍結清單](../../../runs/ur-adaptive-validation-20261222-001/lock.json) 保存了實際裝置、雜湊、模型與設定。TinyYOLO、AlphaPose、ST-GCN 均嚴格載入並有真實前向。上游 YOLO 有 CUDA tensor 建構方式的棄用提示，不影響執行。沒有隨機備援。

## real_end_to_end

- 全部 23 支獨立四次原始推論。共 13,492 次 RGB 解碼、13,508 個取樣及 JPEG、11,502 列窗口、9,540 列合法 512 維特徵、9,228 個去重合法時間端點、76 段正式事件、1,044 個有可見警示的取樣。加總跨四組，獨立影片數仍為 23。逐項見[逐片查核](checks.csv)與[總核對](verified.json)。
- 以原始觀測獨立重建因果時鐘、同軌連續、有效關節、品質比率和窗口。以 NumPy 矩陣逐層套用凍結 Scaler 與 512–256–64–256–512 網路，重算逐窗 MSE，與 GPU 差值上限 1.91 × 10⁻⁶。精確事件依原逐窗 GPU 分數及原浮點門檻核對，未用容許差改判，adl-35 等於門檻仍正常。
- 另算雙肩下降、同軌 K3、兩路 OR、每段開始／末次活躍／終止／原因／峰值，CSV 一致。每張解碼檢查警示色帶及顯示資料中同軌當下品質、狀態和可見集合。逐片 CSV 重算混淆矩陣、分母、Accuracy、Precision、Recall、F1、首次時間與總吞吐量。無分母、事件或警示遮罩不一致。未把 JPEG 色帶檢查視作人工確認關節準確。
- 原流程兩版分別與過往 Wide、合併正式 Validation 及課堂彙整對齊，遮罩與事件一致。過往六片前處理的原流程和自適應逐幀讀出相符。[精度查核](precision.json) 比對 3,302 副原骨架及 2,250 筆可用雙肩分數。舊快取對追蹤框以 float32 儲存及相減，重現後最大差異為 0。
- [離線檢查](viewer-check.json) 用本機 Chrome 檢查 23 支 × 2 模型 × 2 欄的圖片來源與 FPS、跳轉與播放、桌機和窄螢幕版面。[桌機](compare-desktop.png)及[行動版](compare-mobile.png)均有存證。頁面讀取本次組別的 JPEG，移動頁面時須保留專案內相對位置。未改課堂程式。

## 完整性與範圍

凍結前 [local_readout](../../../runs/ur-adaptive-crop-20261222-001/repair-lock.json) 的 recipe SHA-256 為 `1c403b7e978951456bb3168a51f3152318a8067fc1b38c9a004788ada55c928b`，本輪 lock SHA-256 為 `fed7039e55159c2f1deda4c0c309ae9f4359c25cb6bda5eb9ef2fe1be91cd80e`。原流程與新輸入各模型分目錄及 recipe，未回填舊快取。前輪鎖定鏈計 2,856 個參照，加前輪交付清單 99 個。另查本輪 105 項直接固定輸入或程式，與歷史參照可重疊。只讀原切分中 Validation 的資料，無重新切分、擬合、調參、Test 特徵解碼或評估。

結構探索先做 codebase-memory Tier 2 搜尋、呼叫關係、片段及 coverage。圖譜部分同名呼叫解析到其他模組，新建檔案有索引延遲。對實際 import、方法、被排除的輸出、未追蹤權重或原始資料直接核對來源、檔案或雜湊，圖譜沒有覆蓋這些資產。根層進度和驗收文件列在舊實驗保護清單，本次另存本目錄。

## 可直接執行的唯讀驗證

在專案根目錄使用 PowerShell。以下命令不會重新訓練或再次跑影像辨識。驗證會重讀本次幀圖、模型與過往受保護輸入的雜湊。

```powershell
Set-Location -LiteralPath 'C:\成大專案\fall-detection-anomaly'
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.adaptive_validation.delivery
Import-Csv -LiteralPath '.\outputs\ur-adaptive-validation-20261222-001\metrics.csv' | Format-Table mode,correct,total,fp,fn,valid,visible_ticks,fps
Start-Process -FilePath '.\outputs\ur-adaptive-validation-20261222-001\index.html'
```

重新執行風險測試不寫入封存 XML。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_adaptive_validation.py tests/test_adaptive_crop.py tests/test_adaptive_feedback.py tests/test_track_association.py tests/test_track_scale.py tests/test_track_scale_metrics.py tests/test_track_boundary.py tests/test_boundary_metrics.py tests/test_sample_pose_comparison.py tests/test_sample_pose_metrics.py tests/test_skeleton_timing.py tests/test_sample_human.py tests/test_dense_schedule.py tests/test_classroom_live.py -k "not real_sample_weights_extract_preclassifier_features"
```

本次執行順序為 `bench lock`、`bench run`、`measure`、`viewer`、`audit`、`precision`、`delivery seal`，皆在 `scripts.adaptive_validation` 模組下。正式輸出已存在，寫入入口會拒絕重用。唯讀查核使用不帶參數的 `delivery`。

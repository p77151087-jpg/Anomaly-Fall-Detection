# 2026-12-22 驗收增補 · 人物追蹤框與邊界補償

[主報告](../../ur-track-boundary-20261222.md) · [計畫](../../ur-track-boundary-20261222-plan.md) · [獨立核對](audit.json) · [交付清單](delivery.json)

**技術核對通過，候選未通過採用條件。** 骨架單幀顯示、同軌時間窗、影片辨識及警示時間分開處理。後兩者本輪未評估。原正式展示維持。

|層級|內容與證據|
|---|---|
|synthetic 與邊界檢查|事前 15 項追蹤框風險測試通過。最終 [75 項測試](risk.xml)通過，含前 15 項，涵蓋各側與四邊越界、真實 crop_dets 在合成影像的反平移、無效提案、不改偵測張量、畫外點、多軌、因果重採樣、窗口、顯示與防覆寫。刻意排除 1 項無關的真實 ST-GCN 特徵測試。上游 scipy.misc 與 NumPy 有 12 則棄用警告。|
|real_feature_smoke|本輪沒有 ST-GCN 特徵或 AE。僅做到真實 Pose pilot，fall-19、fall-18、adl-35 各前 56、52、5 幀，合計 113。三路真實前向、偵測與姿態嚴格載入、單幀前態和現行基準吻合，兩段跌倒均實際觸發補邊。完整執行前綴與 pilot 完全相同。見 [pilot](../../../runs/ur-track-boundary-20261222-001/pilot/verified.json)。|
|real_end_to_end|原始 RGB 到確認姿態、因果樣本、品質和窗口的局部流程完成。六片 791 幀各跑三路，連續兩路各 794 樣本及 620 端點。沒有執行完整異常偵測，不宣稱 AE 端到端驗收。見 [capture](../../../runs/ur-track-boundary-20261222-001/capture/verified.json)。|
|資料及來源|僅固定六支 Validation。原切分索引保留 Test 的未準備欄位。未準備或讀取 Test 影像與特徵，未新增 Test 評估。檢查前次 1,651 筆交付與其 969 筆歷史參照，合計 2,620 筆。凍結設定、真實權重及原圖來源另有鎖定。|
|逐筆核對|比較封存基準、原影格 SHA、偵測輸入、單步前態、裁切幾何與 2,352 筆追蹤提案。用時間戳二分搜尋、軌跡交集和每軌至少 24/30 良好重算 1,240 個窗口，核對 10 筆狀態差異、兩組 13 個已確認人工點、7,860 個配對三連點與停止條件。|
|視覺與離線操作|完整解碼 791 幀 H.264 影片。初版比對區包含偵測線，改由相同原圖及已保存座標重繪全部 2,373 個圖像面板核對，最大面板平均絕對像素差 2.9101/255，14 幅關鍵影格另與整張圖比對。離線 Chrome 實測 6 個選項、14 個跳轉、逐幀與播放，1440 及 390 px 無水平溢出。見[操作紀錄](ui-check.json)、[桌面](ui-1440.png)、[窄螢幕](ui-390.png)。|

事前 6 個擴大驗證條件均未通過。只在六片觀測到下側出框，無法推論其他方向或完整資料集表現。未重訓、未改品質、未校準、未增加方法、未上傳。

## 可重查命令

從專案根目錄執行。第一行會核對交付檔案、原圖、舊成果、逐筆計算與影片，可讀取本機已保留之 6 支 Validation，不會執行模型。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.track_boundary.audit
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_track_boundary.py tests/test_boundary_metrics.py tests/test_sample_pose_comparison.py tests/test_sample_pose_metrics.py tests/test_skeleton_timing.py tests/test_sample_human.py tests/test_dense_schedule.py tests/test_classroom_live.py -k "not real_sample_weights_extract_preclassifier_features"
```

graph 使用 Tier 2，對鎖定流程、原姿態路徑、計算及核對模組查符號、呼叫與片段，並檢查候選路徑 coverage。上游 checkout、資料、部分執行輸出屬排除，新增檔曾顯示 not_tracked，已另讀實際原始碼、資料、輸出及雜湊。圖譜的同名呼叫推測以直接來源為準，未宣稱完整圖譜證明。

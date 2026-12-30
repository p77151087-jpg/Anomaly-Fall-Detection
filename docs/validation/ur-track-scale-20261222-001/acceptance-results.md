# 2026-12-22 驗收增補 · 追蹤框尺度保護

[事前設計](../../ur-track-scale-20261222-plan.md) · [報告](../../ur-track-scale-20261222.md) · [獨立核對](audit.json) · [交付清單](delivery.json)

技術驗證通過，候選因 fall-09 退步及新增重複追蹤未通過擴大驗證條件。沒有改動正式 AE＋雙肩展示、Notebook、影片、上游原始碼或舊快取。

## 證據層級

|層級|執行與限制|
|---|---|
|synthetic 與契約|鎖定前 22 項追蹤尺度測試通過。最後 [100 項通過](risk.xml)，包含前 22 項及先前框、時間、連續性、畫內點、前態、多軌與展示防護。排除 1 項與本輪無關的真實 ST-GCN 權重前向測試。22 則警告來自第三方 scipy.misc 和 NumPy 介面棄用。|
|real_feature_smoke|本輪未抽取 ST-GCN 特徵，僅有 [Pose 真實試跑](../../../runs/ur-track-scale-20261222-001/pilot/verified.json)及窗口輸入檢查。fall-18 前 52、fall-19 前 56、fall-09 前 155、adl-35 前 5，共 268 原幀。真實偵測與姿態嚴格載入，啟用與未啟用、原圖身分、前態及原流程重現通過，正式執行前綴一致。|
|real_end_to_end|[六片完整回放](../../../runs/ur-track-scale-20261222-001/capture/verified.json)止於骨架、同軌窗口和正規化輸入。791 幀，三路逐幀實跑 2,373 筆，連續兩路各 794 個因果樣本與 620 個端點。沒有 AE 端到端辨識、警示時間、誤報或漏報成績。|

## 核對

- [執行鎖](../../../runs/ur-track-scale-20261222-001/lock.json) SHA-256 `d31d0763269d6110be838221b2756b308ea1e326bc2d8a40bcf6efe0cfea7b14`。三路 recipe 分開，來源、原設定、程式及權重留存。原始 RGB 逐幀核對，原流程追蹤、位置、信心和偵測與前輪相同。前次 60 筆交付及其 2,620 筆保護參照均核對。只讀原切分索引，無 Test 影像、特徵或結果評估。
- [權重實錄](../../../runs/ur-track-scale-20261222-001/capture/weights.json)記錄 torch 2.8.0+cu128、RTX 5060 Laptop 與兩組 strict 載入 SHA。偵測器發出 CUDA 舊建構方式警告，無降級。沒有訓練、擬合、校準或網格搜尋。
- 從過去幀獨立回查最近同軌可靠參照，核對 2,370 筆幾何與原 NMS 框。首版核對器將單幀診斷的「前態來自原流程」錯當成本幀也不擴框。已在核對器分開處理前態來源和本幀介入，重新驗證全部幾何，不改控制程式、門檻與推論輸出。
- 獨立依時間戳二分搜尋、30 樣本 ID 交集及每軌信心計數重建 1,240 個窗口決策、1,272 筆逐軌歷史。比對 1,024 組合法窗口[輸入雜湊](../../../outputs/ur-track-scale-20261222-001/window-inputs.csv)，498 個兩路共用端點中 483 組相同。fall-19 的 23 組全部相同。以已保存的兩批 13 個可見人工點核對距離。
- 完整解碼 791 幀 H.264，逐張以相同來源及保存位置重繪 2,373 個面板，比對壓縮後像素，最大面板平均絕對差 3.2669/255。27 個關鍵影格另與整張 PNG 比對。[離線 Chrome](ui-check.json)檢驗 6 支、27 個跳轉、逐幀與播放。[桌面](ui-1440.png)與[窄螢幕](ui-390.png)均無水平溢出。fall-09 七幀是 AI 直接影像檢視與幾何對照，未當作人工身份標註。
- Tier 2 graph 已查符號、呼叫、來源片段及 coverage。上游 Track 及執行產物有排除路徑，新增檔曾顯示 not_tracked。直接讀取必要的 Tracker、Kalman、crop、已保存結果及檔案內容或雜湊，未以圖譜未命中推論功能不存在。

## 可直接執行

在專案根目錄執行。audit 預設唯讀，會重讀六片原圖與本次影片、核對參照與交付雜湊、重算統計和輸入資料，不做模型推論。離線頁和同目錄 MP4 一起保留。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.track_scale.audit
Start-Process -FilePath (Resolve-Path '.\outputs\ur-track-scale-20261222-001\review\index.html').Path
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_track_scale.py tests/test_track_scale_metrics.py tests/test_track_boundary.py tests/test_boundary_metrics.py tests/test_sample_pose_comparison.py tests/test_sample_pose_metrics.py tests/test_skeleton_timing.py tests/test_sample_human.py tests/test_dense_schedule.py tests/test_classroom_live.py -k "not real_sample_weights_extract_preclassifier_features"
```

一次性執行順序為 `scripts.track_scale.capture lock`、`pilot`、`capture`，再依序執行 `scripts.track_scale.measure`、`scripts.track_scale.gallery`、`scripts.track_scale.viewer`、風險測試與介面檢查、`scripts.track_scale.audit record`、文件、`scripts.track_scale.audit seal`。原目錄禁止重寫。日常查閱不需重新實跑。

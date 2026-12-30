# FallScope 課堂 Live Demo 操作與驗收

本機啟動檔為 [Classroom-Live.cmd](../Classroom-Live.cmd)。直接雙擊會開啟瀏覽器。若 8877 已被占用，程式會顯示並開啟另一個可用的本機網址。關閉視窗或按 Ctrl+C 可結束服務。所有模型、JavaScript、圖示與字型皆在本機使用，無須連到外部服務。

## 現場展示

1. 開始前接電源，試跑一支片載入模型。保留這個服務視窗。這台 NVIDIA RTX 5060 Laptop GPU 第一次請求到模型就緒約需 20.4 秒。每次點「開始辨識」或「重新辨識」都重新解碼與推論，只有模型留在記憶體。
2. 點右上角 **中文 / EN** 和全螢幕。先選 **adl-35**，讓觀眾看到左側預覽。按 **Start detection**，右側出現追蹤骨架和當前判定。處理結束後自動回看相對門檻最高且可顯示的分數。這支正常片 3.300 秒 AE K3 恰好等於門檻，依原規則沒有警示。它曾參與正常樣本定標。
3. 換成 **fall-19**，確認紀錄歸零後再次啟動。第一個可見警示落在 1.500 秒，首警示來源為原始第 45 幀。取樣格從 0 起算，進度 46 / 100 表示第 46 個格點。雙肩規則過線，原 AE 單獨未觸發。此處仍有人工標記的骨架錯位。
4. 畫面上方會標出辨識或回看。完成後使用上一格、下一格、時間軸或方向鍵核對，點「警示紀錄」回到事件。可選 1×、0.5×、0.25× 播放這次結果。回放不會重新推論，速度設定不影響模型。若畫面信心太低，即使歷史事件存在也會隱藏當前警示。
5. **Open video** 可選其他原始短片。格式支援取決於本機解碼器，已實測 MP4。課堂介面限制每檔 256 MiB、120 秒及 7,200 幀。請勿選用 Test、已加骨架或已加字幕的影片。內建清單限兩支 Validation，其他影片僅憑檔名無法證實來源。

### 建議英文口條

> We start with raw RGB frames and their original timestamps. Every run detects the person, estimates the pose and extracts motion features. The autoencoder learned from normal activities. In this fall, its score stayed below the threshold. Both shoulders dropped fast enough to trigger the second rule. A fast squat can trigger it too, as we saw in the one false alarm on our previously seen test set.

## 推論與呈現

- [推論程式](../scripts/classroom_live/engine.py) 沿用專案的原片讀取器、真人偵測器、AlphaPose、追蹤器、因果取樣器、WindowBuilder、ST-GCN、Scorer、EventState 和 ShoulderDemo。模型為 `ur-isotropic-wide-20261012-001` 加 `ur-fall19-shoulder-descent-20261107-001`。沒有改動原始 demo、七類分類對照或模型設定。新介面只呈現 AE 和雙肩。
- 每次建立獨立追蹤與時序狀態。以原資料中影格及時間同步檔為輸入，30 Hz 取樣、30 幀等比例正規化、步長 1、512 維。相同 track 最近三個連續合法分數的最小值為 K3。門檻採嚴格大於，AE 為 0.5341113805770874，雙肩為 0.18564587694466197。任一分支通過才觸發。分數沒有機率意義。
- 置信度 0.2、至少 9/13 個關節、每窗口至少 80% 良好姿態。當下條件未通過會隱藏對應骨架與分數。K3 未累積完顯示破折號。多人物時優先顯示警示中的追蹤對象。左右共用同一張原片的顯示用 JPEG，右側依本次座標繪圖。未來影格不會回填到早期時間點。
- 實測 FPS 為本次解碼原始幀數除以從讀取到推論與傳送影格的時間，結束時同步 GPU。涵蓋影格輸出，排除載入權重、最後寫入報表和瀏覽器繪圖。30 Hz 為判定格點頻率。回看保留整次推論的平均 FPS。
- [本機服務](../scripts/classroom_live/server.py) 只綁定 127.0.0.1。同一服務一次只處理一支，重新啟動服務會重新載入權重。每次以不重複目錄存入 [outputs/classroom-live](../outputs/classroom-live/)。細節面板列出本次資料夾及來源雜湊。輸出含縮圖、姿態、特徵、逐窗 CSV、事件 CSV、timeline.json、summary.json。自選影片會另存本機輸入副本，停止或失敗可能保留不完整資料夾。請留意磁碟空間和影片隱私。請勿公開分享資料夾。

## 本輪驗收

| 原始來源 | 原始影格 / 時間格 | 合法特徵 / 窗口 | 首警示 | 可見警示格 | 服務初測 FPS | 瀏覽器實測 FPS |
|---|---:|---:|---:|---:|---:|---:|
| [fall-19](../outputs/classroom-live/20261220-153649-79f8bc7adb/summary.json) | 100 / 100 | 23 / 71 | 1.500 秒 | 7 | 15.81 | 34.80 |
| [adl-35](../outputs/classroom-live/20261220-153716-93aa2b4b06/summary.json) | 280 / 283 | 252 / 254 | 無 | 0 | 26.21 | 24.52 |

- **synthetic**　[48 個測試通過](validation/classroom-live-20261220-001/risk.xml)，包含來源限制、防覆寫、禁止並行、低信心、分支分離、閾值相等、遮罩、窗口中斷及事件重置。
- **real_feature_smoke**　兩個原始來源的偵測器、Pose、ST-GCN 皆嚴格載入並有實際 forward。AE 載入原始凍結權重。275 筆 512 維特徵數值有限，與 [原有 RGB demo 驗收](ur-shoulder-demo-20261112.md) 的兩片姿態及特徵檔案逐位元相同。
- **real_end_to_end**　兩片各從原始 RGB 進行服務及瀏覽器驗收，兩輪各核對 383 個格點。每格比對原圖 JPEG、座標、分數、顯示狀態及警示，重算每個分支的 K3、合併規則與事件起點。事件與逐窗 CSV 均和原結果相同。另以瀏覽器檢查中文、英文、開始和完成畫面、重置、逐格、跳轉及慢放。未逐格對瀏覽器螢幕擷取畫面做像素驗證。
- **影片檔入口**　[測試 MP4](../outputs/classroom-live/file-input-check-001/validation-rgb.mp4) 僅含 fall-19 彩色影格，固定 30 FPS，無既有姿態與分數。[本機開檔實跑](../outputs/classroom-live/20261220-154128-71deb8caa6/summary.json) 確認解碼 100 幀、21 合法窗、首警示 1.467 秒。重新編碼及時間戳均變動，不能取代原始同步序列數字，也不能算作另一支影片。
- [獨立核對報告](validation/classroom-live-20261220-001/real-verification.json) 和 [456 個受保護檔案](validation/classroom-live-20261220-001/protected.json) 均已核對。codebase-memory 先查符號、雙向呼叫、片段及 coverage。圖譜排除的 raw、outputs、runs 與權重依實際檔案、CSV 及雜湊確認。舊成果鎖住原程式、進度和驗收文件，故本次新增獨立報告。未重訓、調參、重新校準、存取 Test 影格或特徵、執行 Test 或上傳。這是展示功能核對，沒有新的模型準確率結論。

## 可直接執行

在專案根目錄的 PowerShell 執行以下任一啟動方式。

```powershell
.\Classroom-Live.cmd
# 或指定 GPU、連接埠並自行開網頁
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.classroom_live.server --device cuda --port 8877 --no-browser
```

唯讀重驗本次指定批次，並執行合成風險測試。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.classroom_live.verify
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_classroom_live.py tests/test_shoulder_demo.py tests/test_streaming_video.py tests/test_events_metrics.py
```

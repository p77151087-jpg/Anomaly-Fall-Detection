# 課堂 Live Demo 全部 23 支 Validation 驗收

[開啟本機頁面](http://127.0.0.1:8877/) ｜ [啟動檔](../Classroom-Live.cmd) ｜ [逐片 CSV](validation/classroom-validation-20261220-001/clips.csv) ｜ [驗收摘要](validation/classroom-validation-20261220-001/summary.json)

## 上台操作

1. 雙擊 `Classroom-Live.cmd`，保留服務視窗。使用啟動視窗印出的本機網址。若已開過舊版網頁，重新整理。先選 EN 或中文，右上角可切全螢幕。
2. 讓教授直接在左上選單挑一支。影片依編號排序，分為跌倒 15 支和日常活動 8 支。預設為 fall-19。分組表示資料集類別，模型推論只接收原始影格、時間與追蹤資料。
3. 按「開始辨識」或 **Start detection**。初次需載入權重。左圖顯示原始畫面，右圖顯示本次推論的追蹤骨架與警示。切換來源會清空上一片的分數、警示和時序狀態。
4. 結束時畫面會回到首次可見警示，沒有警示的片段會回看可顯示的最高相對分數。可點警示紀錄、按左右鍵逐格檢查，或用 0.25× 回放。想重新從原始影格推論，按 **Run again**。切換影片時不必重開服務。
5. `fall-18` 和 `fall-30` 各只有 4 格可見警示。下方顯示的時間是影片的取樣時刻，處理秒數則是電腦運算耗時。兩者分開解讀。

## 逐片結果

點影片編號可開啟實跑時的瀏覽器截圖。首警示與首次可見警示在這批影片相同。破折號表示全片沒有警示。可用端點計算任一追蹤人物可取得合法特徵的時間格，每格只計一次。

| 影片 | 事件數 | 首次可見（秒） | 可見格數 | 可用端點 / 排定 | 處理秒數 | FPS |
|---|---:|---:|---:|---:|---:|---:|
| [fall-02](../outputs/classroom-validation-20261220-001/browser-03/fall-02.png) | 2 | 2.100 | 29 | 79 / 81 | 4.10 | 26.82 |
| [fall-06](../outputs/classroom-validation-20261220-001/browser-03/fall-06.png) | 2 | 1.333 | 52 | 69 / 71 | 3.57 | 28.01 |
| [fall-07](../outputs/classroom-validation-20261220-001/browser-03/fall-07.png) | 2 | 3.300 | 51 | 125 / 127 | 6.19 | 25.20 |
| [fall-08](../outputs/classroom-validation-20261220-001/browser-03/fall-08.png) | 2 | 1.633 | 13 | 60 / 62 | 3.48 | 26.12 |
| [fall-09](../outputs/classroom-validation-20261220-001/browser-03/fall-09.png) | 2 | 4.567 | 16 | 133 / 156 | 7.64 | 24.20 |
| [fall-11](../outputs/classroom-validation-20261220-001/browser-03/fall-11.png) | 2 | 2.333 | 27 | 96 / 101 | 5.76 | 22.57 |
| [fall-13](../outputs/classroom-validation-20261220-001/browser-03/fall-13.png) | 1 | 1.967 | 14 | 54 / 56 | 5.15 | 16.51 |
| [fall-14](../outputs/classroom-validation-20261220-001/browser-03/fall-14.png) | 1 | 1.300 | 21 | 30 / 32 | 3.24 | 18.82 |
| [fall-16](../outputs/classroom-validation-20261220-001/browser-03/fall-16.png) | 1 | 1.400 | 13 | 24 / 26 | 2.00 | 27.52 |
| [fall-18](../outputs/classroom-validation-20261220-001/browser-03/fall-18.png) | 1 | 1.300 | 4 | 16 / 36 | 2.27 | 28.59 |
| [fall-19](../outputs/classroom-validation-20261220-001/browser-03/fall-19.png) | 1 | 1.500 | 7 | 23 / 71 | 4.24 | 23.57 |
| [fall-22](../outputs/classroom-validation-20261220-001/browser-03/fall-22.png) | 1 | 1.100 | 17 | 25 / 27 | 2.07 | 27.05 |
| [fall-25](../outputs/classroom-validation-20261220-001/browser-03/fall-25.png) | 2 | 2.133 | 7 | 46 / 56 | 3.42 | 24.84 |
| [fall-29](../outputs/classroom-validation-20261220-001/browser-03/fall-29.png) | 1 | 2.467 | 6 | 54 / 70 | 3.51 | 28.20 |
| [fall-30](../outputs/classroom-validation-20261220-001/browser-03/fall-30.png) | 2 | 1.567 | 4 | 26 / 41 | 2.35 | 29.80 |
| [adl-01](../outputs/classroom-validation-20261220-001/browser-03/adl-01.png) | 0 | — | 0 | 114 / 121 | 5.81 | 25.81 |
| [adl-04](../outputs/classroom-validation-20261220-001/browser-03/adl-04.png) | 0 | — | 0 | 118 / 120 | 5.52 | 27.17 |
| [adl-16](../outputs/classroom-validation-20261220-001/browser-03/adl-16.png) | 0 | — | 0 | 124 / 211 | 6.60 | 36.34 |
| [adl-18](../outputs/classroom-validation-20261220-001/browser-03/adl-18.png) | 0 | — | 0 | 171 / 235 | 9.17 | 28.91 |
| [adl-20](../outputs/classroom-validation-20261220-001/browser-03/adl-20.png) | 0 | — | 0 | 184 / 240 | 9.38 | 28.79 |
| [adl-23](../outputs/classroom-validation-20261220-001/browser-03/adl-23.png) | 0 | — | 0 | 168 / 191 | 9.19 | 23.93 |
| [adl-35](../outputs/classroom-validation-20261220-001/browser-03/adl-35.png) | 0 | — | 0 | 252 / 254 | 12.59 | 22.23 |
| [adl-37](../outputs/classroom-validation-20261220-001/browser-03/adl-37.png) | 0 | — | 0 | 296 / 325 | 15.39 | 22.75 |

## 驗收與範圍

- **real_end_to_end**　[正式瀏覽器批次](../outputs/classroom-validation-20261220-001/browser-03/) 使用獨立本機服務、無頭 Chrome 及 CUDA，在同一頁逐支選片，交替使用中英文。核對預覽、切換清空、啟動、每格警示顯示狀態、兩組 K3、來源影格、追蹤編號、處理速度、警示紀錄、首警示回看與時間軸跳轉。每片另存一張實際截圖及逐格介面紀錄，未逐格保存完整螢幕截圖。每次推論另寫入 `outputs/classroom-live/<run>`，各資料夾名稱見 CSV。
- 讀入 3,373 張原始 RGB，依同步檔產生 3,377 個因果格點。逐格核對原圖 JPEG、骨架座標、品質遮罩與視覺警示，並從每個 track 的 CSV 重新計算 K3 和事件。2,917 個追蹤窗口中有 2,363 筆有限的 512 維特徵。合法唯一端點 2,287 / 2,710（84.39%）。多追蹤片段包括 fall-11、fall-13、fall-14。這些編號可能含誤追蹤，不等於實際人數。
- 15 支跌倒都有可見警示，8 支日常活動都沒有警示。影片層級 TP 15、TN 8、FP 0、FN 0、unknown 0。23 次事件包含同片重複警示，共 281 格可見。Validation 已用於方法選擇和校準。本次結果重現先前雙肩版，沒有新增泛化結論，亦無法據此確認是否趕在落地前提醒。
- 不含權重載入和瀏覽器繪圖，3,373 張影格共處理 132.67 秒，合計約 25.43 FPS。單片 16.51–36.34 FPS。處理速度隨硬體負載變動，30 Hz 指取樣頻率。
- **synthetic 與介面契約**　[51 項測試](validation/classroom-validation-20261220-001/risk-final.xml) 通過，含選單與切分、拒絕非 Validation 編號、相同來源雜湊、低信心遮罩、事件、軌跡及防覆蓋。非 Validation 路由只驗證拒絕回應，沒有開啟其原始影像或特徵。第一版單元測試誤把回放速度的預設選項也計入，已限縮到來源選單。瀏覽器驗收前兩次準備分別受預覽重用及測試等待方式影響，保留 browser-01、browser-02 與未完成目錄，正式統計只含 browser-03 完整批次。未放寬瀏覽器安全政策。
- **real_feature_smoke**　沒有另跑獨立特徵小樣本。上述特徵驗證納入完整端到端實跑。
- 清單來自雜湊固定的 wide run `split-manifest.json`。開啟影片仍支援其他本機原始短片，UR-FALL 請用內建清單。保留原 30 幀、stride 1、等比例正規化、品質、凍結模型與雙肩門檻。未重訓、未調參、未執行 Test、未上傳。新舊 23 組骨架、特徵、逐窗、合併事件與 AE 事件共 115 個檔案逐一位元組雜湊相同。[原版程式備份](../outputs/classroom-validation-20261220-001/original-viewer.zip) 及 [5,683 個受保護檔案](validation/classroom-validation-20261220-001/input-lock.json) 已核對，先前兩片驗收文件和鎖定檔保持原狀。

## 指令

在專案根目錄，第一條指令啟動介面。第二條可在另一個 PowerShell 視窗唯讀複核本次 23 支結果。第三條執行風險測試。

```powershell
.\Classroom-Live.cmd
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.classroom_live.verify_menu
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_classroom_live.py tests/test_shoulder_demo.py tests/test_streaming_video.py tests/test_events_metrics.py
```

若需再次完整自動化實跑，下列選用指令使用本次隔離於暫存目錄的 Playwright 1.52、系統 Chrome 和 NVIDIA GPU。日常展示無需此套件。每次選擇全新目錄，另啟獨立服務。

```powershell
$batch = Join-Path 'outputs' ('classroom-check-' + [guid]::NewGuid().ToString('N'))
$previous = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path $env:TEMP 'ur-qa-classroom23-20261220-001'
    .\.venv\Scripts\python.exe -B -X utf8 -m scripts.classroom_live.exercise_menu $batch
} finally {
    $env:PYTHONPATH = $previous
}
```

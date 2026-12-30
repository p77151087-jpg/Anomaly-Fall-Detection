# 708 維純 AE 課堂 Live Demo　原始影片驗收

2026-12-22　｜　[啟動檔](../Classroom-AE708.cmd)　·　[驗收明細](validation/classroom-squared-20261222-001/acceptance-results.md)　·　[逐片 CSV](validation/classroom-squared-20261222-001/clips.csv)　·　[事前規格](classroom-squared-20261222-plan.md)

**23 支 Validation 均可從原始 RGB 完整推論。15 支跌倒都有事件，14 支出現可見紅框，8 支日常活動都沒有誤報。** fall-30 只有紀錄，骨架品質不足，不能承諾教授任挑一支跌倒片都會看到紅框。保留原本的 [Wide AE＋雙肩正式展示](classroom-validation-20261220.md)。這是凍結模型及介面的重現驗收，沿用已校準的 Validation，沒有新泛化結論。

## 現場操作

1. 若服務已啟動，直接開啟 [本機 708 維介面](http://127.0.0.1:8878/)。未啟動時雙擊 `Classroom-AE708.cmd`，使用啟動視窗印出的網址。預設埠為 8878，遇到占用會另選埠。原始正式入口 `Classroom-Live.cmd` 保留。
2. 切換中文或 EN，讓教授從 23 支原片任選。按「開始辨識」後，左側顯示原始畫面，右側即時顯示這次的追蹤、骨架及警示。第一次需要載入模型，這次約 7.71 秒。若要讓觀眾看清楚過程，可先展示 [fall-02](../outputs/classroom-squared-20261222-001/batch-01/browser/fall-02.png)，共有 45 格可見紅框，接著切到 [adl-35](../outputs/classroom-squared-20261222-001/batch-01/browser/adl-35.png) 展示低姿態。
3. 結束後會停在第一個可見警示。若事件全程受品質限制，會停在首次事件，明示「已記錄，未顯示」。無事件時停在最高可顯示分數。點警示紀錄、拖時間軸或用左右方向鍵逐格回看，回放可切換 0.25×。回看沿用本次的影格，按「重新辨識」才會再次推論。
4. 「方法與執行資訊」列出來源雜湊及本次存檔位置。日常執行另存 `outputs/classroom-ae708-live/<新識別碼>`。介面只允許原 Validation 選單，不接收其他檔案。

## 實際運作方式

從原 cam0 RGB 影格序列和同步時間檔開始，逐幀做人物偵測、AlphaPose 與人物追蹤。把同軌記錄按 30 Hz 因果取樣，30 格一窗、stride 1，逐格等比例正規化。以真實 ST-GCN 提取 512 維特徵，再串接全身動態 100 維與肩部 96 維。其中 24 維共同下降量先平方。凍結的 Train Scaler 和第 31 輪 708→256→64→256→708 AE 處理每個合法窗，計算有效維度平均平方重建誤差。只有同軌連續三個合法窗的最低分 K3 嚴格大於 0.6417872905731201 才會警示。沒有另加雙肩判定。分數不能解讀為機率。

一個合法窗需至少 24/30 格符合品質。畫面另外檢查當下同軌是否有至少 9/13 關節信心達 0.2。未通過時不顯示該軌的骨架、分數或紅框，保留事件紀錄。多人情況優先顯示有警示且品質合格的軌道，不轉移其他軌道的分數。關節信心不等同於人工確認座標正確。

## 辨識和展示的差異

| 同一批 Validation | 本輪 708 維純 AE | 既有正式 Wide AE＋雙肩 |
|---|---:|---:|
| 影片判對 | 23/23 | 23/23 |
| TP／TN／FP／FN／unknown | 15／8／0／0／0 | 15／8／0／0／0 |
| 跌倒片有可見紅框 | 14/15 | 15/15 |
| 事件次數 | 17 | 23 |
| 可見格數 | 306 | 281 |
| 後端處理速度 | 25.15 FPS | 25.43 FPS |

兩版的影片判定相同。純 AE 於 15 支共同檢出的跌倒片中，13 支首次事件較晚、2 支同時，差值中位數約 +0.100 秒。fall-06、fall-09 各出現兩次事件。重複警示未經逐次人工確認。這批純 AE 的 346 個事件有效格中有 306 格通過可見條件。總格數較多不代表每支影片都顯示得更好。正式版來自[已封存的瀏覽器批次](validation/classroom-validation-20261220-001/clips.csv)，未重新推論，硬體負載也未配對控制。

### 四支有人工區間的跌倒片

| 片段 | 已有人工區間（秒） | 首事件（秒） | 首格可靠關節 | 可見格數 | 解讀 |
|---|---|---:|---:|---:|---|
| fall-19 | 下降階段 1.067–2.002 | 1.633 | 9/13 | 3 | 位於下降階段，首格 K3 0.654558 |
| fall-09 | 可能落地 4.705–5.973 | 4.767 | 13/13 | 13 | 首次落在區間內，5.900 秒再次觸發 |
| fall-18 | 可能落地 1.301–1.534 | 1.400 | 9/13 | 1 | 落在區間內，只有一格紅框，約 33 毫秒的影片時間 |
| fall-30 | 可能落地 1.635–1.868 | 1.700 | 6/13 | 0 | 事件落在區間內，全程沒有紅框 |

[fall-19 人工階段](ur-fall19-human-amendment-20261013.md)與[三段人工區間](../outputs/ur-validation-human-timing-20261105-001/comparisons.csv)用途不同。這些區間不能證實是否在撞地前警示，也無法提供精確延遲。其餘片段只報影片內時刻。

[fall-30 的實際頁面](../outputs/classroom-squared-20261222-001/batch-01/browser/fall-30.png)停在 1.700 秒。後端首個事件 K3 為 0.712480，六個有效事件格的可靠關節數依序為 6、6、5、1、6、7，全都未達 9 點，右下角事件紀錄仍可點回。此結果和既有離線重播相符。

**正常片 adl-35 非常接近門檻。** Live 最高 K3 為 0.6417872309684753，低於原門檻約 5.96 × 10⁻⁸。離線校準 CSV 的最高分恰等於門檻，兩者均未嚴格超過。現場若換裝置或數值環境，不能保證此片穩定。保留原始浮點判定，畫面的小數顯示只供閱讀。

## 逐片瀏覽器實測

點影片編號看 Chrome 實際截圖，點事件數開啟對應 CSV。時間為影片內秒數。可見／事件格只計該片事件處於有效狀態的時間格，0/0 表示沒有事件。合法端點各取樣時刻只計一次，與逐追蹤窗口總數不同。

| 影片 | 判定 | 事件 | 純 AE 首次 | 首次可見 | 可見／事件格 | 正式版首次 | 合法／排定 | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [fall-02](../outputs/classroom-squared-20261222-001/batch-01/browser/fall-02.png) | TP | [1](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184726-11484efd0c/events.csv) | 2.167 | 2.167 | 45/45 | 2.100 | 79/81 | 25.98 |
| [fall-06](../outputs/classroom-squared-20261222-001/batch-01/browser/fall-06.png) | TP | [2](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184732-6e2adf5feb/events.csv) | 1.500 | 1.500 | 39/39 | 1.333 | 69/71 | 26.88 |
| [fall-07](../outputs/classroom-squared-20261222-001/batch-01/browser/fall-07.png) | TP | [1](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184737-9538fd24b9/events.csv) | 3.500 | 3.500 | 47/51 | 3.300 | 125/127 | 25.46 |
| [fall-08](../outputs/classroom-squared-20261222-001/batch-01/browser/fall-08.png) | TP | [1](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184745-f805358d6d/events.csv) | 1.867 | 1.867 | 35/35 | 1.633 | 60/62 | 25.23 |
| [fall-09](../outputs/classroom-squared-20261222-001/batch-01/browser/fall-09.png) | TP | [2](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184751-98af12b8ce/events.csv) | 4.767 | 4.767 | 13/19 | 4.567 | 133/156 | 24.65 |
| [fall-11](../outputs/classroom-squared-20261222-001/batch-01/browser/fall-11.png) | TP | [1](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184800-705eaa4913/events.csv) | 2.433 | 2.433 | 54/54 | 2.333 | 96/101 | 25.30 |
| [fall-13](../outputs/classroom-squared-20261222-001/batch-01/browser/fall-13.png) | TP | [1](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184807-586125832c/events.csv) | 2.233 | 2.233 | 6/12 | 1.967 | 54/56 | 15.51 |
| [fall-14](../outputs/classroom-squared-20261222-001/batch-01/browser/fall-14.png) | TP | [1](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184814-493da40f7c/events.csv) | 1.400 | 1.400 | 19/19 | 1.300 | 30/32 | 18.00 |
| [fall-16](../outputs/classroom-squared-20261222-001/batch-01/browser/fall-16.png) | TP | [1](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184819-b41ba4fe8b/events.csv) | 1.467 | 1.467 | 11/11 | 1.400 | 24/26 | 26.23 |
| [fall-18](../outputs/classroom-squared-20261222-001/batch-01/browser/fall-18.png) | TP | [1](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184823-78cc8f32fe/events.csv) | 1.400 | 1.400 | 1/5 | 1.300 | 16/36 | 27.40 |
| [fall-19](../outputs/classroom-squared-20261222-001/batch-01/browser/fall-19.png) | TP | [1](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184658-e30aa85429/events.csv) | 1.633 | 1.633 | 3/5 | 1.500 | 23/71 | 21.73 |
| [fall-22](../outputs/classroom-squared-20261222-001/batch-01/browser/fall-22.png) | TP | [1](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184826-0b19a4ca95/events.csv) | 1.100 | 1.100 | 22/23 | 1.100 | 25/27 | 22.48 |
| [fall-25](../outputs/classroom-squared-20261222-001/batch-01/browser/fall-25.png) | TP | [1](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184831-9e359b9e64/events.csv) | 2.200 | 2.200 | 5/11 | 2.133 | 46/56 | 23.11 |
| [fall-29](../outputs/classroom-squared-20261222-001/batch-01/browser/fall-29.png) | TP | [1](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184836-eea4adacd2/events.csv) | 2.467 | 2.467 | 6/11 | 2.467 | 54/70 | 24.32 |
| [fall-30](../outputs/classroom-squared-20261222-001/batch-01/browser/fall-30.png) | TP | [1](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184842-69f7421d0c/events.csv) | 1.700 | — | 0/6 | 1.567 | 26/41 | 25.83 |
| [adl-01](../outputs/classroom-squared-20261222-001/batch-01/browser/adl-01.png) | TN | [0](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184846-45144e03c8/events.csv) | — | — | 0/0 | — | 114/121 | 25.35 |
| [adl-04](../outputs/classroom-squared-20261222-001/batch-01/browser/adl-04.png) | TN | [0](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184854-fd06914b7a/events.csv) | — | — | 0/0 | — | 118/120 | 22.78 |
| [adl-16](../outputs/classroom-squared-20261222-001/batch-01/browser/adl-16.png) | TN | [0](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184902-fcc53c8601/events.csv) | — | — | 0/0 | — | 124/211 | 32.27 |
| [adl-18](../outputs/classroom-squared-20261222-001/batch-01/browser/adl-18.png) | TN | [0](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184912-8544ccac82/events.csv) | — | — | 0/0 | — | 171/235 | 28.06 |
| [adl-20](../outputs/classroom-squared-20261222-001/batch-01/browser/adl-20.png) | TN | [0](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184923-636a34977a/events.csv) | — | — | 0/0 | — | 184/240 | 30.64 |
| [adl-23](../outputs/classroom-squared-20261222-001/batch-01/browser/adl-23.png) | TN | [0](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184934-86b4ed5a48/events.csv) | — | — | 0/0 | — | 168/191 | 25.44 |
| [adl-35](../outputs/classroom-squared-20261222-001/batch-01/browser/adl-35.png) | TN | [0](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184712-92e23055f2/events.csv) | — | — | 0/0 | — | 252/254 | 24.07 |
| [adl-37](../outputs/classroom-squared-20261222-001/batch-01/browser/adl-37.png) | TN | [0](../outputs/classroom-squared-20261222-001/batch-01/sessions/20261222-184945-0d8f4f9389/events.csv) | — | — | 0/0 | — | 296/325 | 24.27 |

## 速度與可重現範圍

本機 NVIDIA GeForce RTX 5060 Laptop GPU、CUDA、無頭 Chrome 159，1366 × 768。解碼 3,373 原始 RGB、3,377 格點，2,917 個追蹤窗口、2,363 個有效 708 維輸入，合法時間端點 2,287/2,710（84.39%），2,237 個端點可計 K3。原片推論計時合計 134.11 秒，整體每秒 25.15 幀，單片 15.51–32.27 FPS。21 支低於每秒 30 幀，無法保證全程追上原速。後端計時排除初次載入、準備及最終存檔。瀏覽器由按下開始至完成回看合計 159.62 秒，含第一支載入和最終存檔，排除另外的驗證時間。逐格核對網頁元素和狀態，每片拍一張回看截圖。沒有量測實體投影機刷新或觀眾是否看見每一格。

[進度附錄](validation/classroom-squared-20261222-001/current-progress.md)　·　[驗收統計](validation/classroom-squared-20261222-001/summary.json)　·　[啟動時的來源鎖](../outputs/classroom-squared-20261222-001/batch-01/start.json)　·　[兩片先導驗收](../outputs/classroom-squared-20261222-001/batch-01/pilot.json)　·　[輸出雜湊](../outputs/classroom-squared-20261222-001/batch-01/complete.json)

### 可直接執行的 PowerShell 命令

於專案根目錄啟動獨立介面。

```powershell
.\Classroom-AE708.cmd
```

唯讀驗算 23 支實跑輸出，不執行模型。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.squared_live.verify
```

若日後需要重新做瀏覽器實跑，以下命令使用本次獨立的 Playwright 暫存套件、Chrome 與 CUDA。每次建立全新目錄。一般現場操作只需啟動檔。

```powershell
$previous = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path $env:TEMP 'ur-qa-classroom23-20261220-001'
    $folder = Join-Path 'outputs' ('ae708-classroom-check-' + [guid]::NewGuid().ToString('N'))
    .\.venv\Scripts\python.exe -B -X utf8 -m scripts.squared_live.exercise $folder
} finally {
    $env:PYTHONPATH = $previous
}
```

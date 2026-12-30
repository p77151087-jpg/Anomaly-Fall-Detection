# 708 維純 AE 課堂版　事件顯示與慢速回看

2026-12-22　｜　[啟動檔](../Classroom-AE708-Alerts.cmd)　·　[操作中的本機頁面](http://127.0.0.1:8879/)　·　[逐片 CSV](validation/ae708-visibility-20261222-001/clips.csv)　·　[驗收](validation/ae708-visibility-20261222-001/acceptance-results.md)　·　[事前規格](ae708-visibility-20261222-plan.md)

**原始 RGB 實跑 23 支 Validation，15 支跌倒片全都顯示事件紀錄，8 支正常片沒有觸發。** 原有當下紅框仍出現在 14/15 支跌倒片，總共 306 格，所有紅框所在格點均與[前一版](classroom-squared-20261222.md)一致。新功能讓講者能在事件發生後查閱觸發時刻與當時的品質。沒有提高辨識成績、延長判定區間或放寬品質要求。

## 現場操作

1. 若本機服務尚未啟動，在專案根目錄雙擊 `Classroom-AE708-Alerts.cmd`。預設使用 8879 埠，若已被占用請用啟動視窗的網址。舊的 8878 與正式版入口保留。選中文或 EN、挑片、按「開始辨識」。每次都從原始影格重新推論。
2. **紅框**只在目前影格同軌骨架品質合格且正在警示時出現。**琥珀色事件列**顯示播放位置之前最近一筆 AE 事件，含觸發時間、軌跡編號、當時合格點數與有無紅框。事件結束後仍可讀取。下一次事件會更新，回到觸發前、新片或重跑會清除對應記錄。右下方保留本次所有事件，可逐筆點選。
3. 辨識結束會停在首個可見警示，若全程無紅框則停在首次事件。按 **慢放至觸發點 · 0.25×** 從前 0.8 秒開始，播至觸發格自動暫停，等候講者操作。若有多筆，先點右下方的時間。可中止慢放，結束後會還原原回放速度。完全沒有事件的影片維持原本的最高分回看。回放只用本次已收到的畫面。
4. 示範 fall-30 時可說「AE 在 1.700 秒記錄到疑似跌倒，這一格只有 6 個可靠關節，所以保留事件紀錄並隱藏骨架與紅框。」接著用 fall-18 或 fall-19 示範慢放後停在有紅框的原始觸發格。

## 三支重點影片

| 影片 | 首次事件 | 觸發格可靠關節 | 紅框格數 | 事件列格數 | 慢放實測 | 暫停後畫面 |
|---|---:|---:|---:|---:|---:|---|
| [fall-30](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-30.png) | 1.700 秒 | 6/13 | 0 | 19 | 3.337 秒 | [事件列、無紅框](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-30-tail.png) |
| [fall-18](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-18.png) | 1.400 秒 | 9/13 | 1 | 23 | 3.319 秒 | 觸發格紅框，[片尾保留紀錄](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-18-tail.png) |
| [fall-19](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-19.png) | 1.633 秒 | 9/13 | 3 | 51 | 3.340 秒 | 觸發格紅框，[片尾保留紀錄](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-19-tail.png) |

事件列格數計算首次觸發到片尾的取樣格數，不含靜止回看。三支影片慢放時都逐格經過 24 個先前格點與觸發格，在自動暫停後 2.39–2.48 秒再次檢查，畫面仍停在該格。紅框沒有複製到其他影格。紅框條件仍為同軌且當下至少 9/13 個關節信心達 0.2，合法窗仍要求 24/30 格良好。fall-30 事件內六格的可靠點數分別是 6、6、5、1、6、7。

## 全部 23 支 Validation

點影片編號可開啟該次原片實跑的瀏覽器截圖。首次時間以影片秒數計。表中「僅紀錄」表示該格事件列有紀錄且當下沒有紅框，不代表該格正在跌倒。全部 17 次事件，fall-06、fall-09 各有兩次。兩次 fall-09 均可獨立慢放及暫停。

| 片段 | 判定 | 事件 | 首次秒數 | 紅框格數 前 / 後 | 事件列格數 | 僅紀錄格數 | 處理 FPS |
|---|---|---:|---:|---:|---:|---:|---:|
| [fall-02](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-02.png) | TP | 1 | 2.167 | 45 / 45 | 45 | 0 | 24.32 |
| [fall-06](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-06.png) | TP | 2 | 1.500 | 39 / 39 | 55 | 16 | 25.61 |
| [fall-07](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-07.png) | TP | 1 | 3.500 | 47 / 47 | 51 | 4 | 23.46 |
| [fall-08](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-08.png) | TP | 1 | 1.867 | 35 / 35 | 35 | 0 | 22.83 |
| [fall-09](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-09.png) | TP | 2 | 4.767 | 13 / 13 | 42 | 29 | 26.65 |
| [fall-11](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-11.png) | TP | 1 | 2.433 | 54 / 54 | 57 | 3 | 24.93 |
| [fall-13](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-13.png) | TP | 1 | 2.233 | 6 / 6 | 18 | 12 | 16.78 |
| [fall-14](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-14.png) | TP | 1 | 1.400 | 19 / 19 | 19 | 0 | 17.16 |
| [fall-16](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-16.png) | TP | 1 | 1.467 | 11 / 11 | 11 | 0 | 23.74 |
| [fall-18](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-18.png) | TP | 1 | 1.400 | 1 / 1 | 23 | 22 | 21.84 |
| [fall-19](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-19.png) | TP | 1 | 1.633 | 3 / 3 | 51 | 48 | 26.13 |
| [fall-22](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-22.png) | TP | 1 | 1.100 | 22 / 22 | 23 | 1 | 24.85 |
| [fall-25](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-25.png) | TP | 1 | 2.200 | 5 / 5 | 19 | 14 | 21.93 |
| [fall-29](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-29.png) | TP | 1 | 2.467 | 6 / 6 | 25 | 19 | 23.66 |
| [fall-30](../outputs/ae708-visibility-20261222-001/raw-01/browser/fall-30.png) | TP | 1 | 1.700 | 0 / 0 | 19 | 19 | 14.05 |
| [adl-01](../outputs/ae708-visibility-20261222-001/raw-01/browser/adl-01.png) | TN | 0 | — | 0 / 0 | 0 | 0 | 25.58 |
| [adl-04](../outputs/ae708-visibility-20261222-001/raw-01/browser/adl-04.png) | TN | 0 | — | 0 / 0 | 0 | 0 | 22.46 |
| [adl-16](../outputs/ae708-visibility-20261222-001/raw-01/browser/adl-16.png) | TN | 0 | — | 0 / 0 | 0 | 0 | 30.16 |
| [adl-18](../outputs/ae708-visibility-20261222-001/raw-01/browser/adl-18.png) | TN | 0 | — | 0 / 0 | 0 | 0 | 28.25 |
| [adl-20](../outputs/ae708-visibility-20261222-001/raw-01/browser/adl-20.png) | TN | 0 | — | 0 / 0 | 0 | 0 | 23.65 |
| [adl-23](../outputs/ae708-visibility-20261222-001/raw-01/browser/adl-23.png) | TN | 0 | — | 0 / 0 | 0 | 0 | 24.77 |
| [adl-35](../outputs/ae708-visibility-20261222-001/raw-01/browser/adl-35.png) | TN | 0 | — | 0 / 0 | 0 | 0 | 23.51 |
| [adl-37](../outputs/ae708-visibility-20261222-001/raw-01/browser/adl-37.png) | TN | 0 | — | 0 / 0 | 0 | 0 | 24.00 |

**影片級判定維持 23/23。** TP 15、TN 8、FP 0、FN 0、unknown 0。可判定及整體 Accuracy 分母都是 23，Fall F1 30/30。瀏覽器逐格讀值共 3,377 格，事件列出現 493 格，其中 187 格沒有當下紅框。該批 Validation 曾用於校準，沒有重新跑 Test，沒有新增盲測或人工時間真值。這裡驗證的是瀏覽器輸出，無法證明投影機呈現每一格或觀眾均有看到。

本次原始影格 3,373 張，後端處理總計 140.93 秒，合計 23.93 FPS，前版為 25.15 FPS。未做負載控制，因此不能歸因於介面變更。30 Hz 是取樣頻率，無法保證全程跟上原速。

[驗算結果](validation/ae708-visibility-20261222-001/summary.json)　·　[進度附錄](validation/ae708-visibility-20261222-001/current-progress.md)　·　[原片實跑目錄](../outputs/ae708-visibility-20261222-001/raw-01/)　·　[批次清單](../outputs/ae708-visibility-20261222-001/raw-01/complete.json)

## 命令

在專案根目錄用 PowerShell 開啟新版。

```powershell
.\Classroom-AE708-Alerts.cmd
```

用以下命令唯讀核對已保存的結果，無須啟動推論或訓練。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.ae708_visibility.verify
```

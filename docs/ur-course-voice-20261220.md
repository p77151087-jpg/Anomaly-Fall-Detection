# Wide AE 訓練曲線與五分鐘影片

## 如何讀這張圖

本輪直接讀取 `runs/ur-isotropic-wide-20261012-001/training-history.csv`，並以該 run 的 `frozen-artifacts.json` 核對 SHA-256。橫軸是實際完成的 34 輪，縱軸是自編碼器重建標準化特徵的均方誤差（MSE）。每一點都是原始紀錄，沒有平滑或補值。24 支 Train 日常活動影片切成 3,638 個高度重疊的窗口。正常驗證曲線只含 8 支 Validation 日常活動影片。跌倒影片和 Test 都未參與這兩條曲線。

| Epoch | 訓練 MSE | 正常驗證 MSE | 說明 |
| --- | ---: | ---: | --- |
| 1 | 0.30442 | 0.20602 | 第一次紀錄 |
| 24 | 0.05247 | 0.11562 | 正常驗證 MSE 最低，保留這一輪權重 |
| 34 | 0.05129 | 0.11948 | 連續十輪未改善，停止訓練 |

第 24 輪為既有 wide AE 的選模結果。雙肩分支使用位移規則，沒有另外的模型訓練曲線。MSE 描述重建誤差，無法單獨證明跌倒辨識改善，也不等於跌倒機率。

## 可用成品

[成品目錄](../outputs/ur-course-voice-20261220-001/) 內的 `Wide_AE_Loss_zh-TW` 和 `Wide_AE_Loss_en` 各有 PNG、SVG 與 PDF。PNG 可直接插入簡報。SVG 適合縮放。原始 CSV 的位元組與訓練 run 一致。

- [中文版](../outputs/ur-course-voice-20261220-001/UR_Fall_AE_Shoulder_5min_zh-TW.mp4) 與 [英文版](../outputs/ur-course-voice-20261220-001/UR_Fall_AE_Shoulder_5min_en.mp4) 均含畫面字幕，另附同名 SRT。播放器可關閉外掛字幕以避免疊字。
- 00:52–01:10 說明選用第 24 輪的依據。01:47–02:05 以相隔 0.2 秒的兩張畫面說明雙肩同步下降。正規化可能讓整體位移資訊變弱，仍屬假設。兩段各有中英文 18 秒試看片。
- 03:20 起保留唯一的下蹲誤報。原速播放的 `adl-14` 在取樣索引 167、168 顯示警示，後續慢動作和定格重播同一次警示。影片是既有實驗的剪輯，課堂即時展示仍從原始影片啟動。
- 配音採本機 Qwen3-TTS-12Hz-1.7B-CustomVoice 的 Serena 與 Aiden 聲線。中文採華語合成聲音和繁體字幕。未上傳影片或語音。工作目錄 `production` 內保留試音、逐段生成設定與音檔雜湊。以 `timing.*.json` 記錄的 take 為準。沒有重訓、重新推論或新增 Test 評估。

## 驗證與重畫

兩版均為 1,600 × 900、30 fps、9,000 幀，64 則字幕。逐幀比對字幕、540 幀曲線顯示和 2,790 幀案例狀態帶，並解碼比對旁白。輸入檔案雜湊及結果保留在 [驗證目錄](validation/ur-course-voice-20261220-001/)。這是影音輸出查驗，未另作模型成績驗收。

在專案根目錄使用 PowerShell。以下指令每次將圖輸出至新的目錄，兩條稽核命令只讀取既有成品。

```powershell
$folder = Join-Path 'outputs' ('wide-loss-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -B -X utf8 scripts/course_voice_20261220/loss.py --out $folder
.\.venv\Scripts\python.exe -B -X utf8 scripts/course_voice_20261220/audit.py zh
.\.venv\Scripts\python.exe -B -X utf8 scripts/course_voice_20261220/audit.py en
```

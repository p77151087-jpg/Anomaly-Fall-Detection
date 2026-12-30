# 708 維純 AE 課程繳交包

2026-12-22　｜　[單一繳交 ZIP](../outputs/ae708-submission-20261222-001/AD_project_UR_Fall_708AE.zip)　·　[五分鐘中文影片](../outputs/ae708-submission-20261222-001/Term_project/UR_Fall_Demo_zh-TW.mp4)　·　[離線報告](../outputs/ae708-submission-20261222-001/Term_project/FallScope_708AE.html)　·　[驗收紀錄](../outputs/ae708-submission-20261222-001/verified.json)

## 本版內容

依課程 AD_project_Sample.zip 的 Term_project 目錄另建一份檔案。採用 708 維平方純 AE，保留先前正式展示版及舊繳交包。沿用原提案的組員及分工規劃。本輪僅製作本機交付檔，沒有上傳 YouTube、公開、寄送或代交。教師簡報第 50 張另要求事前上傳五分鐘影片，先前不同方法的連結未沿用。

- 11 頁報告有 PDF 與單檔 HTML。第 4 頁為真實訓練曲線，第 7–8 頁為比較和漏報，第 9–10 頁為兩組各 23 支影片逐片成績。
- 05:00 中文影片為 1920 × 1080、30 fps、H.264 與 AAC。使用 Qwen3-TTS 內建 Serena 聲音合成，附 64 段繁體中文字幕與 SRT。畫面取自七支已驗收 Validation 的原始 RGB 推論履歷，在同一介面逐格回放。慢放及定格已標示。課堂現場仍使用專案根目錄的 Classroom-AE708-Alerts.cmd，從原始影格推論。
- 原始碼包附本組第 31 輪 AE 權重、Train Scaler、兩支 Validation 的衍生範例及獨立計分程式。資料包是可追溯的評估資料與截圖。完整原始影像、上游權重、第三方 checkout、完整快取與環境不隨包交付。

## 驗收

| 證據層級 | 本輪核對 |
|---|---|
| synthetic | 獨立計分程式通過四項測試，涵蓋同分與時間中斷、跨軌、無依據的紅框與 unknown 分母。 |
| real_feature_smoke | 從最終 ZIP 另解壓，以 CPU 嚴格載入本組模型。adl-16 的 124 窗均無事件，fall-19 的 23 窗於 1.633 秒首次觸發。相較原分數，最大絕對誤差分別為 5.96e-8、9.54e-7。 |
| real_end_to_end | 原始 RGB 推論證據沿用 [23 支 Validation 的實跑](ae708-visibility-20261222.md)。本輪核對原 23 支回放事件、時間及紅框，一共 17 次事件、15 支有紀錄、14 支有紅框。沒有新增原片推論或 Test 評估。 |
| 檔案與重算 | 解壓後以新核心執行 Notebook 的 7 個程式儲存格，與原內嵌輸出相符。核對來源雜湊、內外 ZIP、原交付包 13 項雜湊、9,000 格影片解碼、音軌、字幕、逐頁 PDF 與逐段影片預覽。 |

[Validation](ur-squared-descent-ae-20261222.md) 23/23，曾參與設計和校準。[原 Test 紀錄](ur-squared-descent-test-20261222.md) 22/23，Fall F1 28/29，TP 14、TN 8、FP 0、FN 1、unknown 0。純 AE 漏報 fall-20。舊雙肩規則版誤報 adl-14，兩版正確支數相同。原 Test 已在研究中使用過。本輪未訓練、未校準、未以 Test 影像或特徵重新推論。

## 專案內唯讀核對

在本專案根目錄以 PowerShell 執行。交付包獨立用法另見內附 README。

~~~powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest scripts.submission_708.test_offline
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.submission_708.check
~~~

使用 Tier 2 graph 查詢實作與呼叫方向，並核對相關路徑 coverage。輸出、研究快取、權重及部分純文字不在圖索引，改用實體檔、來源清單及 SHA-256 核對。圖索引不作為媒體或數據正確性的證明。現有彙總文件和研究成果由舊交付雜湊保護，繳交進度與驗收在此獨立保存。

繳交 ZIP 的 SHA-256 為 ea2436ee07b0cd3850bc53c769e58edc31843c3844b5d9e943c384ee4925eb8c。

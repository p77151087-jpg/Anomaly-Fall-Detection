UR-FALL 期末專案　｜　從正常活動學習跌倒偵測
2026-12-19　　wide AE ＋ 雙肩下移

請先完整解壓縮交付包。

1. 開啟 index.html。可從章節選單播放 5 分鐘有聲影片，或直接使用 MP4。
2. UR_Fall_AE_Shoulder_20261219.html 是離線成果報告，內含 23 支 Test 判定、Loss、混淆矩陣、警示與誤報分析。
3. 在 Jupyter 開啟 UR_Fall_AE_Shoulder_20261219.ipynb，選取 Python 3 核心後執行全部儲存格。保留同目錄的 UR_Fall_evidence_20261219.zip，這一層不用解壓縮。已用 Python 3.11.16、IPython 9.17.1、Matplotlib 3.11.1 驗證。執行只讀取固定證據，不需 GPU，也不執行模型。
4. 字幕已內嵌畫面，subtitles.zh-TW.srt 是額外字幕文字。旁白為 Microsoft Hanhan 台灣中文合成。narration.zh-TW.md、chapters.json 與 frame-map.csv 可查時間。
5. source/ 提供專案核心、設定、評估程式、相關測試及報表製作原始碼。src/fall_detect/detection/shoulder_demo.py 實作雙肩，training/experiment.py 實作 AE 訓練與推論。原始碼用於查閱，重建影片或重跑模型需完整本機專案、原資料、第三方依賴、權重及封存快取。此包不提供原始資料集、預訓練模型、執行環境或第三方 checkout。
6. verification/ 為影片與 Notebook 驗收資料。SHA256SUMS.txt 列出交付內容的 SHA-256。

本次展示用 UR Fall Detection Dataset，Camera 0 RGB。預訓練資源出自 GajuuzZ / Human-Falling-Detect-Tracks，版本及模型指紋見 Notebook。展示影格、字幕和紀錄限本機課堂成果查閱。未公開上傳。

原 Test 共 23 支。Accuracy 22/23，Fall F1 30/31，誤報 1，漏報 0，無法判定 0。03:20 至 04:00 完整說明 adl-14 的下蹲誤報。過去已使用此 Test，切分未保證人物獨立。時間以原影片起點為準，不等於相對人工標註的預警時間。

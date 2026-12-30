# 期末成果　從正常活動學習跌倒偵測

2026-12-19　｜　`ur-course-final-20261219-001`

[五分鐘展示頁](../outputs/ur-course-final-20261219-001/index.html) · [有聲影片](../outputs/ur-course-final-20261219-001/UR_Fall_AE_Shoulder_5min.mp4) · [離線成果報告](../notebooks/UR_Fall_AE_Shoulder_20261219.html) · [已執行 Notebook](../notebooks/UR_Fall_AE_Shoulder_20261219.ipynb) · [課堂交付包](../outputs/ur-course-final-20261219-001/UR_Fall_Final_20261219.zip)

本次依使用者要求恢復正式 Notebook 與五分鐘影片製作，採用先前已凍結的 wide AE ＋雙肩結果。舊版 Notebook、影片、原模型、原 demo 預設及所有歷史評估均保留。本次沒有重新訓練、改動參數、重新推論 Test 或上傳。

## 影片要回答的問題

正常快速下蹲也會讓雙肩下降。對照正常資料學習的原 AE 與加上雙肩的組合，判對影片由 18/23 變為 22/23。原本漏報的五支跌倒全部補回，多一次正常下蹲誤報。原 Test 曾被查看，未保證人物隔離，不作新盲測或課程成績宣稱。

| 段落 | 內容 |
|---|---|
| 00:00–01:27 | 跌倒與下蹲、先切分再取窗口、模型架構、真實 Loss、Validation 方法比較 |
| 01:27–02:23 | Validation fall-19 的原 AE 漏報與骨架錯點、雙肩規則、正常定標片 adl-35 |
| 02:23–03:20 | 固定後的 Test 混淆矩陣、fall-27 原速與慢放、fall-23、21、20、03 慢放片段 |
| **03:20–04:00** | **唯一誤報 adl-14**，原速警示位於全片約 03:26.067。接續慢放、定格、原圖與觸發過程 |
| 04:00–05:00 | 首次警示差、同片多事件、當下骨架品質、測試限制與結論 |

影像使用原片和既有關節快取，在 30 Hz 因果時間格上重播 CSV。畫面分列時間格、來源幀與來源時間。原速只說明播放速度，不代表模型每秒處理 30 幀。原速四段使用完整已存格序，另外四支為首次警示附近的慢放。重播、慢放、定格不增加事件或影片數。

**誤報照原判定保留。** adl-14 在原片 5.567 秒首次觸發，兩個警示格分別對應來源第 167、169 幀。觸發 K3 使用的三個當前來源卻是第 166、167、167 幀，這兩種計數意義不同。K3 最高 0.185647989636，僅高於 0.185645876945 門檻約 0.000002113。下一格仍有一組過線的位移，無法據此確定去重就能消除誤報。

## Notebook 與完整性

- [Notebook](../notebooks/UR_Fall_AE_Shoulder_20261219.ipynb) 與 [38 份證據的壓縮檔](../notebooks/UR_Fall_evidence_20261219.zip) 放同一目錄，執行全部儲存格即可重算。證據檔保持 ZIP 原狀，無須解開。測試使用 Python 3.11.16、IPython 9.17.1、Matplotlib 3.11.1 和 ipykernel。未安裝 Jupyter 時可直接開 HTML。
- 從已存結果重新統計 Validation、Test、分母、混淆矩陣、K3、事件、顯示時間格及合法窗口。Test 組合 Accuracy 22/23，Precision 15/16，Recall 15/15，F1 30/31，誤報 1、漏報 0、unknown 0。兩版共同檢出的 10 支影片有 9 支提早、1 支持平。事件由 11 次增至 27 次。詳細結果見[單次評估報告](ur-wide-shoulder-test-20261219.md)。
- [Notebook 驗收](validation/ur-course-final-20261219-001/notebook-verification.json)　兩個全新 .venv 核心，其中一次在僅有 Notebook 和證據 ZIP 的隔離目錄。15 個程式儲存格、31 筆輸出、7 張圖、零錯誤。首次核對遇到 stdout 分包數不同，改為依序合併相鄰同類文字流後重新執行，完整輸出雜湊一致。
- [影片驗收](validation/ur-course-final-20261219-001/film-verification.json)　H.264、1600 × 900、30 fps、9,000 幀、300 秒。中文合成語音 Microsoft Hanhan，64 句繁中字幕已燒入畫面。[另附字幕](../outputs/ur-course-final-20261219-001/subtitles.zh-TW.srt) 與[講稿](../outputs/ur-course-final-20261219-001/narration.zh-TW.md)。無聲版留在本機，影像軌雜湊和有聲版相同。兩版皆完整解碼。2,790 格案例畫面的時間、來源、K3 與顯示標記對照 CSV，另核對成片狀態色帶，並抽看各章畫面。沒有宣稱每個文字像素都經人工覆核。
- **證據層級**　既有 synthetic 及 real_feature_smoke 沿用上輪驗收。real_end_to_end 原片推論與畫面驗收來自歷史 Validation。原 Test 是已凍結特徵上的一次推論。此次工作是報表與影片重播驗收，沒有新模型成績或人工時間真值。
- 本次 graph 的 list_projects、index_status、search_graph 及 check_index_coverage 皆回傳 Transport closed。已直接查閱專案說明、必要程式、正式 CSV、來源影像與 SHA-256，未宣稱完成 graph 驗證。
- [製作前來源鎖](validation/ur-course-final-20261219-001/source-lock.json) 與[交付查驗](validation/ur-course-final-20261219-001/delivery.json)另存。前輪 SHA-256 清單含 docs/current-progress.md 和 docs/acceptance-results.md，因此本輪進度和驗收單獨記在這份文件，保留兩份舊文件的原始位元組。

## 本機開啟與只讀查驗

```powershell
Set-Location 'C:\成大專案\fall-detection-anomaly'
Invoke-Item 'outputs/ur-course-final-20261219-001/index.html'
Invoke-Item 'notebooks/UR_Fall_AE_Shoulder_20261219.html'
.\.venv\Scripts\python.exe -B -X utf8 scripts/course_final_20261219/deliver.py check
```

交付包供解壓後離線使用，含有聲影片、Notebook、HTML、證據 ZIP、講稿、字幕及實作來源。資料集、模型權重、第三方程式庫、舊成果與本機環境沒有打入交付包。部分原圖節錄與骨架已呈現在影片及 Notebook。沒有上傳、寄送或代填組員資料。

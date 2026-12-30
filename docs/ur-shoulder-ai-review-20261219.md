# 四段雙肩警示畫面覆核

2026-12-19　｜　`ur-shoulder-ai-review-20261219-001`　｜　UR-FALL Validation

[開啟本機播放器](http://127.0.0.1:8852/index.html) · [離線頁面](../outputs/ur-shoulder-ai-review-20261219-001/index.html) · [四段慢放 MP4](../outputs/ur-shoulder-ai-review-20261219-001/shoulder-review.mp4) · [四筆 AI 覆核 JSON](../outputs/ur-shoulder-ai-review-20261219-001/shoulder-four-clips-ai-review.json) · [逐幀 CSV](../outputs/ur-shoulder-ai-review-20261219-001/frame-audit.csv) · [慢放時間對照](../outputs/ur-shoulder-ai-review-20261219-001/playback-map.csv)

四段首警示都由雙肩分支觸發，第一格的當前警示都能看見。AI 抽看 72 個畫面，四段首警示均可見人物前傾下墜。原有人工參照的精度不同，無法據此主張四段都有精確落地前預警。已另存四筆 AI 觀察，無須重填表單。未代勾本人確認，未建立新人工時間真值，原人工表單、覆核檔與前次成品保留。

## 各段判讀

| 片段 | 合輯開始 | 首警示／當時來源觀測（秒） | 首次可見幀數／全片可見幀數 | 既有人工參照及 AI 觀察 |
|---|---:|---:|---:|---|
| fall-19 | 0.000 | 1.500／1.468 | 7／7 | 原第 45 幀在第 33–61 幀的轉換階段，人物向前倒，手腳連線有錯位。保留本人原標記 `wrong_or_drift`。 |
| fall-09 | 6.333 | 4.567／4.538 | 8／16 | 首警示在人工開始可能範圍 4.304–4.571 秒，已屈膝、伸手向下，軀幹大致相符。5.900 秒另有 AE 事件，人已在地面附近且出框，無從推論第二次跌倒。 |
| fall-18 | 16.133 | 1.300／1.268 | 4／4 | 從椅上前撲，髖膝與軀幹大致相符。已過最晚可能開始 1.101 秒，距最早可能落地 1.301 秒僅 1 ms，遠小於一幀。 |
| fall-30 | 23.067 | 1.567／1.534 | 4／4 | 首警示在最晚可能開始 1.534 與最早可能落地 1.635 秒間。人物離椅前傾，模糊及出框使部分關節難判。1.867 秒第二筆 AE 事件只更新歷史。 |

表中首警示取自 30 Hz 的輸出時間，來源觀測是該格採用的原始影格時間。合輯為 0.25 倍播放並插入定格，畫面上的原片時間不受慢放影響。fall-19 的人工資料為整段姿態階段，另三片是各時刻可能的最早與最晚界限。AI 意見只針對畫面，不取代整片的舊人工備註。JSON 中的 `slow_only` 表達保守的慢放建議，沒有做真人閱讀速度實驗。

## 警示顯示與事件

- 只讀 [既有四片覆核包](ur-shoulder-display-review-20261112.md) 綁定的影片、[既有雙肩 demo](ur-shoulder-demo-20261112.md) 的 CSV 與原人工參照。原模型、預設選項、品質判定與門檻不變。
- 由 304 個窗口的既有原始分數分別核算兩路連續三窗最小值，缺值中斷，嚴格大於原門檻後取聯集。共 6 筆事件，其中 5 筆在起點顯示當前警示，四片的第一次均可見。33 個達標時間格中 31 格顯示當前警示。
- fall-18 的 1.433 秒是第一筆事件的最後一個達標時間格。fall-30 的 1.867 秒是第二筆事件的唯一達標時間格。兩者均為 AE 達標、當下骨架信心不足，畫面顯示無法判定並保留事件紀錄，符合原規則。
- 左側 ACTION 為獨立分類。在四片首次警示時依序是 WALKING、WALKING、STANDING UP、STANDING UP。右側的 ALERT RECORDED 表示已有事件，Current 才是當前狀態。fall-19 與 fall-09 第一段分別僅約 233 和 267 ms，另兩片均約 133 ms，慢放便於看清兩者切換。
- 逐幀比對 420/420 格的右側當前狀態字形、歷史紅字、最近事件時間及 CSV。面板最大平均絕對誤差為 4.08171，低於原上限 8。合輯另驗 904 幀、30 fps、1280 × 720、30.133 秒、無聲。4 次首警示定格各增加 42 幀，兩次低信心定格各增加 30 幀，不能算入原片警示長度。

## 驗證範圍

原覆核包 312 份來源 SHA 核對通過，影片 SHA 及既有參照雜湊與原包相同。21 項既有 synthetic 覆核測試通過，Ruff 通過。另驗證原本人驗證器拒收 AI 格式、兩個輸出流程拒絕覆寫，五份新成品 SHA 保持不變。瀏覽器實測四片切換、首警示與狀態變化定位。HTTP Range 要求 100–199 得 206、100 bytes。

本輪只做成品覆核。未執行 real_feature_smoke 或模型 real_end_to_end，沒有訓練、重新推論、校準或 Test 存取。既有 23/23 屬先前反覆使用的 Validation，沒有新增 Accuracy 或 F1。雙肩模式 Test 仍未知。新版正式 Notebook、五分鐘影片與公開上傳繼續暫緩。

結構查核先查 Tier 2 graph 與 coverage，再直接檢查程式與原始輸出。初始 generation 為 2026-11-15T17:01:28Z。更新後 review.py 與 replay.py 已查到 metadata_match，outputs 由設計排除。最後查新增 serve.py 與文件時 MCP 連線關閉，改為直讀、執行和瀏覽器實測，未完成全範圍 graph 驗證。

## 專案根目錄命令

```powershell
# 只讀核對原檔、AI 紀錄與合輯
.\.venv\Scripts\python.exe -B -X utf8 scripts/shoulder_display_review_v2.py verify
.\.venv\Scripts\python.exe -B -X utf8 docs/validation/ur-shoulder-ai-review-20261219-001/review.py verify
.\.venv\Scripts\python.exe -B -X utf8 docs/validation/ur-shoulder-ai-review-20261219-001/replay.py verify

# 本機播放器未啟動時使用
.\.venv\Scripts\python.exe -B -X utf8 docs/validation/ur-shoulder-ai-review-20261219-001/serve.py
```

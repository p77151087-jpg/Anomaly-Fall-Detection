# 課堂 708 維純 AE 驗收紀錄

2026-12-22　｜　[歷史驗收主檔](../../acceptance-results.md)　·　[事前條件](../../classroom-squared-20261222-plan.md)　·　[報告](../../classroom-squared-20261222.md)　·　[數據](summary.json)

## synthetic

[60 項測試](risk.xml)全數通過。含權重清單異動、原切分與來源限制、低品質當下隱藏、不可轉移至旁人、窗口連續性、遮罩、事件、顯示及同名目錄拒寫。另以 Ruff 檢查與格式核對 Python、Node 檢查前端 JS 語法。非 Validation 的測試僅測拒絕請求，未解碼其影格或讀取特徵。

## real_feature_smoke

[先導紀錄](../../../outputs/classroom-squared-20261222-001/batch-01/pilot.json)使用前兩次完整端到端實跑，不重複計片數。對照封存的原片推論，fall-19 有效 23 窗、adl-35 有效 252 窗，兩片的 708 維輸入、缺值位置、分數、事件與可見軌跡一致。fall-19 在第 49–51 格可見（格點從 0 起算），adl-35 全片無事件。兩者通過才開始其餘 21 支。

## real_end_to_end

- [瀏覽器批次](../../../outputs/classroom-squared-20261222-001/batch-01/browser/menu.json)以同一頁交替中文和英文，逐一按開始辨識。每片重置追蹤、窗口、K3 與介面，重讀原 RGB 及同步檔。真實偵測器、AlphaPose 與 ST-GCN 均嚴格載入且 SHA-256 相符。708 維 AE 嚴格載入原第 31 輪，使用原 24 支 Train ADL 的 Scaler，無第二警示分支。比較檔案只用於事前完整性核對與事後比對。
- 3,377 格逐一核對畫面來源影格、原始 JPEG、時間因果性、軌道、可顯示點位與遮罩、分數、K3、關節數、FPS、警示徽章、紅框與歷史筆數。23 張實際瀏覽器回看截圖另存，抽查 fall-19、adl-35、fall-09、fall-18 與 fall-30。完成後檢查回看第一格與逐筆點選事件，未因回看新增推論。
- [唯讀驗證器](../../../scripts/squared_live/verify.py)用保存的輸入及重建向量重算 2,363 筆分數，最大絕對差 1.79 × 10⁻⁶。與封存原始 RGB 重播的分數差為 0，與校準用正式 CSV 最大差 1.91 × 10⁻⁶。原 708 維輸入與遮罩一致，超線判定差異為零。獨立重建同軌 K3、17 個事件起訖與峰值、23 個影片判定。核對 1,765 個保護檔及本輪 3,587 個批次檔案雜湊。
- TP 15、TN 8、FP 0、FN 0、unknown 0。可判定與全部 Accuracy 均 23/23，Precision 15/15、Recall 15/15、Fall F1 30/30。14/15 支跌倒與 0/8 支正常片曾有可見警示。17 次事件中 16 次在觸發格可見。fall-30 在 1.700 秒已記錄但六格均無紅框。此為既有品質門檻的顯示限制。原本正式版在同批影片為 15/15 支可見。沒有把顯示狀態重新當成分類結果。
- 資料屬於已參與校準的 Validation。無新增 Test、未量測教室投影或攝影機即時延遲。介面與事件一致性通過，無法保證每支跌倒片都有紅框或穩定達 30 FPS。未替換正式展示。

於根目錄執行 `.\.venv\Scripts\python.exe -B -X utf8 -m scripts.squared_live.verify` 可唯讀驗算。新檔清單見同目錄 `delivery.json`，包含 [批次雜湊清單](../../../outputs/classroom-squared-20261222-001/batch-01/complete.json)。

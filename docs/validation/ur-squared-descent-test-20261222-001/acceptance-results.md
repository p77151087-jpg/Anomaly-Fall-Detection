# 708 維平方版純 AE 單次 Test 驗收

2026-12-22　｜　[歷史驗收主檔](../../acceptance-results.md)　·　[事前規格](../../ur-squared-descent-test-20261222-plan.md)　·　[比較報告](../../ur-squared-descent-test-20261222.md)　·　[進度紀錄](current-progress.md)

## synthetic

[103 項測試](synthetic.xml)全部通過。範圍涵蓋原切分、凍結狀態、平方特徵及缺值、合法窗口、分數方向、連續 K3、事件、分母與重複執行保護。此處只驗證程式行為。

## real_feature_smoke

先核對已封存的 Validation 特徵、單窗分數、K3 及警示。合計 481 個排定窗口，408 個有效。adl-35 有效 252/254，無警示。fall-19 有效 23/71，首次 1.633 秒。fall-09 有效 133/156，首次 4.767 秒。均與原紀錄相符。[執行鎖內 controls](../../../outputs/ur-squared-descent-test-20261222-001/lock.json)

## 凍結模型在真實 Test 特徵上的評估

- 依[起始標記](../../../outputs/ur-squared-descent-test-20261222-001/started.json)與[完成紀錄](../../../outputs/ur-squared-descent-test-20261222-001/completed.json)，平方版完成一次原切分 23 支 Test。使用既有 Pose 與 ST-GCN 快取，衍生 708 維資料另存。未擬合、訓練、校準或更換正式版。其餘三版只使用歷史輸出。
- 2,631 個排定時間端點有 2,133 個可計分，2,083 個可計 K3。[獨立驗算](../../../outputs/ur-squared-descent-test-20261222-001/verification.json)只用存檔重建向量與輸入重算，最大分數絕對差約 1.06 × 10⁻⁶，超線判定相異 0 筆。重新核對四版事件、可見性、逐片判定、混淆矩陣及分母。
- 平方版 TP 14、TN 8、FP 0、FN 1、unknown 0。可判定與整體 Accuracy 均為 22/23，Precision 14/14、Recall 14/15、Fall F1 28/29。15 次事件分布於 14 支跌倒片，fall-03 觸發兩次。符合顯示條件的跌倒片為 13/15。詳見[逐片 CSV](../../../outputs/ur-squared-descent-test-20261222-001/comparison.csv)。
- [執行鎖](../../../outputs/ur-squared-descent-test-20261222-001/lock.json) SHA-256 為 `baff744c8389bc809dcf0540d3e42d2ff82a10b634618f210cb2103e96272cc0`。[封存紀錄](seal.json)與 2,096 個受保護來源及歷史檔案均已核對。本輪程式、報告、資料與結果另列於同目錄的 `delivery.json`。在專案根目錄執行 `.\.venv\Scripts\python.exe -B -X utf8 -m scripts.verify_frozen_squared` 可唯讀複核。

## real_end_to_end

本輪未從原始 RGB 重跑偵測、追蹤與特徵提取，也未實測播放器。可見警示依骨架品質及同軌事件回放計算。既有 Test 已由其他模型查看，沒有新增盲測或人工時間真值。

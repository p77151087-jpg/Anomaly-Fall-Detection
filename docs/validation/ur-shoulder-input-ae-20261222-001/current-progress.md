# 2026-12-22｜雙肩特徵純 AE 進度增補

[實驗報告](../../ur-shoulder-input-ae-20261222.md)　·　[原規格](../../ur-shoulder-input-ae-20261222-plan.md)　·　[驗收](acceptance-results.md)

`ur-shoulder-input-ae-20261222-001` 已結案。708 維單一 AE 只使用正常 Train ADL 更新參數，加入雙肩連續特徵，無獨立肩部警示或門檻。實際 33 輪，選第 23 輪。23 支 Validation 原始 RGB 均已重播驗證。正式 Wide AE＋雙肩、Notebook 與成品不變。

判對 22/23，Fall F1 0.9677，Recall 15/15，Precision 15/16。原漏報 fall-19 於 1.733 秒確認，但顯示受當前品質限制。新增 adl-16 起身誤報。準確率與 Wide、612 維均持平，未通過誤報條件。未改選或調參，不部署。未跑 Test，本版 Test 未知。

可能的下一步為檢查正常快速起身與下降的方向表示，另建事前規格，不能拿 adl-16 當作 Train。已有證據顯示本輪雙肩有號輸入的向上觀測對該片峰值三窗總殘差貢獻 56.74%。本次沒有增加其他候選。

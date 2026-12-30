# 自適應追蹤框裁切驗收

2026-12-22　·　[實驗報告](../../ur-adaptive-crop-20261222.md)　·　[事前設計](../../ur-adaptive-crop-20261222-plan.md)　·　[進度](current-progress.md)

## 條件判定

`local_readout`、`parallel_readout`、`local_feedback` 三組通過六片檢查。依合法端點、合法當下良好、既有輸入保持相同數及事前順序，首選 `local_readout`。四組皆恢復第 150 幀及 21 個窗口。平行原框回饋組在 152 失去原當下良好，另在 167 多一幀暫定雙更新，未通過。詳見[四組逐項判定](../../../outputs/ur-adaptive-crop-20261222-001/measure.json)。

### synthetic

[初次測試](risk.xml) 154 項通過。[修正後測試](risk-final.xml) 155 項通過，零失敗及錯誤，其中新增 32 項涵蓋選擇、遮擋、非同人、低信心、畫外、重合、雙軌模糊、拒絕跨軌、回饋隔離與保護寫入。含既有追蹤、品質、時序及展示測試。未選取 1 項不相關的 ST-GCN 真實特徵測試。上游 SciPy 與 NumPy 棄用警告 22 筆。新程式與測試通過 Ruff。

### real_feature_smoke

此層驗證到真實骨架及正規化輸入，沒有執行 ST-GCN 特徵推論。

- 初次試跑在接受重裁切的次幀沿用臨時裁切器，觸發 `Retry must be track only`，未提交任何影片結果。保留[初次鎖定檔](../../../runs/ur-adaptive-crop-20261222-001/lock.json)及[失敗試跑權重紀錄](../../../runs/ur-adaptive-crop-20261222-001/pilot/weights.json)。[修正入口](../../../scripts/adaptive_crop/execute.py)只延續接受的追蹤狀態與參考尺度，次幀回到普通尺度保護，新增跨幀測試。[技術修正鎖定檔](../../../runs/ur-adaptive-crop-20261222-001/repair-lock.json)保留相同來源、候選、規則、分割、試跑及驗收，雜湊為 `1225baaded86f42cc1fe56e52f18ff69b7624dd2e41cb2318527f3a9fc247417`。原鎖定檔 SHA-256 為 `134e2bd137fc56ad5e2d3c50610d8f9755677258c05526f617d5f99650b142e4`。
- NVIDIA GeForce RTX 5060 Laptop GPU 嚴格載入 [TinyYOLO 和 AlphaPose](../../../runs/ur-adaptive-crop-20261222-001/capture/weights.json)。[349 幀試跑](../../../runs/ur-adaptive-crop-20261222-001/pilot_v2/verified.json)五片前綴與[完整執行](../../../runs/ur-adaptive-crop-20261222-001/capture/verified.json)相同。六片 791 原幀按來源、時間及位元組檢查。原框與前輪關聯兩條控制完整重現。
- [獨立核對](audit.json)依原圖重建 53 筆有擴張的共用或已分流主狀態與 112 筆候選重裁切決策的像素、解碼座標。前輪與四組合計重播 3,955 次追蹤主更新和 112 筆替代更新，獨立比較同軌、姿態與回饋的選擇。5 筆接受均位於 fall-09 的 149 或 150，包含候選間重複。重算六流程 4,746 筆原幀狀態、3,720 個唯一流程端點、3,224 個合法窗口的原始與正規化輸入雜湊。核對時舊控制配方從初始鎖定檔讀取，技術修正鎖定檔只保存新配方。
- [逐關節清單](../../../outputs/ur-adaptive-crop-20261222-001/joints.csv)有 156 筆，涵蓋兩幀、六個流程與 13 個關節。重合關節對數和出現重合的良好幀數[分開記錄](../../../outputs/ur-adaptive-crop-20261222-001/overlap.json)。首選良好幀中雙達標點重合仍為 5 幀，含低信心點計算則全片多 1 對。首選兩幀均有 9 個畫內達標點，骨架解剖位置缺少額外人工真值。
- [本機三欄頁面](../../../outputs/ur-adaptive-crop-20261222-001/review/index.html)及 [15 fps 慢放](../../../outputs/ur-adaptive-crop-20261222-001/review/adaptive.mp4)呈現前輪與兩個只換姿態的候選，四組結果均見 CSV。逐欄核對影片全部 791 幀，單欄平均像素絕對誤差最大 3.2594 / 255。Chrome 離線測試六片 36 個跳點、鍵盤、播放與逐幀，見[紀錄](ui-check.json)、[桌面](ui-1440.png)、[手機寬度](ui-390.png)。圖解使用 [focus.png](../../../outputs/ur-adaptive-crop-20261222-001/review/focus.png) 避免初版數學符號字型缺字。
- 程式探索先走 Tier 2 圖查詢、呼叫追蹤、片段與覆蓋檢查。上游 checkout、原始資料與輸出等有排除，新檔有索引延遲，另查實際程式、資料、雜湊及重播。圖驗證限已索引範圍。舊成果保護鏈 2,856 筆參照。[新檔案清單](delivery.json)獨立封存。

### real_end_to_end

本輪未執行 AE、雙肩分數、影片級判定或警示時間評估。只有一支正常片，且已知目標來自 Validation。未讀取 Test 影像或輸入作推論，未使用 Test 調參，新方法 Test 成績未知。沒有外部資料、再訓練、校準或部署。舊資料和程式不覆寫。

## 唯讀重查

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.adaptive_crop.audit
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.adaptive_crop.joints
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_adaptive_crop.py tests/test_adaptive_feedback.py tests/test_track_association.py tests/test_track_scale.py tests/test_track_scale_metrics.py tests/test_track_boundary.py tests/test_boundary_metrics.py tests/test_sample_pose_comparison.py tests/test_sample_pose_metrics.py tests/test_skeleton_timing.py tests/test_sample_human.py tests/test_dense_schedule.py tests/test_classroom_live.py -k "not real_sample_weights_extract_preclassifier_features"
```

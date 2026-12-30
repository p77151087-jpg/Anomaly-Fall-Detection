# 追蹤抑制與關聯驗收

2026-12-22　·　`ur-track-association-20261222-001`　·　[結果與判定](../../ur-track-association-20261222.md)　·　[進度](current-progress.md)

## 實驗判定

| 事前檢查 | 只抑制 | 抑制＋重新關聯 |
|---|---|---|
| 同時確認更新清零、fall-09 主軌連續 | 通過 | 通過 |
| fall-09 原 12 窗、133 合法與 127 當下良好 | 8 窗、129、123，未通過 | 12 窗、133、127，通過 |
| 所有原合法端點完整保留 | 少 152、153、175、176 | 通過 |
| 所有原合法且當下良好端點完整保留 | 少 150、151、152、175、176 | 少 150 |
| fall-18、fall-30 的增益及另三片不退步 | 通過 | 通過 |
| 既有 fall-19 人工點距離 | 不變 | 不變 |
| 是否建議擴大或部署 | 否 | 否 |

[鎖定規則](../../ur-track-association-20261222-plan.md)與[判定檔](../../../outputs/ur-track-association-20261222-001/measure.json)一致。即使兩組在 tick 146 均新增當下良好，也不能抵銷失去的端點。所有行為固定在本次實驗腳本，不修改正式 demo。

## 證據分級

### synthetic

- [風險測試](risk.xml) 123 項通過，0 失敗，0 錯誤。新 23 項涵蓋另一名人物、模糊配對、低信心、畫外、缺少軀幹、競爭、平手、保留不相干軌跡、回退、範圍與防覆蓋。另含既有裁切、追蹤、時序、窗口和展示回歸。使用合成座標與真實追蹤器的測試仍屬合成證據。未選入 1 項無關的 ST-GCN 真實權重特徵測試。上游 SciPy、NumPy 相容性警告共 22 筆。
- 新增 Python 檔與測試通過 Ruff check 及 format --check。未修改上游或環境。

### real_feature_smoke

- 實際驗證至骨架前處理層。[觀察紀錄](../../../runs/ur-track-association-20261222-001/observation/verified.json) 先重現前輪的連續尺度保護。兩組候選均以 NVIDIA GeForce RTX 5060 Laptop GPU 實跑，嚴格載入真實 [TinyYOLO／AlphaPose 權重](../../../runs/ur-track-association-20261222-001/capture/weights.json)，凍結推論。完整執行前，[343 幀試跑](../../../runs/ur-track-association-20261222-001/pilot/verified.json)檢查五片前綴，均與完整實跑相同。
- [六片執行紀錄](../../../runs/ur-track-association-20261222-001/capture/verified.json)涵蓋 791 原幀，每版 794 個因果取樣。以既有兩組對照和兩組候選共核對 3,164 筆原幀狀態、3,167 筆追蹤框、2,480 個端點、2,512 筆逐軌窗口歷史以及 2,072 筆合法窗的關節、位置與動作輸入雜湊。只重新計算骨架前處理，未產生新 ST-GCN 特徵。
- 從姿態 NMS 後候選獨立重算衝突條件、排序，透過原 Kalman 追蹤器重播 2,373 次更新，核對原配對、新配對、建軌、確認、ID、框與關節。共 13 次介入，0 次回退。重算每組時序、同軌狀態、時段分母、逐窗增減與人工點，見[唯讀稽核結果](audit.json)和[輸入清單](../../../outputs/ur-track-association-20261222-001/window-inputs.csv)。
- 查核一開始假設浮點搜尋框改變必伴隨像素改變，重播發現第 153 幀為例外。改為對 160 筆有搜尋框變動的幀次從原圖各自重做前後裁切，核對兩組輸入雜湊與解碼座標。僅 fall-09 的重新關聯第 153 幀前後像素相同，解碼框上緣 313.707 → 313.034，整數取樣相同。此修正僅涉及核對程式，原實跑、候選、窗口品質和驗收條件未變。
- [離線頁面](../../../outputs/ur-track-association-20261222-001/review/index.html)由同一原始影格與凍結觀測產生。解碼 791 幀並逐欄比對，最大單欄平均絕對像素誤差 3.2617 / 255，低於 8。Chrome 離線測試通過六片 34 個跳點、播放、鍵盤及單步，見[紀錄](ui-check.json)、[桌面](ui-1440.png)、[窄螢幕](ui-390.png)。畫面中畫內達標點與整幀品質分開呈現。

### real_end_to_end

本輪未進行從影片到警示的辨識評估。新方法的 Accuracy、F1、誤報、漏報、警示時間和 Test 表現均未知。只驗證已知六片，無法推論其餘影片、多人安全或解剖位置準確性。無訓練、調參、重新切分或外部資料。

## 來源與保存

- [鎖定檔](../../../runs/ur-track-association-20261222-001/lock.json) SHA-256 為 `86066557dd36b4432be51f00a13d4101fbabd22e91e0e8355175ee74c098abab`。含原切分及影片來源、兩個對照與兩個獨立配方、保護清單鏈結。只在此 run、輸出及驗收子目錄新增成果。前輪及更早成果共 2,760 筆受保護參照，包含展示、模型與文件。[新成果清單](delivery.json)另存。保留根層歷史進度與驗收文件原雜湊。
- 依 Tier 2 查圖、呼叫關係、片段與 coverage。第三方追蹤與裁切、未索引的輸出、素材及部分新檔有排除或索引延遲，另查實際原碼、資料、雜湊、畫面與重播。圖索引不涵蓋所有證據。
- 在專案目錄可直接執行下列唯讀查核。稽核重放追蹤與裁切，無網路模型前向，不產生第二份實驗。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m scripts.track_association.audit
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_track_association.py tests/test_track_scale.py tests/test_track_scale_metrics.py tests/test_track_boundary.py tests/test_boundary_metrics.py tests/test_sample_pose_comparison.py tests/test_sample_pose_metrics.py tests/test_skeleton_timing.py tests/test_sample_human.py tests/test_dense_schedule.py tests/test_classroom_live.py -k "not real_sample_weights_extract_preclassifier_features"
```

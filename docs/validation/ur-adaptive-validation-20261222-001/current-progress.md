# 專案進度增補｜2026-12-22

[完整實驗報告](../../ur-adaptive-validation-20261222.md)　·　[驗收](acceptance-results.md)　·　[逐片回放](../../../outputs/ur-adaptive-validation-20261222-001/index.html)

本次 `ur-adaptive-validation-20261222-001` 已完成，原始 23 支 UR Validation 在原流程與凍結 local_readout 下各自接回 Wide AE 與 AE＋雙肩，共 92 次完整推論。未動正式展示。根層的 current-progress.md 與 acceptance-results.md 已受歷史 lock 保護，此處依同日實驗做法另存具名增補。

- 良好原幀 2,948 → 2,994 / 3,373，合法端點 2,287 → 2,327 / 2,710。Wide 仍 22/23，唯一漏報 fall-19，合併仍 23/23。四組皆零誤報、零 unknown。
- Wide 的 fall-09 首次事件提前 800 ms，fall-18 和 fall-30 新增可見警示。合併的首次事件與首次可見時刻全部持平。兩模型可見格各增加 42。fall-22 事件分段，adl-23 損失 9 個端點，Wide 在 fall-30 的新增可見格在人工區間後。
- 全部 FPS 以原始解碼幀數除總秒數。Wide 23.38 → 22.42，合併 23.02 → 22.36。新方案保留為研究對照。若日後研究，先檢查 adl-23 第 194 幀配對中斷及 fall-22 短暫低分，保留原規則和展示。
- 本輪沒有重訓、校準、Test 推論、變更交付版本或上傳。新方案的 Test 泛化未知。

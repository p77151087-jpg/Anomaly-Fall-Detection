"""Package a self-contained local comparison with no external requests."""

import json

from scripts.predictive_ae.protocol import check, read, table, verify_files

from .gallery import MARKS, ORDER, VIEW
from .observe import IDS, OUT, SRC

INFO = {
    "fall-09": "原流程 133 個合法窗。只抑制救回 8 個，重新關聯救回全部 12 個。第 150 幀的當幀品質退步仍未解決。",
    "fall-18": "原流程 16 個合法窗。尺度保護新增第 47–49 個 tick，兩組都保留。這三個端點當下信心仍不足。",
    "fall-30": "原流程 26 個合法窗。兩組都保留尺度保護新增的 13 個端點，均在人工落地可能範圍之後。",
    "fall-19": "全片沒有觸發衝突處理。合法窗仍為 23 / 71，第 62 幀起沒有合法窗。",
    "fall-08": "未觸發衝突處理。三組追蹤和合法端點相同。",
    "adl-35": "唯一正常活動對照，未觸發衝突處理。未計算 AE 或雙肩分數，無法評估誤報。",
}
NOTES = {
    146: "原流程 8 點，三欄皆為 9 點。這個端點多了當幀良好，無法抵消第 150 幀的退步。",
    150: "原流程達標 10 點，三欄都只有 8 點。此時只有一筆姿態，關聯尚未介入。窗口仍合法。",
    151: "兩筆姿態框 IoU 0.737。左欄替 13 點的姿態建軌，中欄捨棄它，右欄將它配回主軌。",
    152: "右欄回到 25 / 30 良好樣本，其中當幀有 9 個信心達標點，只有 8 點在畫內。",
    153: "左欄第二軌首次確認。右欄單軌有 24 / 30 良好樣本，窗口恢復，當幀只有 8 點達標。",
    154: "左欄主軌未更新，只有第二軌。中欄與右欄主軌都未中斷。",
    158: "左欄主軌再次未更新，影響後續 30 樣本窗口。",
    166: "右欄姿態框 IoU 0.464，低於 0.5。新暫定軌下一幀消失，未輸出第二副確認骨架。",
    175: "左欄主軌缺 4 個樣本。中欄樣本齊全但僅 23 個良好，右欄以 24 個通過。",
    176: "只抑制仍只有 23 個良好樣本。右欄有 24 個，合法且當幀良好。",
    177: "只抑制從這個端點起連續救回最後 8 窗。",
    184: "最後一個端點。左欄仍缺 3 個主軌樣本，另兩欄皆合法且當幀良好。",
}


def content():
    offsets = read(OUT / "gallery.json")["offsets"]
    clips = table(OUT / "clips.csv")
    raw = table(OUT / "frames.csv")
    result = {}
    for sid in IDS:
        stats = {x["arm"]: x for x in clips if x["sid"] == sid}
        n = int(stats["scale"]["rgb"])
        marks = {}
        for j in MARKS[sid]:
            rr = next(
                x for x in raw if x["sid"] == sid and x["arm"] == "associate" and int(x["fid"]) == j
            )
            msg = f"右欄本幀有 {rr['visible_best']} 個畫內達標點。"
            if int(rr["swaps"]):
                msg = "右欄改用另一筆完整姿態配回主軌。" + msg
            if int(rr["collisions"]):
                msg += "有關節位置重合，需留意遮擋與定位誤差。"
            if sid == "fall-09":
                msg = NOTES.get(j, msg)
            marks[j] = msg
        result[sid] = {
            "sid": sid,
            "n": n,
            "offset": offsets[sid],
            "first": 153 if sid == "fall-09" else MARKS[sid][0],
            "summary": INFO[sid],
            "marks": marks,
            "stats": [
                [label, " · ".join(stats[k][col] for k in ORDER)]
                for label, col in (
                    ("合法窗 / " + stats["scale"]["scheduled"], "valid"),
                    ("當幀良好", "valid_with_good_now"),
                    ("雙軌確認幀", "multi"),
                    ("良好原幀 / " + str(n), "good"),
                )
            ],
        }
    src = (SRC / "viewer.html").read_text(encoding="utf8")
    check(src.count("__DATA__") == 1, "Template")
    return src.replace("__DATA__", json.dumps(result, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    verify_files(read(OUT / "gallery.json")["files"])
    with (VIEW / "index.html").open("x", encoding="utf8", newline="") as fp:
        fp.write(content())

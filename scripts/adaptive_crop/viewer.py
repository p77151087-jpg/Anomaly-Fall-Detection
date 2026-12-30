"""Package a self-contained local comparison with no external requests."""

import json

from scripts.predictive_ae.protocol import check, read, table, verify_files

from .capture import IDS, OUT, SRC, paired
from .execute import locked
from .gallery import MARKS, ORDER, VIEW, summary
from .measure import data

INFO = {
    "fall-09": "中、右兩欄都恢復端點 154–174 的 21 窗。前輪與兩個候選皆無雙軌確認。建議先看 149、150、154。",
    "fall-18": "保留前輪新增的 3 窗。第 47–49 個端點當下仍低信心。",
    "fall-30": "保留前輪新增的 13 窗。均晚於人工落地可能範圍。",
    "fall-19": "新裁切沒有通過替換條件，合法窗仍為 23 / 71。",
    "fall-08": "未觸發重裁切，仍為 60 / 62 個合法窗。",
    "adl-35": "唯一正常片，未觸發重裁切。本輪不計警示或誤報。",
}
NOTES = {
    145: "三組當幀都未達標。第 145 幀仍影響直到窗口 174。",
    146: "三欄都保留前一輪的品質增益。此幀有 9 點達標。",
    149: "同軌原框由 7 點增至 9 點。交並比 0.969，7 個共同達標點都相近。平行原框未達門檻。",
    150: "前輪有 8 點。同軌原框有 9 點，左腕恢復，左踝仍低於 0.2。平行原框有 10 點。兩者都達標。",
    151: "三欄皆保留原有的抑制與重新關聯，主軌採用 13 點姿態。",
    152: "三欄皆有 9 個信心達標點，8 點在畫內。沿用原有品質規則。",
    153: "前輪已消除的雙軌確認未再出現。當幀仍未達標。",
    154: "第一個恢復的窗口。同軌原框有 25 / 30 良好樣本，平行原框有 24 / 30。當幀仍只有 7 點在畫內達標。",
    155: "從窗口 155 起到 174，兩種原框的合法窗都同時符合當下良好。",
    166: "三欄均有一條暫定軌，未確認。只輸出一副骨架。",
    167: "暫定軌已消失。三欄的主軌均未中斷。",
    174: "最後一個恢復的端點。這 21 個重疊窗都包含第 149、150 幀。",
    175: "原本就合法的窗口，這次也完整保留。",
    184: "最後一個端點。中、右兩欄各有 154 個合法窗，僅暖機的兩個端點無效。",
}


def content():
    offsets = read(OUT / "gallery.json")["offsets"]
    clips = table(OUT / "clips.csv")
    raw = table(OUT / "frames.csv")
    result = {}
    for sid in IDS:
        stats = {x["arm"]: x for x in clips if x["sid"] == sid}
        n = int(stats["associate"]["rgb"])
        marks = {}
        for j in MARKS[sid]:
            rr = next(
                x
                for x in raw
                if x["sid"] == sid and x["arm"] == "parallel_readout" and int(x["fid"]) == j
            )
            msg = f"右欄本幀有 {rr['visible_best']} 個畫內達標點。"
            if int(rr["swaps"]):
                msg = "三欄沿用原本的重新關聯。" + msg
            if int(rr["collisions"]):
                msg += "有關節位置重合，需留意遮擋與定位誤差。"
            if sid == "fall-09":
                msg = NOTES.get(j, msg)
            marks[j] = msg
        result[sid] = {
            "sid": sid,
            "n": n,
            "offset": offsets[sid],
            "first": 150 if sid == "fall-09" else MARKS[sid][0],
            "summary": INFO[sid],
            "marks": marks,
            "stats": [
                [label, " · ".join(stats[k][col] for k in ORDER)]
                for label, col in (
                    ("合法窗 / " + stats["associate"]["scheduled"], "valid"),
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
    # Use the portable legend for Windows fonts without the mathematical comparison glyph.
    idx = locked()
    items = data("fall-09")
    focus = [
        (items[x.source_frame_id - 1], x.image_bgr.copy())
        for x, _ in paired(idx, "fall-09", 150)
        if x.source_frame_id in (149, 150)
    ]
    with (VIEW / "focus.png").open("xb") as fp:
        summary(focus, portable=True).save(fp, format="PNG")
    with (VIEW / "index.html").open("x", encoding="utf8", newline="") as fp:
        fp.write(content())

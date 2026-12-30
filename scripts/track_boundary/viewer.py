"""Standalone, offline review of the three recorded paths."""

import json

from scripts.predictive_ae.protocol import check, read, table, verify_files

from .capture import OUT, SRC, prev
from .gallery import KEYS, VIEW

NOTES = {
    "fall-19": (
        "第 47–61 幀兩版各有 5 幀在畫內達標。落地後新增的良好幀沒有接成合法窗口。",
        {
            47: "左側偵測框落在背包附近。人物的追蹤框還沒越界，三欄結果相同。",
            49: "達標點從 9 增至 12，但左肩離人工標記從 9.14 增至 10.79 像素。",
            53: "左欄只有 4 點達標，歷史窗口仍合法。兩種補邊都沒有收到本幀的確認骨架。",
            62: "連續補邊恢復 9 個達標點，先前的追蹤中斷使窗口仍不合法。",
        },
    ),
    "fall-18": (
        "第 46–52 幀三欄都沒有畫內達標的骨架。原流程的追蹤提案在裁切前就持續縮小。",
        {
            44: "原流程有 7 個達標點。只補這一幀有 10 個，逐幀連續補邊只剩 3 個。",
            46: "左欄與中欄仍有低信心骨架。右欄已缺少確認更新，比左欄早一幀中斷。",
            51: "看左欄畫面下方的小藍框。預測高度只剩 11.6 像素，整個框都在畫內，補邊不會觸發。",
        },
    ),
    "fall-30": (
        "原流程有 26 個合法窗口，連續補邊只有 24 個。",
        {
            55: "單幀補邊讓 6 個達標點增為 9 個。連續補邊卻沒有保留骨架，連帶失去第 55、56 個取樣時點的窗口。"
        },
    ),
    "fall-09": (
        "連續補邊有 16 幀同時出現兩條確認軌跡。同一窗口不能混合不同軌跡。",
        {
            152: "主軌跡過去 30 個樣本中，良好樣本從 25 個降到 23 個，少於規定的 24 個。",
            153: "右欄同一人附近出現兩條軌跡。新軌跡雖有 11 點達標，仍缺少連續 30 個樣本的歷史。",
            164: "兩條軌跡同時通過單幀品質檢查，仍無合法窗口。多出一條骨架可能是重複追蹤。",
            175: "主軌跡當幀有 12 個畫內達標點，但最近 30 個樣本中只剩 21 個達標。",
        },
    ),
    "fall-08": (
        "兩版都有 60 / 62 個合法窗口。",
        {75: "這一幀無須補邊。三欄都有 13 個畫內達標點。"},
    ),
    "adl-35": (
        "正常活動對照。兩版都有 252 / 254 個合法窗口。",
        {141: "連續補邊多了 1 個畫內達標點，兩版的窗口都合法。"},
    ),
}


def content():
    clips = table(OUT / "clips.csv")
    gallery = read(OUT / "gallery.json")
    payload = {}
    for sid in prev.IDS:
        a, b = [v for v in clips if v["sid"] == sid]

        def pair(x, base=a, arm=b):
            return base[x] + " → " + arm[x]

        summary, marks = NOTES[sid]
        check(tuple(marks) == KEYS[sid], "Missing caption")
        stats = [
            ("良好原幀 / " + a["rgb"], pair("good")),
            ("合法窗口 / " + a["scheduled"], pair("valid")),
            ("合法且同軌當下良好", pair("valid_with_good_now")),
            ("多軌原幀", pair("multi")),
        ]
        payload[sid] = {
            "sid": sid,
            "n": int(a["rgb"]),
            "first": {"fall-19": 53, "fall-18": 51, "fall-09": 153}.get(sid, next(iter(marks))),
            "offset": gallery["offsets"][sid],
            "summary": summary,
            "marks": marks,
            "stats": stats,
        }
    return (
        (SRC / "viewer.html")
        .read_text(encoding="utf-8")
        .replace("__DATA__", json.dumps(payload, ensure_ascii=False))
    )


if __name__ == "__main__":
    for name in ("measure", "gallery"):
        verify_files(read(OUT / (name + ".json"))["files"])
    with (VIEW / "index.html").open("x", encoding="utf-8") as fp:
        fp.write(content())

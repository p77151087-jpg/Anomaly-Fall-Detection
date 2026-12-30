"""Create the offline review and diagnostic-only tables without altering measurements."""

import json
from itertools import combinations

from fall_detect.skeleton.preprocessing import HUMAN13_NAMES
from scripts.predictive_ae.protocol import check, csv_new, read, table, verify_files

from .capture import OUT, SRC, prev
from .gallery import DUP, MARKS, VIEW
from .measure import CONT, data

NOTES = {
    "fall-18": (
        "第 46–52 幀的確認更新由 1 增至 7 幀。新增的 3 個合法窗口均在人工落地時間上限後。",
        {
            44: "前一幀品質不足，右欄開始參照第 42 幀可靠框。此時畫內仍只有 7 點達標。",
            46: "原流程只有 1 點。單幀保護回到 8 點，連續保護達到 9 點。此時兩版都有合法窗口。",
            47: "連續版保有主軌更新，最近 30 個樣本有 26 個良好。當幀只有 3 點達標。",
            49: "右欄有 24/30 個良好樣本，剛好形成最後一個合法窗口。原流程已連續 3 幀沒有更新。",
            51: "主軌搜尋框從約 16 × 12 變為 150 × 74。右欄這一幀沒有再擴框，差異來自先前的連續更新。",
            52: "右欄有 10 點信心達標，但左右肩的預測座標相同。只靠信心不能確認定位正確。歷史僅 22/30 個良好樣本。",
            58: "右欄 9 點信心達標，其中 1 點在畫外。左右腕座標相同，畫內達標點數不等於相異位置數。",
        },
    ),
    "fall-19": (
        "第 47–61 幀兩版各有 5 幀畫內良好，合法窗口各 7 個。倒地期皆無合法窗口。",
        {
            53: "兩版仍有合法窗口，但當下只有 4 點達標。這是兩版最後一個合法端點。",
            54: "第一次實際保護。畫內搜尋高度約 101 → 103 px。偵測框在左側背包，右欄沒有得到確認更新。",
            55: "沒有偵測框。三欄都有追蹤提案，姿態 NMS 後均無更新。",
            59: "右欄恢復主軌，畫內 4 點達標，未達 9 點。窗口仍有第 54、55 幀缺口。",
            68: "連續版多了一次缺更新。第 62–100 幀兩版均沒有良好原幀。",
        },
    ),
    "fall-30": (
        "連續版新增 13 個合法端點，都在人工落地上限之後。",
        {
            55: "連續保護讓當下骨架也達標，兩版都有合法窗口。",
            58: "原流程缺少追蹤更新，連續版有確認更新且當幀達標。",
        },
    ),
    "fall-09": (
        "七幀同時有兩條更新軌跡。第 154–156、158 幀只剩第二軌更新，窗口不能跨軌拼接。",
        {
            151: "右欄建立待確認的第二軌，此時仍只輸出一副骨架。主軌未達單幀門檻。",
            152: "右欄的主軌只有 23/30 個良好樣本，尚缺 1 個。第二軌仍待確認。",
            153: "第二軌首次確認。兩副骨架落在同一人身上，主軌良好樣本不足，第二軌歷史不完整。",
            154: "只有軌跡 2 更新。此幀品質已達標，主軌連續性卻中斷。",
            **{
                i: "原圖只見一位藍衣人物，兩條已確認軌跡同時更新。窗口不能利用第二軌補第一軌的缺口。"
                for i in DUP
                if i != 153
            },
            175: "兩版當下都有良好骨架。連續版窗口仍包含主軌第 154–156、158 幀缺口。",
        },
    ),
    "fall-08": ("此片未觸發保護。兩版逐幀一致。", {75: "原流程與保護版各有 60/62 個合法端點。"}),
    "adl-35": (
        "正常活動對照，未觸發保護。",
        {141: "此片沒有直接檢驗擴框後的誤報風險。原流程與保護版各有 252/254 個合法端點。"},
    ),
}


def content():
    clips = table(OUT / "clips.csv")
    index = read(OUT / "gallery.json")
    payload = {}
    for sid in prev.IDS:
        a, b = [x for x in clips if x["sid"] == sid]
        summary, marks = NOTES[sid]
        check(sorted(marks) == MARKS[sid], "Missing review point")
        stats = [
            [title, a[field] + " → " + b[field]]
            for field, title in [
                ("good", "良好幀 / " + a["rgb"]),
                ("valid", "合法窗 / " + a["scheduled"]),
                ("valid_with_good_now", "合法且當下良好"),
                ("multi", "多軌更新幀"),
            ]
        ]
        payload[sid] = {
            "sid": sid,
            "first": {"fall-18": 46, "fall-19": 54, "fall-09": 153}.get(sid, min(marks)),
            "offset": index["offsets"][sid],
            "n": int(a["rgb"]),
            "summary": summary,
            "marks": marks,
            "stats": stats,
        }
    return (
        (SRC / "viewer.html")
        .read_text(encoding="utf-8")
        .replace("__DATA__", json.dumps(payload, ensure_ascii=False))
    )


def diagnostic():
    samples = table(OUT / "samples.csv")
    count = []
    collisions = []
    for sid in prev.IDS:
        frames = data(sid)
        for k in CONT:
            for row in frames:
                for p in row["arms"][k]["poses"]:
                    if p["quality"] != "valid":
                        continue
                    pts = p["points"]
                    pairs = [
                        f"{HUMAN13_NAMES[i]}+{HUMAN13_NAMES[j]}"
                        for i, j in combinations(range(13), 2)
                        if min(pts[i][2], pts[j][2]) >= 0.2 and pts[i][:2] == pts[j][:2]
                    ]
                    if pairs:
                        collisions.append(
                            {
                                "sid": sid,
                                "arm": k,
                                "fid": row["fid"],
                                "track": p["id"],
                                "pairs": "|".join(pairs),
                            }
                        )
            ticks = [int(x["source"]) for x in samples if x["sid"] == sid and x["arm"] == k]
            for i in range(29, len(ticks)):
                seq = ticks[i - 29 : i + 1]
                obs = [
                    {p["id"]: p["quality"] == "valid" for p in frames[f - 1]["arms"][k]["poses"]}
                    for f in seq
                ]
                for tid in sorted(set().union(*obs)):
                    missing = [j for j, x in zip(seq, obs, strict=True) if tid not in x]
                    good = sum(bool(x.get(tid)) for x in obs)
                    count.append(
                        {
                            "sid": sid,
                            "arm": k,
                            "tick": i,
                            "source": seq[-1],
                            "track": tid,
                            "seen": 30 - len(missing),
                            "good": good,
                            "missing_sources": "|".join(map(str, missing)),
                            "valid": int(not missing and good >= 24),
                        }
                    )
    return count, collisions


def main():
    for name in ("measure", "gallery"):
        verify_files(read(OUT / (name + ".json"))["files"])
    changes = [
        p for p in table(OUT / "comparison.csv") if int(p["delta_valid"]) or int(p["delta_now"])
    ]
    count, collisions = diagnostic()
    markup = content()
    files = [OUT / (k + ".csv") for k in ("changes", "history", "coincident_points")]
    check(not any(x.exists() for x in files + [VIEW / "index.html"]), "Review exists")
    for path, rows in zip(files, (changes, count, collisions), strict=True):
        csv_new(path, rows)
    with (VIEW / "index.html").open("x", encoding="utf8") as fp:
        fp.write(markup)
    print("Review", len(changes), len(count), len(collisions))


if __name__ == "__main__":
    main()

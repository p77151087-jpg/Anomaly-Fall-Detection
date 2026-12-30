"""Read-only joint-level cross-check of fall-09. No pose annotations inferred."""

import sys
from itertools import combinations
from math import dist

from fall_detect.skeleton.preprocessing import HUMAN13_NAMES
from scripts.predictive_ae.protocol import check, csv_new, read, save, table

from .capture import OUT
from .measure import ALL, data


def inspect():
    rows = data("fall-09")
    detail = []
    stats = {}
    for k in ALL:
        pairs = []
        for f in rows:
            obs = f["arms"][k]["poses"]
            if len(obs) != 1:
                continue
            pts = obs[0]["points"]
            ref = f["arms"]["associate"]["poses"][0]["points"]
            same = [(i, j) for i, j in combinations(range(13), 2) if pts[i][:2] == pts[j][:2]]
            for i, j in same:
                pairs.append(
                    (f["fid"], HUMAN13_NAMES[i], HUMAN13_NAMES[j], min(pts[i][2], pts[j][2]) >= 0.2)
                )
            if f["fid"] not in (149, 150):
                continue
            for idx, ((x, y, c), (a, b, q)) in enumerate(zip(pts, ref, strict=True)):
                detail.append(
                    {
                        "arm": k,
                        "fid": f["fid"],
                        "ms": f["ms"],
                        "joint": HUMAN13_NAMES[idx],
                        "x": x,
                        "y": y,
                        "confidence": c,
                        "inside": int(0 <= x < 640 and 0 <= y < 480),
                        "passes": int(c >= 0.2),
                        "previous_confidence": q,
                        "previous_passes": int(q >= 0.2),
                        "distance_from_associate_px": dist([x, y], [a, b]),
                        "shares_xy": "|".join(
                            HUMAN13_NAMES[j]
                            for j, p in enumerate(pts)
                            if j != idx and p[:2] == [x, y]
                        ),
                    }
                )
        stats[k] = {
            "pairs": len(pairs),
            "both_reliable": sum(int(p[-1]) for p in pairs),
            "reliable_frames": len(
                {
                    p[0]
                    for p in pairs
                    if p[-1] and rows[p[0] - 1]["arms"][k]["poses"][0]["quality"] == "valid"
                }
            ),
            "pairs_in_focus": [list(p) for p in pairs if p[0] in (149, 150)],
        }
    for x in table(OUT / "clips.csv"):
        if x["sid"] == "fall-09":
            check(
                int(x["coincident"]) == stats[x["arm"]]["reliable_frames"],
                "Coincidence cross-check",
            )
    check(
        len(detail) == 156
        and stats["local_readout"]["pairs_in_focus"] == [[150, "left_ankle", "right_ankle", False]],
        "Low confidence ankle finding",
    )
    return detail, stats


def main():
    path = OUT / "joints.csv"
    extra = OUT / "overlap.json"
    check(sys.argv[1:] in ([], ["record"]), "Expected no arguments or record")
    points, stats = inspect()
    if sys.argv[1:]:
        check(not path.exists() and not extra.exists(), "Already recorded")
        csv_new(path, points)
        save(extra, stats)
    else:
        check(
            table(path) == [{k: str(v) for k, v in x.items()} for x in points]
            and read(extra) == stats,
            "Joint comparison changed",
        )
    print(len(points), "joint records", stats["local_readout"])


if __name__ == "__main__":
    main()

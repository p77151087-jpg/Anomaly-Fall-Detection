"""Evaluate frozen replays. Only the two continuous arms have a time axis for windows."""

from math import dist
from statistics import mean

import numpy as np

from fall_detect.io_utils import sha256
from fall_detect.skeleton.preprocessing import HUMAN13_NAMES
from scripts.predictive_ae.protocol import check, csv_new, hashes, read, save, table, verify_files
from scripts.sample_pose.measure import inside, measure, obs, paired, source_record

from .capture import ARMS, OUT, RUN, locked, prev

CONT = ARMS[:2]
PIN_LOCK = "bb68a01111713ec7e5c5edb5e24484a91d74c14b432c1a92389eb2aa078b2122"
FOCUS = {"fall-18": (46, 52), "fall-19": (47, 61)}


def data(sid):
    check(sid in prev.IDS, "Validation selection")
    item = read(RUN / "capture" / (sid + ".json"))
    check(
        item["sid"] == sid
        and item["split"] == "validation"
        and item["lock"] == PIN_LOCK
        and item["source_hash"] == read(RUN / "lock.json")["source"][sid],
        "Source or lock mismatch",
    )
    return item["frames"]


def iou(a, b):
    def area(x):
        return max(0, x[2] - x[0]) * max(0, x[3] - x[1])

    overlap = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return overlap / (area(a) + area(b) - overlap)


def count_visible(p):
    pts = np.asarray(p["points"])
    return int((inside(pts) & (pts[:, 2] >= 0.2)).sum())


def augment(raw, row, k):
    m = row["meta"][k]
    poses = row["arms"][k]["poses"]
    counts = [count_visible(p) for p in poses]
    raw.update(
        inside_good=int(any(n >= 9 for n in counts)),
        visible_by_track="|".join(f"{p['id']}:{n}" for p, n in zip(poses, counts, strict=True)),
        changed_crop=int(m["actual_digest"] != m["base_digest"]),
        overhang=sum(any(p["pad"]) for p in m["proposals"]),
        fresh_box_iou=iou(*(p["box"] for p in poses)) if len(poses) == 2 else None,
    )


def proposal_rows(sid, row, k):
    for p in row["meta"][k]["proposals"]:
        line = {
            "sid": sid,
            "fid": row["fid"],
            "ms": row["ms"],
            "arm": k,
            "track": p["id"],
            "age": p["age"],
            "confirmed": int(p["confirmed"]),
            "crosses": int(any(p["pad"])),
            "padded": int(k != "current" and any(p["pad"])),
            "fresh": int(any(q["id"] == p["id"] for q in row["arms"][k]["poses"])),
        }
        for prefix in ("raw", "clip", "before", "actual"):
            x, y, u, v = p[prefix]
            for name, value in zip(
                ("x1", "y1", "x2", "y2", "w", "h"), (x, y, u, v, u - x, v - y), strict=True
            ):
                line[prefix + "_" + name] = value
        for name, value in zip("ltrb", p["pad"], strict=True):
            line["required_pad_" + name] = value
        yield line


def intervals(sid, arm, raw, ends):
    def summary(kind, name, start, end, frames, points):
        return {
            "sid": sid,
            "arm": arm,
            "axis": kind,
            "part": name,
            "start": start,
            "end": end,
            "rgb": len(frames),
            "good": sum(x["good"] for x in frames),
            "inside_good": sum(x["inside_good"] for x in frames),
            "no_pose": sum(not x["tracks"] for x in frames),
            "multi": sum(x["tracks"] > 1 for x in frames),
            "active": sum(x["changed_crop"] for x in frames),
            "scheduled": len(points) if arm in CONT else None,
            "valid": sum(x["valid"] for x in points) if arm in CONT else None,
            "valid_good": sum(x["valid_good"] for x in points) if arm in CONT else None,
        }

    yield summary("source_fid", "all", raw[0]["fid"], raw[-1]["fid"], raw, ends)
    parts = {}
    if sid in FOCUS:
        parts["focus"] = FOCUS[sid]
    if sid == "fall-19":
        parts.update(upright=(1, 32), transition=(33, 61), ground=(62, 100))
    for name, (lo, hi) in parts.items():
        yield summary(
            "source_fid",
            name,
            lo,
            hi,
            [f for f in raw if lo <= f["fid"] <= hi],
            [e for e in ends if lo <= e["source"] <= hi],
        )
    for x in table(prev.OUT / "intervals.csv"):
        if x["sid"] == sid and x["arm"] == "current" and x["phase"] == "impact_bounds":
            lo, hi = float(x["begin_ms"]), float(x["end_ms"])
            frames = [f for f in raw if lo <= f["ms"] <= hi]
            pts = [e for e in ends if lo <= e["ms"] <= hi]
            check(
                len(frames) == int(x["rgb"])
                and (arm != "current" or len(pts) == int(x["scheduled"])),
                "Time bounds",
            )
            yield summary("clock_ms", "impact_bounds", lo, hi, frames, pts)


def manual(rows):
    result = []
    frames = {r["fid"]: r for r in rows}
    for ref in table(prev.OUT / "human.csv"):
        if ref["arm"] != "current":
            continue
        fid = int(ref["fid"])
        j = HUMAN13_NAMES.index(ref["joint"])
        target = (float(ref["reviewed_x"]), float(ref["reviewed_y"]))
        for k in ARMS:
            poses = frames[fid]["arms"][k]["poses"]
            x, y, conf = poses[0]["points"][j] if len(poses) == 1 else (None,) * 3
            if k == "current":
                check((x, y) == (float(ref["x"]), float(ref["y"])), "Baseline correspondence")
            result.append(
                {
                    "group": ref["group"],
                    "fid": fid,
                    "joint": ref["joint"],
                    "arm": k,
                    "reviewed_x": target[0],
                    "reviewed_y": target[1],
                    "tracks": len(poses),
                    "x": x,
                    "y": y,
                    "confidence": conf,
                    "distance_px": dist((x, y), target) if x is not None else None,
                }
            )
    return result


def changes(before, after, field, key):
    pairs = list(zip(before, after, strict=True))
    check(all(l[key] == r[key] for l, r in pairs), "Unpaired data")
    gain = [l[key] for l, r in pairs if r[field] and not l[field]]
    loss = [l[key] for l, r in pairs if not r[field] and l[field]]
    return gain, loss


def gate(clips, parts, human):
    comparisons = [
        (
            next(x for x in clips if x["sid"] == sid and x["arm"] == "current"),
            next(x for x in clips if x["sid"] == sid and x["arm"] == "boundary"),
        )
        for sid in prev.IDS
    ]
    focus = {
        sid: {s["arm"]: s["inside_good"] for s in parts if s["part"] == "focus" and s["sid"] == sid}
        for sid in FOCUS
    }
    effect = [x["boundary"] - x["current"] for x in focus.values()]
    errors = {}
    for group, n in (("whole_visible", 6), ("elbow_visible", 7)):
        errors[group] = {}
        for k in ARMS:
            vals = [
                h["distance_px"]
                for h in human
                if h["group"] == group and h["arm"] == k and h["distance_px"] is not None
            ]
            check(k != "current" or len(vals) == n, "Manual count")
            errors[group][k] = {"n": len(vals), "mean_px": mean(vals) if vals else None}
    checks = {
        "net_valid_positive": sum(y["valid"] - x["valid"] for x, y in comparisons) > 0,
        "per_clip_valid": all(y["valid"] >= x["valid"] for x, y in comparisons),
        "per_clip_valid_now": all(
            y["valid_with_good_now"] >= x["valid_with_good_now"] for x, y in comparisons
        ),
        "focus_visible": min(effect) >= 0 and max(effect) > 0,
        "no_extra_multi": all(y["multi"] <= x["multi"] for x, y in comparisons),
        "manual": all(
            x["boundary"]["n"] == x["current"]["n"]
            and x["boundary"]["mean_px"] <= x["current"]["mean_px"]
            for x in errors.values()
        ),
    }
    return {"conditions": checks, "expand": all(checks.values()), "focus": focus, "human": errors}


def main():
    idx = locked()
    check(
        sha256(RUN / "lock.json") == PIN_LOCK and not any(OUT.iterdir()),
        "Existing study or changed lock",
    )
    verify_files(read(RUN / "capture/verified.json")["files"])
    cfg = idx["preparation_config"]
    store = {
        name: []
        for name in (
            "clips",
            "frames",
            "samples",
            "endpoints",
            "proposals",
            "intervals",
            "joints",
            "human",
            "changed_endpoints",
            "deltas",
        )
    }
    for sid in prev.IDS:
        rows = data(sid)
        original, baseline = [], []
        for k in ARMS:
            if k in CONT:
                stats, raw, ticks, ends = measure(sid, rows, k, cfg)
                store["clips"].append(stats)
                store["samples"].extend(ticks)
                store["endpoints"].extend(ends)
            else:
                raw = [
                    source_record(*obs(sid, i, row, k, cfg), row, k, cfg)
                    for i, row in enumerate(rows)
                ]
                ends = []
            for rec, row in zip(raw, rows, strict=True):
                augment(rec, row, k)
                store["proposals"].extend(proposal_rows(sid, row, k))
            store["frames"].extend(raw)
            store["intervals"].extend(intervals(sid, k, raw, ends))
            if k == "current":
                original, baseline = raw, ends
                continue
            for field in ("good", "inside_good", "valid", "valid_good"):
                if field.startswith("valid"):
                    if k not in CONT:
                        continue
                    gain, loss = changes(baseline, ends, field, "tick")
                else:
                    gain, loss = changes(original, raw, field, "fid")
                store["deltas"].append(
                    {
                        "sid": sid,
                        "arm": k,
                        "field": field,
                        "unit": "tick" if field.startswith("valid") else "fid",
                        "gains": len(gain),
                        "losses": len(loss),
                        "gained": "|".join(map(str, gain)),
                        "lost": "|".join(map(str, loss)),
                    }
                )
            if k == "boundary":
                for a, b in zip(baseline, ends, strict=True):
                    check(a["source"] == b["source"] and a["ms"] == b["ms"], "Temporal drift")
                    if (a["valid"], a["valid_good"]) != (b["valid"], b["valid_good"]):
                        line = {name: a[name] for name in ("sid", "tick", "ms", "source")}
                        for c in (a, b):
                            for name in ("valid", "valid_good", "status"):
                                line[c["arm"] + "_" + name] = c[name]
                        store["changed_endpoints"].append(line)
        # Reuse the previous two-arm geometric estimator with local input names only.
        adapter = [
            {
                "fid": f["fid"],
                "arms": {"current": f["arms"]["current"], "sample": f["arms"]["boundary"]},
            }
            for f in rows
        ]
        for result in paired(sid, adapter):
            store["joints"].append(
                {key.replace("sample_", "boundary_"): v for key, v in result.items()}
            )
        if sid == "fall-19":
            store["human"] = manual(rows)
    checks = gate(store["clips"], store["intervals"], store["human"])
    for key, items in store.items():
        csv_new(OUT / (key + ".csv"), items)
    print(checks)
    save(OUT / "measure.json", dict(lock=PIN_LOCK, **checks, files=hashes(OUT.glob("*.csv"))))


if __name__ == "__main__":
    main()

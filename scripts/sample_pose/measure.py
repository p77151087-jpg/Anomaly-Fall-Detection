"""Matched source frames and causal endpoint accounting. No model selection or scoring."""

from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np

from fall_detect.contracts import FrameRecord, PoseRecord, Sample
from fall_detect.io_utils import sha256
from fall_detect.skeleton.preprocessing import HUMAN13_NAMES, good_frame
from fall_detect.skeleton.windows import CausalResampler, WindowBuilder
from scripts.classroom_live.engine import display
from scripts.predictive_ae.protocol import check, csv_new, hashes, read, save, table, verify_files

from .protocol import ARMS, CLIPS, ELBOW, IDS, OUT, PHASE, RUN, TIMES, WHOLE, verify

CAP = RUN / "capture"
SIZE = (640, 480)
PAIR = ("current", "sample")


def data(sid):
    check(sid in IDS, "Invalid selection")
    item = read(CAP / f"{sid}.json")
    check(
        item["sequence_id"] == sid
        and item["split"] == "validation"
        and item["lock"] == sha256(RUN / "lock.json")
        and item["source_hash"] == read(RUN / "lock.json")["source"][sid],
        "Broken source chain",
    )
    return item["frames"]


def inside(pts):
    x, y = pts[:, 0], pts[:, 1]
    return (x >= 0) & (x < 640) & (y >= 0) & (y < 480)


def masks(pts):
    clear = pts[:, 2] >= 0.2
    visible = inside(pts)
    demo = visible & clear & (int(clear.sum()) >= 9)
    loose = visible & (pts[:, 2] > 0.05)
    return clear, demo, loose


def longest(bits):
    return max((len(list(g)) for b, g in groupby(bits) if b), default=0)


def obs(sid, i, row, arm, cfg):
    frame = FrameRecord(
        sid, row["fid"], i, row["ms"], None, *SIZE, timestamp_estimated=row["estimated"]
    )
    a = row["arms"][arm]
    poses = []
    for p in a["poses"]:
        pts = np.array(p["points"], dtype=np.float32)
        check(
            (p["quality"] == "valid") == good_frame(pts, cfg["quality"]), "Frame quality mismatch"
        )
        check([p["id"], True, 0] in a["tracks"], "Stale or unconfirmed pose")
        poses.append(
            PoseRecord(
                sid,
                row["fid"],
                i,
                row["ms"],
                p["id"],
                np.array(p["box"]),
                pts,
                SIZE,
                p["score"],
                p["quality"],
            )
        )
    return frame, poses


def source_record(frame, poses, row, arm, cfg):
    a = row["arms"][arm]
    tick = Sample(frame.sequence_id, frame.sample_index, row["ms"], row["fid"], poses, SIZE)
    shown = display(tick, [], cfg["quality"])["poses"]
    counts = Counter()
    for p in poses:
        pts = p.keypoints
        clear, demo, loose = masks(pts)
        in_view = inside(pts)
        counts.update(
            {
                "reliable": int(clear.sum()),
                "demo_dots": int(demo.sum()),
                "loose_dots": int(loose.sum()),
                "low_extra": int((loose & ~clear).sum()),
                "gate_extra": int((loose & clear & ~demo).sum()),
                "offscreen_reliable": int((clear & ~in_view).sum()),
                "good": int(clear.sum() >= 9),
            }
        )
    check(
        counts["demo_dots"] == sum(x is not None for p in shown for x in p["points"]),
        "Classroom rendering mismatch",
    )
    if counts["good"]:
        stage = "good"
    elif poses:
        stage = "low_confidence"
    elif not a["crops"]:
        stage = "no_crop"
    elif not a["after_pose_nms"]:
        stage = "no_pose_after_nms"
    elif any(not confirmed and age == 0 for _, confirmed, age in a["tracks"]):
        stage = "tentative"
    else:
        stage = "no_confirmed_update"
    return {
        "sid": frame.sequence_id,
        "arm": arm,
        "fid": row["fid"],
        "ms": row["ms"],
        "yolo": len(row["yolo"]),
        "crops": len(a["crops"]),
        "post_nms": a["after_pose_nms"],
        "tracks": len(poses),
        "ids": "|".join(str(p.track_id) for p in poses),
        "stage": stage,
        "good": int(counts["good"] > 0),
        "measured": len(poses) * 13,
        "reliable": counts["reliable"],
        "offscreen_reliable": counts["offscreen_reliable"],
        "demo_dots": counts["demo_dots"],
        "loose_dots": counts["loose_dots"],
        "extra_low": counts["low_extra"],
        "extra_frame_gate": counts["gate_extra"],
        "mean_conf": float(np.mean([p.keypoints[:, 2] for p in poses])) if poses else None,
    }


def measure(sid, rows, arm, cfg):
    grid = CausalResampler(30, "bounded_jitter", 0.0)
    builder = WindowBuilder(cfg)
    raw, ticks, ends = [], [], []
    for i, row in enumerate(rows):
        frame, poses = obs(sid, i, row, arm, cfg)
        raw.append(source_record(frame, poses, row, arm, cfg))
        for tick in grid.push(frame, poses):
            windows = builder.push(tick)
            good = {p.track_id for p in tick.poses if p.quality == "valid"}
            line = {
                "sid": sid,
                "arm": arm,
                "tick": tick.sample_index,
                "ms": tick.timestamp_ms,
                "source": tick.source_frame_id,
                "missing": int(tick.missing),
                "repeated": int(tick.repeated),
                "good": int(bool(good)),
            }
            ticks.append(line)
            if windows:
                valid = {w.track_id for w in windows if w.quality == "valid"}
                ends.append(
                    dict(
                        **line,
                        valid=int(bool(valid)),
                        valid_good=int(bool(valid & good)),
                        valid_count=len(valid),
                        status="|".join(f"{w.track_id}:{w.quality}" for w in windows),
                    )
                )
    cfg_counts = Counter(t["stage"] for t in raw)
    n = sum(r["tracks"] for r in raw)
    active = [r for r in ends if r["valid"]]
    result = dict(
        sid=sid,
        arm=arm,
        rgb=len(raw),
        no_yolo=sum(not x["yolo"] for x in raw),
        no_pose=sum(not x["tracks"] for x in raw),
        multi=sum(x["tracks"] > 1 for x in raw),
        observed_poses=n,
        low=cfg_counts["low_confidence"],
        good=cfg_counts["good"],
        no_crop=cfg_counts["no_crop"],
        no_pose_after_nms=cfg_counts["no_pose_after_nms"],
        tentative=cfg_counts["tentative"],
        unmatched=cfg_counts["no_confirmed_update"],
        max_no_pose_run=longest([not r["tracks"] for r in raw]),
        max_bad_run=longest([not r["good"] for r in raw]),
        yolo_absent_good=sum(not r["yolo"] and r["good"] for r in raw),
        yolo_present_bad=sum(bool(r["yolo"]) and not r["good"] for r in raw),
        mean_conf=sum((r["mean_conf"] or 0) * r["tracks"] for r in raw) / n if n else None,
        **{
            k: sum(r[k] for r in raw)
            for k in (
                "measured",
                "reliable",
                "offscreen_reliable",
                "demo_dots",
                "loose_dots",
                "extra_low",
                "extra_frame_gate",
            )
        },
        loose_only_frames=sum(r["loose_dots"] > 0 and r["demo_dots"] == 0 for r in raw),
        samples=len(ticks),
        scheduled=len(ends),
        valid=len(active),
        valid_with_good_now=sum(r["valid_good"] for r in ends),
        coverage=len(active) / len(ends) if ends else None,
        last_valid_ms=active[-1]["ms"] if active else None,
    )
    return result, raw, ticks, ends


def paired(sid, rows):
    by_joint = []
    for j, joint in enumerate(HUMAN13_NAMES):
        pairs, delta = [], []
        stats = {k: Counter() for k in PAIR}
        streak = []
        for row in rows:
            if any(len(row["arms"][k]["poses"]) != 1 for k in PAIR):
                streak = []
                continue
            pair = [row["arms"][k]["poses"][0] for k in PAIR]
            pts = np.asarray([p["points"][j] for p in pair], np.float32)
            for ki, k in enumerate(PAIR):
                stats[k]["joint"] += 1
                stats[k]["score"] += float(pts[ki, 2])
                stats[k]["usable"] += int(inside(pts)[ki] and pts[ki, 2] >= 0.2)
            if not (inside(pts) & (pts[:, 2] >= 0.2)).all():
                streak = []
                continue
            pairs.append(float(np.linalg.norm(pts[0, :2] - pts[1, :2])))
            key = tuple(p["id"] for p in pair)
            if streak and (streak[-1][0] != key or streak[-1][1] + 1 != row["fid"]):
                streak = []
            streak.append((key, row["fid"], pts[:, :2]))
            if len(streak) >= 3:
                delta.append(
                    np.linalg.norm(streak[-1][-1] - 2 * streak[-2][-1] + streak[-3][-1], axis=1)
                )
        by_joint.append(
            {
                "sid": sid,
                "joint": joint,
                "paired_obs": stats["current"]["joint"],
                "current_conf": stats["current"]["score"] / stats["current"]["joint"]
                if stats["current"]["joint"]
                else None,
                "sample_conf": stats["sample"]["score"] / stats["sample"]["joint"]
                if stats["sample"]["joint"]
                else None,
                "current_usable": stats["current"]["usable"],
                "sample_usable": stats["sample"]["usable"],
                "common": len(pairs),
                "median_distance_px": float(np.median(pairs)) if pairs else None,
                "p90_distance_px": float(np.percentile(pairs, 90)) if pairs else None,
                "triples": len(delta),
                "current_second_diff_px": float(np.median(np.array(delta)[:, 0]))
                if delta
                else None,
                "sample_second_diff_px": float(np.median(np.array(delta)[:, 1])) if delta else None,
            }
        )
    return by_joint


def manual(index):
    rows = {r["fid"]: r for r in data("fall-19")}
    path = Path(index["sequences"]["fall-19"]["pose_path"])
    meta = read(path.with_suffix(".json"))
    whole, elbow = read(WHOLE), read(ELBOW)
    for item in [whole, elbow]:
        check(
            item["human_confirmed"]
            and item["pose_array_sha256"] == sha256(path)
            and item["pose_metadata_sha256"] == sha256(path.with_suffix(".json")),
            "Wrong references",
        )
    selected = [
        ("whole_visible", f, p)
        for f in whole["frames"]
        for p in f["points"]
        if p["status"] == "mislocated_visible"
    ]
    check(len(selected) == 6, "Bad count")
    selected.extend(
        ("elbow_visible", p, p) for p in elbow["points"] if p["visibility"] == "visible"
    )
    check(len(selected) == 13, "Bad elbow count")
    result = []
    for kind, f, p in selected:
        fid = f["source_frame_id"]
        r = rows[fid]
        j = p["joint_index"]
        check(
            f["timestamp_ms"] == r["ms"]
            and f["frame_size_wh"] == list(SIZE)
            and f["image_sha256"] == meta["source_identity"]["files"][fid - 1]["sha256"]
            and r["arms"]["current"]["poses"][0]["points"][j][:2] == p["original_xy"],
            "Annotation alignment",
        )
        for k in ARMS:
            tracks = r["arms"][k]["poses"]
            xy = tracks[0]["points"][j] if len(tracks) == 1 else None
            result.append(
                {
                    "group": kind,
                    "fid": fid,
                    "joint": p["joint_name"],
                    "arm": k,
                    "reviewed_x": p["xy"][0],
                    "reviewed_y": p["xy"][1],
                    "tracks": len(tracks),
                    "x": xy[0] if xy else None,
                    "y": xy[1] if xy else None,
                    "confidence": xy[2] if xy else None,
                    "distance_px": float(np.linalg.norm(np.subtract(xy[:2], p["xy"])))
                    if xy
                    else None,
                }
            )
    return result


def intervals(sid, source, ends):
    ranges = {}
    if sid == "fall-19":
        ranges = read(PHASE)["fall19_phase_ranges_ms"]
    for clip in read(TIMES)["clips"]:
        if clip["sequence_id"] == sid:
            o1, o2 = clip["onset"]["bounds_frame_ids"]
            i1, i2 = clip["impact"]["bounds_frame_ids"]
            for name, lo, hi in (
                ("possible", o1, i2),
                ("inner", o2, i1),
                ("impact_bounds", i1, i2),
            ):
                ranges[name] = [source[lo - 1]["ms"], source[hi - 1]["ms"]]
    out = []
    for phase, (lo, hi) in ranges.items():
        raw = [f for f in source if lo <= f["ms"] <= hi]
        ticks = [e for e in ends if lo <= e["ms"] <= hi]
        out.append(
            {
                "sid": sid,
                "arm": source[0]["arm"],
                "phase": phase,
                "begin_ms": lo,
                "end_ms": hi,
                "rgb": len(raw),
                "good": sum(f["good"] for f in raw),
                "no_track": sum(f["tracks"] == 0 for f in raw),
                "scheduled": len(ticks),
                "valid": sum(t["valid"] for t in ticks),
                "valid_good": sum(t["valid_good"] for t in ticks),
            }
        )
    return out


def main():
    index = verify()
    verify_files(read(CAP / "verified.json")["hashes"])
    ref = {x["id"]: x for x in table(CLIPS)}
    tables = {
        k: [] for k in ("clips", "frames", "samples", "endpoints", "joints", "intervals", "paired")
    }
    for sid in IDS:
        rows = data(sid)
        tables["joints"].extend(paired(sid, rows))
        for k in ARMS:
            res, raw, ticks, ends = measure(sid, rows, k, index["preparation_config"])
            if k == "current":
                for name, old in (
                    ("rgb", "rgb"),
                    ("samples", "samples"),
                    ("valid", "valid_endpoints"),
                    ("scheduled", "scheduled"),
                ):
                    check(res[name] == int(ref[sid][old]), "Classroom count changed")
                base = ends
            check(
                [(x["ms"], x["source"]) for x in ends] == [(x["ms"], x["source"]) for x in base],
                "Unaligned endpoints",
            )
            tables["clips"].append(res)
            tables["frames"].extend(raw)
            tables["samples"].extend(ticks)
            tables["endpoints"].extend(ends)
            tables["intervals"].extend(intervals(sid, raw, ends))
            if k != "current":
                c = Counter((b["valid"], x["valid"]) for b, x in zip(base, ends, strict=True))
                tables["paired"].append(
                    {
                        "sid": sid,
                        "arm": k,
                        "scheduled": len(ends),
                        "both": c[1, 1],
                        "gained": c[0, 1],
                        "lost": c[1, 0],
                        "neither": c[0, 0],
                    }
                )
    tables["human"] = manual(index)
    for name, items in tables.items():
        csv_new(OUT / (name + ".csv"), items)
    save(
        OUT / "measure.json",
        {
            "lock": sha256(RUN / "lock.json"),
            "capture": sha256(CAP / "verified.json"),
            "program": sha256(Path(__file__)),
            "files": hashes(OUT.glob("*.csv")),
        },
    )
    print("Checked classroom and produced", {k: len(v) for k, v in tables.items()})


if __name__ == "__main__":
    main()

"""Recompute quality, causality, branch scores, events and presentation independently."""

import json
import math
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import groupby, pairwise
from operator import itemgetter

import cv2
import numpy as np
import torch

from scripts.adaptive_crop import measure as past
from scripts.adaptive_validation.measure import verify_capture
from scripts.adaptive_validation.protocol import (
    CUTS,
    DOC,
    IDS,
    LOCK,
    MODES,
    OUT,
    RUN,
    fixed,
    frozen,
    live,
)
from scripts.predictive_ae.protocol import (
    APP,
    PHASE,
    REF,
    check,
    csv_new,
    read,
    save,
    sha256,
    table,
    verify_files,
)


def num(x):
    return None if x in ("", None) else float(x)


def near(x, y, tol=1e-8):
    a, b = num(x), num(y)
    if a is None or b is None:
        return a is b
    return abs(a - b) <= tol


def good(point):
    values = np.asarray(point["points"], np.float32)
    check(values.shape == (13, 3) and np.isfinite(values).all(), "Bad measurement")
    return bool(np.count_nonzero(values[:, 2] >= np.float32(0.2)) >= 9)


def k3(history, tid, i):
    values = [history.get((tid, j)) for j in range(i - 2, i + 1)]
    return min(values) if None not in values else None


def descent(a, b, x, y):
    if a is None or b is None or x is None or y is None or x >= y or not good(a) or not good(b):
        return None
    xy = np.array([a["points"][1:3], b["points"][1:3]], np.float64)
    h = a["box"][3] - a["box"][1]
    if h <= 0 or xy[:, :, 2].min() < 0.2:
        return None
    return max(0.0, float(min(xy[1, :, 1] - xy[0, :, 1]) / h))


def score_fn():
    mdl = torch.load(live.RUN / "autoencoder.pt", map_location="cpu", weights_only=True)
    check(
        [mdl[k] for k in ("input_dim", "hidden_dim", "latent_dim")] == [512, 256, 64],
        "Architecture",
    )
    weights = {k: v.numpy() for k, v in mdl["state_dict"].items()}
    with np.load(live.RUN / "scaler.npz") as params:
        mean, scale = params["mean"], params["scale"]

    def score(features):
        z = ((features - mean) / scale).astype(np.float32)
        h = z
        for name in ("encoder.0", "encoder.2", "decoder.0", "decoder.2"):
            h = h @ weights[name + ".weight"].T + weights[name + ".bias"]
            if name != "decoder.2":
                h = np.maximum(h, 0)
        return np.mean((h - z) ** 2, axis=1)

    return score


def raw_check(sid, arm, raw, old, q):
    count = Counter()
    for i, row in enumerate(raw):
        o = row["arms"][arm]
        if old:
            prev = old[i]
            alias = "local_readout" if arm == "adaptive" else arm
            check(
                prev["fid"] == row["fid"]
                and prev["arms"][alias] == o
                and prev["meta"][alias] == row["meta"][arm],
                "Frozen observation mismatch",
            )
        if arm == "adaptive":
            d = row["decision"]
            area, reason = fixed.target(d["main"], None, "local")
            check(area == d["area"] and (area is None) == (d["retry"] is None), "Retry eligibility")
            if area is not None:
                count["attempts"] += 1
                reason = fixed.judge(d["main"], d["retry"])
            check(
                reason == d["reason"]
                and o == fixed.output(d, False)["obs"]
                and o["tracks"] == d["main"]["obs"]["tracks"],
                "Unexpected feedback",
            )
            count["accepted"] += reason == "accepted"
        for p in o["poses"]:
            check(
                good(p) == (p["quality"] == "valid") and [p["id"], True, 0] in o["tracks"],
                "Bad track quality",
            )
        count["good"] += any(good(p) for p in o["poses"])
        count["inside_good"] += any(
            sum(0 <= x < 640 and 0 <= y < 480 and c >= 0.2 for x, y, c in p["points"]) >= 9
            for p in o["poses"]
        )
        count["multi"] += len(o["poses"]) > 1
        count["no_pose"] += not o["poses"]
    for k in ("good", "inside_good", "multi", "no_pose", "attempts", "accepted"):
        check(int(q[k]) == count[k], f"Frame accounting {sid} {k}")


def clock(raw, arm, ticks):
    stamps = [x["ms"] for x in raw]
    pts = []
    check(
        all(x < y for x, y in pairwise(stamps))
        and len(ticks) == 1 + math.floor((stamps[-1] - stamps[0]) * 0.03 + 1e-7),
        "Clock",
    )
    for i, t in enumerate(ticks):
        now = stamps[0] + 1000 * i / 30
        j = bisect_right(stamps, now + 1e-7) - 1
        valid = now - stamps[j] <= 50 + 1e-7
        source = raw[j]["fid"] if valid else None
        check(t["i"] == i and t["source"] == source and near(now, t["ms"]), "Timing")
        pts.append({p["id"]: p for p in raw[j]["arms"][arm]["poses"]} if valid else {})
    return pts


def expected_windows(pts):
    for i in range(29, len(pts)):
        block = pts[i - 29 : i + 1]
        for tid in sorted(set().union(*block)) or [None]:
            ratio = 0
            if tid is None:
                status = "no_person"
            elif any(tid not in tick for tick in block):
                status = "track_gap"
            else:
                joints = np.asarray([sample[tid]["points"] for sample in block], np.float32)
                ratio = float(((joints[:, :, 2] >= 0.2).sum(axis=1) >= 9).mean())
                status = (
                    "low_confidence"
                    if ratio < 0.8
                    else "degenerate_pose"
                    if (np.ptp(joints[:, :, :2], axis=1) <= 1e-8).any()
                    else "valid"
                )
            yield i, tid, status, ratio


def check_rows(pts, ticks, rows, features, scores, pair):
    raw, aux = {}, {}
    valid, shown = set(), set()
    events = defaultdict(list)
    errors = 0
    n = 0
    for (i, tid, quality, ratio), row in zip(expected_windows(pts), rows, strict=True):
        check(
            int(row["sample_index"]) == i
            and num(row["track_id"]) == tid
            and near(row["available_at_ms"], ticks[i]["ms"])
            and near(row["start_ms"], ticks[i - 29]["ms"])
            and num(row["source_frame_id"]) == ticks[i]["source"],
            "Wrong window identity",
        )
        check(
            row["quality"] == quality and near(row["good_frame_ratio"], ratio), "Window eligibility"
        )
        v = num(row["wide_raw"])
        u = num(row["shoulder_raw"])
        check((v is not None) == (quality == "valid"), "Invalid raw score")
        if v is not None:
            check(
                int(row["row_index"]) == n and np.isclose(v, scores[n], rtol=2e-5, atol=1e-6),
                "Independent AE",
            )
            errors = max(errors, abs(v - float(scores[n])))
            n += 1
            valid.add(i)
            if good(pts[i][tid]):
                shown.add(i)
        ref = (
            descent(
                pts[i - 6].get(tid), pts[i].get(tid), ticks[i - 6]["source"], ticks[i]["source"]
            )
            if pair and v is not None
            else None
        )
        check(near(u, ref, 1e-12), "Shoulder raw")
        raw[tid, i] = v
        aux[tid, i] = u
        a, b = k3(raw, tid, i), k3(aux, tid, i)
        check(near(a, row["wide_k3"]) and near(b, row["shoulder_k3"]), "Noncausal K3")
        rel = max((x / t for x, t in zip((a, b), CUTS, strict=True) if x is not None), default=None)
        check(near(rel, row["combined_k3_ratio"]), "Fusion")
        wa = a is not None and a > CUTS[0]
        sa = b is not None and b > CUTS[1]
        check(
            (row["wide_state"] == "suspected_fall") == wa
            and (row["shoulder_state"] == "suspected_fall") == sa
            and (row["combined_state"] == "suspected_fall") == bool(wa or sa),
            "Strict state",
        )
        if wa or sa:
            events[tid].append((i, rel if pair else v))
    check(features.shape == (n, 512) and np.isfinite(features).all(), "Feature matrix")
    return valid, shown, events, errors


def runs(events):
    by_start = {}
    for tid, items in events.items():
        for _, g in groupby(enumerate(items), lambda z: z[1][0] - z[0]):
            values = [v for _, v in g]
            by_start[tid, values[0][0]] = (values[-1][0], max(v for _, v in values))
    return by_start


def check_events(events, ticks, rows, log, end, pair):
    grouped = runs(events)
    records = {(int(x["track_id"]), int(x["sample_index"])): x for x in rows if x["track_id"]}
    check(len(grouped) == len(log), "Event count")
    for e in log:
        tid = int(e["track_id"])
        i = round((float(e["confirmed_start_ms"]) - ticks[0]["ms"]) * 0.03)
        j, peak = grouped.pop((tid, i))
        k = next((k for k in range(j + 1, len(ticks)) if (tid, k) in records), None)
        when = end if k is None else ticks[k]["ms"]
        if k is None:
            reason = "sequence_end"
        elif k != j + 1:
            reason = "time_gap"
        else:
            r = records[tid, k]
            reason = (
                (r["wide_reason"] or r["shoulder_reason"] or "low_score")
                if pair
                else (r["wide_reason"] if not r["wide_raw"] else "low_score")
            )
        check(
            near(e["confirmed_start_ms"], ticks[i]["ms"])
            and near(e["last_active_ms"], ticks[j]["ms"])
            and near(e["peak_score"], peak)
            and near(e["end_ms"], when)
            and e["end_reason"] == reason,
            "Event duration/peak",
        )
    return len(log)


def check_images(folder, ticks, pts, events):
    current = defaultdict(set)
    for track, items in events.items():
        for i, _ in items:
            current[i].add(track)
    count = 0
    for i, t in enumerate(ticks):
        ok = {tid for tid, p in pts[i].items() if good(p)}
        shown = current[i] & ok
        check(
            ok == {p["id"] for p in t["poses"]}
            and shown == set(t["visible"]) == {p["id"] for p in t["poses"] if p["alert"]},
            "Bad visibility",
        )
        data = (folder / "frames" / f"{i:05d}.jpg").read_bytes()
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        check(image.shape == (480, 640, 3), "Bad preview")
        b, g, r = image[6:23, 580:625].mean(axis=(0, 1))
        check(
            bool(shown) == (r > 180 and g < 80 and b < 80) and (shown or r < 60), "Rendered badge"
        )
        count += bool(shown)
    return count


def legacy(sid, pair, rows, ticks, log, features, idx):
    def subset(base, name):
        return [r for r in table(base / (name + ".csv")) if r["sequence_id"] == sid]

    with np.load(idx["sequences"][sid]["feature_path"]) as data:
        check(np.array_equal(data["features"], features), "Legacy feature drift")
    order = itemgetter("track_id", "sample_index")
    diff = Counter()
    for x, y in zip(
        sorted(rows, key=order),
        sorted(subset(live.BRANCH, "validation-windows"), key=order),
        strict=True,
    ):
        check(
            order(x) == order(y) and near(x["available_at_ms"], y["available_at_ms"]), "Past grid"
        )
        for k in (
            ["wide_raw", "wide_k3", "shoulder_raw", "shoulder_k3", "combined_k3_ratio"]
            if pair
            else ["wide_raw", "wide_k3"]
        ):
            check(near(x[k], y[k], 1e-5), "Legacy score changed")
            diff[k] = max(diff[k], abs(float(x[k] or 0) - float(y[k] or 0)))
        check(
            (x["wide_state"] == "suspected_fall") == (y["wide_active"] == "True"), "Past Wide event"
        )
        if pair:
            check(
                (x["shoulder_state"] == "suspected_fall") == (y["shoulder_active"] == "True")
                and x["combined_state"] == y["combined_state"],
                "Past pair event",
            )
    seq = subset(live.BRANCH, "validation-comparison")[0]
    check(int(seq["prediction" if pair else "wide_prediction"]) == bool(log), "Past prediction")
    prev = subset(live.BRANCH, "validation-events") if pair else subset(REF, "events")
    key = lambda x: (int(x["track_id"]), float(x["confirmed_start_ms"]))
    for u, v in zip(sorted(log, key=key), sorted(prev, key=key), strict=True):
        check(
            key(u) == key(v)
            and all(near(u[k], v[k]) for k in ("last_active_ms", "end_ms"))
            and u["end_reason"] == v["end_reason"]
            and near(u["peak_score"], v["peak_relative_k3" if pair else "peak_score"], 1e-5),
            "Past event",
        )
    for t, p in zip(ticks, subset(live.BRANCH, "display-grid"), strict=True):
        check(
            t["i"] == int(p["sample_index"])
            and t["source"] == num(p["source_frame_id"])
            and set(t["visible"])
            == set(json.loads(p[("combined" if pair else "wide") + "_current_alert_tracks"])),
            "Past display",
        )
    if pair:
        ui = next(x for x in table(APP.parent / "clips.csv") if x["id"] == sid)
        starts = [float(x["confirmed_start_ms"]) / 1000 for x in log]
        vis = [t["ms"] / 1000 for t in ticks if t["visible"]]
        check(
            len(vis) == int(ui["visible_samples"])
            and len(log) == int(ui["events"])
            and near(ui["first_event_s"], min(starts, default=None), 1e-5)
            and near(ui["first_visible_s"], min(vis, default=None), 1e-5),
            "Past classroom",
        )
    return diff


def audit_clip(sid, score, idx, quality, clips, images=True):
    previous = past.data(sid) if sid in read(frozen.LOCK)["source"] else None
    bases = {}
    detectors = None
    results = []
    for mode in sorted(MODES):
        arm, head = mode.split("-")
        pair = head == "pair"
        folder = RUN / "forward" / sid / mode
        raw = read(folder / "observations.json")
        ticks = read(folder / "display.json")
        rows = table(folder / "windows.csv")
        log = table(folder / "events.csv")
        features = np.load(folder / "features.npy", allow_pickle=False)
        q = next(x for x in quality if x["sid"] == sid and x["arm"] == arm)
        info = next(x for x in clips if x["mode"] == mode and x["sid"] == sid)
        if pair:
            raw_check(sid, arm, raw, previous, q)
            track = [(x["fid"], x["ms"], x["yolo"], x["meta"][arm]["detector_digest"]) for x in raw]
            check(detectors is None or detectors == track, "Detector changed")
            detectors = track
        upstream = (
            sha256(folder / "observations.json"),
            sha256(folder / "features.npy"),
            [
                (x["track_id"], x["sample_index"], x["quality"], x["wide_raw"], x["wide_k3"])
                for x in rows
            ],
        )
        check(bases.setdefault(arm, upstream) == upstream, "Paired branches")
        pts = clock(raw, arm, ticks)
        valid, shown, events, err = check_rows(pts, ticks, rows, features, score(features), pair)
        check_events(events, ticks, rows, log, raw[-1]["ms"], pair)
        count = (
            check_images(folder, ticks, pts, events)
            if images
            else sum(bool(x["visible"]) for x in ticks)
        )
        check(
            int(info["visible_ticks"]) == count
            and int(info["events"]) == len(log)
            and int(info["valid"]) == len(valid)
            and int(info["valid_good"]) == len(shown),
            "Bad summary",
        )
        check(
            near(info["fps"], len(raw) / float(info["seconds"]))
            and int(info["rgb"]) == len(raw)
            and int(info["scheduled"]) == len(ticks) - 29
            and len(ticks) == int(info["samples"]),
            "Bad rate",
        )
        check(
            near(
                info["first_alarm_ms"],
                min((e["confirmed_start_ms"] for e in log), key=float, default=None),
            )
            and near(
                info["first_visible_ms"], next((t["ms"] for t in ticks if t["visible"]), None)
            ),
            "Bad first",
        )
        diff = legacy(sid, pair, rows, ticks, log, features, idx) if arm == "current" else {}
        results.append(
            dict(
                sid=sid,
                mode=mode,
                raw=len(raw),
                frames=len(ticks),
                windows=len(rows),
                valid=len(valid),
                features=len(features),
                events=len(log),
                visible=count,
                old_pose=bool(previous),
                cpu_abs=err,
                **{
                    "old_" + k: diff.get(k)
                    for k in (
                        "wide_raw",
                        "wide_k3",
                        "shoulder_raw",
                        "shoulder_k3",
                        "combined_k3_ratio",
                    )
                },
            )
        )
    return results


def totals():
    events, windows, clips, metrics = [
        table(OUT / (p + ".csv")) for p in ("events", "windows", "clips", "metrics")
    ]
    check(len(metrics) == 4 and len(clips) == 92, "Runs")
    for mode in MODES:
        lab = []
        times = 0
        frames = 0
        for sid in IDS:
            p = RUN / "forward" / sid / mode
            row = next(x for x in clips if (x["sid"], x["mode"]) == (sid, mode))
            ws = table(p / "windows.csv")
            ev = table(p / "events.csv")
            for source, actual in ((events, ev), (windows, ws)):
                wanted = [
                    {k: v for k, v in r.items() if k in actual[0]}
                    for r in source
                    if r["sequence_id"] == sid and r["mode"] == mode and actual
                ]
                check(
                    wanted == actual
                    and len(actual)
                    == sum(r["sequence_id"] == sid and r["mode"] == mode for r in source),
                    "Export CSV",
                )
            pred = (
                "1"
                if ev
                else "0"
                if any(x["wide_k3"] or x["shoulder_k3"] for x in ws)
                else "unknown"
            )
            gt = "0" if sid.startswith("adl") else "1"
            check(pred == row["prediction"] and gt == row["label"], "CSV decision")
            lab.append((gt, pred))
            times += float(row["seconds"])
            frames += int(row["rgb"])
        rec = next(x for x in metrics if x["mode"] == mode)
        tp, fn, tn, fp, uf, un = [
            lab.count(tuple(k))
            for k in ("11", "10", "00", "01", ("1", "unknown"), ("0", "unknown"))
        ]
        n = 23 - uf - un
        check(
            [
                int(rec[k])
                for k in ("tp", "fn", "tn", "fp", "unknown_fall", "unknown_adl", "known", "total")
            ]
            == [tp, fn, tn, fp, uf, un, n, 23],
            "Confusion",
        )
        for k, value in {
            "accuracy": (tp + tn) / 23,
            "accuracy_binary": (tp + tn) / n,
            "recall": tp / 15,
            "precision": tp / (tp + fp),
            "recall_binary": tp / (15 - uf),
            "f1": 2 * tp / (15 + tp + fp),
            "f1_binary": 2 * tp / (15 - uf + tp + fp),
            "fps": frames / times,
        }.items():
            check(near(rec[k], value), "Independent metric " + k)
    return len(windows), len(events)


def main():
    verify_capture()
    check(
        sha256(LOCK) == "fed7039e55159c2f1deda4c0c309ae9f4359c25cb6bda5eb9ef2fe1be91cd80e",
        "Invalid bench pin",
    )
    refs = read(PHASE)["source_sha256"]
    verify_files({p.as_posix(): refs[p.as_posix()] for p in REF.glob("*.csv")})
    idx = read(live.RUN / "dataset-index.json")
    score = score_fn()
    windows, events = totals()
    quality, clips = table(OUT / "quality.csv"), table(OUT / "clips.csv")
    rows = []
    for sid in IDS:
        rows.extend(audit_clip(sid, score, idx, quality, clips))
        print(sid, "OK", flush=True)
    check(
        windows == sum(x["windows"] for x in rows) and events == sum(x["events"] for x in rows),
        "Event join",
    )
    result = dict(
        clips=len(rows),
        **{
            k: sum(x[k] for x in rows)
            for k in ("raw", "frames", "windows", "valid", "features", "events", "visible")
        },
        six_previous=len({x["sid"] for x in rows if x["old_pose"]}),
        maximum_error={
            k: max(x[k] for x in rows if x[k] is not None)
            for k in rows[0]
            if k.startswith("old_") and k != "old_pose" or k == "cpu_abs"
        },
    )
    csv_new(DOC / "checks.csv", rows)
    save(DOC / "verified.json", result)
    print(result)


if __name__ == "__main__":
    main()

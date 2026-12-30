"""Independent and read-only by default. No torch or model calls. Run at repository root."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from scripts.verify_frozen_shoulder import (
    check,
    check_counts,
    groups,
    num,
    read,
    rows,
    sha,
    verify_stream,
)

TAG = "ur-kinematic-ablation-test-20261222-001"
OUT = Path("outputs") / TAG
QA = Path("docs/validation") / TAG
CACHE = Path("data/cache") / TAG
WIDE = Path("outputs/ur-isotropic-wide-test-20261012-001")
COMBO = Path("outputs/ur-wide-shoulder-test-20261219-001")
SEAL = "98bcc16e828e60a54396e60ffa1ec4478a2c581513c482cd448617f40bfe50fe"
T = 0.5594862699508667
TAU = {"wide": 0.5341113805770874, "shoulder": 0.18564587694466197}
MODES = ("wide", "ae612", "combo")
PARTS = ("stgcn", "displacement", "speed", "horizontal_spread", "vertical_spread")


def verify_hashes(manifest):
    for path, digest in manifest.items():
        check(sha(Path(path)) == digest, path)


def source_check():
    check(sha(OUT / "lock.json") == SEAL, "Unexpected lock")
    lock = read(OUT / "lock.json")
    start, done = read(OUT / "started.json"), read(OUT / "completed.json")
    check(
        lock["locked_utc"] < start["start_utc"] < done["end_utc"]
        and start["lock_sha256"] == done["lock_sha256"] == SEAL
        and start["test_passes"] == done["test_passes"] == lock["authorized_passes"] == 1
        and done["n_sequences"] == 23
        and lock["threshold"] == T
        and len(done["files"]) == 47
        and read(Path(lock["calibration"]))["chosen"]["threshold"] == T,
        "Wrong execution contract",
    )
    for manifest in [
        lock["code"],
        lock["protected"],
        read(QA / "seal.json"),
        done["files"],
        read(OUT / "result-hashes.json"),
    ]:
        verify_hashes(manifest)
    index = read(Path(lock["source_index"]))
    parent = read(Path("runs") / lock["source"] / "dataset-index.json")
    check(
        index["split_manifest"] == parent["split_manifest"]
        and lock["test"]
        == [s for s in index["split_manifest"]["sequences"] if s["split"] == "test"]
        and all(
            parent["sequences"][s["sequence_id"]]["status"] == "not_prepared" for s in lock["test"]
        ),
        "Changed training scope",
    )
    return lock, index


def motion_check(windows, heights, kept):
    def weights(a, b):
        c = np.clip(a[:, :, 2], 0, 1) * np.clip(b[:, :, 2], 0, 1)
        return c / c.sum(1)[:, None]

    def mean(w, x):
        return np.einsum("ij,ij->i", w, x)

    def spread(w, x):
        return np.sqrt(mean(w, (x - mean(w, x)[:, None]) ** 2))

    motion = []
    for i in range(5, 30):
        start, lag, now = windows[:, 0], windows[:, i - 5], windows[:, i]
        a, b = weights(start, now), weights(lag, now)
        dy = mean(a, now[:, :, 1] - start[:, :, 1])
        speed = mean(b, now[:, :, 1] - lag[:, :, 1]) * 6
        change = [spread(a, now[:, :, k]) - spread(a, start[:, :, k]) for k in [0, 1]]
        motion.append(np.stack((dy, speed, *change), axis=1) / heights[:, None])
    independent = np.stack(motion, axis=1).reshape(len(windows), 100)
    np.testing.assert_allclose(kept, independent, rtol=1e-6, atol=1e-7)
    return float(np.abs(independent - kept).max())


def reconstruct_saved(sid, entry, clip, scaler):
    f, p = Path(entry["feature_path"]), Path(entry["pose_path"])
    pose, meta = read(p.with_suffix(".json")), read(f.with_suffix(".json"))
    check(
        pose["split"] == meta["split"] == clip["split"] == "test"
        and pose["source_hash"]
        == meta["source_hash"]
        == clip["source_hash"]
        == entry["source_hash"]
        and pose["sequence_id"] == meta["sequence_id"] == clip["summary"]["sequence_id"] == sid,
        sid,
    )
    with np.load(f, allow_pickle=False) as z:
        base = z["features"]
    with np.load(p, allow_pickle=False) as z:
        pts = z["keypoints"].astype(np.float64)
    array = CACHE / (sid + ".npz")
    check(sha(array) == clip["array_sha256"] and clip["lock_sha256"] == SEAL, sid)
    with np.load(array, allow_pickle=False) as z:
        x, y = z["features"], z["reconstruction"]
    check(
        x.shape == y.shape == (len(base), 612)
        and np.array_equal(x[:, :512], base)
        and x.dtype == y.dtype == np.float32
        and np.isfinite(y).all(),
        sid,
    )
    frames = pose["frames"]
    ts = np.array([fr["timestamp_ms"] for fr in frames])
    ticks = ts[0] + np.arange(entry["n_samples"]) * (1000 / 30)
    latest = np.searchsorted(ts, ticks + 1e-7, side="right") - 1
    tracks, good = {}, {}
    for tick, (n, d) in enumerate(zip(latest, clip["display"], strict=True)):
        frame = frames[n]
        check(
            d["sample_index"] == tick
            and ticks[tick] == d["timestamp_ms"]
            and d["source_frame_id"] == frame["source_frame_id"],
            (sid, tick),
        )
        if (
            not frame["source_missing"]
            and ticks[tick] - ts[n] <= max(50, 1000 / (frame["source_fps"] or 30)) + 1e-7
        ):
            for a in frame["pose_indices"]:
                tr = pose["poses"][a]["track_id"]
                check((tr, tick) not in tracks, (sid, tick))
                tracks[tr, tick] = a
                good[tr, tick] = int(np.count_nonzero(pts[a, :, 2] >= 0.2))
        check(
            d["good_tracks"] == sorted(t for (t, i), g in good.items() if i == tick and g >= 9),
            (sid, tick),
        )
    orig = {(q["sample_index"], q["track_id"]): q for q in meta["records"]}
    check(len(orig) == len(clip["windows"]), sid)
    order = [None] * len(x)
    for w in clip["windows"]:
        tr, j = w["track_id"], w["sample_index"]
        q = orig.pop((j, tr))
        check(
            all(
                q[k] == w[k]
                for k in (
                    "row_index",
                    "available_at_ms",
                    "window_id",
                    "quality",
                    "start_ms",
                    "end_ms",
                )
            )
            and w["available_at_ms"] == ticks[j]
            and w["start_ms"] == ticks[j - 29],
            sid,
        )
        if w["row_index"] is not None:
            check(w["quality"] == "valid" and order[w["row_index"]] is None, sid)
            order[w["row_index"]] = [tracks[tr, i] for i in range(j - 29, j + 1)]
    win = pts[order]
    check(
        (
            np.count_nonzero(np.count_nonzero(win[:, :, :, 2] >= 0.2, axis=2) >= 9, axis=1) >= 24
        ).all(),
        sid,
    )
    heights = np.asarray([pose["poses"][a[-1]]["frame_size_wh"][1] for a in order])
    delta = motion_check(win, heights, x[:, 512:])
    z = ((x - scaler["mean"]) / scaler["scale"]).astype(np.float32)
    err = (z.astype(np.float64) - y) ** 2
    score = err.mean(axis=1)
    contribution = (
        np.column_stack((err[:, :512].sum(1), err[:, 512:].reshape(-1, 25, 4).sum(1))) / 612
    )
    source = np.asarray(
        [
            w["raw_score"]
            for w in sorted(
                (w for w in clip["windows"] if w["row_index"] is not None),
                key=lambda w: w["row_index"],
            )
        ]
    )
    np.testing.assert_allclose(score, source, rtol=1e-6, atol=1e-7)
    check(np.array_equal(score > T, source > T), "Threshold decision changed")
    return delta, float(np.max(abs(score - source))), contribution, good


def stored(part, records):
    check(len(part) == len(records), "CSV length")
    for item, row in zip(part, records, strict=True):
        check(
            {k: str(v) if v is not None else "" for k, v in item.items()} == row,
            ("CSV differs from per-sequence file", row["sequence_id"]),
        )


def check_ae(summary, windows, events, display, end, tau, wide=False):
    sid = summary["sequence_id"]
    hit = defaultdict(set)
    expect = []
    peaks = []
    streams = defaultdict(list)
    valid = set()
    for w in windows:
        streams[w["track_id"]].append(w)
    for tr, stream in streams.items():
        run = None
        last = None
        recent = []
        for w in stream:
            t = float(w["available_at_ms"])
            j = int(w["sample_index"])
            score = num(w["raw_score"])
            if last is not None and last + 1 != j:
                check(last < j, sid)
                if run is not None:
                    expect.append((*run, t, "time_gap"))
                    run = None
                recent = []
            last = j
            if score is not None:
                valid.add(j)
                recent = (recent + [score])[-3:]
            else:
                recent = []
            k = min(recent) if len(recent) == 3 else None
            if k is not None:
                peaks.append(k)
            alarm = k is not None and k > tau
            state = (
                "suspected_fall"
                if alarm
                else "normal"
                if k is not None
                else "warming_up"
                if score is not None
                else "unknown"
            )
            check(k == num(w["event_score"]) and w["state"] == state, (sid, j))
            if alarm:
                hit[j].add(int(tr))
                if run is None:
                    run = [tr, t, t, score]
                run[2] = t
                run[3] = max(run[3], score)
            elif run is not None:
                expect.append((*run, t, w["reason"] if score is None else "low_score"))
                run = None
        if run is not None:
            expect.append((*run, end, "sequence_end"))
    observed = [
        (
            r["track_id"],
            float(r["confirmed_start_ms"]),
            float(r["last_active_ms"]),
            float(r["peak_score"]),
            float(r["end_ms"]),
            r["end_reason"],
        )
        for r in events
    ]
    check(sorted(observed) == sorted(expect), (sid, "events"))
    peak = max(peaks, default=None)
    check(
        num(summary["sequence_score"]) == peak
        and int(summary["n_valid_endpoints"]) == len(valid)
        and summary["prediction"] == ("" if peak is None else str(int(peak > tau)))
        and min((a[1] for a in expect), default=None) == num(summary["first_alarm_ms"]),
        sid,
    )
    visible = []
    for d in display:
        i = int(d["sample_index"])
        active = hit.get(i, set())
        if not wide:
            check(set(json.loads(d["active_tracks"])) == active, (sid, i))
        shown = active.intersection(json.loads(d["good_tracks"]))
        check(
            set(json.loads(d["wide_visible_tracks" if wide else "visible_tracks"])) == shown,
            (sid, i),
        )
        if shown:
            visible.append(float(d["timestamp_ms"]))
    if not wide:
        check(
            len(visible) == int(summary["visible_ticks"])
            and (visible[0] if visible else None) == num(summary["first_visible_ms"]),
            sid,
        )
    return visible[0] if visible else None


def seconds(ms):
    return None if ms is None else ms / 1000


def delta(a, b):
    return a - b if a is not None and b is not None else None


def paired(videos, ref, field):
    pairs = [
        r[f"delta_{ref}_{field}"]
        for r in videos
        if r["ae612"] == r[ref] == "TP" and r[f"delta_{ref}_{field}"] is not None
    ]
    return {
        "n": len(pairs),
        "earlier": sum(v < 0 for v in pairs),
        "equal": pairs.count(0.0),
        "later": sum(v > 0 for v in pairs),
        "median_delta_s": median(pairs) if pairs else None,
    }


def describe(windows, contribution, good, grid):
    valid = [w for w in windows if w["raw_score"] is not None]
    by_tick = {(w["track_id"], w["sample_index"]): w for w in windows}
    peak = max((w for w in valid if w["event_score"] is not None), key=lambda w: w["event_score"])
    over = [w for w in valid if w["raw_score"] > T]
    first = next((w for w in valid if w["state"] == "suspected_fall"), None)
    tr, j = peak["track_id"], peak["sample_index"]
    triplet = [by_tick[tr, i] for i in range(j - 2, j + 1)]
    items = contribution[[w["row_index"] for w in triplet]].mean(0)
    last = valid[-1]
    following = by_tick.get((last["track_id"], last["sample_index"] + 1))
    detail = {
        "k3_peak": peak["event_score"],
        "peak_over_tau": peak["event_score"] / T,
        "peak_s": seconds(peak["available_at_ms"]),
        "peak_track": tr,
        "peak_scores": " ".join(str(w["raw_score"]) for w in triplet),
        "raw_max": max(w["raw_score"] for w in valid),
        "raw_over": len(over),
        "over_s": " ".join(f"{seconds(w['available_at_ms']):.4f}" for w in over),
        "last_valid_s": seconds(last["available_at_ms"]),
        "next_quality": following["quality"] if following else "end_or_absent",
        "first_event_good_joints": good[first["track_id"], first["sample_index"]]
        if first
        else None,
        "first_event_source_frame": grid[first["sample_index"]]["source_frame_id"]
        if first
        else None,
    }
    detail.update(
        {name + "_fraction": float(v / items.sum()) for name, v in zip(PARTS, items, strict=True)}
    )
    return detail


def audit():
    lock, index = source_check()
    ids = [s["sequence_id"] for s in lock["test"]]
    check(len(set(ids)) == len(ids) == 23, "Cohort")
    paths = dict(zip(MODES, (WIDE, OUT, COMBO), strict=True))
    data = {}
    report = {
        "lock": SEAL,
        "old_hashes": len(lock["protected"]),
        "n_scores": 0,
        "motion_max_abs": 0.0,
        "mse_max_abs": 0.0,
        "threshold_mismatches": 0,
        "models": {},
    }
    for key, p in paths.items():
        seq = rows(p / "sequence-results.csv")
        check([q["sequence_id"] for q in seq] == ids, key)
        met = read(p / "metrics.json")
        check(met["split_hash"] == lock["split_hash"], "Split")
        matrix = check_counts(seq, met)
        grids = groups(rows((COMBO if key == "wide" else p) / "display-grid.csv"))
        events = groups(rows(p / "events.csv"))
        ww = groups(rows(p / "window-results.csv"))
        check(set(ww) == set(grids) == set(ids) and set(events) <= set(ids), key)
        data[key] = {
            s["sequence_id"]: (
                s,
                ww[s["sequence_id"]],
                events[s["sequence_id"]],
                grids[s["sequence_id"]],
            )
            for s in seq
        }
        report["models"][key] = {
            "matrix": matrix,
            "events": sum(map(len, events.values())),
            "timeline": sum(map(len, grids.values())),
            "schedule": sum(map(len, ww.values())),
            "coverage": met["window_coverage"],
            "accuracy": met["operational_accuracy"],
            "fall_f1": met["sequence_fall_f1"],
            "precision": met["sequence_fall_precision"],
            "recall": met["end_to_end_fall_recall"],
        }
    with np.load(lock["scaler"], allow_pickle=False) as z:
        scaler = dict(z)
    summary = []
    details = []
    for s in lock["test"]:
        sid = s["sequence_id"]
        entry = index["sequences"][sid]
        a, b, c = [data[k][sid] for k in MODES]
        check(
            all(
                int(m[0]["label"]) == s["label"]
                and int(m[0]["n_scheduled_endpoints"]) == len(b[3]) - 29
                for m in (a, b, c)
            ),
            sid,
        )
        clip = read(OUT / "per-sequence" / (sid + ".json"))
        stored([clip["summary"]], [b[0]])
        for records, items in zip(b[1:], ("windows", "events", "display"), strict=True):
            stored(clip[items], records)
        dm, ds, parts, good = reconstruct_saved(sid, entry, clip, scaler)
        report["n_scores"] += len(parts)
        report["motion_max_abs"] = max(dm, report["motion_max_abs"])
        report["mse_max_abs"] = max(ds, report["mse_max_abs"])
        for u, v, w in zip(a[1], b[1], c[1], strict=True):
            check(
                all(
                    u[k] == v[k] == w[k]
                    for k in (
                        "track_id",
                        "sample_index",
                        "available_at_ms",
                        "window_id",
                        "start_ms",
                        "end_ms",
                    )
                )
                and w["quality"] == v["quality"]
                and w["row_index"] == v["row_index"]
                and u["raw_score"] == w["wide_raw"]
                and u["event_score"] == w["wide_k3"]
                and bool(v["raw_score"]) == bool(u["raw_score"]),
                sid,
            )
        for v, w in zip(b[3], c[3], strict=True):
            check(
                all(
                    v[k] == w[k]
                    for k in ("source_frame_id", "sample_index", "timestamp_ms", "good_tracks")
                ),
                sid,
            )
        end = float(c[0]["source_end_ms"])
        check(end == float(b[0]["source_end_ms"]), sid)
        wide_visible = check_ae(*a, end, TAU["wide"], True)
        trial_visible = check_ae(*b, end, T)
        verify_stream(c[0], c[1], c[3], c[2], TAU)
        visible = [wide_visible, trial_visible, num(c[0]["first_current_alert_ms"])]
        record = {
            "sequence_id": sid,
            "label": s["label"],
            "valid": int(b[0]["n_valid_endpoints"]),
            "scheduled": int(b[0]["n_scheduled_endpoints"]),
            "k3_endpoints": int(b[0]["n_k3_endpoints"]),
        }
        for name, (seq, _, events, _), show in zip(MODES, (a, b, c), visible, strict=True):
            pred = seq["prediction"]
            record[name] = (
                (("TN", "FP"), ("FN", "TP"))[s["label"]][int(pred)] if pred else "unknown"
            )
            record[name + "_first_s"] = seconds(num(seq["first_alarm_ms"]))
            record[name + "_visible_s"] = seconds(show)
            record[name + "_events"] = len(events)
        for ref in ("wide", "combo"):
            for fld in ("first_s", "visible_s"):
                record[f"delta_{ref}_{fld}"] = (
                    delta(record["ae612_" + fld], record[ref + "_" + fld])
                    if record["ae612"] == record[ref] == "TP"
                    else None
                )
        check(record["ae612"] == b[0]["outcome"], sid)
        summary.append(record)
        details.append(
            {
                "sequence_id": sid,
                "wide_k3": num(a[0]["sequence_score"]),
                "combo_k3_ratio": num(c[0]["sequence_score"]),
                **describe(clip["windows"], parts, good, clip["display"]),
            }
        )
    for mode in MODES:
        report["models"][mode].update(
            visible_falls=sum(
                r["label"] == 1 and r[mode + "_visible_s"] is not None for r in summary
            ),
            visible_normals=sum(
                r["label"] == 0 and r[mode + "_visible_s"] is not None for r in summary
            ),
            repeated_ids=[r["sequence_id"] for r in summary if r[mode + "_events"] > 1],
            false_positives=[r["sequence_id"] for r in summary if r[mode] == "FP"],
            false_negatives=[r["sequence_id"] for r in summary if r[mode] == "FN"],
        )
    report["paired"] = {
        ref: {fld: paired(summary, ref, fld) for fld in ("first_s", "visible_s")}
        for ref in ("wide", "combo")
    }
    report["endpoints"] = {
        k: sum(r[k] for r in summary) for k in ("scheduled", "valid", "k3_endpoints")
    }
    return summary, details, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    videos, cases, report = audit()
    for name, records in (("comparison", videos), ("diagnostics", cases)):
        path = OUT / (name + ".csv")
        if args.record:
            with path.open("x", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        stored(records, rows(path))
    if args.record:
        with (OUT / "verification.json").open("x", encoding="utf8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    check(report == read(OUT / "verification.json"), "Changed audit")
    if (QA / "delivery.json").exists():
        verify_hashes(read(QA / "delivery.json"))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Independent and read-only by default. No torch or model calls. Run at repository root."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from scripts.verify_frozen_612 import check_ae, delta, motion_check, seconds, stored, verify_hashes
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

TAG = "ur-squared-descent-test-20261222-001"
OUT = Path("outputs") / TAG
QA = Path("docs/validation") / TAG
CACHE = Path("data/cache") / TAG
WIDE = Path("outputs/ur-isotropic-wide-test-20261012-001")
COMBO = Path("outputs/ur-wide-shoulder-test-20261219-001")
SEAL = "baff744c8389bc809dcf0540d3e42d2ff82a10b634618f210cb2103e96272cc0"
T = 0.6417872905731201
OLD = Path("outputs/ur-kinematic-ablation-test-20261222-001")
T612 = 0.5594862699508667
TAU = {"wide": 0.5341113805770874, "shoulder": 0.18564587694466197}
MODES = ("wide", "squared", "combo", "ae612")
PARTS = ("stgcn", "body", "left_down", "right_down", "mid_speed", "common_squared")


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
        boxes = z["boxes"].astype(float)
    array = CACHE / (sid + ".npz")
    check(sha(array) == clip["array_sha256"] and clip["lock_sha256"] == SEAL, sid)
    with np.load(array, allow_pickle=False) as z:
        x, y = z["features"], z["reconstruction"]
        mask = z["observed"]
        check(
            np.array_equal(mask, np.isfinite(x)) and mask[:, :612].all() and not np.isinf(x).any(),
            "Mask",
        )
    check(
        x.shape == y.shape == (len(base), 708)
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
    delta = motion_check(win, heights, x[:, 512:612])
    with np.load(Path("data/cache") / OLD.name / (sid + ".npz"), allow_pickle=False) as z:
        check(np.array_equal(x[:, :612], z["features"]), "Existing prefix")
    # Re-derive the 96 columns from the two original tracked shoulders and reference box.
    derived = np.full((len(order), 24, 4), np.nan, dtype=np.float32)
    for w in clip["windows"]:
        i = w["row_index"]
        if i is None:
            continue
        tr = w["track_id"]
        for k in range(24):
            j = w["sample_index"] - 23 + k
            b = tracks[tr, j]
            if good[tr, j] < 9 or min(pts[b, 1:3, 2]) < 0.2:
                continue
            for lag in (3, 6):
                a = tracks[tr, j - lag]
                height = boxes[a, 3] - boxes[a, 1]
                if (
                    good[tr, j - lag] < 9
                    or min(pts[a, 1:3, 2]) < 0.2
                    or height <= 0
                    or frames[latest[j - lag]]["source_frame_id"]
                    >= frames[latest[j]]["source_frame_id"]
                ):
                    continue
                dl, dr = (pts[b, 1:3, 1] - pts[a, 1:3, 1]) / height
                if lag == 6:
                    common = np.float32(max(0, min(dl, dr)))
                    derived[i, k, [0, 1, 3]] = (max(0, dl), max(0, dr), common * common)
                else:
                    derived[i, k, 2] = max(0, (dl + dr) * 5)
    np.testing.assert_array_equal(x[:, 612:], derived.reshape(len(order), 96))
    denom = mask.sum(1)
    z = ((x - scaler["mean"]) / scaler["scale"]).astype(np.float32)
    err = (z.astype(np.float64) - y) ** 2
    err[~mask] = 0
    score = err.sum(1) / denom
    contribution = (
        np.column_stack(
            (err[:, :512].sum(1), err[:, 512:612].sum(1), err[:, 612:].reshape(-1, 24, 4).sum(1))
        )
        / denom[:, None]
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


def paired(videos, ref, field):
    pairs = [
        r[f"delta_{ref}_{field}"]
        for r in videos
        if r["squared"] == r[ref] == "TP" and r[f"delta_{ref}_{field}"] is not None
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
    low = min(triplet, key=lambda w: w["raw_score"])
    low_parts = contribution[low["row_index"]]
    last = valid[-1]
    following = by_tick.get((last["track_id"], last["sample_index"] + 1))
    detail = {
        "k3_peak": peak["event_score"],
        "limiting_tick": low["sample_index"],
        "limiting_joints": good[tr, low["sample_index"]],
        "limiting_common": float(low_parts[-1]),
        "limiting_mse": float(low_parts.sum()),
        "peak_tick": j,
        "margin": peak["event_score"] - T,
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
    paths = dict(zip(MODES, (WIDE, OUT, COMBO, OLD), strict=True))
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
        a, b, c, d = [data[k][sid] for k in MODES]
        check(
            all(
                int(m[0]["label"]) == s["label"]
                and int(m[0]["n_scheduled_endpoints"]) == len(b[3]) - 29
                for m in (a, b, c, d)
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
        for u, v, w, old in zip(a[1], b[1], c[1], d[1], strict=True):
            check(
                all(
                    u[k] == v[k] == w[k] == old[k]
                    for k in (
                        "track_id",
                        "sample_index",
                        "available_at_ms",
                        "window_id",
                        "start_ms",
                        "end_ms",
                    )
                )
                and w["quality"] == v["quality"] == old["quality"]
                and w["row_index"] == v["row_index"] == old["row_index"]
                and u["raw_score"] == w["wide_raw"]
                and u["event_score"] == w["wide_k3"]
                and bool(v["raw_score"]) == bool(u["raw_score"]),
                sid,
            )
        for v, w, old in zip(b[3], c[3], d[3], strict=True):
            check(
                all(
                    v[k] == w[k] == old[k]
                    for k in ("source_frame_id", "sample_index", "timestamp_ms", "good_tracks")
                ),
                sid,
            )
        end = float(c[0]["source_end_ms"])
        check(end == float(b[0]["source_end_ms"]), sid)
        wide_visible = check_ae(*a, end, TAU["wide"], True)
        trial_visible = check_ae(*b, end, T)
        verify_stream(c[0], c[1], c[3], c[2], TAU)
        visible = [
            wide_visible,
            trial_visible,
            num(c[0]["first_current_alert_ms"]),
            check_ae(*d, end, T612),
        ]
        record = {
            "sequence_id": sid,
            "label": s["label"],
            "valid": int(b[0]["n_valid_endpoints"]),
            "scheduled": int(b[0]["n_scheduled_endpoints"]),
            "k3_endpoints": int(b[0]["n_k3_endpoints"]),
        }
        for name, (seq, _, events, _), show in zip(MODES, (a, b, c, d), visible, strict=True):
            pred = seq["prediction"]
            record[name] = (
                (("TN", "FP"), ("FN", "TP"))[s["label"]][int(pred)] if pred else "unknown"
            )
            record[name + "_first_s"] = seconds(num(seq["first_alarm_ms"]))
            record[name + "_visible_s"] = seconds(show)
            record[name + "_events"] = len(events)
        for ref in ("wide", "combo", "ae612"):
            for fld in ("first_s", "visible_s"):
                record[f"delta_{ref}_{fld}"] = (
                    delta(record["squared_" + fld], record[ref + "_" + fld])
                    if record["squared"] == record[ref] == "TP"
                    else None
                )
        check(record["squared"] == b[0]["outcome"] and record["ae612"] == d[0]["outcome"], sid)
        summary.append(record)
        details.append(
            {
                "sequence_id": sid,
                "wide_k3": num(a[0]["sequence_score"]),
                "ae612_k3": num(d[0]["sequence_score"]),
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
        for ref in ("wide", "combo", "ae612")
    }
    report["endpoints"] = {
        k: sum(r[k] for r in summary) for k in ("scheduled", "valid", "k3_endpoints")
    }
    check(report["n_scores"] == 2133, "Legal windows")
    check(len(summary) == 23 and len(details) == 23, "Missing rows")
    archive = {v["sequence_id"]: v for v in rows(OLD / "comparison.csv")}
    for record in summary:
        old = archive[record["sequence_id"]]
        for mode in ("wide", "ae612", "combo"):
            for suffix in ("", "_events", "_first_s", "_visible_s"):
                q = mode + suffix
                check(
                    old[q] == ("" if record[q] is None else str(record[q])),
                    "Paired prior comparison",
                )
    for x in ("valid", "scheduled", "k3_endpoints"):
        want = report["endpoints"][x]
        check(
            want
            == read(OUT / "metrics.json")[
                {
                    "valid": "n_valid_endpoints",
                    "scheduled": "n_scheduled_endpoints",
                    "k3_endpoints": "n_k3_endpoints",
                }[x]
            ],
            "Totals",
        )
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

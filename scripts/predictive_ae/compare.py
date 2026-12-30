"""Sequence-level Validation only. Reuse Wide's untouched official CSV."""

import json
import statistics
from collections import defaultdict

import numpy as np
import torch

from fall_detect.data.cache import load_pose_cache
from fall_detect.detection.events import score_sequence
from fall_detect.evaluation.metrics import sequence_metrics
from fall_detect.skeleton.windows import CausalResampler
from fall_detect.training.experiment import cache_for, choose_threshold
from fall_detect.training.scaler import FeatureScaler
from fall_detect.visualization.cached_replay import CachedDisplayReplay

from .fit import paired, reload_model, setup
from .protocol import (
    HUMAN,
    METHOD,
    OUT,
    PHASE,
    RECIPE,
    REF,
    RUN,
    SPEC,
    SPLIT,
    WIDE,
    check,
    csv_new,
    hashes,
    read,
    save,
    scoped,
    sources,
    table,
    verify_files,
    verify_lock,
)


def ref_scores(index):
    data = {}
    saved = defaultdict(list)
    for r in table(REF / "windows.csv"):
        saved[r["sequence_id"]].append(r)
    for s in sources(index, "validation", False):
        sid = s["sequence_id"]
        c = cache_for(index, sid)
        scores = np.full(len(c.features), np.nan)
        for a, b in zip(
            sorted(c.records, key=lambda z: (z.sample_index, z.track_id or -1)),
            saved[sid],
            strict=True,
        ):
            check(
                str(a.track_id if a.track_id is not None else "") == b["track_id"]
                and a.sample_index == int(b["sample_index"])
                and a.available_at_ms == float(b["available_at_ms"]),
                sid,
            )
            if a.row_index is not None:
                scores[a.row_index] = float(b["raw_score"])
        check(np.isfinite(scores).all(), sid)
        data[sid] = (c, scores, s["label"])
    check(set(data) == set(saved), "Unmatched baseline videos")
    return data


def calibrate(data):
    rows = []
    for c, scores, label in data.values():
        r, _, _ = score_sequence(c, scores, 0.0)
        rows.append(
            {
                k: r[k]
                for k in (
                    "sequence_id",
                    "sequence_score",
                    "n_scheduled_endpoints",
                    "n_valid_endpoints",
                )
            }
            | {"label": label}
        )
    chosen, grid = choose_threshold(rows, SPEC["objective"])
    return {"objective": SPEC["objective"], "chosen": chosen, "candidates": grid, "input": rows}


def replay(index, sid, threshold, windows):
    r = index["sequences"][sid]
    cfg = index["preparation_config"]
    sk = cfg["skeleton"]
    expected = {
        "sequence_id": sid,
        "split": "validation",
        "source_kind": "real",
        "source_hash": r["source_hash"],
        "split_hash": SPLIT,
        "recipe_hash": RECIPE,
    }
    obs, _ = load_pose_cache(r["pose_path"], expected)
    resampler = CausalResampler(
        sk["target_fps"], sk["resampling_hold_policy"], sk["timestamp_tolerance_ms"]
    )
    engine = CachedDisplayReplay(cfg, threshold)
    grouped = defaultdict(list)
    for row in windows:
        grouped[row["sample_index"]].append(row)
    grid = []
    for frame, poses in obs:
        for sample in resampler.push(frame, poses):
            updates = grouped.pop(sample.sample_index, [])
            _, visible = engine.step(sample, updates)
            active = [w["track_id"] for w in updates if w["state"] == "suspected_fall"]
            shown = [tid for tid, v in visible.items() if v["state"] == "suspected_fall"]
            check(set(shown) <= set(active), "Unexpected hold or visibility")
            grid.append(
                {
                    "sequence_id": sid,
                    "sample_index": sample.sample_index,
                    "ms": sample.timestamp_ms,
                    "active_tracks": " ".join(map(str, sorted(active))),
                    "visible_tracks": " ".join(map(str, sorted(shown))),
                }
            )
    check(not grouped and len(grid) == r["n_samples"], "Replay timeline mismatch")
    return grid


def outcome(label, prediction):
    if prediction is None:
        return "unknown"
    return (("TN", "FP"), ("FN", "TP"))[label][prediction]


def evaluate(index, data, threshold):
    rows, windows, events, display = [], [], [], []
    for sid, (c, scores, label) in data.items():
        row, ww, ev = score_sequence(c, scores, threshold, 3)
        start = min((e["confirmed_start_ms"] for e in ev), default=None)
        # EventState appends on close. Always take earliest confirmation across all tracks.
        row.update(label=label, first_alarm_ms=start)
        grid = replay(index, sid, threshold, ww)
        vis = [tick for tick in grid if tick["visible_tracks"]]
        row.update(
            outcome=outcome(label, row["prediction"]),
            events=len(ev),
            first_visible_ms=vis[0]["ms"] if vis else None,
            visible_ticks=len(vis),
            active_ticks=sum(bool(t["active_tracks"]) for t in grid),
            n_k3_endpoints=len({w["sample_index"] for w in ww if w["event_score"] is not None}),
        )
        rows.append(row)
        windows.extend(ww)
        events.extend(ev)
        display.extend(grid)
    m = sequence_metrics(rows)
    for k in (
        "n_scheduled_endpoints",
        "n_valid_endpoints",
        "n_k3_endpoints",
        "events",
        "active_ticks",
        "visible_ticks",
    ):
        m[k] = sum(row[k] for row in rows)
    m.update(
        threshold=threshold,
        visible_videos=sum(r["first_visible_ms"] is not None for r in rows),
        display_ticks=len(display),
    )
    for k in ("FP", "FN", "unknown"):
        m[k + "_ids"] = [r["sequence_id"] for r in rows if r["outcome"] == k]
    return {"sequences": rows, "windows": windows, "events": events, "display": display}, m


def baseline(index):
    data = ref_scores(index)
    threshold = read(WIDE / "threshold.json")["threshold"]
    check(calibrate(data)["chosen"]["threshold"] == threshold, "Wide calibration mismatch")
    files, metrics = evaluate(index, data, threshold)
    for k in ("windows", "events", "sequences"):
        for r, saved in zip(files[k], table(REF / (k + ".csv")), strict=True):
            for col, v in saved.items():
                check(
                    ("" if r[col] is None else str(r[col])) == v,
                    f"{k} {r['sequence_id']} {col}: {v} vs {r[col]}",
                )
    return files, metrics


@torch.inference_mode()
def predict(index):
    device = setup()
    net = reload_model(device)
    scaler = FeatureScaler.load(RUN / "fit/scaler.npz")
    data, links = {}, []
    for s in sources(index, "validation", False):
        sid = s["sequence_id"]
        x, y, c, rows = paired(cache_for(index, sid), scaler)
        links.extend(rows)
        # Same single-window inference shape for calibration and every subsequent decision.
        a, b = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
        z = [(net(one[None]) - target).square().mean() for one, target in zip(a, b, strict=True)]
        scores = torch.stack(z).cpu().numpy() if z else np.empty(0)
        check(len(scores) == len(y) and np.isfinite(scores).all(), sid)
        data[sid] = (c, scores, s["label"])
    return data, links


def seconds(ms):
    return ms / 1000 if ms is not None else None


def delta(a, b):
    return seconds(b - a) if a is not None and b is not None else None


def timing(sid, ms, human):
    if ms is None:
        return "no_alarm"
    if sid in human:
        r = human[sid]
        lo, hi = json.loads(r["impact_bounds_ms"])
        a, b = json.loads(r["onset_bounds_ms"])
        if ms < a:
            return "before_onset"
        if ms < b:
            return "onset_uncertainty"
        if ms < lo:
            return "after_onset_before_impact"
        if ms <= hi:
            return "impact_uncertainty"
        return "after_impact"
    if sid == "fall-19":
        for name, (lo, hi) in read(PHASE)["fall19_phase_ranges_ms"].items():
            if lo <= ms <= hi:
                return "phase_" + name
        return "between_phase_samples"
    return "no_human_bounds" if sid.startswith("fall") else "false_alarm"


def comparison(ref, new):
    paired_rows = []
    human = {r["sequence_id"]: r for r in table(HUMAN / "comparisons.csv")}
    for a, b in zip(ref["sequences"], new["sequences"], strict=True):
        sid = a["sequence_id"]
        check(
            sid == b["sequence_id"] and a["n_scheduled_endpoints"] == b["n_scheduled_endpoints"],
            sid,
        )
        r = {
            "sequence_id": sid,
            "label": a["label"],
            "wide": a["outcome"],
            "predictive": b["outcome"],
            "wide_s": seconds(a["first_alarm_ms"]),
            "predictive_s": seconds(b["first_alarm_ms"]),
            "delta_s": delta(a["first_alarm_ms"], b["first_alarm_ms"]),
            "wide_visible_s": seconds(a["first_visible_ms"]),
            "predictive_visible_s": seconds(b["first_visible_ms"]),
            "visible_delta_s": delta(a["first_visible_ms"], b["first_visible_ms"]),
            "scheduled": a["n_scheduled_endpoints"],
        }
        for prefix, row in [("wide", a), ("predictive", b)]:
            for k in [
                "n_valid_endpoints",
                "n_k3_endpoints",
                "sequence_score",
                "events",
                "active_ticks",
                "visible_ticks",
            ]:
                r[prefix + "_" + k] = row[k]
            r[prefix + "_timing"] = timing(sid, row["first_alarm_ms"], human)
            r[prefix + "_visible_timing"] = timing(sid, row["first_visible_ms"], human)
        paired_rows.append(r)
    return sorted(paired_rows, key=lambda r: r["sequence_id"])


def stats(rows, key):
    dt = [r[key] for r in rows if r["wide"] == r["predictive"] == "TP" and r[key] is not None]
    return {
        "both_tp_with_times": len(dt),
        "earlier": sum(v < 0 for v in dt),
        "same": dt.count(0.0),
        "later": sum(v > 0 for v in dt),
        "median_s": statistics.median(dt) if dt else None,
    }


def main():
    check(not OUT.exists(), "Already evaluated, no overwrite")
    verify_lock()
    verify_files(read(RUN / "fit-hashes.json"))
    index = scoped()
    ref, wm = baseline(index)
    data, links = predict(index)
    cal = calibrate(data)
    new, pm = evaluate(index, data, cal["chosen"]["threshold"])
    rows = comparison(ref, new)
    summary = {
        "method": METHOD,
        "wide": wm,
        "predictive": pm,
        "timing": stats(rows, "delta_s"),
        "visibility": stats(rows, "visible_delta_s"),
        "test_evaluated": False,
        "formal_demo_changed": False,
    }
    OUT.mkdir(exist_ok=False, parents=True)
    csv_new(OUT / "validation-pairs.csv", links)
    csv_new(OUT / "comparison.csv", rows)
    save(OUT / "calibration.json", cal)
    for name, files in (("wide", ref), ("predictive", new)):
        for stem, values in files.items():
            keys = list(ref[stem][0])
            csv_new(OUT / f"{name}-{stem}.csv", values, keys)
    save(OUT / "summary.json", summary)
    verify_lock()
    save(OUT / "result-hashes.json", hashes([RUN / "fit-hashes.json", *OUT.iterdir()]))
    for k in ("wide", "predictive"):
        print(
            k,
            {
                i: summary[k][i]
                for i in (
                    "TP",
                    "TN",
                    "FP_ids",
                    "FN_ids",
                    "unknown_ids",
                    "threshold",
                    "n_valid_endpoints",
                    "events",
                    "visible_videos",
                )
            },
        )
    print(summary["timing"], summary["visibility"])


if __name__ == "__main__":
    main()

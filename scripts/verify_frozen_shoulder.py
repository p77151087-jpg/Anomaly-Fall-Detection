"""Read-only verification of one completed assessment. No model imports or inference."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = "ur-wide-shoulder-test-20261219-001"
OUT = ROOT / "outputs" / TAG
QA = ROOT / "docs/validation" / TAG
ALERT = "suspected_fall"


def check(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def num(s):
    return None if s in ("", None) else float(s)


def equal(x, y):
    if num(x) is None or num(y) is None:
        return num(x) is num(y)
    return math.isclose(num(x), num(y), abs_tol=1e-10, rel_tol=1e-10)


def check_counts(results, metrics):
    counts = Counter((r["label"], r["prediction"]) for r in results)
    matrix = [[counts[y, p] for p in ("0", "1", "")] for y in ("0", "1")]
    (tn, fp, ua), (fn, tp, uf) = matrix
    n = tp + fp + tn + fn
    expected = {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "n_evaluable": n,
        "n_total": n + ua + uf,
        "n_unknown": ua + uf,
        "sequence_accuracy": (tp + tn) / n,
        "operational_accuracy": (tp + tn) / len(results),
        "sequence_fall_f1": 2 * tp / (2 * tp + fp + fn),
        "sequence_fall_precision": tp / (tp + fp),
        "sequence_fall_recall": tp / (tp + fn),
        "end_to_end_fall_recall": tp / (tp + fn + uf),
        "sequence_coverage": n / len(results),
    }
    for k, v in expected.items():
        check(equal(v, metrics[k]), k)
    check(matrix == metrics["outcomes_with_unknown"], matrix)
    for label, name in [(None, None), ("1", "Fall"), ("0", "ADL")]:
        selected = [s for s in results if label is None or s["label"] == label]
        correct = sum(int(s["n_valid_endpoints"]) for s in selected)
        total = sum(int(s["n_scheduled_endpoints"]) for s in selected)
        record = metrics if name is None else metrics["by_class"][name]
        check(equal(correct / total, record["window_coverage"]), name)
    return matrix


def verify_stream(seq, windows, display, events, thresholds):
    sid = seq["sequence_id"]
    per_track = defaultdict(list)
    grid = {int(x["sample_index"]): x for x in display}
    check(len(display) == len(grid) == int(seq["n_samples"]), sid)
    visible = defaultdict(set)
    valid = set()
    for row in windows:
        idx = int(row["sample_index"])
        check(
            row["source_frame_id"] == grid[idx]["source_frame_id"]
            and row["available_at_ms"] == row["end_ms"] == grid[idx]["timestamp_ms"],
            row,
        )
        check((row["quality"] == "valid") == bool(row["wide_raw"]), row)
        if row["wide_raw"]:
            valid.add(idx)
        if row["shoulder_raw"]:
            check(
                row["wide_raw"]
                and row["reference_source_frame_id"] == grid[idx - 6]["source_frame_id"]
                and int(row["source_frame_id"]) > int(row["reference_source_frame_id"]),
                row,
            )
        per_track[row["track_id"]].append(row)
    check(
        len(valid) == int(seq["n_valid_endpoints"])
        and {int(r["sample_index"]) for r in windows} == set(range(29, len(grid)))
        and len(grid) - 29 == int(seq["n_scheduled_endpoints"]),
        sid,
    )
    expected = []
    peaks = []
    for track, stream in per_track.items():
        active = None
        last_idx = -1
        for j, row in enumerate(stream):
            idx = int(row["sample_index"])
            check(idx > last_idx, sid)
            t = float(row["available_at_ms"])
            recent = stream[max(0, j - 2) : j + 1]
            ratios = []
            raw = []
            for name, tau in thresholds.items():
                triplet = [num(s[name + "_raw"]) for s in recent]
                contiguous = len(triplet) == 3 and int(recent[0]["sample_index"]) == idx - 2
                k = min(triplet) if contiguous and None not in triplet else None
                check(equal(k, row[name + "_k3"]), (sid, idx, name))
                if k is not None:
                    ratios.append(k / tau)
                if triplet[-1] is not None:
                    raw.append(triplet[-1] / tau)
                check(
                    (k is not None and k > tau) == (row[name + "_state"] == ALERT), (sid, idx, name)
                )
            ratio = max(ratios, default=None)
            hit = ratio is not None and ratio > 1
            check(
                equal(ratio, row["event_score"])
                and equal(ratio, row["combined_k3_ratio"])
                and equal(max(raw, default=None), row["raw_score"]),
                row,
            )
            check((row["state"] == ALERT) == hit and row["state"] == row["combined_state"], row)
            if ratio is not None:
                peaks.append(ratio)
            if active is not None and (not hit or last_idx != idx - 1):
                why = (
                    "time_gap"
                    if last_idx != idx - 1
                    else (row["wide_reason"] or row["shoulder_reason"] or "low_score")
                )
                expected.append((*active, t, why))
                active = None
            last_idx = idx
            if hit:
                if active is None:
                    active = [track, t, t, ratio]
                active[2] = t
                active[3] = max(active[3], ratio)
                if int(track) in json.loads(grid[idx]["good_tracks"]):
                    visible[idx].add(int(track))
        if active is not None:
            expected.append((*active, float(seq["source_end_ms"]), "sequence_end"))
    check(len(expected) == len(events) == int(seq["event_count"]), sid)
    for want, e in zip(
        sorted(expected),
        sorted(events, key=lambda r: (r["track_id"], float(r["confirmed_start_ms"]))),
        strict=True,
    ):
        check(
            want[0] == e["track_id"]
            and want[-1] == e["end_reason"]
            and all(
                equal(value, e[key])
                for value, key in zip(
                    want[1:5],
                    ["confirmed_start_ms", "last_active_ms", "peak_score", "end_ms"],
                    strict=True,
                )
            ),
            (want, e),
        )
    peak = max(peaks, default=None)
    check(
        equal(peak, seq["sequence_score"])
        and seq["prediction"] == ("" if peak is None else str(int(peak > 1))),
        sid,
    )
    check(equal(min((e[1] for e in expected), default=None), seq["first_alarm_ms"]), sid)
    for i, d in grid.items():
        check(set(json.loads(d["visible_tracks"])) == visible.get(i, set()), (sid, i))
    check(
        len(visible) == int(seq["current_alert_frames"])
        and equal(
            grid[min(visible)]["timestamp_ms"] if visible else None, seq["first_current_alert_ms"]
        ),
        sid,
    )


def groups(data):
    grouped = defaultdict(list)
    for r in data:
        grouped[r["sequence_id"]].append(r)
    return grouped


def main():
    lock = read(OUT / "lock.json")
    digest = sha(OUT / "lock.json")
    completed = read(OUT / "completed.json")
    check(
        digest
        == read(QA / "lock-sha256.json")["sha256"]
        == completed["lock_sha256"]
        == read(OUT / "started.json")["lock_sha256"],
        "seal",
    )
    for base, hashes in [(ROOT, lock["source_sha256"]), (OUT, completed["files"])]:
        for name, expected in hashes.items():
            check(sha(base / name) == expected, name)
    old = ROOT / lock["old_wide_test"]
    results = rows(OUT / "sequence-results.csv")
    archived = rows(old / "sequence-results.csv")
    metrics = read(OUT / "metrics.json")
    prev = read(old / "metrics.json")
    check(
        metrics["split_hash"] == prev["split_hash"] == lock["split_hash"]
        and metrics["recipe_hash"] == prev["recipe_hash"] == lock["recipe_hash"]
        and metrics["artifact_hashes"] == prev["artifact_hashes"] == lock["run_hashes"],
        "run",
    )
    ids = {s["sequence_id"]: str(s["label"]) for s in lock["test"] if s["split"] == "test"}
    check(
        len(ids) == len(archived) == len(results) == 23
        and completed["ae_inferences_by_sequence"] == dict.fromkeys(ids, 1),
        "23 videos",
    )
    for rows_ in (archived, results):
        check({r["sequence_id"]: r["label"] for r in rows_} == ids, "protocol")
    new = check_counts(results, metrics)
    before = check_counts(archived, prev)
    check(
        [
            [int(r[c]) for c in ("normal", "suspected_fall", "unknown")]
            for r in rows(OUT / "outcomes-with-unknown.csv")
        ]
        == new,
        "matrix",
    )
    windows = rows(OUT / "window-results.csv")
    old_windows = rows(old / "window-results.csv")

    def key(r):
        return r["sequence_id"], r["track_id"], r["sample_index"]

    previous = {key(w): w for w in old_windows}
    check(
        len(previous) == len(old_windows) == len(windows) == len({key(w) for w in windows}),
        "window count",
    )
    max_delta = 0
    changed = 0
    for w in windows:
        original = previous[key(w)]
        check(
            all(
                w[k] == original[k] for k in ("window_id", "start_ms", "end_ms", "available_at_ms")
            ),
            key(w),
        )
        for k, v in [("wide_raw", "raw_score"), ("wide_k3", "event_score")]:
            check(bool(w[k]) == bool(original[v]), "missing")
            if w[k]:
                max_delta = max(max_delta, abs(float(w[k]) - float(original[v])))
        changed += int(w["wide_state"] != original["state"])
    sets = [groups(x) for x in (windows, rows(OUT / "display-grid.csv"), rows(OUT / "events.csv"))]
    check(all(set(g) <= set(ids) for g in sets), "extra sequence")
    thresholds = {
        "wide": lock["branch"]["wide_threshold"],
        "shoulder": lock["branch"]["shoulder_threshold"],
    }
    old_rows = {x["sequence_id"]: x for x in archived}
    different = []
    for r in results:
        sid = r["sequence_id"]
        verify_stream(r, *(g[sid] for g in sets), thresholds)
        old_row = old_rows[sid]
        if r["wide_prediction"] != old_row["prediction"] or not equal(
            r["wide_first_alarm_ms"], old_row["first_alarm_ms"]
        ):
            different.append(sid)
        check(all(r[k] == old_row[k] for k in ("n_valid_endpoints", "n_scheduled_endpoints")), sid)
    old_events = rows(old / "events.csv")
    ae_events = rows(OUT / "wide-events.csv")
    same_events = [{k: v for k, v in e.items() if k != "peak_score"} for e in ae_events] == [
        {k: v for k, v in e.items() if k != "peak_score"} for e in old_events
    ]
    return {
        "verified": True,
        "test_forward_passes_in_verifier": 0,
        "videos": len(results),
        "windows": len(windows),
        "events": sum(map(len, sets[2].values())),
        "display_grid": sum(map(len, sets[1].values())),
        "wide_2x3": before,
        "combined_2x3": new,
        "max_wide_score_delta": max_delta,
        "changed_wide_window_states": changed,
        "changed_wide_predictions_or_first_times": different,
        "same_wide_event_intervals_and_reasons": same_events,
        "source_hashes": len(lock["source_sha256"]),
        "output_hashes": len(completed["files"]),
    }


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False))

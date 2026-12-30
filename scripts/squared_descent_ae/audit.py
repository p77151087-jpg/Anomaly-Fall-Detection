"""Independent pose reconstruction, masked MSE and per-track event audit."""

import math
import statistics
import sys
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch

from scripts.kinematic_ablation.audit import observations
from scripts.kinematic_ae.audit import network
from scripts.predictive_ae.audit import (
    best_cutoff,
    good_tracks,
    grouped,
    maybe,
    recompute,
    summary_check,
)
from scripts.predictive_ae.protocol import (
    check,
    csv_new,
    hashes,
    read,
    save,
    sha256,
    table,
    verify_files,
)
from scripts.shoulder_input_ae.audit import event_rows
from scripts.shoulder_input_ae.audit import independent as original_input

from .experiment import (
    CACHE,
    FIT,
    METHOD,
    OUT,
    PLAN,
    QA,
    RECIPE,
    RUN,
    SRC,
    TEST,
    check_cache,
    ref,
    setup,
)
from .replay import DEST

REPORT = Path("docs/ur-squared-descent-ae-20261222.md")
SEAL = QA / "delivery.json"
PIN = "100df319e68b3cb1fece6ca5a7ac1f4edd65a56d413bc0a674dc232f4d19c8e5"


def independent(sid, entry, wide, prefix):
    signed = original_input(sid, entry, wide, prefix)
    # Independent reconstruction of the signed values uses pose arrays and time pairs.
    expected = signed.copy()
    for j in range(24):
        for k in range(612 + 4 * j, 615 + 4 * j):
            expected[signed[:, k] < 0, k] = 0
    with np.load(ref.CACHE / (sid + ".npz"), allow_pickle=False) as f:
        check(
            np.array_equal(expected, f["observations"], equal_nan=True),
            "Directional reconstruction",
        )
    changed = 0
    for col in range(615, 708, 4):
        y = signed[:, col].copy()
        ok = np.isfinite(y)
        expected[ok, col] = y[ok] * y[ok]
        changed += int((expected[ok, col] != y[ok]).sum())
    path = CACHE / (sid + ".npz")
    side = read(path.with_suffix(".json"))
    parent = ref.CACHE / (sid + ".json")
    with np.load(path, allow_pickle=False) as z:
        check(
            np.array_equal(expected, z["observations"], equal_nan=True)
            and np.array_equal(np.isfinite(signed), z["observed"]),
            "Directional inputs or missing values",
        )
    check(
        side["recipe"] == RECIPE
        and side["sequence_id"] == sid
        and side["split"] == read(parent)["split"]
        and side["pose_sha"] == read(parent)["pose_sha"]
        and side["sha256"] == sha256(path)
        and side["parent_sha"] == sha256(parent)
        and side["records"] == read(parent)["records"]
        and side["changed_d"] == changed
        and side["observed_d"] == int(np.isfinite(signed[:, 615::4]).sum())
        and side["masked"] == int(np.isnan(expected).sum()),
        "Observation lineage",
    )
    return expected


def fit_audit(data, train, normal):
    train_data = np.concatenate([data[k] for k in train]).astype(np.float64)
    mean = np.nanmean(train_data, axis=0)
    sd = np.nanstd(train_data, axis=0)
    sd[sd == 0] = 1.0
    with np.load(FIT / "scaler.npz") as f:
        check(
            np.array_equal(mean, f["mean"])
            and np.array_equal(sd, f["scale"])
            and np.array_equal(np.isfinite(train_data).sum(0), f["train_observed"]),
            "Independent Train-only scaler",
        )
    cfg = read(FIT / "training.json")
    start = read(FIT / "start.json")
    check(
        start["lock"] == PIN and start["cache"] == sha256(RUN / "cache-hashes.json"),
        "Training sources",
    )
    for key, ids in [("train", train), ("validation_adl", normal)]:
        check(cfg[key] == start[key] == {s: len(data[s]) for s in ids}, "Selection set")
    ck = torch.load(FIT / "model.pt", map_location="cuda", weights_only=True)
    check(
        ck["recipe"] == RECIPE
        and ck["method"] == METHOD
        and ck["shape"] == [708, 256, 64, 256, 708],
        "Model",
    )
    hist = table(FIT / "training-history.csv")
    samples = np.load(FIT / "train-indices.npy", allow_pickle=False)
    check(
        samples.shape == (len(hist), len(train_data))
        and samples.min() >= 0
        and samples.max() < len(train_data),
        "Sampler",
    )
    original = np.load(ref.ref.FIT / "train-indices.npy", allow_pickle=False)
    n = min(len(original), len(samples))
    check(
        np.array_equal(original[:n], samples[:n]) and cfg["matched_signed_epochs"] == n,
        "Signed sampler",
    )
    previous = np.load(ref.FIT / "train-indices.npy", allow_pickle=False)
    shared = min(len(previous), len(samples))
    check(
        np.array_equal(samples[:shared], previous[:shared])
        and cfg["matched_sampler_epochs"] == shared,
        "Sampler parity",
    )
    prior = read(ref.RUN / "lock.json")
    control = read(RUN / "lock.json")
    check(
        control["config"] == {**prior["config"], "feature_recipe": RECIPE}
        and prior["recipe"] != RECIPE
        and prior["method"] != METHOD
        and cfg["parameters"] == read(ref.FIT / "training.json")["parameters"]
        and cfg["parameters"] == sum(p.numel() for p in ck["state_dict"].values()),
        "Unpaired model configuration",
    )
    best = stop = math.inf
    for i, row in enumerate(hist, 1):
        vl = float(row["val_normal_loss"])
        if vl < best:
            best, epoch = vl, i
        if vl < stop - 1.0e-6:
            stop, change = vl, i
        check(
            i == int(row["epoch"])
            and int(row["best_epoch"]) == epoch
            and i - change == int(row["stale"])
            and (i - change < 10 or i == len(hist))
            and math.isfinite(float(row["train_loss"])),
            "Patience",
        )
    check(
        (i == 100 or i == change + 10)
        and len(hist) == cfg["epochs"]
        and epoch == cfg["best_epoch"] == ck["best_epoch"]
        and best == cfg["best_loss"] == ck["val_normal_loss"],
        "Checkpoint",
    )

    def forward(x, batch):
        m = np.isfinite(x)
        z = torch.tensor(np.nan_to_num((x - mean) / sd).astype(np.float32), device="cuda")
        mask = torch.as_tensor(m, device="cuda")
        error = torch.cat([(network(b, ck["state_dict"]) - b) ** 2 for b in z.split(batch)])
        error[~mask] = 0.0
        return (error.sum(1) / mask.sum(1)).cpu().numpy().astype(float), error.cpu().numpy().astype(
            float
        ) / m.sum(1, keepdims=True)

    vl, _ = forward(np.concatenate([data[s] for s in normal]), 256)
    check(len(vl) == 1427 and np.mean(vl) == best, "Best checkpoint normal MSE")
    return forward, best


def compare_times(rows, summary):
    for name in ("signed", "directional"):
        for k, prefix in (("alarm", ""), ("visible", "visible_")):
            d = []
            for item in rows:
                a, b = [maybe(item[m + "_" + prefix + "s"]) for m in (name, "new")]
                dx = maybe(item[prefix + "delta_" + name + "_s"])
                if None not in (a, b) and item["new"] == item[name] == "TP":
                    check(abs((b - a) - dx) < 1e-9, "Paired times")
                    d.append(dx)
                else:
                    check(dx is None, "Unpaired")
            check(
                summary["vs_" + name][k]
                == {
                    "n": len(d),
                    "median_s": statistics.median(d) if d else None,
                    "earlier": sum(x < 0 for x in d),
                    "same": d.count(0),
                    "later": sum(x > 0 for x in d),
                },
                "Timing totals",
            )


def raw_audit(sid, info, x, rows, display, events):
    p = DEST / sid
    check(
        np.array_equal(x, np.load(p / "features.npy", allow_pickle=False), equal_nan=True),
        "Raw feature drift " + sid,
    )
    stream = table(p / "windows.csv")
    diff = 0.0
    altered = 0
    for a, b in zip(rows, stream, strict=True):
        check(
            all(
                a[k] == b[k]
                for k in (
                    "track_id",
                    "sample_index",
                    "available_at_ms",
                    "sequence_id",
                    "state",
                    "reason",
                )
            ),
            "Raw state " + sid,
        )
        for k in ("raw_score", "event_score"):
            u, v = maybe(a[k]), maybe(b[k])
            check((u is None) == (v is None), "Missing score")
            diff = max(diff, abs((u or 0) - (v or 0)))
        altered += a["raw_score"] != b["raw_score"]
    for a, b in zip(display, table(p / "display.csv"), strict=True):
        check(all(a[k] == b[k] for k in a), "Raw display " + sid)
    actual = event_rows(read(p / "events.json"))
    for a, b in zip(events, actual, strict=True):
        check(a[:3] == b[:3] and a[4:] == b[4:] and abs(a[3] - b[3]) <= 1e-5, "Raw events " + sid)
    check(
        diff <= 1.0e-5
        and int(info["features"]) == len(x)
        and int(info["ticks"]) == len(display)
        and int(info["events"]) == len(actual),
        "Raw values",
    )
    return diff, altered


@torch.inference_mode()
def audit():
    setup()
    check(sha256(RUN / "lock.json") == PIN, "Lock changed")
    saved = check_cache()
    for path in (RUN / "fit-hashes.json", OUT / "result-hashes.json", DEST / "complete.json"):
        verify_files(read(path))
    verify_files(read(DEST / "start.json")["files"])
    index, entries, train, val, normal, arrays, maxerr = observations()
    check(index == saved and index == read(RUN / "dataset-index.json"), "Index drift")
    data = {
        sid: independent(sid, index["sequences"][sid], m, x) for sid, (m, _, x) in arrays.items()
    }
    forward, best = fit_audit(data, train, normal)
    summary = read(OUT / "summary.json")
    check(
        summary["method"] == METHOD
        and summary["recipe"] == RECIPE
        and not summary["test_evaluated"]
        and not summary["demo_changed"],
        "Scope",
    )
    metrics = summary["new"]
    tau = metrics["threshold"]
    check(tau == read(DEST / "start.json")["tau"], "Raw threshold")
    windows, events, ticks, components = [
        grouped(table(OUT / (n + ".csv")))
        for n in ("new-windows", "new-events", "new-display", "residuals")
    ]
    comparisons = {x["sequence_id"]: x for x in table(OUT / "comparison.csv")}
    infos = {x["sid"]: x for x in table(DEST / "clips.csv")}
    seq = table(OUT / "new-sequences.csv")
    check(
        set(windows)
        == set(comparisons)
        == set(infos)
        == set(ticks)
        == set(components)
        == set(val)
        == {r["sequence_id"] for r in seq}
        and set(events) <= set(val),
        "Scope",
    )
    old_outcomes = {}
    for name, root in (("signed", ref.ref.OUT), ("directional", ref.OUT)):
        src = table(root / "new-sequences.csv")
        check(summary[name] == read(root / "summary.json")["new"], "Baseline replaced")
        old_outcomes[name] = summary_check(src, summary[name])
        for rec in src:
            item = comparisons[rec["sequence_id"]]
            check(
                item[name] == rec["outcome"]
                and maybe(item[name + "_sequence_score"]) == maybe(rec["sequence_score"]),
                "Baseline",
            )
            for k, q in [("_s", "first_alarm_ms"), ("_visible_s", "first_visible_ms")]:
                a, b = maybe(item[name + k]), maybe(rec[q])
                check(a == (b / 1000 if b is not None else None), "Time fidelity")
    results = []
    peaks = {}
    check(len(seq) == len(table(OUT / "comparison.csv")) == 23, "Duplicate sequence")
    references = {
        name: tuple(
            grouped(table(root / f"new-{part}.csv")) for part in ("windows", "events", "display")
        )
        for name, root in (("signed", ref.ref.OUT), ("directional", ref.OUT))
    }
    for s in seq:
        sid = s["sequence_id"]
        meta = arrays[sid][0]
        item = comparisons[sid]
        truth = entries[sid]["label"]
        check(
            entries[sid]["split"] == "validation"
            and truth == int(s["label"]) == int(item["label"]),
            "Label",
        )
        rows = windows[sid]
        tracks = good_tracks(index["sequences"][sid])
        for name, (old_windows, old_events, old_display) in references.items():
            previous, valid0, ready0, active0, ev0 = recompute(
                old_windows[sid], meta, summary[name]["threshold"]
            )
            check(
                previous == maybe(item[name + "_sequence_score"])
                and ev0 == event_rows(old_events[sid])
                and len(active0) == int(item[name + "_active_ticks"])
                and {v["sequence_id"] for v in rows} == {sid},
                "Old K3, activity and events",
            )
            for a, b in zip(rows, old_windows[sid], strict=True):
                check(
                    all(
                        a[f] == b[f]
                        for f in ("track_id", "window_id", "sample_index", "available_at_ms")
                    )
                    and bool(a["raw_score"]) == bool(b["raw_score"]),
                    "Old timeline",
                )
            seen = []
            for j, t in enumerate(old_display[sid]):
                ms, _, q = tracks[j]
                active_at = active0.get(j, set())
                visible_at = {i for i in active_at if q.get(i, 0) >= 9}
                check(
                    float(t["ms"]) == ms
                    and j == int(t["sample_index"])
                    and set(map(int, t["active_tracks"].split())) == active_at
                    and set(map(int, t["visible_tracks"].split())) == visible_at,
                    "Old display",
                )
                if visible_at:
                    seen.append(ms)
            check(
                len(seen) == int(item[name + "_visible_ticks"])
                and len(ev0) == int(item[name + "_events"])
                and maybe(item[name + "_visible_s"]) == (seen[0] / 1000 if seen else None)
                and maybe(item[name + "_s"]) == min((a[1] / 1000 for a in ev0), default=None),
                "Old alarm and display time",
            )
        expected, contributions = forward(data[sid], 1)
        for a, w in zip(
            sorted(meta["records"], key=lambda r: (r["sample_index"], r["track_id"] or -1)),
            rows,
            strict=True,
        ):
            check(
                all(maybe(w[k], int) == a[k] for k in ["track_id", "window_id", "sample_index"])
                and all(float(w[k]) == a[k] for k in ["available_at_ms", "start_ms", "end_ms"]),
                "Schedule",
            )
            i = a["row_index"]
            if i is None:
                check(not w["raw_score"] and w["reason"] == a["quality"], "Illegal score")
                continue
            b = components[sid][i]
            check(
                float(w["raw_score"]) == float(b["raw_score"]) == expected[i]
                and int(b["row"]) == i
                and b["sample_index"] == w["sample_index"]
                and b["track_id"] == w["track_id"]
                and int(b["observed"]) == int(np.isfinite(data[sid][i]).sum()),
                "Independent score",
            )
            cols = [
                contributions[i, :512],
                contributions[i, 512:612],
                *[contributions[i, 612 + j :: 4] for j in range(4)],
            ]
            check(
                all(
                    np.isclose(z.sum(), float(b[k]), rtol=1e-10, atol=1e-10)
                    for z, k in zip(
                        cols,
                        [
                            "pose",
                            "body",
                            "left_down6",
                            "right_down6",
                            "midpoint_down_v3",
                            "common_down6_squared",
                        ],
                        strict=True,
                    )
                ),
                "Residual export",
            )
        peak, valid, ready, active, ev = recompute(rows, meta, tau)
        check(
            valid == valid0
            and ready == ready0
            and len(valid) == int(item["valid"])
            and len(ready) == int(item["k3_endpoints"])
            and int(item["scheduled"]) == meta["n_samples"] - 29,
            "Endpoint sets",
        )
        peaks[sid] = (peak, truth)
        check(ev == event_rows(events[sid]) and len(ev) == int(s["events"]), "Event span")
        predicted = None if peak is None else int(peak > tau)
        kind = (
            "unknown"
            if predicted is None
            else ("T" if truth == predicted else "F") + ("P" if predicted else "N")
        )
        check(
            kind == s["outcome"] == item["new"]
            and maybe(s["prediction"], int) == predicted
            and peak == maybe(s["sequence_score"]) == maybe(item["new_sequence_score"]),
            "Decision",
        )
        check(
            (len(valid), len(ready), meta["n_samples"] - 29)
            == (
                int(s["n_valid_endpoints"]),
                int(s["n_k3_endpoints"]),
                int(s["n_scheduled_endpoints"]),
            ),
            "Coverage",
        )
        visible = []
        track = good_tracks(index["sequences"][sid])
        for j, t in enumerate(ticks[sid]):
            ms, _, q = track[j]
            alarm = active.get(j, set())
            seen = {tid for tid in alarm if q.get(tid, 0) >= 9}
            check(
                ms == float(t["ms"])
                and j == int(t["sample_index"])
                and alarm == set(map(int, t["active_tracks"].split()))
                and seen == set(map(int, t["visible_tracks"].split())),
                "Quality gate",
            )
            if seen:
                visible.append(ms)
        check(
            len(active) == int(s["active_ticks"]) and len(visible) == int(s["visible_ticks"]),
            "Displayed counts",
        )
        for k, q, v in [
            ("first_alarm_ms", "new_s", min((a[1] for a in ev), default=None)),
            ("first_visible_ms", "new_visible_s", min(visible, default=None)),
        ]:
            check(maybe(s[k]) == v and maybe(item[q]) == (None if v is None else v / 1000), "Times")
        for col in ("events", "visible_ticks", "active_ticks"):
            check(item["new_" + col] == s[col], "Comparison values")
        rawdiff, changed = raw_audit(sid, infos[sid], data[sid], rows, ticks[sid], ev)
        results.append(
            {
                "sid": sid,
                "label": truth,
                "rows": len(expected),
                "outcome": kind,
                "events": len(ev),
                "visible": len(visible),
                "raw_max_abs": rawdiff,
                "roundoff_rows": changed,
            }
        )
    cal = read(OUT / "calibration.json")
    check(
        {v["sequence_id"]: (v["sequence_score"], v["label"]) for v in cal["input"]} == peaks
        and cal["objective"] == "balanced_sequence_accuracy"
        and best_cutoff(peaks) == tau == cal["chosen"]["threshold"],
        "Cutoff",
    )
    compare_times(comparisons.values(), summary)
    totals = summary_check(seq, metrics)
    return {
        "old_tp_tn_fp_fn_unknown": old_outcomes,
        "matched_sampler_epochs": read(FIT / "training.json")["matched_sampler_epochs"],
        "preserved": len(read(RUN / "lock.json")["protected"]),
        "input_error": maxerr,
        "train": len(train),
        "normal_validation": len(normal),
        "exact_input_rows": sum(len(v) for v in data.values()),
        "best_normal_loss": best,
        "test_arrays": 0,
        "tp_tn_fp_fn_unknown": totals,
        "rgb": sum(int(v["rgb"]) for v in infos.values()),
        "ticks": sum(map(len, ticks.values())),
        "windows": sum(map(len, windows.values())),
        "events": sum(map(len, events.values())),
        "scores": sum(v["rows"] for v in results),
        "raw_max_abs": max(v["raw_max_abs"] for v in results),
        "raw_changed_states": 0,
        "raw_changed_display": 0,
        "roundoff_rows": sum(v["roundoff_rows"] for v in results),
    }, results


def files():
    return {
        p
        for root in (SRC, CACHE, RUN, OUT, QA)
        for p in root.rglob("*")
        if p.is_file() and p != SEAL and "__pycache__" not in p.parts
    } | {REPORT, TEST, PLAN}


def main():
    args = sys.argv[1:]
    check(args in ([], ["record"], ["seal"]), "Unknown command")
    if args:
        check(not SEAL.exists(), "Already sealed")
    else:
        manifest = read(SEAL)
        check(set(manifest) == {p.as_posix() for p in files()}, "Delivery scope")
        verify_files(manifest)
    results, rows = audit()
    if args == ["record"]:
        save(QA / "verified.json", results)
        csv_new(QA / "verification.csv", rows)
    else:
        check(
            read(QA / "verified.json") == results
            and table(QA / "verification.csv")
            == [{k: str(v) for k, v in row.items()} for row in rows],
            "Audit drift",
        )
        suites = ElementTree.parse(QA / "synthetic.xml").findall("testsuite")
        check(
            sum(int(s.get("tests")) for s in suites) == 116
            and all(int(s.get("errors")) + int(s.get("failures")) == 0 for s in suites),
            "Risk results",
        )
        if args:
            check(
                all(
                    p.is_file()
                    for p in [
                        REPORT,
                        QA / "current-progress.md",
                        QA / "acceptance-results.md",
                        OUT / "loss.png",
                        OUT / "comparison.png",
                        OUT / "diagnostics.csv",
                        OUT / "timing.png",
                        OUT / "paired-peaks.csv",
                        OUT / "focus.csv",
                    ]
                ),
                "Incomplete delivery",
            )
            save(SEAL, hashes(files()))
        print("Sealed" if args else "Verified", len(read(SEAL)), sha256(SEAL))
    print(results)


if __name__ == "__main__":
    main()

"""Independent CUDA layer evaluation and reconstruction of events. Read-only by default."""

import argparse
import math
import os
import statistics

import numpy as np
import torch

from scripts.kinematic_ablation import audit as prior
from scripts.kinematic_ae.audit import network
from scripts.predictive_ae.audit import (
    best_cutoff,
    good_tracks,
    grouped,
    maybe,
    recompute,
    summary_check,
)
from scripts.predictive_ae.protocol import WIDE, check, read, save, table, verify_files

from .experiment import CACHE, FIT, METHOD, OUT, QA, RECIPE, RUN, verify_lock


def arrays_and_fit(data, train, normal, entries):
    checkpoint = torch.load(FIT / "model.pt", map_location="cuda", weights_only=True)
    check(
        (checkpoint["method"], checkpoint["recipe"], checkpoint["input_dims"])
        == (METHOD, RECIPE, [512, 100]),
        "Checkpoint identity",
    )
    cfg = read(FIT / "training.json")
    for k, ids in [("train", train), ("validation_adl", normal)]:
        check(
            cfg[k] == {s: len(data[s][2]) for s in ids}
            and all(entries[s]["label"] == 0 for s in ids),
            "ADL only",
        )
    meta = read(RUN / "derived-index.json")
    check(
        set(data) == set(meta["sequences"])
        and meta["recipe"] == RECIPE
        and {f.name for f in CACHE.iterdir()}
        == {s + ext for s in data for ext in (".json", ".npz")},
        "Cache scope",
    )
    for sid, (_, _, x) in data.items():
        entry = meta["sequences"][sid]
        check(
            entry == read(CACHE / (sid + ".json"))
            and entry["split"] == entries[sid]["split"]
            and entry["split"] in ("train", "validation")
            and entry["recipe"] == RECIPE
            and entry["sequence_id"] == sid
            and entry["rows"] == len(x),
            "Wrong cache identity",
        )
        with np.load(CACHE / (sid + ".npz"), allow_pickle=False) as z:
            check(
                np.array_equal(z["pose"], x[:, :512])
                and np.array_equal(z["motion"], x[:, 512:].reshape(-1, 25, 4)),
                "Source drift",
            )
    raw = np.concatenate([data[s][2] for s in train]).astype(np.float64)
    mu, std = raw.mean(0), raw.std(0)
    std[std == 0] = 1
    with np.load(FIT / "scaler.npz", allow_pickle=False) as z:
        check(np.array_equal(mu, z["mean"]) and np.array_equal(std, z["scale"]), "Scaler fit")
    state = checkpoint["state_dict"]
    branches = [
        {k.removeprefix(name): v for k, v in state.items() if k.startswith(name)}
        for name in ("pose.", "motion.")
    ]
    check([sum(v.numel() for v in b.values()) for b in branches] == [296000, 15092], "Capacity")

    def errors(raw_x, batch):
        x = torch.from_numpy(((raw_x - mu) / std).astype(np.float32)).cuda()
        values = []
        for part in x.split(batch):
            u, v = part.split([512, 100], dim=1)
            p = (network(u.contiguous(), branches[0]) - u.contiguous()).square().mean(1)
            m = (network(v.contiguous(), branches[1]) - v.contiguous()).square().mean(1)
            values.append(torch.stack([p, m, (p + m) / 2], 1))
        return torch.cat(values).cpu().numpy().astype(np.float64)

    hist = table(FIT / "training-history.csv")
    best = stop = math.inf
    for j, r in enumerate(hist, 1):
        loss = float(r["val_normal_loss"])
        if loss < best:
            best, epoch = loss, j
        if loss < stop - 1e-6:
            stop, last = loss, j
        for prefix, key in [("train", "train_loss"), ("val", "val_normal_loss")]:
            check(
                math.isclose(
                    (float(r[prefix + "_pose"]) + float(r[prefix + "_motion"])) / 2,
                    float(r[key]),
                    rel_tol=2e-7,
                ),
                "Loss fusion",
            )
        check(
            int(r["best_epoch"]) == epoch
            and j == int(r["epoch"])
            and j - last == int(r["stale"])
            and (j - last < 10 or j == len(hist)),
            "Early stopping",
        )
    check(
        (len(hist) == 100 or len(hist) == last + 10)
        and len(hist) == cfg["epochs"]
        and epoch == cfg["best_epoch"] == checkpoint["best_epoch"]
        and best == cfg["best_loss"] == checkpoint["val_normal_loss"],
        "Best epoch",
    )
    val = errors(np.concatenate([data[s][2] for s in normal]), 256)
    check(
        len(val) == 1427
        and val.mean(0).tolist()
        == [float(hist[epoch - 1][k]) for k in ("val_pose", "val_motion", "val_normal_loss")],
        "Normal validation checkpoint",
    )
    return errors, best


def check_dual(data, entries, index, errors, comparison, summary):
    info = summary["dual"]
    tau = info["threshold"]
    seq = table(OUT / "dual-sequences.csv")
    windows, events, grid, branches = [
        grouped(table(OUT / (k + ".csv")))
        for k in ("dual-windows", "dual-events", "dual-display", "branches")
    ]
    check(
        set(windows)
        == set(grid)
        == set(branches)
        == set(comparison)
        == {r["sequence_id"] for r in seq}
        and set(events) <= set(comparison),
        "Validation scope",
    )
    peaks = {}
    count = 0
    hidden = []
    diagnostics = []
    for r in seq:
        sid = r["sequence_id"]
        label = entries[sid]["label"]
        item = comparison[sid]
        check(
            int(r["label"]) == label == int(item["label"])
            and entries[sid]["split"] == "validation",
            "Label drift",
        )
        meta, _, x = data[sid]
        mse = errors(x, 1)
        count += len(x)
        rows = windows[sid]
        orig = sorted(meta["records"], key=lambda v: (v["sample_index"], v["track_id"] or -1))
        lookup = {}
        for a, b in zip(orig, rows, strict=True):
            check(
                all(a[k] == maybe(b[k], int) for k in ("track_id", "window_id", "sample_index"))
                and all(a[k] == float(b[k]) for k in ("start_ms", "end_ms", "available_at_ms")),
                "Track alignment",
            )
            idx = a["row_index"]
            if idx is None:
                check(not b["raw_score"] and b["reason"] == a["quality"], "Unexpected score")
            else:
                z = branches[sid][idx]
                check(
                    idx == int(z["row"])
                    and all(z[k] == b[k] for k in ("sample_index", "track_id", "available_at_ms")),
                    "Row drift",
                )
                check(
                    [float(z[k]) for k in ("pose_mse", "motion_mse", "raw_score")]
                    == mse[idx].tolist()
                    and float(b["raw_score"]) == mse[idx, 2],
                    "Single-window component mismatch",
                )
                lookup[a["track_id"], a["sample_index"]] = idx
        peak, valid, ready, active, ev = recompute(rows, meta, tau)
        peaks[sid] = (peak, label)
        actual = sorted(
            [
                [
                    int(v["track_id"]),
                    float(v["confirmed_start_ms"]),
                    float(v["last_active_ms"]),
                    float(v["peak_score"]),
                    float(v["end_ms"]),
                    v["end_reason"],
                ]
                for v in events[sid]
            ]
        )
        check(
            ev == actual and len(ev) == int(r["events"]) == int(item["dual_events"]),
            "Event intervals",
        )
        pred = None if peak is None else int(peak > tau)
        kind = (
            "unknown" if pred is None else ("T" if pred == label else "F") + ("P" if pred else "N")
        )
        check(
            maybe(r["prediction"], int) == pred
            and item["dual"] == r["outcome"] == kind
            and peak == maybe(r["sequence_score"]) == maybe(item["dual_sequence_score"]),
            "Outcome",
        )
        check(
            (len(valid), len(ready), meta["n_samples"] - 29)
            == tuple(
                int(r[k]) for k in ("n_valid_endpoints", "n_k3_endpoints", "n_scheduled_endpoints")
            )
            == tuple(int(item[k]) for k in ("valid", "k3_endpoints", "scheduled")),
            "Denominator",
        )
        first = min((a[1] for a in ev), default=None)
        coords = good_tracks(index["sequences"][sid])
        check(len(coords) == len(grid[sid]), "Timeline length")
        visible = []
        for j, d in enumerate(grid[sid]):
            ms, fid, q = coords[j]
            fired = active.get(j, set())
            shown = {tid for tid in fired if q.get(tid, 0) >= 9}
            check(
                int(d["sample_index"]) == j
                and float(d["ms"]) == ms
                and fired == set(map(int, d["active_tracks"].split()))
                and shown == set(map(int, d["visible_tracks"].split())),
                "Current display gate",
            )
            if shown:
                visible.append(ms)
            if ms == first and not shown:
                hidden.append([sid, ms, fid, max(q.get(tid, 0) for tid in fired)])
        check(
            len(active) == int(r["active_ticks"]) == int(item["dual_active_ticks"])
            and len(visible) == int(r["visible_ticks"]) == int(item["dual_visible_ticks"]),
            "Display counts",
        )
        for k, val, suffix in [
            ("first_alarm_ms", first, "_s"),
            ("first_visible_ms", min(visible, default=None), "_visible_s"),
        ]:
            check(
                maybe(r[k]) == val
                and maybe(item["dual" + suffix]) == (val / 1000 if val is not None else None),
                "First time",
            )
        hit = next(v for v in rows if maybe(v["event_score"]) == peak)
        tr, j = int(hit["track_id"]), int(hit["sample_index"])
        triple = mse[[lookup[tr, i] for i in range(j - 2, j + 1)]]
        diagnostics.append(
            {
                "sequence_id": sid,
                "outcome": kind,
                "max_raw": float(mse[:, 2].max()),
                "above": int((mse[:, 2] > tau).sum()),
                "peak_k3": peak,
                "peak_ratio": peak / tau,
                "peak_s": float(hit["available_at_ms"]) / 1000,
                "track": tr,
                "peak_pose": " ".join(map(str, triple[:, 0])),
                "peak_motion": " ".join(map(str, triple[:, 1])),
                "peak_scores": " ".join(map(str, triple[:, 2])),
                "last_valid_s": max(float(v["available_at_ms"]) for v in rows if v["raw_score"])
                / 1000,
            }
        )
    cal = read(OUT / "calibration.json")
    check(
        {v["sequence_id"]: (v["sequence_score"], v["label"]) for v in cal["input"]} == peaks
        and cal["chosen"]["threshold"] == best_cutoff(peaks) == tau
        and cal["objective"] == "balanced_sequence_accuracy",
        "Validation-only calibration",
    )
    return {
        "scores_exact": count,
        "tp_tn_fp_fn_unknown": summary_check(seq, info),
        "events": sum(map(len, events.values())),
        "track_windows": sum(map(len, windows.values())),
        "display_ticks": sum(map(len, grid.values())),
        "initial_hidden_id_ms_source_good_joints": hidden,
    }, sorted(diagnostics, key=lambda v: v["sequence_id"])


def check_times(pair, summary):
    for name in ("wide", "four"):
        for variant, suffix, prefix in (
            ("alarm", "_s", "delta_"),
            ("visible", "_visible_s", "visible_delta_"),
        ):
            times = []
            for r in pair.values():
                a, b = maybe(r[name + suffix]), maybe(r["dual" + suffix])
                v = maybe(r[prefix + name + "_s"])
                if r[name] == r["dual"] == "TP" and None not in (a, b):
                    check(v is not None and abs(v - (b - a)) < 1e-9, "Pairwise time")
                    times.append(b - a)
                else:
                    check(v is None, "Unpaired time")
            z = summary["vs_" + name][variant]
            check(
                len(times) == z["n"]
                and sum(v < 0 for v in times) == z["earlier"]
                and times.count(0.0) == z["same"]
                and sum(v > 0 for v in times) == z["later"]
                and abs(statistics.median(times) - z["median_s"]) < 1e-9,
                "Timing summary",
            )


@torch.inference_mode()
def audit():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    lock = verify_lock()
    verify_files(lock["tests"])
    for path in (RUN / "cache-hashes.json", RUN / "fit-hashes.json", OUT / "result-hashes.json"):
        verify_files(read(path))
    index, entries, train, val, normal, data, error = prior.observations()
    check(index == read(RUN / "dataset-index.json"), "Original scope")
    errors, best = arrays_and_fit(data, train, normal, entries)
    summary = read(OUT / "summary.json")
    check(
        summary["method"] == METHOD
        and summary["recipe"] == RECIPE
        and not summary["test_evaluated"]
        and not summary["demo_changed"],
        "Identity",
    )
    rows = table(OUT / "comparison.csv")
    pair = {r["sequence_id"]: r for r in rows}
    check(len(rows) == 23 and set(pair) == set(val), "Paired IDs")
    results = {
        "preserved_hashes": len(lock["protected"]),
        "max_input_error": error,
        "exact_input_rows": sum(len(x[2]) for x in data.values()),
        "normal_validation_mse": best,
        "train_rows": sum(len(data[s][2]) for s in train),
        "normal_validation_rows": sum(len(data[s][2]) for s in normal),
        "test_arrays": 0,
    }
    normalize, net, _ = prior.verify_fit(data, train, normal)
    for name, weights in [
        (
            "wide",
            torch.load(WIDE / "autoencoder.pt", weights_only=True, map_location="cuda")[
                "state_dict"
            ],
        ),
        ("four", net),
    ]:
        results[name] = prior.verify_model(
            name, weights, normalize, data, index, entries, summary, pair
        )
    results["dual"], diagnostics = check_dual(data, entries, index, errors, pair, summary)
    check_times(pair, summary)
    return results, diagnostics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    verified, diagnosis = audit()
    if args.record:
        from scripts.predictive_ae.protocol import csv_new

        save(OUT / "verification.json", verified)
        csv_new(OUT / "diagnostics.csv", diagnosis)
    check(
        verified == read(OUT / "verification.json")
        and table(OUT / "diagnostics.csv")
        == [{k: str(v) for k, v in row.items()} for row in diagnosis],
        "Saved audit",
    )
    if (QA / "delivery.json").exists():
        verify_files(read(QA / "delivery.json"))
    print(verified)

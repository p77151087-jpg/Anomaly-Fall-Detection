"""Read-only validation from saved arrays/CSVs. Independent CPU GRU equations, K3 and display checks."""

import argparse
import math
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .protocol import (
    OUT,
    RECIPE,
    REF,
    RUN,
    SCOPED,
    SPLIT,
    WIDE,
    check,
    read,
    save,
    table,
    verify_files,
    verify_lock,
)


def linear(x, state, name):
    return F.linear(x, state[name + ".weight"], state[name + ".bias"])


def decode(z, state):
    return linear(F.relu(linear(z, state, "decoder.0")), state, "decoder.2")


def forecast(x, state):
    # Explicit recurrence on eight past standardized observations. No fit.py imports.
    h = torch.zeros((len(x), 64))
    for obs in x.transpose(0, 1):
        emb = F.relu(linear(obs, state, "embedding.0"))

        def gates(kind, data):
            return F.linear(
                data,
                state[f"encoder.weight_{kind}_l0"],
                state[f"encoder.bias_{kind}_l0"],
            ).chunk(3, 1)

        ir, iz, inn = gates("ih", emb)
        hr, hz, hn = gates("hh", h)
        z = (iz + hz).sigmoid()
        n = (inn + (ir + hr).sigmoid() * hn).tanh()
        h = (1 - z) * n + z * h
    return decode(h, state)


def grouped(rows):
    d = defaultdict(list)
    for r in rows:
        d[r["sequence_id"]].append(r)
    return d


def maybe(v, kind=float):
    return None if v == "" else kind(v)


def hist_keys(meta):
    valid = {
        (r["track_id"], r["sample_index"]): r["row_index"]
        for r in meta["records"]
        if r["row_index"] is not None and r["track_id"] is not None
    }
    result = {}
    for (tr, j), idx in valid.items():
        keys = [(tr, i) for i in range(j - 8, j)]
        if all(k in valid for k in keys):
            result[tr, j] = ([valid[k] for k in keys], idx)
    return result


def pair_check(meta, links):
    expected = hist_keys(meta)
    observed = {}
    for r in links:
        key = (int(r["track_id"]), int(r["target"]))
        check(
            r["split"] == meta["split"]
            and r["sequence_id"] == meta["sequence_id"]
            and int(r["history_start"]) == key[1] - 8
            and int(r["history_end"]) == key[1] - 1,
            "pair source",
        )
        observed[key] = (list(map(int, r["history_rows"].split())), int(r["target_row"]))
    check(len(expected) == len(links) and expected == observed, "History mismatch")
    return expected


def good_tracks(sequence):
    p = Path(sequence["pose_path"])
    meta = read(p.with_suffix(".json"))
    with np.load(p, allow_pickle=False) as arrays:
        points = arrays["keypoints"]
    frames = meta["frames"]
    samples = {}
    i = 0
    for j in range(sequence["n_samples"]):
        ms = frames[0]["timestamp_ms"] + j * (1000 / 30)
        while i + 1 < len(frames) and frames[i + 1]["timestamp_ms"] <= ms + 1e-7:
            i += 1
        frame = frames[i]
        limit = max(50, 1000 / frame["source_fps"] if frame["source_fps"] else 0)
        ok = {}
        if not frame["source_missing"] and ms - frame["timestamp_ms"] <= limit + 1e-7:
            for ix in frame["pose_indices"]:
                ok[meta["poses"][ix]["track_id"]] = int(np.sum(points[ix, :, 2] >= 0.2))
        samples[j] = (ms, frame["source_frame_id"], ok)
    return samples


def recompute(rows, meta, threshold):
    per_track = defaultdict(list)
    scores = {}
    valid = set()
    ready = set()
    active = defaultdict(set)
    for r in rows:
        tr = maybe(r["track_id"], int)
        j = int(r["sample_index"])
        key = tr, j
        check(key not in scores, "duplicate track tick")
        per_track[tr].append(r)
        scores[key] = maybe(r["raw_score"])
        if scores[key] is not None:
            valid.add(j)
    peaks = []
    events = []
    for tr, items in per_track.items():
        e = None
        prev = -1
        for r in items:
            j = int(r["sample_index"])
            ms = float(r["available_at_ms"])
            raw = scores[tr, j]
            recent = [scores.get((tr, i)) for i in (j - 2, j - 1, j)]
            k = None if None in recent else min(recent)
            if k is not None:
                peaks.append(k)
                ready.add(j)
            alarm = k is not None and k > threshold
            state = (
                "suspected_fall"
                if alarm
                else "normal"
                if k is not None
                else "warming_up"
                if raw is not None
                else "unknown"
            )
            check(maybe(r["event_score"]) == k and r["state"] == state and j > prev, "K3 or state")
            if e is not None and (j != prev + 1 or not alarm):
                reason = (
                    "time_gap" if j != prev + 1 else r["reason"] if raw is None else "low_score"
                )
                events.append(e + [ms, reason])
                e = None
            if alarm:
                active[j].add(tr)
                e = [tr, ms, ms, raw] if e is None else [tr, e[1], ms, max(e[3], raw)]
            prev = j
        if e is not None:
            events.append(e + [float(meta["end_ms"]), "sequence_end"])
    return max(peaks, default=None), valid, ready, active, sorted(events)


def best_cutoff(peaks):
    values = sorted({p for p, y in peaks.values() if p is not None})

    def rank(t):
        tn = sum(p is not None and p <= t and not y for p, y in peaks.values())
        tp = sum(p is not None and p > t and y for p, y in peaks.values())
        fp = sum(p is not None and p > t and not y for p, y in peaks.values())
        return (8 * tp + 15 * tn, -fp, t)

    return max([math.nextafter(values[0], -math.inf)] + values, key=rank)


def single_cuda(x, weights, gru, meta, pairs):
    """Recreate the deployed arithmetic using B=1, without the experiment model class."""
    z = x.cuda()
    errors = {}
    if gru is None:
        for a in meta["records"]:
            if a["row_index"] is not None:
                obs = z[a["row_index"]].unsqueeze(0)
                code = linear(linear(obs, weights, "encoder.0").relu(), weights, "encoder.2").relu()
                errors[a["track_id"], a["sample_index"]] = (
                    (obs - decode(code, weights)).square().mean()
                )
    else:
        for key, (past, row) in pairs.items():
            _, h = gru(linear(z[past].unsqueeze(0), weights, "embedding.0").relu())
            errors[key] = (decode(h[0], weights) - z[row]).square().mean()
    return dict(zip(errors, torch.stack(list(errors.values())).cpu().tolist(), strict=True))


def summary_check(rows, m):
    n = Counter(r["outcome"] for r in rows)
    tp, tn, fp, fn = (n[k] for k in ("TP", "TN", "FP", "FN"))
    ev = tp + tn + fp + fn
    check((len(rows), sum(int(r["label"]) for r in rows)) == (23, 15), "Wrong denominators")
    for key, value in {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "n_unknown": 23 - ev,
        "n_total": 23,
        "n_evaluable": ev,
        "operational_accuracy": (tp + tn) / 23,
        "sequence_accuracy": (tp + tn) / ev,
        "sequence_fall_f1": 2 * tp / (2 * tp + fp + fn),
        "sequence_fall_precision": tp / (tp + fp),
        "sequence_fall_recall": tp / (tp + fn),
        "end_to_end_fall_recall": tp / 15,
    }.items():
        check(m[key] == value, key)
    check(
        m["outcomes_with_unknown"] == [[tn, fp, 8 - tn - fp], [fn, tp, 15 - fn - tp]],
        "Confusion matrix",
    )
    for key in (
        "n_scheduled_endpoints",
        "n_valid_endpoints",
        "n_k3_endpoints",
        "events",
        "active_ticks",
        "visible_ticks",
    ):
        check(m[key] == sum(int(r[key]) for r in rows), key)
    check(m["window_coverage"] == m["n_valid_endpoints"] / m["n_scheduled_endpoints"], "Coverage")
    for name in ("FP", "FN", "unknown"):
        check(m[name + "_ids"] == [r["sequence_id"] for r in rows if r["outcome"] == name], name)
    check(
        sum(bool(r["first_visible_ms"]) for r in rows) == m["visible_videos"], "visible video count"
    )
    return [tp, tn, fp, fn, 23 - ev]


def audit_branch(name, summary, arrays, index, links, by_id, weights, comparison):
    m = summary[name]
    threshold = m["threshold"]
    windows = table(OUT / f"{name}-windows.csv")
    events = table(OUT / f"{name}-events.csv")
    seq = table(OUT / f"{name}-sequences.csv")
    if name == "wide":
        for k, items in [("events", events), ("windows", windows), ("sequences", seq)]:
            orig = table(REF / (k + ".csv"))
            check([{c: r[c] for c in orig[0]} for r in items] == orig, "Wide baseline differs")
        check(read(WIDE / "threshold.json")["threshold"] == threshold, "Wide threshold")
    else:
        check(
            read(OUT / "calibration.json")["chosen"]["threshold"] == threshold,
            "Predictive threshold",
        )
    grid = table(OUT / f"{name}-display.csv")
    ww, ee, gg = map(grouped, (windows, events, grid))
    check(
        len(grid) == m["display_ticks"]
        and set(ww) == set(gg) == set(links) == {r["sequence_id"] for r in seq}
        and set(ee) <= set(ww),
        "Validation scope",
    )
    max_error = 0.0
    cpu_peaks = {}
    cpu_trace = {}
    max_relative = 0.0
    outside_cpu_tolerance = 0
    gpu = {k: v.cuda() for k, v in weights.items()}
    gru = None
    if name == "predictive":
        gru = torch.nn.GRU(128, 64, batch_first=True)
        gru.load_state_dict(
            {k.removeprefix("encoder."): v for k, v in weights.items() if k.startswith("encoder.")},
            strict=True,
        )
        gru.eval().requires_grad_(False).cuda()
    count = 0
    peaks = {}
    hidden = []
    for r in seq:
        sid = r["sequence_id"]
        meta, x = arrays[sid]
        label = by_id[sid]["label"]
        check(by_id[sid]["split"] == "validation" and int(r["label"]) == label, "Label")
        valid = pair_check(meta, links[sid]) if name != "wide" else None
        err = {}
        if name == "wide":
            z = F.relu(linear(F.relu(linear(x, weights, "encoder.0")), weights, "encoder.2"))
            mse = (x - decode(z, weights)).square().mean(1)
            for a in meta["records"]:
                if a["row_index"] is not None:
                    err[a["track_id"], a["sample_index"]] = mse[a["row_index"]].item()
        else:
            y = forecast(x[torch.tensor([v[0] for v in valid.values()])], weights)
            mse = (x[[v[1] for v in valid.values()]] - y).square().mean(1)
            err = dict(zip(valid, mse.tolist(), strict=True))
        exact = single_cuda(x, gpu, gru, meta, valid)
        cpu_trace[sid] = {
            (tr, j): min(err[tr, k] for k in (j - 2, j - 1, j))
            for tr, j in err
            if (tr, j - 1) in err and (tr, j - 2) in err
        }
        cpu_peaks[sid] = (max(cpu_trace[sid].values(), default=None), label)
        for a, w in zip(
            sorted(meta["records"], key=lambda a: (a["sample_index"], a["track_id"] or -1)),
            ww[sid],
            strict=True,
        ):
            key = (a["track_id"], a["sample_index"])
            check(
                key == (maybe(w["track_id"], int), int(w["sample_index"]))
                and all(
                    float(w[k]) == a[k]
                    for k in ("start_ms", "end_ms", "available_at_ms", "window_id")
                ),
                "Alignment",
            )
            value = maybe(w["raw_score"])
            if key in err:
                check(
                    value is not None and exact[key] == value,
                    f"CUDA MSE check {name} {sid} {key}: {exact[key]} vs {value}",
                )
                outside_cpu_tolerance += int(
                    not math.isclose(err[key], value, rel_tol=1e-5, abs_tol=1e-6)
                )
                max_relative = max(max_relative, abs(err[key] - value) / max(abs(value), 1e-30))
                max_error = max(max_error, abs(err[key] - value))
                count += 1
            else:
                check(
                    value is None
                    and w["reason"]
                    == (a["quality"] if a["row_index"] is None else "temporal_history_warmup"),
                    "Illegal observation",
                )
        peak, usable, ready, active, ev = recompute(ww[sid], meta, threshold)
        peaks[sid] = (peak, label)
        expected = sorted(
            [
                [
                    int(e["track_id"]),
                    float(e["confirmed_start_ms"]),
                    float(e["last_active_ms"]),
                    float(e["peak_score"]),
                    float(e["end_ms"]),
                    e["end_reason"],
                ]
                for e in ee[sid]
            ]
        )
        check(ev == expected and len(ev) == int(r["events"]), "Event mismatch")
        pred = None if peak is None else int(peak > threshold)
        kind = (
            "unknown" if pred is None else ("T" if pred == label else "F") + ("P" if pred else "N")
        )
        check(
            kind == r["outcome"] == comparison[sid][name]
            and pred == maybe(r["prediction"], int)
            and peak == maybe(r["sequence_score"]),
            "Video decision",
        )
        check(
            (len(usable), len(ready), meta["n_samples"] - 29)
            == tuple(
                int(r[k]) for k in ("n_valid_endpoints", "n_k3_endpoints", "n_scheduled_endpoints")
            ),
            "Timeline denominator",
        )
        shown = []
        samples = good_tracks(index["sequences"][sid])
        check(len(gg[sid]) == len(samples), "Grid ticks")
        for j, t in enumerate(gg[sid]):
            ms, fid, quality = samples[j]
            act = active.get(j, set())
            vis = {tr for tr in act if quality.get(tr, 0) >= 9}
            check(
                int(t["sample_index"]) == j
                and float(t["ms"]) == ms
                and act == set(map(int, t["active_tracks"].split()))
                and vis == set(map(int, t["visible_tracks"].split())),
                "Visibility check",
            )
            if vis:
                shown.append(ms)
            if act and not vis and ms == maybe(r["first_alarm_ms"]):
                hidden.append([sid, ms, fid, quality.get(next(iter(act)), 0)])
        check(
            int(r["active_ticks"]) == len(active) and int(r["visible_ticks"]) == len(shown),
            "Per-video alert ticks",
        )
        for field, val, suffix in [
            ("first_alarm_ms", min((e[1] for e in ev), default=None), "_s"),
            ("first_visible_ms", min(shown, default=None), "_visible_s"),
        ]:
            check(
                maybe(r[field]) == val
                and maybe(comparison[sid][name + suffix]) == (None if val is None else val / 1000),
                "First alert time",
            )
    check(best_cutoff(peaks) == threshold, "Validation selection mismatch")
    cpu_t = best_cutoff(cpu_peaks)
    changed = []
    for sid, ticks in cpu_trace.items():
        active = {
            (int(w["track_id"]), int(w["sample_index"]))
            for w in ww[sid]
            if w["state"] == "suspected_fall"
        }
        if active != {k for k, v in ticks.items() if v > cpu_t}:
            changed.append(sid)
    return {
        "count": count,
        "cuda_single_exact_matches": count,
        "cpu_recomputed_cutoff_diagnostic_only": cpu_t,
        "cpu_changed_active_tick_videos": changed,
        "cpu_outside_abs1e_6_rel1e_5": outside_cpu_tolerance,
        "max_relative_cpu_mse_difference": max_relative,
        "max_abs_cpu_mse_difference": max_error,
        "windows": len(windows),
        "events": len(events),
        "samples": len(grid),
        "first_alarm_hidden_sid_ms_source_good_joints": hidden,
        "tp_tn_fp_fn_unknown": summary_check(seq, m),
    }


@torch.inference_mode()
def verify():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    lock = verify_lock()
    verify_files(read(RUN / "fit-hashes.json"))
    verify_files(read(OUT / "result-hashes.json"))
    index = read(RUN / "dataset-index.json")
    check(
        index == read(SCOPED)
        and index["split_manifest"]["split_hash"] == SPLIT
        and index["recipe_hash"] == RECIPE,
        "Provenance",
    )
    entries = index["split_manifest"]["sequences"]
    by_id = {r["sequence_id"]: r for r in entries}
    train = [s["sequence_id"] for s in entries if s["split"] == "train"]
    check(len(train) == 24 and all(by_id[s]["label"] == 0 for s in train), "Train only")
    val = [s["sequence_id"] for s in entries if s["split"] == "validation"]
    val_adl = [s for s in val if not by_id[s]["label"]]
    check(len(val_adl) == 8 and len(val) == 23, "Validation scope")
    for s in entries:
        if s["split"] == "test":
            rec = index["sequences"][s["sequence_id"]]
            check(
                rec["status"] == "not_prepared"
                and "feature_path" not in rec
                and "pose_path" not in rec,
                "Test isolation",
            )
    arrays = {}
    for sid in train + val:
        p = Path(index["sequences"][sid]["feature_path"])
        meta = read(p.with_suffix(".json"))
        check(
            meta["sequence_id"] == sid
            and meta["split"] == by_id[sid]["split"]
            and meta["recipe_hash"] == RECIPE
            and meta["split_hash"] == SPLIT,
            "Feature source",
        )
        with np.load(p, allow_pickle=False) as f:
            arrays[sid] = (meta, f["features"])
    x = np.concatenate([arrays[s][1] for s in train]).astype(np.float64)
    mu = x.mean(0)
    std = x.std(0)
    std[std == 0] = 1
    for p in (RUN / "fit/scaler.npz", WIDE / "scaler.npz"):
        with np.load(p, allow_pickle=False) as f:
            check(
                np.array_equal(mu, f["mean"]) and np.array_equal(std, f["scale"]),
                "Scaler must match only raw Train ADL",
            )
    arrays = {
        s: (m, torch.from_numpy(((v - mu) / std).astype(np.float32)))
        for s, (m, v) in arrays.items()
    }
    fit = read(RUN / "fit/training.json")
    check(
        fit["train_hashes"] == {s: arrays[s][0]["array_sha256"] for s in train},
        "Train hash identity",
    )
    for mode, ids, name in [
        ("train", train, "train_pairs"),
        ("checkpoint", val_adl, "checkpoint_adl_pairs"),
    ]:
        g = grouped(table(RUN / f"fit/{mode}-pairs.csv"))
        check(
            set(g) == set(ids)
            and fit[name] == {s: len(pair_check(arrays[s][0], g[s])) for s in ids},
            "Train or checkpoint leakage",
        )
    cpu = torch.load(RUN / "fit/model.pt", map_location="cpu", weights_only=True)
    hist = table(RUN / "fit/loss.csv")
    best = float("inf")
    for n, r in enumerate(hist, 1):
        loss = float(r["validation_adl_mse"])
        if loss < best - 1e-6:
            best = loss
            epoch = n
        check(
            n == int(r["epoch"])
            and n - epoch == int(r["stale"])
            and (n - epoch < 10 or n == len(hist)),
            "Early stopping",
        )
    check(
        epoch == cpu["best_epoch"] == fit["best_epoch"]
        and (len(hist) == 100 or len(hist) == epoch + 10)
        and best == fit["best_loss"] == cpu["best_validation_adl_mse"],
        "Checkpoint",
    )
    sq = []
    for sid in val_adl:
        m, t = arrays[sid]
        pairs = list(hist_keys(m).values())
        sq.extend(
            (forecast(t[[q[0] for q in pairs]], cpu["state_dict"]) - t[[q[1] for q in pairs]])
            .square()
            .mean(1)
            .tolist()
        )
    check(abs(statistics.mean(sq) - best) < 1e-6, "Selected normal Validation loss")
    summary = read(OUT / "summary.json")
    comparison = {r["sequence_id"]: r for r in table(OUT / "comparison.csv")}
    check(
        set(comparison) == set(val) and len(table(OUT / "comparison.csv")) == len(val),
        "Paired coverage",
    )
    links = grouped(table(OUT / "validation-pairs.csv"))
    check(set(links) == set(val), "Validation sources")
    results = {
        "protected": len(lock["preserved"]),
        "scaler_train_rows": len(x),
        "train_videos": len(train),
        "training_pairs": sum(fit["train_pairs"].values()),
        "checkpoint_adl_videos": len(val_adl),
        "checkpoint_pairs": len(sq),
        "best_normal_loss_cpu": statistics.mean(sq),
        "validation_pairs": sum(map(len, links.values())),
        "test_arrays_loaded": 0,
    }
    for name, state in [
        (
            "wide",
            torch.load(WIDE / "autoencoder.pt", map_location="cpu", weights_only=True)[
                "state_dict"
            ],
        ),
        ("predictive", cpu["state_dict"]),
    ]:
        results[name] = audit_branch(name, summary, arrays, index, links, by_id, state, comparison)
    for key, part, suffix in [
        ("timing", "delta_s", "_s"),
        ("visibility", "visible_delta_s", "_visible_s"),
    ]:
        ds = []
        for r in comparison.values():
            a, b = maybe(r["wide" + suffix]), maybe(r["predictive" + suffix])
            if None in (a, b):
                check(not r[part], "Missing alarm must not be timed")
            else:
                check(abs(float(r[part]) - (b - a)) < 1e-9, "Timing delta")
                if r["wide"] == r["predictive"] == "TP":
                    ds.append(b - a)
        t = summary[key]
        check(
            len(ds) == t["both_tp_with_times"]
            and sum(z < 0 for z in ds) == t["earlier"]
            and ds.count(0) == t["same"]
            and sum(z > 0 for z in ds) == t["later"]
            and abs(statistics.median(ds) - t["median_s"]) < 1e-9,
            "Paired timing",
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true", help="Create a new verification file once")
    args = parser.parse_args()
    result = verify()
    print(result)
    if args.record:
        save(OUT / "verification.json", result)

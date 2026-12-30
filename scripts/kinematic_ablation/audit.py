"""Independent read-only check of removal, original observations, model and three event streams."""

import argparse
import math
import os
import statistics

import numpy as np
import torch

from scripts.kinematic_ae import experiment as full
from scripts.kinematic_ae.audit import derive_independent, network
from scripts.predictive_ae.audit import (
    best_cutoff,
    good_tracks,
    grouped,
    maybe,
    recompute,
    summary_check,
)
from scripts.predictive_ae.protocol import REF, SCOPED, WIDE, check, read, save, table, verify_files

from .experiment import CACHE, FIT, KEPT, METHOD, OUT, RECIPE4, RUN, verify_lock


def observations():
    index = read(SCOPED)
    check(
        index == read(RUN / "dataset-index.json")
        and index["preparation_scope"] == ["train", "validation"],
        "Scoped index",
    )
    entries = {s["sequence_id"]: s for s in index["split_manifest"]["sequences"]}
    train = [k for k, s in entries.items() if s["split"] == "train"]
    val = [k for k, s in entries.items() if s["split"] == "validation"]
    normal = [k for k in val if entries[k]["label"] == 0]
    check(
        len(entries) == 70
        and len(train) == 24
        and all(entries[k]["label"] == 0 for k in train)
        and len(val) == 23
        and len(normal) == 8,
        "ADL scope",
    )
    for sid in set(entries) - set(train + val):
        r = index["sequences"][sid]
        check(
            entries[sid]["split"] == "test"
            and not r.keys() & {"pose_path", "feature_path"}
            and r["status"] == "not_prepared",
            "Test isolation",
        )
    check(
        {p.name for p in CACHE.iterdir()}
        == {s + ext for s in train + val for ext in (".npz", ".json")},
        "Extra or missing data",
    )
    arrays = {}
    max_error = 0.0
    for sid in train + val:
        meta, all_five, err = derive_independent(
            index["sequences"][sid], sid, entries[sid]["split"]
        )
        max_error = max(err, max_error)
        side = read(CACHE / (sid + ".json"))
        check(
            side["recipe"] == RECIPE4
            and side["sequence_id"] == sid
            and side["split"] == entries[sid]["split"]
            and side["records"] == read(full.CACHE / (sid + ".json"))["records"],
            "Derived source",
        )
        with np.load(CACHE / (sid + ".npz"), allow_pickle=False) as z:
            four = z["motion"]
        check(four.shape == (len(all_five), 25, 4), "Exact width")
        # Assemble by explicit time offset, independently of the ablation helper.
        for t in range(25):
            check(
                np.array_equal(four[:, t], all_five[:, 512 + 5 * t : 516 + 5 * t]),
                "Retained dimensions",
            )
        arrays[sid] = (meta, all_five, np.column_stack((all_five[:, :512], four.reshape(-1, 100))))
    return index, entries, train, val, normal, arrays, max_error


def verify_fit(arrays, train, normal):
    cfg = read(FIT / "training.json")
    for key, ids in [("train", train), ("validation_adl", normal)]:
        check(cfg[key] == {s: len(arrays[s][2]) for s in ids}, "Normal IDs")
    training = np.concatenate([arrays[s][1] for s in train]).astype(np.float64)
    mean, sd = training.mean(0), training.std(0)
    sd[sd == 0] = 1.0
    select = {
        "wide": list(range(512)),
        "five": list(range(637)),
        "four": [j for j in range(637) if j < 512 or (j - 512) % 5 < 4],
    }
    for name, path in [("wide", WIDE), ("five", full.FIT), ("four", FIT)]:
        with np.load(path / "scaler.npz", allow_pickle=False) as z:
            check(
                np.array_equal(mean[select[name]], z["mean"])
                and np.array_equal(sd[select[name]], z["scale"]),
                "Train-only scale",
            )

    def normalize(x, name):
        cols = select[name]
        return torch.as_tensor(((x - mean[cols]) / sd[cols]).astype(np.float32), device="cuda")

    checkpoint = torch.load(FIT / "model.pt", map_location="cuda", weights_only=True)
    check(
        checkpoint["method"] == METHOD
        and checkpoint["motion_recipe"] == RECIPE4
        and checkpoint["input_dim"] == 612,
        "Wrong model",
    )
    best = stop = math.inf
    hist = table(FIT / "training-history.csv")
    for i, r in enumerate(hist, 1):
        loss = float(r["val_normal_loss"])
        if loss < best:
            best, epoch = loss, i
        if loss < stop - 1.0e-6:
            stop, changed = loss, i
        check(
            int(r["best_epoch"]) == epoch
            and int(r["epoch"]) == i
            and i - changed == int(r["stale"])
            and (i - changed < 10 or i == len(hist)),
            "Stopping",
        )
    check(
        (i == 100 or i == changed + 10)
        and epoch == cfg["best_epoch"] == checkpoint["best_epoch"]
        and i == cfg["epochs"]
        and best == cfg["best_loss"] == checkpoint["val_normal_loss"],
        "Best epoch",
    )
    z = normalize(np.concatenate([arrays[s][2] for s in normal]), "four")
    net = checkpoint["state_dict"]
    mse = np.concatenate(
        [(network(x, net) - x).square().mean(1).cpu().numpy() for x in z.split(256)]
    ).astype(float)
    check(mse.mean() == best and len(mse) == 1427, "Normal Validation MSE")
    return normalize, net, best


def verify_model(name, weights, normalize, arrays, index, entries, summary, comparison):
    info = summary[name]
    cutoff = info["threshold"]
    csv = {k: table(OUT / f"{name}-{k}.csv") for k in ("windows", "events", "sequences", "display")}
    if name == "wide":
        for k in ("events", "sequences", "windows"):
            orig = table(REF / (k + ".csv"))
            check([{f: r[f] for f in orig[0]} for r in csv[k]] == orig, "Wide fidelity")
        check(read(WIDE / "threshold.json")["threshold"] == cutoff, "Wide threshold")
    elif name == "five":
        for k, r in csv.items():
            check(r == table(full.OUT / f"kinematic-{k}.csv"), "Full motion reference")
        check(cutoff == read(full.OUT / "summary.json")["kinematic"]["threshold"], "Five threshold")
    else:
        check(cutoff == read(OUT / "calibration.json")["chosen"]["threshold"], "Ablation threshold")
    windows, events, grid = map(grouped, (csv["windows"], csv["events"], csv["display"]))
    contrib = grouped(table(OUT / "residuals.csv"))
    check(
        set(windows)
        == set(grid)
        == set(contrib)
        == set(comparison)
        == {r["sequence_id"] for r in csv["sequences"]}
        and set(events) <= set(comparison),
        "Validation IDs",
    )
    peaks = {}
    hidden = []
    count = 0
    for row in csv["sequences"]:
        sid = row["sequence_id"]
        label = entries[sid]["label"]
        pair = comparison[sid]
        check(
            label == int(row["label"]) == int(pair["label"])
            and entries[sid]["split"] == "validation",
            "Labels",
        )
        meta, five, four = arrays[sid]
        z = normalize({"wide": five[:, :512], "five": five, "four": four}[name], name)
        errors = [(network(v, weights) - v).square() for v in z.split(1)]
        scores = torch.stack([v.mean() for v in errors]).cpu().tolist()
        count += len(scores)
        if name == "four":
            for j, (r, err) in enumerate(
                zip(contrib[sid], torch.cat(errors).cpu().numpy().astype(float), strict=True)
            ):
                check(
                    j == int(r["row"])
                    and scores[j] == float(r["raw_score"])
                    and math.isclose(float(r["stgcn"]), sum(err[:512]) / 612, abs_tol=1.0e-12),
                    "Contribution check",
                )
                for k, ch in enumerate(KEPT):
                    check(
                        math.isclose(float(r[ch]), sum(err[512 + k :: 4]) / 612, abs_tol=1.0e-12),
                        "Per-channel contributions",
                    )
        orig = sorted(meta["records"], key=lambda a: (a["sample_index"], a["track_id"] or -1))
        for a, b in zip(orig, windows[sid], strict=True):
            check(
                all(a[k] == maybe(b[k], int) for k in ("track_id", "sample_index", "window_id"))
                and all(a[k] == float(b[k]) for k in ("start_ms", "end_ms", "available_at_ms")),
                "Time and track",
            )
            i = a["row_index"]
            if i is None:
                check(not b["raw_score"] and b["reason"] == a["quality"], "Unknown reason")
            else:
                check(scores[i] == float(b["raw_score"]), f"{name} B=1 {sid} / {i}")
                if name == "four":
                    r = contrib[sid][i]
                    check(
                        all(r[k] == b[k] for k in ("track_id", "sample_index", "available_at_ms")),
                        "Alignment",
                    )
        peak, valid, ready, active, independent = recompute(windows[sid], meta, cutoff)
        peaks[sid] = peak, label
        observed = sorted(
            [
                [
                    int(a["track_id"]),
                    float(a["confirmed_start_ms"]),
                    float(a["last_active_ms"]),
                    float(a["peak_score"]),
                    float(a["end_ms"]),
                    a["end_reason"],
                ]
                for a in events[sid]
            ]
        )
        check(
            independent == observed
            and len(independent) == int(row["events"]) == int(pair[name + "_events"]),
            "Event start/end/peak",
        )
        pred = None if peak is None else int(peak > cutoff)
        kind = (
            "unknown" if pred is None else ("T" if pred == label else "F") + ("P" if pred else "N")
        )
        check(
            pred == maybe(row["prediction"], int)
            and kind == pair[name] == row["outcome"]
            and peak == maybe(row["sequence_score"]) == maybe(pair[name + "_sequence_score"]),
            "Outcome",
        )
        check(
            (len(valid), len(ready), meta["n_samples"] - 29)
            == tuple(
                int(row[k])
                for k in ("n_valid_endpoints", "n_k3_endpoints", "n_scheduled_endpoints")
            )
            == tuple(int(pair[k]) for k in ("valid", "k3_endpoints", "scheduled")),
            "Denominators",
        )
        first = min((v[1] for v in independent), default=None)
        observed_grid = good_tracks(index["sequences"][sid])
        check(len(observed_grid) == len(grid[sid]), "Display denominator")
        visible = []
        for j, t in enumerate(grid[sid]):
            ms, fid, quality = observed_grid[j]
            alarms = active.get(j, set())
            shown = {track for track in alarms if quality.get(track, 0) >= 9}
            check(
                int(t["sample_index"]) == j
                and float(t["ms"]) == ms
                and alarms == set(map(int, t["active_tracks"].split()))
                and shown == set(map(int, t["visible_tracks"].split())),
                "Visible gate",
            )
            if shown:
                visible.append(ms)
            if ms == first and not shown:
                hidden.append([sid, ms, fid, max(quality.get(k, 0) for k in alarms)])
        check(
            len(visible) == int(row["visible_ticks"]) and len(active) == int(row["active_ticks"]),
            "Active ticks",
        )
        for field, val, suffix in [
            ("first_alarm_ms", first, "_s"),
            ("first_visible_ms", min(visible, default=None), "_visible_s"),
        ]:
            check(
                maybe(row[field]) == val
                and maybe(pair[name + suffix]) == (None if val is None else val / 1000),
                "Alarm time",
            )
    check(best_cutoff(peaks) == cutoff, "Calibration check")
    return {
        "scores_exact": count,
        "tp_tn_fp_fn_unknown": summary_check(csv["sequences"], info),
        "events": len(csv["events"]),
        "track_windows": len(csv["windows"]),
        "display_ticks": len(csv["display"]),
        "initial_hidden_id_ms_source_good_joints": hidden,
    }


@torch.inference_mode()
def audit():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    lock = verify_lock()
    for p in (RUN / "cache-hashes.json", RUN / "fit-hashes.json", OUT / "result-hashes.json"):
        verify_files(read(p))
    index, entries, train, val, normal, arrays, max_error = observations()
    normalize, state, best = verify_fit(arrays, train, normal)
    summary = read(OUT / "summary.json")
    paired = {r["sequence_id"]: r for r in table(OUT / "comparison.csv")}
    check(set(paired) == set(val) and len(table(OUT / "comparison.csv")) == 23, "Validation list")
    results = {
        "preserved_hashes": len(lock["protected"]),
        "max_abs_motion_error": max_error,
        "kept_exact_rows": sum(len(a[2]) for a in arrays.values()),
        "train_rows": sum(len(arrays[s][2]) for s in train),
        "val_normal_rows": sum(len(arrays[s][2]) for s in normal),
        "best_val_mse": best,
        "test_arrays": 0,
    }
    for name, p in [
        ("wide", WIDE / "autoencoder.pt"),
        ("five", full.FIT / "model.pt"),
        ("four", None),
    ]:
        net = torch.load(p, map_location="cuda", weights_only=True)["state_dict"] if p else state
        results[name] = verify_model(name, net, normalize, arrays, index, entries, summary, paired)
    for ref in ("wide", "five"):
        for mode, suffix, prefix in [
            ("alarm", "_s", "delta_"),
            ("visible", "_visible_s", "visible_delta_"),
        ]:
            t = summary["vs_" + ref][mode]
            ds = []
            for r in paired.values():
                a, b = maybe(r[ref + suffix]), maybe(r["four" + suffix])
                d = maybe(r[prefix + ref + "_s"])
                if None in (a, b):
                    check(d is None, "Unpaired")
                else:
                    check(abs(d - (b - a)) < 1e-9, "Delta")
                    if r[ref] == r["four"] == "TP":
                        ds.append(b - a)
            check(
                len(ds) == t["n"]
                and sum(d < 0 for d in ds) == t["earlier"]
                and ds.count(0) == t["same"]
                and sum(d > 0 for d in ds) == t["later"]
                and abs(statistics.median(ds) - t["median_s"]) < 1e-9,
                "Paired timing",
            )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = audit()
    if args.record:
        save(OUT / "verification.json", result)
    print(result)

"""Read-only independent recomputation from pose arrays, checkpoints and official CSV."""

import argparse
import math
import os
import statistics
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from scripts.predictive_ae.audit import (
    best_cutoff,
    good_tracks,
    grouped,
    maybe,
    recompute,
    summary_check,
)
from scripts.predictive_ae.protocol import (
    RECIPE,
    REF,
    SCOPED,
    SPLIT,
    WIDE,
    check,
    read,
    save,
    table,
    verify_files,
)

from .experiment import CACHE, FIT, METHOD, MOTION, OUT, RUN, verify_settings
from .features import CHANNELS


def derive_independent(entry, sid, split):
    """Reconstruct tracks from source metadata without WindowBuilder or the feature transform."""
    p = Path(entry["pose_path"])
    pose = read(p.with_suffix(".json"))
    f = Path(entry["feature_path"])
    wide = read(f.with_suffix(".json"))
    for m in (pose, wide):
        check(
            (m["sequence_id"], m["split_hash"], m["recipe_hash"], m["split"], m["source_hash"])
            == (sid, SPLIT, RECIPE, split, entry["source_hash"]),
            "Wrong original source",
        )
    with np.load(p, allow_pickle=False) as z:
        points = z["keypoints"].astype(np.float64)
    with np.load(f, allow_pickle=False) as z:
        original = z["features"]
    by_index = sorted(
        (r for r in wide["records"] if r["row_index"] is not None), key=lambda r: r["row_index"]
    )
    d = read(CACHE / (sid + ".json"))
    check(
        d["recipe"] == MOTION
        and d["sequence_id"] == sid
        and d["split"] == split
        and d["kind"] == "motion_25x5"
        and d["base_sha"] == wide["array_sha256"]
        and d["pose_sha"] == pose["array_sha256"],
        "Cache identity",
    )
    frames = pose["frames"]
    ts = np.array([fr["timestamp_ms"] for fr in frames])
    tick = ts[0] + np.arange(entry["n_samples"]) * (1000 / 30)
    positions = np.searchsorted(ts, tick + 1.0e-7, side="right") - 1
    poses = {}
    for j, i in enumerate(positions):
        fr = frames[i]
        limit = max(50.0, 1000 / fr["source_fps"] if fr["source_fps"] else 0)
        if tick[j] - ts[i] > limit + 1.0e-7 or fr["source_missing"]:
            continue
        for ix in fr["pose_indices"]:
            tr = pose["poses"][ix]["track_id"]
            check(
                (tr, j) not in poses
                and pose["poses"][ix]["source_frame_id"] == fr["source_frame_id"],
                "Track identity",
            )
            poses[tr, j] = ix
    rows = []
    h = []
    for i, (a, b) in enumerate(zip(by_index, d["records"], strict=True)):
        tr, j = a["track_id"], a["sample_index"]
        check(
            b["row"] == a["row_index"] == i
            and tr == b["track_id"]
            and j == b["sample_index"]
            and a["window_id"] == b["window_id"]
            and tick[j] == a["available_at_ms"] == b["available_at_ms"]
            and tick[j - 29] == a["start_ms"] == b["start_ms"]
            and a["quality"] == "valid",
            "Time, quality or row mapping",
        )
        ix = [poses[tr, q] for q in range(j - 29, j + 1)]
        check(all(pose["poses"][n]["frame_size_wh"] == b["size"] for n in ix), "Resolution")
        rows.append(ix)
        h.append(b["size"][1])
    windows = points[rows]
    check(
        (
            np.count_nonzero(np.count_nonzero(windows[:, :, :, 2] >= 0.2, axis=2) >= 9, axis=1)
            >= 24
        ).all(),
        "Window quality",
    )
    height = np.asarray(h)

    def weight(a, b):
        c = a[:, :, 2].clip(0, 1) * b[:, :, 2].clip(0, 1)
        return c / c.sum(1)[:, None]

    def mean(w, d):
        return np.einsum("ij,ij->i", w, d)

    def spread(w, x):
        return np.sqrt(mean(w, (x - mean(w, x)[:, None]) ** 2))

    features = []
    for t in range(5, 30):
        first, lag, now = windows[:, 0], windows[:, t - 5], windows[:, t]
        a, b = weight(first, now), weight(lag, now)
        dx, dy = (now[:, :, :2] - lag[:, :, :2]).transpose(2, 0, 1)
        # Difference of weighted means and variance of the joint displacement.
        fall = mean(a, now[:, :, 1] - first[:, :, 1]) / height
        speed = mean(b, dy) / height / (5 / 30)
        shape = [(spread(a, now[:, :, j]) - spread(a, first[:, :, j])) / height for j in (0, 1)]
        rel = np.hypot(spread(b, dx), spread(b, dy)) * 6 / height
        features.append(np.stack([fall, speed, *shape, rel], axis=1))
    independent = np.stack(features, axis=1)
    with np.load(CACHE / (sid + ".npz"), allow_pickle=False) as z:
        motion = z["motion"]
    np.testing.assert_allclose(independent, motion, atol=2e-7, rtol=1e-6)
    return (
        wide,
        np.concatenate([original, motion.reshape(len(original), 125)], 1),
        float(np.max(abs(independent - motion))),
    )


def network(x, s):
    for j, k in enumerate(["encoder.0", "encoder.2", "decoder.0", "decoder.2"]):
        x = linear(x, s[k + ".weight"], s[k + ".bias"])
        if j < 3:
            x = x.relu()
    return x


def checkpoint_check(arrays, train, val_adl):
    train_x = np.concatenate([arrays[s][1] for s in train]).astype(np.float64)
    mu = train_x.mean(0)
    sigma = train_x.std(0)
    sigma[sigma == 0] = 1.0
    for path, n in [(WIDE / "scaler.npz", 512), (FIT / "scaler.npz", 637)]:
        with np.load(path, allow_pickle=False) as z:
            check(
                np.array_equal(z["mean"], mu[:n]) and np.array_equal(z["scale"], sigma[:n]),
                "Train-only scaler",
            )
    weights = torch.load(FIT / "model.pt", map_location="cuda", weights_only=True)
    check(weights["method"] == METHOD and weights["motion_recipe"] == MOTION, "Weight provenance")
    summary = read(FIT / "training.json")
    for ids, key in [(train, "train"), (val_adl, "validation_adl")]:
        check(summary[key] == {s: len(arrays[s][1]) for s in ids}, "Unexpected split in training")
    hist = table(FIT / "training-history.csv")
    best = stop = math.inf
    for n, r in enumerate(hist, 1):
        loss = float(r["val_normal_loss"])
        if loss < best:
            best, epoch = loss, n
        if loss < stop - 1e-6:
            stop, changed = loss, n
        check(
            int(r["epoch"]) == n
            and int(r["best_epoch"]) == epoch
            and n - changed == int(r["stale"])
            and (n - changed < 10 or n == len(hist)),
            "Stopping rule",
        )
    check(
        (n == 100 or n == changed + 10)
        and epoch == weights["best_epoch"] == summary["best_epoch"]
        and best == weights["val_normal_loss"] == summary["best_loss"],
        "Checkpoint",
    )

    def normalize(x):
        return torch.as_tensor(((x - mu) / sigma).astype(np.float32), device="cuda")

    val = normalize(np.concatenate([arrays[s][1] for s in val_adl]))
    mse = np.concatenate(
        [
            (network(v, weights["state_dict"]) - v).square().mean(1).cpu().numpy()
            for v in val.split(256)
        ]
    )
    check(mse.astype(float).mean() == best, "Checkpoint MSE")
    return normalize, weights["state_dict"], best


def audit_model(name, data, by_id, index, model, zscore, paired, summary):
    m = summary[name]
    threshold = m["threshold"]
    csv = {
        key: table(OUT / f"{name}-{key}.csv")
        for key in ("windows", "sequences", "events", "display")
    }
    if name == "wide":
        for key in ("windows", "sequences", "events"):
            base = table(REF / (key + ".csv"))
            check(
                [{k: r[k] for k in base[0]} for r in csv[key]] == base, "Original Wide file parity"
            )
        check(threshold == read(WIDE / "threshold.json")["threshold"], "Wide cutoff")
    else:
        check(threshold == read(OUT / "calibration.json")["chosen"]["threshold"], "New cutoff")
    w, e, g = map(grouped, (csv["windows"], csv["events"], csv["display"]))
    diag = grouped(table(OUT / "residuals.csv"))
    check(
        set(w) == set(g) == set(paired) == set(diag) == {r["sequence_id"] for r in csv["sequences"]}
        and set(e) <= set(w),
        "Only Validation",
    )
    peaks = {}
    hidden = []
    count = 0
    for r in csv["sequences"]:
        sid = r["sequence_id"]
        label = by_id[sid]["label"]
        source = paired[sid]
        check(
            by_id[sid]["split"] == "validation"
            and int(r["label"]) == int(source["label"]) == label,
            "Label identity",
        )
        meta, x = data[sid]
        z = zscore(x)
        if name == "wide":
            z = z[:, :512].contiguous()
        errors = [(network(v, model) - v).square() for v in z.split(1)]
        # Preserve the allocation alignment as well as the B=1 reduction shape for 637 columns.
        scores = torch.stack([v.mean() for v in errors]).cpu().tolist()
        residual = torch.cat(errors)
        count += len(scores)
        if name == "kinematic":
            for j, (a, err) in enumerate(
                zip(diag[sid], residual.cpu().numpy().astype(float), strict=True)
            ):
                check(
                    int(a["row"]) == j and float(a["raw_score"]) == scores[j],
                    f"Residual identity {sid} row {j}: {a['raw_score']} / {scores[j]}",
                )
                check(
                    math.isclose(
                        float(a["stgcn_contribution"]), sum(err[:512]) / 637, abs_tol=1.0e-12
                    )
                    and math.isclose(
                        float(a["motion_contribution"]), sum(err[512:]) / 637, abs_tol=1.0e-12
                    ),
                    "Residual totals",
                )
                for k, ch in enumerate(CHANNELS):
                    check(
                        math.isclose(float(a[ch]), sum(err[512 + k :: 5]) / 637, abs_tol=1.0e-12),
                        "Channel MSE",
                    )
        for a, b in zip(
            sorted(meta["records"], key=lambda q: (q["sample_index"], q["track_id"] or -1)),
            w[sid],
            strict=True,
        ):
            check(
                all(a[k] == maybe(b[k], int) for k in ("track_id", "sample_index", "window_id"))
                and all(a[k] == float(b[k]) for k in ("start_ms", "end_ms", "available_at_ms")),
                "Schedule",
            )
            i = a["row_index"]
            check(
                (i is None and not b["raw_score"] and b["reason"] == a["quality"])
                or (i is not None and scores[i] == float(b["raw_score"])),
                "B=1 MSE or quality",
            )
        peak, valid, ready, active, events = recompute(w[sid], meta, threshold)
        peaks[sid] = (peak, label)
        actual = sorted(
            [
                [
                    int(a["track_id"]),
                    float(a["confirmed_start_ms"]),
                    float(a["last_active_ms"]),
                    float(a["peak_score"]),
                    float(a["end_ms"]),
                    a["end_reason"],
                ]
                for a in e[sid]
            ]
        )
        check(actual == events and len(actual) == int(r["events"]), "Event bounds")
        pred = None if peak is None else int(peak > threshold)
        outcome = (
            "unknown" if pred is None else ("T" if pred == label else "F") + ("P" if pred else "N")
        )
        check(
            outcome == r["outcome"] == source[name]
            and pred == maybe(r["prediction"], int)
            and peak == maybe(r["sequence_score"]) == maybe(source[name + "_sequence_score"]),
            "Film decision",
        )
        check(
            (len(valid), len(ready), meta["n_samples"] - 29)
            == tuple(
                int(r[k]) for k in ("n_valid_endpoints", "n_k3_endpoints", "n_scheduled_endpoints")
            )
            == tuple(int(source[k]) for k in ("valid", "k3_endpoints", "scheduled")),
            "Coverage",
        )
        grid = good_tracks(index["sequences"][sid])
        visible = []
        check(len(g[sid]) == len(grid), "Display count")
        first = min((ev[1] for ev in events), default=None)
        for j, t in enumerate(g[sid]):
            ms, fid, conf = grid[j]
            alarms = active.get(j, set())
            shown = {tr for tr in alarms if conf.get(tr, 0) >= 9}
            check(
                int(t["sample_index"]) == j
                and ms == float(t["ms"])
                and alarms == set(map(int, t["active_tracks"].split()))
                and shown == set(map(int, t["visible_tracks"].split())),
                "Display quality",
            )
            if shown:
                visible.append(ms)
            if first == ms and not shown:
                hidden.append(
                    {
                        "id": sid,
                        "ms": ms,
                        "frame": fid,
                        "good_joints": max((conf.get(t, 0) for t in alarms), default=0),
                    }
                )
        check(
            len(visible) == int(r["visible_ticks"]) and len(active) == int(r["active_ticks"]),
            "Alert ticks",
        )
        for field, time, suffix in [
            ("first_alarm_ms", first, "_s"),
            ("first_visible_ms", min(visible, default=None), "_visible_s"),
        ]:
            check(
                time == maybe(r[field])
                and maybe(source[name + suffix]) == (None if time is None else time / 1000),
                "Paired alarm time",
            )
    check(best_cutoff(peaks) == threshold, "Validation-only calibration")
    return {
        "score_exact_matches": count,
        "tp_tn_fp_fn_unknown": summary_check(csv["sequences"], m),
        "window_rows": len(csv["windows"]),
        "events": len(csv["events"]),
        "checked_samples": len(csv["display"]),
        "first_hidden": hidden,
    }


@torch.inference_mode()
def verify():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    lock = verify_settings()
    for p in [RUN / "cache-hashes.json", RUN / "fit-hashes.json", OUT / "result-hashes.json"]:
        verify_files(read(p))
    index = read(SCOPED)
    check(
        index == read(RUN / "dataset-index.json")
        and index["preparation_scope"] == ["train", "validation"],
        "Scoped index",
    )
    src = index["split_manifest"]["sequences"]
    by_id = {s["sequence_id"]: s for s in src}
    train = [s for s in by_id if by_id[s]["split"] == "train"]
    val = [s for s in by_id if by_id[s]["split"] == "validation"]
    normals = [s for s in val if not by_id[s]["label"]]
    check(
        (len(train), len(val), len(normals), len(src)) == (24, 23, 8, 70)
        and all(by_id[s]["label"] == 0 for s in train),
        "Split",
    )
    for sid in set(by_id) - set(train + val):
        entry = index["sequences"][sid]
        check(
            by_id[sid]["split"] == "test"
            and entry["status"] == "not_prepared"
            and not {"pose_path", "feature_path"} & entry.keys(),
            "Test isolation",
        )
    check(
        {x.stem for x in CACHE.iterdir()} == set(val + train) and len(list(CACHE.iterdir())) == 94,
        "Cache boundary",
    )
    data = {}
    err = []
    for sid in train + val:
        m, x, d = derive_independent(index["sequences"][sid], sid, by_id[sid]["split"])
        data[sid] = (m, x)
        err.append(d)
    standardize, model, best = checkpoint_check(data, train, normals)
    summary = read(OUT / "summary.json")
    paired = {r["sequence_id"]: r for r in table(OUT / "comparison.csv")}
    check(set(paired) == set(val) and len(table(OUT / "comparison.csv")) == 23, "Pair cardinality")
    results = {
        "old_hashes": len(lock["protected"]),
        "motion_windows": sum(len(v[1]) for v in data.values()),
        "max_abs_motion_difference": max(err),
        "scaler_train_rows": sum(len(data[s][1]) for s in train),
        "normal_validation_rows": sum(len(data[s][1]) for s in normals),
        "best_mse": best,
        "test_arrays": 0,
    }
    original = torch.load(WIDE / "autoencoder.pt", map_location="cuda", weights_only=True)[
        "state_dict"
    ]
    for name, state in [("wide", original), ("kinematic", model)]:
        results[name] = audit_model(name, data, by_id, index, state, standardize, paired, summary)
    for key, part, suffix in [
        ("paired_alarms", "delta_s", "_s"),
        ("paired_visible", "visible_delta_s", "_visible_s"),
    ]:
        ds = []
        for r in paired.values():
            a, b = maybe(r["wide" + suffix]), maybe(r["kinematic" + suffix])
            if None in (a, b):
                check(not r[part], "Unpaired delta")
            else:
                check(abs(float(r[part]) - (b - a)) < 1e-9, "Delta")
                if r["wide"] == r["kinematic"] == "TP":
                    ds.append(b - a)
        t = summary[key]
        check(
            len(ds) == t["n"]
            and sum(z < 0 for z in ds) == t["earlier"]
            and ds.count(0) == t["same"]
            and sum(z > 0 for z in ds) == t["later"]
            and math.isclose(statistics.median(ds), t["median_s"], abs_tol=1e-9),
            "Paired counts",
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    result = verify()
    if parser.parse_args().record:
        save(OUT / "verification.json", result)
    print(result)

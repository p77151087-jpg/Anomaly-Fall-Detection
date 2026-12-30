"""Frozen replay of the two sealed AEs. Read-only unless explicitly exporting a new bundle."""

import sys
from pathlib import Path

import numpy as np

from scripts.predictive_ae.fit import setup
from scripts.predictive_ae.protocol import check, csv_new, read, save, table

from .observations import frame_rows, summary, timeline, window
from .sources import (
    BASE,
    CASES,
    DIR,
    GROUPS,
    OUT,
    PAIRS,
    QA,
    Frozen,
    image_files,
    pair,
    release_files,
    rows_by_id,
    scope,
)

GROUP_NAMES = list(GROUPS)


def k3_at(values, tid, tick):
    scores = [values.get((tid, i)) for i in range(tick - 2, tick + 1)]
    return min(scores) if None not in scores else None


def peak_summary(rows, kind):
    raw = kind + "_raw"
    score = kind + "_k3"
    lookup = {(x["track"], x["tick"]): x for x in rows}
    hits = [x for x in rows if x[score] is not None]
    if not hits:
        return None
    top = max(hits, key=lambda x: x[score])
    tr, j = top["track"], top["tick"]
    seq = [lookup[tr, i] for i in range(j - 2, j + 1)]
    low = min(seq, key=lambda x: x[raw])
    check(low[raw] == top[score], "K3 must be a minimum")
    return {
        "model": kind,
        "sequence_id": top["sequence_id"],
        "track": tr,
        "first": j - 2,
        "last": j,
        "limiting_tick": low["tick"],
        "peak_k3": top[score],
        "threshold": top[kind + "_tau"],
        "margin": top[score] - top[kind + "_tau"],
        "triple_mean": float(np.mean([a[raw] for a in seq])),
        **{"limiting_" + k: low[kind + "_" + k] for k in GROUP_NAMES},
        **{"mean_" + k: float(np.mean([a[kind + "_" + k] for a in seq])) for k in GROUP_NAMES},
    }


def readiness():
    prior = release_files()
    idx, items = scope()
    rgb = image_files(idx, items)
    check(len(prior) == 1494 and len(rgb) == 24, "Unexpected source extent")
    return idx, items, prior, rgb


def sequence(idx, items, sid, frozen, refs, train_max):
    grid, tracks = timeline(idx, items, sid)
    keys, a = pair(idx, items, sid)
    case = sid in CASES
    val = items[sid]["split"] == "validation"
    rows = []
    for i, k in enumerate(keys):
        j, t = k["sample_index"], k["track_id"]
        seq = window(tracks, t, j)
        check(k["row"] == i and seq[-1]["ms"] == k["available_at_ms"], "Grid mismatch")
        q = summary(seq, k["size"], a["signed"][i])
        check(q["good30"] >= 24, "Low quality")
        rows.append(
            {
                "sequence_id": sid,
                "split": items[sid]["split"],
                "label": items[sid]["label"],
                "track": t,
                "tick": j,
                "ms": k["available_at_ms"],
                "source": grid[j][1],
                "observed": int(np.isfinite(a["signed"][i]).sum()),
                **q,
            }
        )
    error = 0.0
    z0 = None
    for model, net in frozen.items():
        z, score, blocks, eps = net.decompose(a[model])
        error = max(error, eps)
        vals = {(r["track"], r["tick"]): float(score[i]) for i, r in enumerate(rows)}
        check(len(vals) == len(rows), "Duplicate row")
        prior = refs[model] if val else None
        if val:
            saved = prior["residuals"][sid]
            check(len(saved) == len(rows), "Unmatched residuals")
            old_grid = {
                (int(v["track_id"]), int(v["sample_index"])): v
                for v in prior["new-windows"][sid]
                if v["raw_score"]
            }
            check(old_grid.keys() == vals.keys(), "Legal endpoints")
        for i, r in enumerate(rows):
            key = (r["track"], r["tick"])
            k3 = k3_at(vals, *key)
            if val:
                row = saved[i]
                check(
                    (
                        int(row["row"]),
                        int(row["track_id"]),
                        int(row["sample_index"]),
                        float(row["available_at_ms"]),
                        int(row["observed"]),
                    )
                    == (i, *key, r["ms"], r["observed"]),
                    "Residual pairing",
                )
                check(
                    float(row["raw_score"]) == vals[key] == float(old_grid[key]["raw_score"]),
                    "Frozen score",
                )
                check(
                    (float(old_grid[key]["event_score"]) if old_grid[key]["event_score"] else None)
                    == k3,
                    "Frozen K3",
                )
                check(
                    (old_grid[key]["state"] == "suspected_fall")
                    == (k3 is not None and k3 > net.tau),
                    "Strict threshold",
                )
                shcols = (
                    ("left_dy6", "right_dy6", "midpoint_v3")
                    if model == "signed"
                    else ("left_down6", "right_down6", "midpoint_down_v3")
                )
                np.testing.assert_allclose(
                    [
                        blocks["points"][i] + blocks["motion"][i],
                        blocks["body"][i],
                        blocks["shoulders"][i],
                    ],
                    [
                        float(row["pose"]),
                        float(row["body"]),
                        sum(float(row[k]) for k in (*shcols, "common_down6")),
                    ],
                    atol=1e-10,
                    rtol=1e-10,
                )
            r.update(
                {
                    model + "_raw": vals[key],
                    model + "_k3": k3,
                    model + "_tau": net.tau,
                    **{model + "_" + k: float(v[i]) for k, v in blocks.items()},
                }
            )
        if model == "signed":
            z0 = z
            motion = z[:, 256:512]
            for i, row in enumerate(rows):
                row["points_rms_z"] = float(np.sqrt(np.mean(z[i, :256].astype(float) ** 2)))
                row["motion_rms_z"] = float(np.sqrt(np.mean(motion[i].astype(float) ** 2)))
                row["motion_above_train_max"] = int((motion[i] > train_max).sum())
        else:
            check(
                z0 is not None and np.array_equal(z[:, :612], z0[:, :612]),
                "Different retained columns",
            )
    peaks = [peak_summary(rows, kind) for kind in PAIRS]
    check(all(peaks), "No peaks")
    if val:
        for p in peaks:
            orig = refs[p["model"]]["new-sequences"][sid][0]
            check(
                float(orig["sequence_score"]) == p["peak_k3"]
                and int(orig["prediction"]) == int(p["margin"] > 0),
                "Published peak",
            )
    frames = []
    if case:
        frames = frame_rows(sid, grid, tracks)
        look = {z["tick"]: z for z in rows}
        prior0, prior1 = [
            table(Path("runs") / name / "raw-validation" / sid / "display.csv")
            for name in (BASE, DIR)
        ]
        for f, b, c in zip(frames, prior0, prior1, strict=True):
            check(
                all(b[k] == c[k] for k in ["joints", "ms", "source", "sample_index"]),
                "Different raw inputs",
            )
            check(
                int(b["source"]) == f["source"]
                and float(b["ms"]) == f["ms"]
                and b["joints"] == ("1=" + str(f["joints"]) if f["joints"] is not None else ""),
                "Tick metadata",
            )
            f["valid_endpoint"] = int(f["tick"] in look)
            for k, w in (("signed", b), ("directional", c)):
                f[k + "_active"] = int(bool(w["active_tracks"]))
                f[k + "_visible"] = int(bool(w["visible_tracks"]))
                for field in ("_raw", "_k3"):
                    f[k + field] = look.get(f["tick"], {}).get(k + field)
                k3 = f[k + "_k3"]
                check(
                    f[k + "_active"] == int(k3 is not None and k3 > frozen[k].tau)
                    and f[k + "_visible"] == int(f[k + "_active"] and bool(f["good"])),
                    "Visibility",
                )
    return rows, peaks, frames, error


def reference(rows):
    fields = [
        "motion_rms_z",
        "points_rms_z",
        "motion_rms_xy",
        "motion_above_train_max",
        "shoulder_v3_max",
        "shoulder_px_s_max",
        "common_d6_max",
        "body_v5_max",
        "body_dy_max",
        "order_changes",
        "reliable_changes",
        "weak_energy_fraction",
        "directional_points",
        "directional_motion",
        "signed_motion",
        "signed_points",
    ]
    records = []
    for data in ["train_adl", "validation_adl", "validation_fall"]:
        group = [x for x in rows if (x["split"] + "_" + ("fall" if x["label"] else "adl")) == data]
        ids = sorted({x["sequence_id"] for x in group})
        for key in fields:
            series = [a[key] for a in group if a[key] is not None]
            peaks = [
                max(
                    [a[key] for a in group if a["sequence_id"] == sid and a[key] is not None],
                    default=None,
                )
                for sid in ids
            ]
            peaks = [x for x in peaks if x is not None]
            records.append(
                {
                    "set": data,
                    "feature": key,
                    "observed_windows": len(series),
                    "videos": len(peaks),
                    "median": float(np.median(series)),
                    "q95": float(np.quantile(series, 0.95)),
                    "q99": float(np.quantile(series, 0.99)),
                    "max": float(max(series)),
                    "median_video_max": float(np.median(peaks)),
                }
            )
    return records


def generate():
    idx, items, old, rgb = readiness()
    device = setup()
    frozen = {k: Frozen(k, device) for k in PAIRS}
    refs = {
        k: {f: rows_by_id(name, f) for f in ("residuals", "new-windows", "new-sequences")}
        for k, name in PAIRS.items()
    }
    train = [sid for sid, a in items.items() if a["split"] == "train"]
    check(len(train) == 24, "Train size")
    # Distribution summary only. No scaler fitting or threshold selection.
    m = frozen["signed"]
    mx = []
    for sid in train:
        _, a = pair(idx, items, sid)
        mx.append(a["signed"][:, 256:512].max(0))
    train_max = ((np.max(mx, 0) - m.mean[256:512]) / m.sd[256:512]).astype(np.float32)
    rows, peaks, frames = [], [], []
    err = 0.0
    for sid in items:
        values, tops, grid, discrepancy = sequence(idx, items, sid, frozen, refs, train_max)
        rows.extend(values)
        peaks.extend(tops)
        frames.extend(grid)
        err = max(err, discrepancy)
    n = sum(v["split"] == "train" for v in rows)
    check((len(rows), n, len(frames), len(peaks)) == (6001, 3638, 383, 94), "Extent")
    stats = {
        "prior_files": len(old),
        "inspected_source_sha256": rgb,
        "device": str(device),
        "models": PAIRS,
        "train": len(train),
        "validation": len(items) - len(train),
        "train_windows": n,
        "validation_windows": len(rows) - n,
        "two_model_validation_scores": 2 * (len(rows) - n),
        "focus_ticks": len(frames),
        "sum_parts_max_abs": err,
        "test_evaluated": False,
        "fit": False,
        "calibrated": False,
        "demo_changed": False,
    }
    return {"windows": rows, "peaks": peaks, "frames": frames, "reference": reference(rows)}, stats


def main():
    check(sys.argv[1:] in ([], ["export"]), "Invalid mode")
    create = len(sys.argv) > 1
    if create:
        check(not OUT.exists() and not QA.exists(), "Refuse overwrite")
    payload, stats = generate()
    if create:
        OUT.mkdir(exist_ok=False)
        QA.mkdir(exist_ok=False)
        save(QA / "verification.json", stats)
        for k, rows in payload.items():
            csv_new(OUT / (k + ".csv"), rows)
    else:
        check(read(QA / "verification.json") == stats, "Summary drift")
        for k, rows in payload.items():
            check(
                table(OUT / (k + ".csv"))
                == [{key: "" if v is None else str(v) for key, v in r.items()} for r in rows],
                "Drift " + k,
            )
    print(
        "Verified paired inputs, scores, K3 and display",
        {k: v for k, v in stats.items() if k != "inspected_source_sha256"},
    )


if __name__ == "__main__":
    main()

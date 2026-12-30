"""Validation-only paired evaluation from a frozen dual model and two archived CSVs."""

from collections import defaultdict
from statistics import median

import numpy as np
import torch

from fall_detect.training.experiment import cache_for
from fall_detect.training.scaler import FeatureScaler
from scripts.kinematic_ablation import experiment as single
from scripts.kinematic_ae.evaluate import report_metrics
from scripts.predictive_ae.compare import calibrate, evaluate, seconds, timing
from scripts.predictive_ae.fit import setup
from scripts.predictive_ae.protocol import (
    HUMAN,
    WIDE,
    check,
    csv_new,
    hashes,
    read,
    save,
    sources,
    table,
    verify_files,
)

from .experiment import (
    FIT,
    METHOD,
    OUT,
    RECIPE,
    RUN,
    DualAE,
    check_cache,
    load,
    predict,
    verify_lock,
)

REFS = ("wide", "four")


def reference(index, name):
    check(name in REFS, "Unknown reference")
    data = {}
    grouped = defaultdict(list)
    for row in table(single.OUT / f"{name}-windows.csv"):
        grouped[row["sequence_id"]].append(row)
    for s in sources(index, "validation", False):
        sid = s["sequence_id"]
        c = cache_for(index, sid)
        scores = np.full(len(c.features), np.nan)
        for item, row in zip(
            sorted(c.records, key=lambda r: (r.sample_index, r.track_id or -1)),
            grouped[sid],
            strict=True,
        ):
            check(
                (item.sample_index, item.track_id, item.available_at_ms)
                == (
                    int(row["sample_index"]),
                    int(row["track_id"]) if row["track_id"] else None,
                    float(row["available_at_ms"]),
                ),
                "Reference changed",
            )
            if item.row_index is not None:
                scores[item.row_index] = float(row["raw_score"])
        check(np.isfinite(scores).all(), "Score missing")
        data[sid] = c, scores, s["label"]
    tau = (
        read(WIDE / "threshold.json")["threshold"]
        if name == "wide"
        else read(single.OUT / "calibration.json")["chosen"]["threshold"]
    )
    parts, metrics = evaluate(index, data, tau)
    for part, values in parts.items():
        check(
            [{k: "" if v is None else str(v) for k, v in r.items()} for r in values]
            == table(single.OUT / f"{name}-{part}.csv"),
            "Reference fidelity " + name + part,
        )
    check(
        report_metrics(parts, metrics) == read(single.OUT / "summary.json")[name],
        "Reference metrics",
    )
    return parts, metrics


def validation(index):
    device = setup()
    state = torch.load(FIT / "model.pt", map_location="cpu", weights_only=True)
    check(
        (state["recipe"], state["method"], state["input_dims"]) == (RECIPE, METHOD, [512, 100]),
        "Wrong model",
    )
    model = DualAE()
    model.load_state_dict(state["state_dict"], strict=True)
    model.to(device).eval().requires_grad_(False)
    scaler = FeatureScaler.load(FIT / "scaler.npz")
    data = {}
    residuals = []
    for s in sources(index, "validation", False):
        sid = s["sequence_id"]
        c, x = load(index, sid)
        z = torch.from_numpy(scaler.transform(x)).to(device)
        scores = predict(model, z, 1).astype(np.float64)
        records = {r.row_index: r for r in c.records if r.row_index is not None}
        for i, (p, m, v) in enumerate(scores.tolist()):
            record = records[i]
            residuals.append(
                {
                    "sequence_id": sid,
                    "row": i,
                    "track_id": record.track_id,
                    "sample_index": record.sample_index,
                    "available_at_ms": record.available_at_ms,
                    "pose_mse": p,
                    "motion_mse": m,
                    "raw_score": v,
                }
            )
        data[sid] = (c, scores[:, 2], s["label"])
    check(len(data) == 23 and len(residuals) == 2363, "Scope")
    return data, residuals


def paired(rows, ref, visible=False):
    field = ("visible_delta_" if visible else "delta_") + ref + "_s"
    v = [r[field] for r in rows if r[ref] == r["dual"] == "TP" and r[field] is not None]
    return {
        "n": len(v),
        "earlier": sum(t < 0 for t in v),
        "same": v.count(0.0),
        "later": sum(t > 0 for t in v),
        "median_s": median(v) if v else None,
    }


def compare(parts):
    human = {r["sequence_id"]: r for r in table(HUMAN / "comparisons.csv")}
    by_id = {
        name: {r["sequence_id"]: r for r in files["sequences"]} for name, files in parts.items()
    }
    check(all(len(v) == 23 and set(v) == set(by_id["wide"]) for v in by_id.values()), "Missing ID")
    rows = []
    for sid in sorted(by_id["dual"]):
        dual = by_id["dual"][sid]
        record = {
            "sequence_id": sid,
            "label": dual["label"],
            "valid": dual["n_valid_endpoints"],
            "scheduled": dual["n_scheduled_endpoints"],
            "k3_endpoints": dual["n_k3_endpoints"],
        }
        for name, mapping in by_id.items():
            r = mapping[sid]
            check(
                all(
                    r[k] == dual[k]
                    for k in (
                        "label",
                        "n_valid_endpoints",
                        "n_scheduled_endpoints",
                        "n_k3_endpoints",
                    )
                ),
                sid,
            )
            record[name] = r["outcome"]
            for key in ("sequence_score", "events", "active_ticks", "visible_ticks"):
                record[name + "_" + key] = r[key]
            for fld, prefix in (("first_alarm_ms", ""), ("first_visible_ms", "visible_")):
                record[name + "_" + prefix + "s"] = seconds(r[fld])
                record[name + "_" + prefix + "timing"] = timing(sid, r[fld], human)
                if name in REFS:
                    record[prefix + "delta_" + name + "_s"] = (
                        (dual[fld] - r[fld]) / 1000
                        if (
                            r["outcome"] == dual["outcome"] == "TP"
                            and dual[fld] is not None
                            and r[fld] is not None
                        )
                        else None
                    )
        rows.append(record)
    return rows


def main():
    check(not OUT.exists(), "No overwrite")
    verify_files(read(RUN / "fit-hashes.json"))
    index = check_cache()
    data, residuals = validation(index)
    cal = calibrate(data)
    dual, metrics = evaluate(index, data, cal["chosen"]["threshold"])
    summary = {"method": METHOD, "recipe": RECIPE, "test_evaluated": False, "demo_changed": False}
    files = {}
    for name in REFS:
        files[name], summary[name] = reference(index, name)
    files["dual"] = dual
    summary["dual"] = report_metrics(dual, metrics)
    rows = compare(files)
    for ref in REFS:
        summary["vs_" + ref] = {"alarm": paired(rows, ref), "visible": paired(rows, ref, True)}
    verify_lock()
    OUT.mkdir(exist_ok=False, parents=True)
    save(OUT / "summary.json", summary)
    save(OUT / "calibration.json", cal)
    csv_new(OUT / "comparison.csv", rows)
    csv_new(OUT / "branches.csv", residuals)
    for k, vals in dual.items():
        csv_new(OUT / f"dual-{k}.csv", vals, list(files["wide"][k][0]))
    save(OUT / "result-hashes.json", hashes([*OUT.iterdir(), RUN / "fit-hashes.json"]))
    print(
        {
            k: metrics[k]
            for k in (
                "TP",
                "TN",
                "FP_ids",
                "FN_ids",
                "unknown_ids",
                "threshold",
                "events",
                "visible_fall_ids",
            )
        }
    )
    print(summary["vs_wide"], summary["vs_four"])


if __name__ == "__main__":
    main()

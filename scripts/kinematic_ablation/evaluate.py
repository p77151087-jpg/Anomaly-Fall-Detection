"""Frozen wide and five-channel reference scores versus the sole four-channel AE."""

from collections import defaultdict

import numpy as np
import torch

from fall_detect.models.autoencoder import Autoencoder
from fall_detect.training.experiment import cache_for
from fall_detect.training.scaler import FeatureScaler
from scripts.kinematic_ae import experiment as full
from scripts.kinematic_ae.evaluate import report_metrics
from scripts.predictive_ae.compare import baseline, calibrate, delta, evaluate, seconds, timing
from scripts.predictive_ae.fit import setup
from scripts.predictive_ae.protocol import (
    HUMAN,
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
    DIM,
    FIT,
    HP,
    KEPT,
    METHOD,
    OUT,
    RECIPE4,
    RUN,
    check_cache,
    load,
    verify_lock,
)


def five_channel_reference(index):
    grouped = defaultdict(list)
    for row in table(full.OUT / "kinematic-windows.csv"):
        grouped[row["sequence_id"]].append(row)
    data = {}
    for s in sources(index, "validation", False):
        sid = s["sequence_id"]
        c = cache_for(index, sid)
        scores = np.full(len(c.features), np.nan)
        for a, b in zip(
            sorted(c.records, key=lambda r: (r.sample_index, r.track_id or -1)),
            grouped[sid],
            strict=True,
        ):
            check(
                (a.sample_index, a.track_id)
                == (int(b["sample_index"]), int(b["track_id"]) if b["track_id"] else None),
                "Reference alignment",
            )
            if a.row_index is not None:
                scores[a.row_index] = float(b["raw_score"])
        check(np.isfinite(scores).all(), "Missing score")
        data[sid] = c, scores, s["label"]
    threshold = read(full.OUT / "summary.json")["kinematic"]["threshold"]
    check(calibrate(data)["chosen"]["threshold"] == threshold, "Five-channel calibration parity")
    files, metrics = evaluate(index, data, threshold)
    for part, rows in files.items():
        old = table(full.OUT / f"kinematic-{part}.csv")
        for row, ref in zip(rows, old, strict=True):
            check(
                {k: "" if v is None else str(v) for k, v in row.items()} == ref,
                "Five-channel mismatch " + part,
            )
    return files, metrics


@torch.inference_mode()
def validation(index):
    device = setup()
    state = torch.load(FIT / "model.pt", weights_only=True, map_location="cpu")
    check(
        (state["input_dim"], state["motion_recipe"], state["method"]) == (DIM, RECIPE4, METHOD),
        "Wrong checkpoint",
    )
    model = Autoencoder(DIM, HP["hidden_dim"], HP["latent_dim"])
    model.load_state_dict(state["state_dict"], strict=True)
    model.to(device).eval().requires_grad_(False)
    scaler = FeatureScaler.load(FIT / "scaler.npz")
    data = {}
    breakdown = []
    for s in sources(index, "validation", False):
        sid = s["sequence_id"]
        c, x = load(index, sid)
        values = torch.from_numpy(scaler.transform(x)).to(device)
        rows = []
        scores = []
        for v in values:
            err = (v[None] - model(v[None])).square()
            scores.append(err.mean().item())
            rows.append(err[0])
        check(len(scores) == len(c.features) and np.isfinite(scores).all(), "Invalid score")
        data[sid] = c, np.asarray(scores, np.float64), s["label"]
        records = {r.row_index: r for r in c.records if r.row_index is not None}
        for i, errors in enumerate(torch.stack(rows).cpu().numpy().astype(np.float64)):
            r = records[i]
            dims = errors[512:].reshape(25, 4).sum(0) / DIM
            breakdown.append(
                {
                    "sequence_id": sid,
                    "track_id": r.track_id,
                    "sample_index": r.sample_index,
                    "available_at_ms": r.available_at_ms,
                    "row": i,
                    "raw_score": scores[i],
                    "stgcn": errors[:512].sum() / DIM,
                    **dict(zip(KEPT, dims.tolist(), strict=True)),
                }
            )
    return data, breakdown


def paired(rows, ref, visible=False):
    key = ("visible_delta_" if visible else "delta_") + ref + "_s"
    ds = [r[key] for r in rows if r["four"] == r[ref] == "TP" and r[key] is not None]
    return {
        "n": len(ds),
        "earlier": sum(d < 0 for d in ds),
        "same": ds.count(0.0),
        "later": sum(d > 0 for d in ds),
        "median_s": float(np.median(ds)) if ds else None,
    }


def compare(files):
    human = {r["sequence_id"]: r for r in table(HUMAN / "comparisons.csv")}
    by_id = {k: {r["sequence_id"]: r for r in values["sequences"]} for k, values in files.items()}
    check(
        all(len(v) == 23 and set(v) == set(by_id["wide"]) for v in by_id.values()),
        "Validation scope",
    )
    rows = []
    for sid in sorted(by_id["wide"]):
        clips = {k: by_id[k][sid] for k in by_id}
        w = clips["wide"]
        check(
            all(
                all(
                    r[t] == w[t]
                    for t in (
                        "label",
                        "n_scheduled_endpoints",
                        "n_valid_endpoints",
                        "n_k3_endpoints",
                    )
                )
                for r in clips.values()
            ),
            "Coverage mismatch",
        )
        row = {
            "sequence_id": sid,
            "label": w["label"],
            **{k: r["outcome"] for k, r in clips.items()},
        }
        for name, r in clips.items():
            row[name + "_s"] = seconds(r["first_alarm_ms"])
            row[name + "_visible_s"] = seconds(r["first_visible_ms"])
        for ref in ("wide", "five"):
            for key, prefix in [("first_alarm_ms", ""), ("first_visible_ms", "visible_")]:
                row[prefix + "delta_" + ref + "_s"] = delta(clips[ref][key], clips["four"][key])
        row.update(
            valid=w["n_valid_endpoints"],
            scheduled=w["n_scheduled_endpoints"],
            k3_endpoints=w["n_k3_endpoints"],
        )
        for name, r in clips.items():
            for key in ["sequence_score", "events", "active_ticks", "visible_ticks"]:
                row[name + "_" + key] = r[key]
            row[name + "_timing"] = timing(sid, r["first_alarm_ms"], human)
            row[name + "_visible_timing"] = timing(sid, r["first_visible_ms"], human)
        rows.append(row)
    return rows


def main():
    check(not OUT.exists(), "No overwriting results")
    verify_files(read(RUN / "fit-hashes.json"))
    index = check_cache()
    wide, wm = baseline(index)
    five, fm = five_channel_reference(index)
    data, parts = validation(index)
    cal = calibrate(data)
    four, nm = evaluate(index, data, cal["chosen"]["threshold"])
    files = {"wide": wide, "five": five, "four": four}
    rows = compare(files)
    summary = {"method": METHOD, "recipe": RECIPE4, "test_evaluated": False, "demo_changed": False}
    for name, metrics in (("wide", wm), ("five", fm), ("four", nm)):
        summary[name] = report_metrics(files[name], metrics)
    for ref in ("wide", "five"):
        summary["vs_" + ref] = {"alarm": paired(rows, ref), "visible": paired(rows, ref, True)}
    verify_lock()
    OUT.mkdir(exist_ok=False, parents=True)
    save(OUT / "summary.json", summary)
    save(OUT / "calibration.json", cal)
    csv_new(OUT / "comparison.csv", rows)
    csv_new(OUT / "residuals.csv", parts)
    for name, items in files.items():
        for part, records in items.items():
            csv_new(OUT / f"{name}-{part}.csv", records, list(wide[part][0]))
    save(OUT / "result-hashes.json", hashes([*OUT.iterdir(), RUN / "fit-hashes.json"]))
    for name in files:
        print(
            name,
            {
                k: summary[name][k]
                for k in (
                    "TP",
                    "TN",
                    "FP_ids",
                    "FN_ids",
                    "unknown_ids",
                    "events",
                    "threshold",
                    "n_valid_endpoints",
                )
            },
        )
    print(summary["vs_wide"], summary["vs_five"])


if __name__ == "__main__":
    main()

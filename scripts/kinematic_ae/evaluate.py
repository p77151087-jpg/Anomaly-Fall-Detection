"""Run a single Validation-only comparison. Component MSEs are descriptive only."""

import numpy as np
import torch

from fall_detect.models.autoencoder import Autoencoder
from fall_detect.training.scaler import FeatureScaler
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

from .experiment import CACHE, FIT, HP, METHOD, MOTION, OUT, RUN, verify_cache, verify_settings
from .features import CHANNELS, DIM, combined


def first_delta(rows, key):
    z = [r[key] for r in rows if r["wide"] == r["kinematic"] == "TP" and r[key] is not None]
    return {
        "n": len(z),
        "earlier": sum(v < 0 for v in z),
        "same": z.count(0.0),
        "later": sum(v > 0 for v in z),
        "median_s": float(np.median(z)) if z else None,
    }


def compare(a, b):
    out = []
    human = {r["sequence_id"]: r for r in table(HUMAN / "comparisons.csv")}
    for w, k in zip(a, b, strict=True):
        sid = w["sequence_id"]
        check(
            sid == k["sequence_id"]
            and w["label"] == k["label"]
            and all(
                w[t] == k[t]
                for t in ("n_valid_endpoints", "n_scheduled_endpoints", "n_k3_endpoints")
            ),
            "Unpaired exposure",
        )
        r = {
            "sequence_id": sid,
            "label": w["label"],
            "wide": w["outcome"],
            "kinematic": k["outcome"],
            "wide_s": seconds(w["first_alarm_ms"]),
            "kinematic_s": seconds(k["first_alarm_ms"]),
            "delta_s": delta(w["first_alarm_ms"], k["first_alarm_ms"]),
            "wide_visible_s": seconds(w["first_visible_ms"]),
            "kinematic_visible_s": seconds(k["first_visible_ms"]),
            "visible_delta_s": delta(w["first_visible_ms"], k["first_visible_ms"]),
            "valid": w["n_valid_endpoints"],
            "scheduled": w["n_scheduled_endpoints"],
            "k3_endpoints": w["n_k3_endpoints"],
        }
        for name, seq in [("wide", w), ("kinematic", k)]:
            for field in ["events", "active_ticks", "visible_ticks", "sequence_score"]:
                r[name + "_" + field] = seq[field]
            r[name + "_timing"] = timing(sid, seq["first_alarm_ms"], human)
            r[name + "_visible_timing"] = timing(sid, seq["first_visible_ms"], human)
        out.append(r)
    return sorted(out, key=lambda r: r["sequence_id"])


def score(model, z):
    # Only the arithmetic mean of all 637 squared residuals enters K3.
    return (z - model(z)).square()


@torch.inference_mode()
def validation(index):
    device = setup()
    checkpoint = torch.load(FIT / "model.pt", map_location="cpu", weights_only=True)
    check(
        checkpoint["method"] == METHOD and checkpoint["motion_recipe"] == MOTION, "Wrong checkpoint"
    )
    net = Autoencoder(DIM, HP["hidden_dim"], HP["latent_dim"])
    net.load_state_dict(checkpoint["state_dict"], strict=True)
    net.to(device).eval().requires_grad_(False)
    scaler = FeatureScaler.load(FIT / "scaler.npz")
    data = {}
    diagnostics = []
    for s in sources(index, "validation", False):
        sid = s["sequence_id"]
        c, x = combined(index, sid, CACHE, MOTION)
        z = torch.from_numpy(scaler.transform(x)).to(device)
        residuals = []
        scores = []
        for v in z:
            r = score(net, v[None])
            scores.append(r.mean().item())
            residuals.append(r[0])
        check(len(scores) == len(c.features) and np.isfinite(scores).all(), "Invalid score")
        data[sid] = (c, np.array(scores, dtype=np.float64), s["label"])
        err = torch.stack(residuals).cpu().numpy().astype(np.float64)
        meta = {r.row_index: r for r in c.records if r.row_index is not None}
        for i, row in enumerate(err):
            r = meta[i]
            parts = row[512:].reshape(25, 5).sum(0) / DIM
            diagnostics.append(
                {
                    "sequence_id": sid,
                    "track_id": r.track_id,
                    "sample_index": r.sample_index,
                    "row": i,
                    "available_at_ms": r.available_at_ms,
                    "raw_score": scores[i],
                    "stgcn_contribution": row[:512].sum() / DIM,
                    "motion_contribution": parts.sum(),
                    **{channel: parts[j] for j, channel in enumerate(CHANNELS)},
                }
            )
    return data, diagnostics


def report_metrics(files, m):
    seq = files["sequences"]
    m["visible_fall_ids"] = [
        r["sequence_id"] for r in seq if r["label"] == 1 and r["first_visible_ms"] is not None
    ]
    m["visible_adl_ids"] = [
        r["sequence_id"] for r in seq if r["label"] == 0 and r["first_visible_ms"] is not None
    ]
    return m


def main():
    check(not OUT.exists(), "Already evaluated")
    verify_files(read(RUN / "fit-hashes.json"))
    index = verify_cache()
    wide, wm = baseline(index)
    data, parts = validation(index)
    cal = calibrate(data)
    new, km = evaluate(index, data, cal["chosen"]["threshold"])
    rows = compare(wide["sequences"], new["sequences"])
    summary = {
        "method": METHOD,
        "motion_recipe": MOTION,
        "wide": report_metrics(wide, wm),
        "kinematic": report_metrics(new, km),
        "paired_alarms": first_delta(rows, "delta_s"),
        "paired_visible": first_delta(rows, "visible_delta_s"),
        "demo_changed": False,
        "test_evaluated": False,
    }
    verify_settings()
    OUT.mkdir(exist_ok=False, parents=True)
    save(OUT / "calibration.json", cal)
    save(OUT / "summary.json", summary)
    csv_new(OUT / "comparison.csv", rows)
    csv_new(OUT / "residuals.csv", parts)
    for name, files in (("wide", wide), ("kinematic", new)):
        for stem, values in files.items():
            csv_new(OUT / f"{name}-{stem}.csv", values, list(wide[stem][0]))
    save(OUT / "result-hashes.json", hashes([RUN / "fit-hashes.json", *OUT.iterdir()]))
    print("events and paired first alarms", summary["paired_alarms"], summary["paired_visible"])
    for m in (wm, km):
        print(
            {
                k: m[k]
                for k in (
                    "TP",
                    "TN",
                    "FP_ids",
                    "FN_ids",
                    "unknown_ids",
                    "threshold",
                    "events",
                    "visible_videos",
                    "n_valid_endpoints",
                )
            }
        )


if __name__ == "__main__":
    main()

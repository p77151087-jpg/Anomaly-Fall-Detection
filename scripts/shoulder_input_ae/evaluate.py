"""Score the single frozen checkpoint and compare with two pure-AE references."""

from statistics import median

import numpy as np
import torch

from scripts.dual_branch_ae.evaluate import reference
from scripts.kinematic_ae.evaluate import report_metrics
from scripts.predictive_ae.compare import calibrate, evaluate, seconds, timing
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

from . import experiment as exp
from .features import EXTRA, WIDTH, errors, normalize


@torch.inference_mode()
def score(index):
    device = exp.setup()
    scaler = exp.FeatureScaler.load(exp.FIT / "scaler.npz")
    net = exp.Autoencoder(WIDTH, 256, 64).to(device)
    ck = torch.load(exp.FIT / "model.pt", map_location=device, weights_only=True)
    check(
        ck["recipe"] == exp.RECIPE
        and ck["method"] == exp.METHOD
        and ck["shape"] == exp.CONFIG["shape"],
        "Model drift",
    )
    net.load_state_dict(ck["state_dict"], strict=True)
    net.eval()
    data = {}
    residuals = []
    for s in sources(index, "validation", False):
        sid = s["sequence_id"]
        base, x = exp.load(index, sid)
        check(base.metadata["split"] == "validation", "Score scope")
        values, mask = [torch.as_tensor(a, device=device) for a in normalize(x, scaler)]
        err = torch.cat(
            [errors(z, net(z), m) for z, m in zip(values.split(1), mask.split(1), strict=True)]
        )
        denom = mask.sum(1)
        y = (err.sum(1) / denom).cpu().numpy().astype(np.float64)
        check(np.isfinite(y).all(), "Nonfinite")
        data[sid] = (base, y, s["label"])
        dist = (err.double() / denom[:, None]).cpu().numpy()
        valid = sorted(
            (a for a in base.records if a.row_index is not None), key=lambda a: a.row_index
        )
        for i, r in enumerate(valid):
            residuals.append(
                dict(
                    sequence_id=sid,
                    row=i,
                    sample_index=r.sample_index,
                    track_id=r.track_id,
                    available_at_ms=r.available_at_ms,
                    observed=int(denom[i]),
                    raw_score=float(y[i]),
                    pose=float(dist[i, :512].sum()),
                    body=float(dist[i, 512:612].sum()),
                    **{k: float(dist[i, 612 + j :: 4].sum()) for j, k in enumerate(EXTRA)},
                )
            )
    check(len(data) == 23 and len(residuals) == 2363, "Incomplete evaluation")
    return data, residuals


def compare(parts):
    human = {x["sequence_id"]: x for x in table(HUMAN / "comparisons.csv")}
    by = {name: {x["sequence_id"]: x for x in f["sequences"]} for name, f in parts.items()}
    rows = []
    for sid in sorted(by["new"]):
        candidate = by["new"][sid]
        r = {
            "sequence_id": sid,
            "label": candidate["label"],
            "valid": candidate["n_valid_endpoints"],
            "scheduled": candidate["n_scheduled_endpoints"],
            "k3_endpoints": candidate["n_k3_endpoints"],
        }
        for name, group in by.items():
            v = group[sid]
            check(
                all(
                    candidate[k] == v[k]
                    for k in (
                        "label",
                        "n_valid_endpoints",
                        "n_scheduled_endpoints",
                        "n_k3_endpoints",
                    )
                ),
                "Coverage drift",
            )
            r[name] = v["outcome"]
            for key in ("events", "active_ticks", "visible_ticks", "sequence_score"):
                r[name + "_" + key] = v[key]
            for prefix, key in (("", "first_alarm_ms"), ("visible_", "first_visible_ms")):
                r[name + "_" + prefix + "s"] = seconds(v[key])
                r[name + "_" + prefix + "timing"] = timing(sid, v[key], human)
                if name != "new":
                    r[prefix + "delta_" + name + "_s"] = (
                        seconds(candidate[key] - v[key])
                        if v["outcome"] == candidate["outcome"] == "TP"
                        and None not in (v[key], candidate[key])
                        else None
                    )
        rows.append(r)
    return rows


def paired(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return {
        "n": len(values),
        "earlier": sum(v < 0 for v in values),
        "same": values.count(0),
        "later": sum(v > 0 for v in values),
        "median_s": median(values) if values else None,
    }


def main():
    check(not exp.OUT.exists(), "Already evaluated")
    verify_files(read(exp.RUN / "fit-hashes.json"))
    index = exp.check_cache()
    data, residuals = score(index)
    cal = calibrate(data)
    files = {}
    summary = {
        "recipe": exp.RECIPE,
        "method": exp.METHOD,
        "test_evaluated": False,
        "demo_changed": False,
    }
    for name in ("wide", "four"):
        files[name], summary[name] = reference(index, name)
    files["new"], metrics = evaluate(index, data, cal["chosen"]["threshold"])
    summary["new"] = report_metrics(files["new"], metrics)
    pairs = compare(files)
    for name in ("wide", "four"):
        summary["vs_" + name] = {
            "alarm": paired(pairs, "delta_" + name + "_s"),
            "visible": paired(pairs, "visible_delta_" + name + "_s"),
        }
    exp.OUT.mkdir(exist_ok=False)
    save(exp.OUT / "summary.json", summary)
    save(exp.OUT / "calibration.json", cal)
    csv_new(exp.OUT / "comparison.csv", pairs)
    csv_new(exp.OUT / "residuals.csv", residuals)
    for name, rows in files["new"].items():
        csv_new(exp.OUT / f"new-{name}.csv", rows, list(files["wide"][name][0]))
    save(exp.OUT / "result-hashes.json", hashes([*exp.OUT.iterdir(), exp.RUN / "fit-hashes.json"]))
    print(metrics, summary["vs_wide"], summary["vs_four"])


if __name__ == "__main__":
    main()

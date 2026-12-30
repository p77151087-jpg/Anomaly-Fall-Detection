"""Compare both frozen 708-D AEs against the single squared-descent model."""

import numpy as np
import torch

from scripts.kinematic_ae.evaluate import report_metrics
from scripts.predictive_ae.compare import calibrate, evaluate
from scripts.predictive_ae.protocol import (
    check,
    csv_new,
    hashes,
    read,
    save,
    sources,
    table,
    verify_files,
)
from scripts.shoulder_input_ae.evaluate import compare, paired
from scripts.shoulder_input_ae.features import WIDTH, errors, normalize

from . import experiment as exp
from .features import FIELDS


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
                    **{k: float(dist[i, 612 + j :: 4].sum()) for j, k in enumerate(FIELDS)},
                )
            )
    check(len(data) == 23 and len(residuals) == 2363, "Incomplete evaluation")
    return data, residuals


def baseline(ref):
    """Parse the frozen reference; never re-calibrate or re-train it."""
    rows = table(ref / "new-sequences.csv")
    summary = read(ref / "summary.json")["new"]
    for row in rows:
        for k in ("first_alarm_ms", "first_visible_ms", "sequence_score"):
            row[k] = float(row[k]) if row[k] else None
        for k in (
            "label",
            "n_valid_endpoints",
            "n_scheduled_endpoints",
            "n_k3_endpoints",
            "events",
            "active_ticks",
            "visible_ticks",
        ):
            row[k] = int(row[k])
    check(len({r["sequence_id"] for r in rows}) == len(rows) == 23, "Baseline scope")
    return {"sequences": rows}, summary


def main():
    check(not exp.OUT.exists(), "Already evaluated")
    verify_files(read(exp.RUN / "fit-hashes.json"))
    index = exp.check_cache()
    data, residuals = score(index)
    cal = calibrate(data)
    signed, prior = baseline(exp.ref.ref.OUT)
    direction, prior_dir = baseline(exp.ref.OUT)
    new, metrics = evaluate(index, data, cal["chosen"]["threshold"])
    pairs = compare({"signed": signed, "directional": direction, "new": new})
    summary = {
        "recipe": exp.RECIPE,
        "method": exp.METHOD,
        "test_evaluated": False,
        "demo_changed": False,
        "signed": prior,
        "directional": prior_dir,
        "vs_directional": {
            "alarm": paired(pairs, "delta_directional_s"),
            "visible": paired(pairs, "visible_delta_directional_s"),
        },
        "new": report_metrics(new, metrics),
        "vs_signed": {
            "alarm": paired(pairs, "delta_signed_s"),
            "visible": paired(pairs, "visible_delta_signed_s"),
        },
    }
    exp.OUT.mkdir(exist_ok=False)
    save(exp.OUT / "summary.json", summary)
    save(exp.OUT / "calibration.json", cal)
    csv_new(exp.OUT / "comparison.csv", pairs)
    csv_new(exp.OUT / "residuals.csv", residuals)
    for name, rows in new.items():
        header = list(table(exp.ref.OUT / f"new-{name}.csv")[0])
        csv_new(exp.OUT / f"new-{name}.csv", rows, header)
    save(exp.OUT / "result-hashes.json", hashes([*exp.OUT.iterdir(), exp.RUN / "fit-hashes.json"]))
    print(metrics, summary["vs_signed"], summary["vs_directional"])


if __name__ == "__main__":
    main()

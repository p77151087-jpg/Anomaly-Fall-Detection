"""Describe the signed measurements at each K3 peak. Never modify scores or thresholds."""

import numpy as np
import torch

from scripts.kinematic_ae.audit import network
from scripts.predictive_ae.protocol import check, csv_new, read, table, verify_files

from .experiment import CACHE, FIT, OUT, RUN, setup


@torch.inference_mode()
def main():
    verify_files(read(OUT / "result-hashes.json"))
    verify_files(read(RUN / "fit-hashes.json"))
    verify_files(read(RUN / "cache-hashes.json"))
    device = setup()
    params = torch.load(FIT / "model.pt", map_location=device, weights_only=True)["state_dict"]
    with np.load(FIT / "scaler.npz") as scale:
        mu, sd = scale["mean"], scale["scale"]
    stats = {x["sequence_id"]: x for x in table(OUT / "diagnostics.csv")}
    rows = []
    for sid, item in read(RUN / "derived-index.json")["sequences"].items():
        with np.load(CACHE / (sid + ".npz")) as f:
            x = f["observations"]
        speed = x[:, 614::4]
        row = {
            "sid": sid,
            "split": item["split"],
            "lowest_velocity": float(np.nanmin(speed)),
            "highest_velocity": float(np.nanmax(speed)),
            "peak_signed_up": None,
            "peak_signed_down": None,
            "peak_signed_zero": None,
            "peak_common": None,
        }
        if item["split"] == "validation":
            s = stats[sid]
            j = int(s["peak_tick"])
            latest = [
                v["row"]
                for v in read(CACHE / (sid + ".json"))["records"]
                if v["track_id"] == int(s["track"]) and j - 2 <= v["sample_index"] <= j
            ]
            check(len(latest) == 3, "Three contiguous inputs")
            a = x[latest]
            z = torch.tensor(np.nan_to_num((a - mu) / sd).astype(np.float32), device=device)
            err = (
                torch.cat([(network(v, params) - v) ** 2 for v in z.split(1)])
                .cpu()
                .numpy()
                .astype(float)
            )
            err[~np.isfinite(a)] = 0
            err /= np.isfinite(a).sum(1, keepdims=True)
            err /= err.sum()
            obs = a[:, 612:].reshape(-1, 4)[:, :3]
            ext = err[:, 612:].reshape(-1, 4)
            signed = ext[:, :3]
            row.update(
                peak_signed_up=float(signed[obs < 0].sum()),
                peak_signed_down=float(signed[obs > 0].sum()),
                peak_signed_zero=float(signed[obs == 0].sum()),
                peak_common=float(ext[:, 3].sum()),
            )
            check(abs(float(ext.sum()) - float(s["shoulder_share"])) < 1e-9, "Peak accounting")
        rows.append(row)
    csv_new(OUT / "direction.csv", rows)
    print([x for x in rows if x["sid"] in ("fall-19", "adl-16")])


if __name__ == "__main__":
    main()

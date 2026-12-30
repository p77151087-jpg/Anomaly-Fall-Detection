"""Describe a preserved shoulder channel and the reconstruction of its largest value."""

import sys
from pathlib import Path

import numpy as np
import torch

from scripts.predictive_ae.fit import setup
from scripts.predictive_ae.protocol import check, csv_new, table

from .analyze import readiness
from .sources import CASES, GROUPS, OUT, PAIRS, Frozen, pair, rows_by_id

COMMON = slice(615, 708, 4)


def get_max(y):
    if not np.isfinite(y).any():
        return None
    return int(np.nanargmax(y))


@torch.inference_mode()
def analyze():
    idx, items, _, _ = readiness()
    device = setup()
    nets = {k: Frozen(k, device) for k in PAIRS}
    old, new = nets.values()
    check(
        np.array_equal(old.mean[COMMON], new.mean[COMMON])
        and np.array_equal(old.sd[COMMON], new.sd[COMMON]),
        "Common channel scaling drift",
    )
    refs = {k: rows_by_id(t, "residuals") for k, t in PAIRS.items()}
    all_rows = table(OUT / "windows.csv")
    videos = []
    cases = []
    for sid, item in items.items():
        keys, obs = pair(idx, items, sid)
        values = obs["signed"][:, COMMON]
        check(
            np.array_equal(obs["directional"][:, COMMON], values, equal_nan=True),
            "Different common descent",
        )
        rows = [r for r in all_rows if r["sequence_id"] == sid]
        check(len(rows) == len(keys) and np.isfinite(values).any(), "Missing observations")
        # Count physical measurement times once, separately by tracked person.
        unique = {}
        for row, key, data in zip(rows, keys, values, strict=True):
            j, tid = key["sample_index"], key["track_id"]
            check(int(row["tick"]) == j and int(row["track"]) == tid, "Row alignment")
            for i, d in enumerate(data):
                if np.isfinite(d):
                    u = tid, j - 23 + i
                    check(
                        u not in unique or unique[u] == float(d), "Inconsistent overlapping windows"
                    )
                    unique[u] = float(d)
        (tr, j), amount = max(unique.items(), key=lambda a: a[1])
        report = {
            "sequence_id": sid,
            "split": item["split"],
            "label": item["label"],
            "unique_observations": len(unique),
            "track_at_max": tr,
            "tick_at_max": j,
            "common_d6_max": amount,
        }
        for k in (
            "motion_rms_z",
            "body_v5_max",
            "shoulder_v3_max",
            "motion_above_train_max",
            "order_changes",
        ):
            report[k] = max(float(q[k]) for q in rows if q[k])
        videos.append(report)
        if sid not in (*CASES, "adl-16"):
            continue
        for name, frozen in nets.items():
            x = obs[name]
            z = torch.tensor(
                np.nan_to_num((x - frozen.mean) / frozen.sd).astype(np.float32), device=device
            )
            pred = torch.cat([frozen.net(a) for a in z.split(1)]).cpu().numpy().astype(float)
            truth = z.cpu().numpy().astype(float)
            check(np.isfinite(pred).all(), "Nonfinite output")
            for i, (key, data) in enumerate(zip(keys, values, strict=True)):
                j = key["sample_index"]
                seen = np.isfinite(x[i])
                pred_y = pred[i] * frozen.sd + frozen.mean
                error = (pred[i] - truth[i]) ** 2
                error[~seen] = 0
                stored = refs[name][sid][i]
                check(
                    np.isclose(
                        float(stored["common_down6"]),
                        error[COMMON].sum() / seen.sum(),
                        rtol=1e-5,
                        atol=1e-7,
                    ),
                    "Channel error",
                )
                k = get_max(data)
                c = None if k is None else 615 + 4 * k
                cases.append(
                    {
                        "sequence_id": sid,
                        "model": name,
                        "track": key["track_id"],
                        "tick": j,
                        "n_observed": int(seen.sum()),
                        "d6_observed": int(seen[COMMON].sum()),
                        "d6_peak_tick": j - 23 + k if k is not None else None,
                        "d6_true": float(x[i, c]) if k is not None else None,
                        "d6_reconstructed": float(pred_y[c]) if k is not None else None,
                        "d6_z_residual": float(truth[i, c] - pred[i, c]) if k is not None else None,
                        "d6_window_contribution": float(error[COMMON].sum() / seen.sum()),
                        **{
                            f"{part}_mse_observed": float(error[h].sum() / seen[h].sum())
                            if seen[h].any()
                            else None
                            for part, h in GROUPS.items()
                        },
                    }
                )
    return videos, cases


def main():
    check(sys.argv[1:] in ([], ["export"]), "Mode")
    create = len(sys.argv) > 1
    paths = [OUT / "video-context.csv", OUT / "common-channel.csv"]
    if create:
        check(not any(p.exists() for p in paths), "Refuse overwrite")
    video, channels = analyze()
    for target, rows in zip(paths, [video, channels], strict=True):
        if create:
            csv_new(target, rows)
        else:
            check(
                table(Path(target))
                == [{k: "" if v is None else str(v) for k, v in q.items()} for q in rows],
                "Drift",
            )
    print(len(video), "clips and", len(channels), "paired window measurements")


if __name__ == "__main__":
    main()

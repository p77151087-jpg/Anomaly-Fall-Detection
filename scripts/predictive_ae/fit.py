"""One bounded forecasting run. No evaluation or raw data preparation entry point."""

import argparse
import os
import random
import time
from datetime import UTC, datetime

import numpy as np
import torch
from torch import nn

from fall_detect.io_utils import sha256
from fall_detect.models.normal_alternatives import temporal_inputs
from fall_detect.training.experiment import cache_for, normal_matrix, training_sampler
from fall_detect.training.scaler import FeatureScaler

from .protocol import (
    METHOD,
    OUT,
    RUN,
    SCOPED,
    SPEC,
    STEPS,
    WIDE,
    check,
    csv_new,
    hashes,
    implementation,
    protected,
    save,
    scoped,
    sources,
    verify_lock,
)


class PredictiveAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Sequential(nn.Linear(512, 128), nn.ReLU())
        self.encoder = nn.GRU(128, 64, batch_first=True)
        self.decoder = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 512))

    def forward(self, x):
        check(
            x.ndim == 3 and tuple(x.shape[1:]) == (STEPS, 512),
            "Expected exactly eight past observations",
        )
        _, h = self.encoder(self.embedding(x))
        return self.decoder(h[-1])


def paired(cache, scaler):
    check(
        cache.metadata["split"] in ("train", "validation") and cache.metadata["stride"] == 1,
        "Wrong split/stride",
    )
    blocks, timeline, links = temporal_inputs(cache, STEPS + 1)
    hist = scaler.transform(blocks[:, :-1].reshape(-1, 512)).reshape(-1, STEPS, 512)
    target = scaler.transform(blocks[:, -1])
    rows = []
    for a in links:
        idx = a["input_sample_indices"]
        check(
            idx == list(range(a["target_sample_index"] - STEPS, a["target_sample_index"] + 1)),
            "Nonadjacent",
        )
        rows.append(
            {
                "split": cache.metadata["split"],
                "sequence_id": a["sequence_id"],
                "track_id": a["track_id"],
                "history_start": idx[0],
                "history_end": idx[-2],
                "target": idx[-1],
                "history_rows": " ".join(map(str, a["input_row_indices"][:-1])),
                "target_row": a["input_row_indices"][-1],
            }
        )
    return hist, target, timeline, rows


def setup():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(SPEC["seed"])
    np.random.seed(SPEC["seed"])
    torch.manual_seed(SPEC["seed"])
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pilot(index, device):
    result = {}
    # Only check input integrity and causality here. No random scores are reported.
    for sid, split in [("adl-05", "train"), ("adl-04", "validation")]:
        cache = cache_for(index, sid)
        check(cache.metadata["split"] == split and cache.metadata["window_size"] == 30, sid)
        scaler = FeatureScaler.load(WIDE / "scaler.npz")
        x, y, t, rows = paired(cache, scaler)
        check(
            len(x) >= 3
            and len(t.records) == len(cache.records)
            and x.shape == (len(y), STEPS, 512),
            sid,
        )
        for j in range(3):
            r = rows[j]
            indices = list(map(int, r["history_rows"].split()))
            check(
                np.array_equal(x[j], scaler.transform(cache.features[indices]))
                and r["target_row"] not in indices,
                sid,
            )
            check(np.array_equal(y[j], scaler.transform(cache.features[[r["target_row"]]])[0]), sid)
        result[sid] = {
            "shape": list(x.shape),
            "target": list(y.shape),
            "n_original": len(cache.features),
            "finite": bool(np.isfinite(x).all() and np.isfinite(y).all()),
            "examples": rows[:3],
        }
    with torch.inference_mode():
        probe = PredictiveAE().to(device).eval()
        test = probe(torch.from_numpy(x[:3]).to(device))
        check(test.shape == (3, 512) and torch.isfinite(test).all(), "Pilot failed")
    return {
        "stage": "real_feature_smoke",
        "scoped_index": sha256(SCOPED),
        "stgcn": index["model_load_reports"]["stgcn"],
        "examples": result,
        "shape_probe_only": True,
        "device": str(device),
    }


def prepare():
    check(not RUN.exists() and not OUT.exists(), "Already reserved. No overwrite.")
    index = scoped()
    old = protected(index)
    code = implementation()
    info = pilot(index, setup())
    RUN.mkdir(exist_ok=False, parents=True)
    save(RUN / "pilot.json", info)
    save(RUN / "dataset-index.json", index)
    save(
        RUN / "lock.json",
        {
            "at_utc": datetime.now(UTC).isoformat(),
            "method": METHOD,
            "spec": SPEC,
            "preserved": old,
            "code": code,
            "pilot": hashes([RUN / "pilot.json", RUN / "dataset-index.json"]),
        },
    )
    print("Pilot passed.", len(old), "protected files", METHOD, flush=True)


def normal_pairs(index, split, scaler):
    xx, yy, counts, links = [], [], {}, []
    for s in sources(index, split):
        sid = s["sequence_id"]
        cache = cache_for(index, sid)
        check(cache.metadata["split"] == split and s["label"] == 0, "Not ADL")
        x, y, _, rows = paired(cache, scaler)
        check(len(x) > 0, f"No usable ADL history in {sid}")
        xx.append(x)
        yy.append(y)
        links.extend(rows)
        counts[sid] = len(y)
    return torch.from_numpy(np.concatenate(xx)), torch.from_numpy(np.concatenate(yy)), counts, links


def train():
    verify_lock()
    index = scoped()
    device = setup()
    path = RUN / "fit"
    path.mkdir(exist_ok=False)
    begin = time.monotonic()
    save(
        path / "started.json",
        {
            "at_utc": datetime.now(UTC).isoformat(),
            "lock": sha256(RUN / "lock.json"),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "device": str(device),
            "hardware": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        },
    )
    raw, sha, original = normal_matrix(index, "train", return_counts=True)
    check(list(original) == [s["sequence_id"] for s in sources(index, "train")], "Fit provenance")
    scaler = FeatureScaler.fit(raw)
    ref = FeatureScaler.load(WIDE / "scaler.npz")
    check(
        np.array_equal(scaler.mean, ref.mean) and np.array_equal(scaler.scale, ref.scale),
        "Original scaler discrepancy",
    )
    with (path / "scaler.npz").open("xb") as f:
        np.savez(f, mean=scaler.mean, scale=scaler.scale)
    x, y, counts, train_links = normal_pairs(index, "train", scaler)
    vx, vy, vcounts, val_links = normal_pairs(index, "validation", scaler)
    csv_new(path / "train-pairs.csv", train_links)
    csv_new(path / "checkpoint-pairs.csv", val_links)
    model = PredictiveAE().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=SPEC["lr"], weight_decay=SPEC["weight_decay"]
    )
    gen = torch.Generator().manual_seed(SPEC["seed"])
    sampler = training_sampler(counts, SPEC["sampling"], gen)
    batch = SPEC["batch_size"]
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y), batch_size=batch, sampler=sampler, generator=gen
    )
    vx, vy = vx.to(device), vy.to(device)
    best = float("inf")
    history = []
    stale = 0
    best_epoch = 0
    print(f"{device} {len(x)} Train pairs, {len(vx)} normal Validation pairs", flush=True)
    for epoch in range(1, SPEC["max_epochs"] + 1):
        model.train()
        loss_sum = 0.0
        for a, b in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(a.to(device)), b.to(device))
            check(torch.isfinite(loss), "Nonfinite train loss")
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(a)
        model.eval()
        with torch.inference_mode():
            val = sum(
                (model(vx[i : i + batch]) - vy[i : i + batch])
                .square()
                .mean(1)
                .double()
                .sum()
                .item()
                for i in range(0, len(vx), batch)
            ) / len(vx)
        check(np.isfinite(val), "Invalid validation loss")
        improved = val < best - SPEC["min_delta"]
        if improved:
            stale = 0
            best_epoch = epoch
            best = val
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        history.append(
            {
                "epoch": epoch,
                "train_mse": loss_sum / len(x),
                "validation_adl_mse": val,
                "improved": improved,
                "stale": stale,
            }
        )
        print(epoch, round(loss_sum / len(x), 7), round(val, 7), "best", best_epoch, flush=True)
        if stale >= SPEC["patience"]:
            break
    with (path / "model.pt").open("xb") as f:
        torch.save(
            {
                "method": METHOD,
                "state_dict": state,
                "best_epoch": best_epoch,
                "best_validation_adl_mse": best,
            },
            f,
        )
    csv_new(path / "loss.csv", history)
    save(
        path / "training.json",
        {
            "method": METHOD,
            "train_hashes": sha,
            "train_features": original,
            "train_pairs": counts,
            "checkpoint_adl_pairs": vcounts,
            "epochs": epoch,
            "best_epoch": best_epoch,
            "best_loss": best,
            "parameters": sum(p.numel() for p in model.parameters()),
            "elapsed_s": time.monotonic() - begin,
            "stop": "patience" if stale >= SPEC["patience"] else "max_epochs",
        },
    )
    verify_lock()
    save(RUN / "fit-hashes.json", hashes([RUN / "lock.json", *path.iterdir()]))
    print("Saved selected checkpoint", best_epoch, best)


def reload_model(device):
    checkpoint = torch.load(RUN / "fit/model.pt", map_location="cpu", weights_only=True)
    check(checkpoint["method"] == METHOD, "Method mismatch")
    net = PredictiveAE()
    net.load_state_dict(checkpoint["state_dict"], strict=True)
    return net.eval().to(device).requires_grad_(False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "train"])
    {"prepare": prepare, "train": train}[parser.parse_args().stage]()

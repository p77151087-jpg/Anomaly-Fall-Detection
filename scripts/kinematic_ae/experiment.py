"""One append-only UR experiment. Train on original ADL, checkpoint on Validation ADL."""

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from fall_detect.io_utils import sha256
from fall_detect.models.autoencoder import Autoencoder, reconstruction_scores
from fall_detect.models.stgcn import HumanFeatureExtractor
from fall_detect.training.experiment import training_reconstruction_loss, training_sampler
from fall_detect.training.scaler import FeatureScaler
from scripts.predictive_ae.fit import setup
from scripts.predictive_ae.protocol import (
    RECIPE,
    SPLIT,
    WIDE,
    check,
    csv_new,
    hashes,
    protected,
    read,
    save,
    scoped,
    sources,
    verify_files,
)

from .features import CHANNELS, DIM, combined, derive

TAG = "ur-kinematic-ae-20261222-001"
RUN = Path("runs") / TAG
OUT = Path("outputs") / TAG
CACHE = Path("data/cache") / TAG
FIT = RUN / "fit"
PLAN = Path("docs/ur-kinematic-ae-20261222-plan.md")
PREV = Path("docs/validation/ur-predictive-ae-20261222-001/delivery.json")
CODE = Path("scripts/kinematic_ae")
DEFINITION = {
    "base": RECIPE,
    "layout": "stgcn512+motion[5..29,channel]",
    "channels": list(CHANNELS),
    "unit": "image_height",
    "weights": "clip01_pairwise_product",
    "lag": 5,
    "fps": 30,
    "anchor": 0,
    "version": "human13-weighted-spread-relative-rms-v1",
    "dim": DIM,
}
MOTION = hashlib.sha256(json.dumps(DEFINITION, sort_keys=True).encode()).hexdigest()
HP = {
    "hidden_dim": 256,
    "latent_dim": 64,
    "sampling": "sequences",
    "batch_size": 32,
    "max_epochs": 100,
    "patience": 10,
    "learning_rate": 0.001,
    "weight_decay": 0.001,
    "input_noise_std": 0.0,
    "min_delta": 1e-6,
}
CONFIG = {
    "seed": 42,
    "ae": HP,
    "optimizer": "Adam",
    "loss_and_score": "mean_squared_error_all_637",
    "dataset": "urfall",
    "feature_recipe": MOTION,
    "training": "original_train_adl",
    "checkpoint": "minimum_validation_adl_mse",
    "calibration": {
        "split": "validation",
        "objective": "balanced_sequence_accuracy",
        "comparison": "gt",
        "consecutive_windows": 3,
    },
    "split": SPLIT,
    "raw_feature_recipe": RECIPE,
    "scope": ["train", "validation"],
}
METHOD = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()


def now():
    return datetime.now(UTC).isoformat()


def code_hashes():
    files = [CODE / (p + ".py") for p in ("__init__", "features", "experiment", "evaluate")]
    files.extend([PLAN, Path("tests/test_kinematic_ae.py")])
    files.extend(
        Path("scripts/predictive_ae") / (p + ".py") for p in ("protocol", "fit", "compare")
    )
    files.extend(
        Path("src/fall_detect") / (p + ".py")
        for p in (
            "config",
            "contracts",
            "io_utils",
            "recipes",
            "data/cache",
            "data/splits",
            "models/autoencoder",
            "models/stgcn",
            "models/weights",
            "training/experiment",
            "training/scaler",
            "skeleton/preprocessing",
            "skeleton/windows",
            "detection/events",
            "evaluation/metrics",
            "visualization/cached_replay",
        )
    )
    return hashes(files)


def inputs():
    index = scoped()
    protected_files = protected(index)
    previous = read(PREV)
    verify_files(previous)
    protected_files.update(previous)
    protected_files.update(hashes([PREV]))
    original = read(WIDE / "dataset-index.json")
    for s in sources(index, "train"):
        sid = s["sequence_id"]
        for ext in (".npz", ".json"):
            a, b = (
                Path(x["sequences"][sid]["pose_path"]).with_suffix(ext) for x in (index, original)
            )
            check(a.name == b.name and sha256(a) == sha256(b), "Training pose mismatch")
            protected_files.update(hashes([a, b]))
    wide = yaml.safe_load((WIDE / "resolved-config.yaml").read_text(encoding="utf8"))
    check(
        wide["project"]["seed"] == 42
        and wide["autoencoder"] == HP
        and wide["calibration"] == CONFIG["calibration"]
        and wide["anomaly_score"] == {"mode": "mse"}
        and all(
            wide[k] == index["preparation_config"][k]
            for k in ("skeleton", "quality", "pose", "features", "demo")
        ),
        "Wide contract mismatch",
    )
    return index, protected_files


def verify_settings():
    lock = read(RUN / "lock.json")
    check(
        lock["config"] == CONFIG
        and lock["code"] == code_hashes()
        and lock["definition"] == DEFINITION
        and lock["method"] == METHOD
        and lock["motion_recipe"] == MOTION,
        "Settings changed",
    )
    verify_files(lock["protected"])
    return lock


def verify_cache():
    verify_settings()
    verify_files(read(RUN / "cache-hashes.json"))
    index = scoped()
    check(index == read(RUN / "dataset-index.json"), "Original scoped data changed")
    sources_manifest = read(RUN / "derived-index.json")
    check(
        sources_manifest["recipe"] == MOTION
        and set(sources_manifest["rows"])
        == {
            s["sequence_id"] for s in sources(index, "train") + sources(index, "validation", False)
        },
        "Unexpected cached split",
    )
    return index


def smoke(index):
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = HumanFeatureExtractor(index["preparation_config"], index["weights"], device)
    with torch.inference_mode():
        examples = [derive(index, sid, None, MOTION, extractor) for sid in ("adl-05", "adl-04")]
    check(
        extractor.forward_verified and extractor.load_report["strict"] is True,
        "Missing strict pretrained parity",
    )
    return {
        "layer": "real_feature_smoke",
        "device": str(device),
        "samples": examples,
        "load_report": extractor.load_report,
        "head_parity": True,
        "motion_recipe": MOTION,
    }


def prepare():
    check(not any(p.exists() for p in (RUN, CACHE, OUT)), "Existing experiment, refuse overwrite")
    index, old = inputs()
    RUN.mkdir(parents=True, exist_ok=False)
    save(
        RUN / "lock.json",
        {
            "utc": now(),
            "motion_recipe": MOTION,
            "definition": DEFINITION,
            "method": METHOD,
            "config": CONFIG,
            "code": code_hashes(),
            "protected": old,
        },
    )
    save(RUN / "dataset-index.json", index)
    save(RUN / "pilot.json", smoke(index))
    print("Real pilot passed. Protected", len(old), "artifacts. Recipe", MOTION, flush=True)
    CACHE.mkdir(parents=True, exist_ok=False)
    records = {}
    for s in sources(index, "train") + sources(index, "validation", False):
        sid = s["sequence_id"]
        records[sid] = derive(index, sid, CACHE, MOTION)
    save(
        RUN / "derived-index.json",
        {
            "recipe": MOTION,
            "definition": DEFINITION,
            "rows": records,
            "test": "not_prepared_no_paths",
        },
    )
    verify_settings()
    save(RUN / "cache-hashes.json", hashes([*CACHE.iterdir(), *RUN.iterdir()]))
    print(len(records), "original videos", sum(r["n"] for r in records.values()), "legal windows")


def normal(index, split):
    arrays = []
    counts = {}
    for s in sources(index, split):
        sid = s["sequence_id"]
        c, x = combined(index, sid, CACHE, MOTION)
        check(
            s["label"] == 0 and c.metadata["split"] == split and len(x) > 0,
            "Not a normal observation",
        )
        counts[sid] = len(x)
        arrays.append(x)
    check(len(counts) == (24 if split == "train" else 8), "Normal count")
    return np.concatenate(arrays), counts


def fit():
    index = verify_cache()
    FIT.mkdir(exist_ok=False)
    device = setup()
    save(
        FIT / "started.json",
        {
            "utc": now(),
            "cache_lock": sha256(RUN / "cache-hashes.json"),
            "torch": str(torch.__version__),
            "device": str(device),
            "hardware": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "numpy": np.__version__,
        },
    )
    start = time.monotonic()
    raw, counts = normal(index, "train")
    val, normal_counts = normal(index, "validation")
    scaler = FeatureScaler.fit(raw)
    wide = FeatureScaler.load(WIDE / "scaler.npz")
    check(
        np.array_equal(scaler.mean[:512], wide.mean)
        and np.array_equal(scaler.scale[:512], wide.scale),
        "Scaler mismatch",
    )
    with (FIT / "scaler.npz").open("xb") as f:
        np.savez(f, mean=scaler.mean, scale=scaler.scale)
    x = scaler.transform(raw)
    vx = scaler.transform(val)
    check(x.shape == (3638, DIM) and vx.shape == (1427, DIM), "Coverage drift")
    model = Autoencoder(DIM, HP["hidden_dim"], HP["latent_dim"]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=HP["learning_rate"], weight_decay=HP["weight_decay"]
    )
    gen = torch.Generator().manual_seed(CONFIG["seed"])
    sampler = training_sampler(counts, HP["sampling"], gen)
    loader = torch.utils.data.DataLoader(
        torch.from_numpy(x), sampler=sampler, batch_size=HP["batch_size"], generator=gen
    )
    best = float("inf")
    stopping = best
    stale = 0
    history = []
    print("Training", x.shape, "Checkpoint ADL", vx.shape, device, flush=True)
    for epoch in range(1, HP["max_epochs"] + 1):
        model.train()
        loss_sum = 0.0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = training_reconstruction_loss(model, batch.to(device))
            check(torch.isfinite(loss), "Divergent loss")
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch)
        vl = float(reconstruction_scores(model, vx, device).mean())
        check(np.isfinite(vl), "Nonfinite validation loss")
        if vl < best:
            best = vl
            selected = epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if vl < stopping - HP["min_delta"]:
            stopping = vl
            stale = 0
        else:
            stale += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / len(x),
                "val_normal_loss": vl,
                "stale": stale,
                "best_epoch": selected,
            }
        )
        print(epoch, round(loss_sum / len(x), 7), round(vl, 7), "best", selected, flush=True)
        if stale >= HP["patience"]:
            break
    with (FIT / "model.pt").open("xb") as f:
        torch.save(
            {
                "method": METHOD,
                "input_dim": DIM,
                "motion_recipe": MOTION,
                "best_epoch": selected,
                "val_normal_loss": best,
                "state_dict": state,
            },
            f,
        )
    csv_new(FIT / "training-history.csv", history)
    save(
        FIT / "training.json",
        {
            "method": METHOD,
            "train": counts,
            "validation_adl": normal_counts,
            "best_epoch": selected,
            "epochs": epoch,
            "best_loss": best,
            "stop": "patience" if stale >= HP["patience"] else "max_epochs",
            "parameters": sum(p.numel() for p in model.parameters()),
            "seconds": time.monotonic() - start,
            "scaler_wide_identity": True,
        },
    )
    verify_settings()
    save(RUN / "fit-hashes.json", hashes([RUN / "cache-hashes.json", *FIT.iterdir()]))
    print("Selected", selected, best, "sealed", sha256(FIT / "model.pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "train"])
    {"prepare": prepare, "train": fit}[parser.parse_args().stage]()

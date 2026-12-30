"""Remove only relative_joint_speed. The original 25x5 arrays are read-only."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from fall_detect.io_utils import sha256
from fall_detect.models.autoencoder import Autoencoder, reconstruction_scores
from fall_detect.training.experiment import (
    cache_for,
    training_reconstruction_loss,
    training_sampler,
)
from fall_detect.training.scaler import FeatureScaler
from scripts.kinematic_ae import experiment as full
from scripts.kinematic_ae.features import CHANNELS, allowed, combined, kinematics, original
from scripts.predictive_ae.fit import setup
from scripts.predictive_ae.protocol import (
    RECIPE,
    SPLIT,
    WIDE,
    check,
    csv_new,
    hashes,
    read,
    save,
    scoped,
    sources,
    verify_files,
)

TAG = "ur-kinematic-ablation-20261222-001"
RUN = Path("runs") / TAG
FIT = RUN / "fit"
OUT = Path("outputs") / TAG
CACHE = Path("data/cache") / TAG
PLAN = Path("docs/ur-kinematic-ablation-20261222-plan.md")
PRIOR = Path("docs/validation") / full.TAG / "delivery.json"
PRIOR_SHA = "fb7b5d1d2fabe77476344cebb7f93d0cbac560622974bb10a84a4c6ac5aa371f"
KEPT = ("vertical_displacement", "signed_vertical_speed", "spread_x_change", "spread_y_change")
DIM = 612
DEFINITION = {
    **full.DEFINITION,
    "channels": list(KEPT),
    "dim": DIM,
    "parent": full.MOTION,
    "removed": "relative_joint_speed",
    "version": "human13-weighted-spread-4-v1",
}
RECIPE4 = hashlib.sha256(json.dumps(DEFINITION, sort_keys=True).encode()).hexdigest()
CONFIG = {**full.CONFIG, "feature_recipe": RECIPE4, "loss_and_score": "mean_squared_error_all_612"}
METHOD = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()
HP = CONFIG["ae"]


def strip_channel(five):
    check(
        five.ndim == 3
        and five.shape[1:] == (25, 5)
        and five.dtype == np.float32
        and CHANNELS == (*KEPT, "relative_joint_speed"),
        "Source channel contract",
    )
    four = five[:, :, :4].copy()
    check(np.isfinite(four).all(), "Nonfinite retained channels")
    return four


def keep_from_full(arr):
    check(arr.shape[-1] == 637, "Wrong reference width")
    return np.delete(arr, np.arange(516, 637, 5), axis=-1)


def protected():
    check(sha256(PRIOR) == PRIOR_SHA, "Previous delivery changed")
    existing = read(PRIOR)
    verify_files(existing)
    index = full.verify_cache()
    previous = read(full.RUN / "lock.json")
    check(
        previous["definition"]["channels"] == [*KEPT, "relative_joint_speed"]
        and full.MOTION != RECIPE4,
        "Wrong parent",
    )
    old = previous["protected"] | previous["code"] | existing | hashes([PRIOR])
    verify_files(old)
    return index, old


def code():
    return hashes(
        [
            PLAN,
            Path("tests/test_kinematic_ablation.py"),
            *[
                Path("scripts/kinematic_ablation") / (n + ".py")
                for n in ("__init__", "experiment", "evaluate")
            ],
        ]
    )


def verify_lock():
    lock = read(RUN / "lock.json")
    check(
        lock["settings"] == CONFIG
        and lock["method"] == METHOD
        and lock["definition"] == DEFINITION
        and lock["code"] == code()
        and lock["recipe"] == RECIPE4,
        "Locked program or settings changed",
    )
    verify_files(lock["protected"])
    return lock


def derive(index, sid):
    base, z = combined(index, sid, full.CACHE, full.MOTION)
    small = strip_channel(z[:, 512:].reshape(-1, 25, 5))
    check(
        np.array_equal(
            np.column_stack((base.features, small.reshape(len(z), 100))), keep_from_full(z)
        ),
        "Unexpected selection",
    )
    parent = full.CACHE / (sid + ".json")
    previous = read(parent)
    path = CACHE / (sid + ".npz")
    with path.open("xb") as fp:
        np.savez(fp, motion=small)
    meta = {
        "kind": "motion_25x4",
        "recipe": RECIPE4,
        "split": base.metadata["split"],
        "split_hash": SPLIT,
        "original_recipe": RECIPE,
        "sequence_id": sid,
        "base_sha": base.metadata["array_sha256"],
        "parent_meta_sha": sha256(parent),
        "parent_npz_sha": previous["sha256"],
        "channels": list(KEPT),
        "sha256": sha256(path),
        "records": previous["records"],
    }
    save(path.with_suffix(".json"), meta)
    return {
        "sequence_id": sid,
        "split": meta["split"],
        "n": len(z),
        "path": path.as_posix(),
        "sha256": meta["sha256"],
    }


def load(index, sid):
    split = allowed(index, sid)
    base = cache_for(index, sid)
    p = CACHE / (sid + ".npz")
    meta = read(p.with_suffix(".json"))
    parent = full.CACHE / (sid + ".json")
    check(
        (
            meta["recipe"],
            meta["kind"],
            meta["channels"],
            meta["sequence_id"],
            meta["split"],
            meta["split_hash"],
            meta["original_recipe"],
            meta["base_sha"],
            meta["sha256"],
            meta["parent_meta_sha"],
        )
        == (
            RECIPE4,
            "motion_25x4",
            list(KEPT),
            sid,
            split,
            SPLIT,
            RECIPE,
            base.metadata["array_sha256"],
            sha256(p),
            sha256(parent),
        ),
        "Stale or aliased motion cache",
    )
    check(meta["records"] == read(parent)["records"], "Schedule changed")
    with np.load(p, allow_pickle=False) as f:
        x = f["motion"]
    check(
        x.shape == (len(base.features), 25, 4) and x.dtype == np.float32 and np.isfinite(x).all(),
        "Invalid motion layout",
    )
    return base, np.concatenate((base.features, x.reshape(len(x), 100)), axis=1)


def check_cache():
    verify_lock()
    verify_files(read(RUN / "cache-hashes.json"))
    index = scoped()
    expected = {
        s["sequence_id"] for s in sources(index, "train") + sources(index, "validation", False)
    }
    check(
        index == read(RUN / "dataset-index.json")
        and set(read(RUN / "derived-index.json")["sequences"]) == expected
        and {p.name for p in CACHE.iterdir()}
        == {sid + ext for sid in expected for ext in (".npz", ".json")},
        "Cache scope",
    )
    return index


def pilot(index):
    result = full.smoke(index)
    for example in result["samples"]:
        sid = example["sequence_id"]
        base, raw, keys, _ = original(index, sid)
        _, reference = combined(index, sid, full.CACHE, full.MOTION)
        extra = strip_channel(kinematics(raw[:3], [r["size"][1] for r in keys[:3]]))
        actual = np.concatenate((base.features[:3], extra.reshape(3, 100)), 1)
        check(
            np.array_equal(actual, keep_from_full(reference[:3])) and np.isfinite(actual).all(),
            "Pilot mismatch",
        )
        example.update({"ablated_dim": actual.shape[1], "retained_values_exact": True})
    return {"four_channel_recipe": RECIPE4, "source_and_selected_windows": result}


def prepare():
    check(not any(p.exists() for p in (RUN, CACHE, OUT)), "Refuse existing experiment")
    index, old = protected()
    RUN.mkdir(exist_ok=False, parents=True)
    save(
        RUN / "lock.json",
        {
            "settings": CONFIG,
            "method": METHOD,
            "definition": DEFINITION,
            "recipe": RECIPE4,
            "utc": full.now(),
            "protected": old,
            "code": code(),
        },
    )
    save(RUN / "dataset-index.json", index)
    save(RUN / "pilot.json", pilot(index))
    print("Strict real pilot passed", len(old), "old files", RECIPE4, flush=True)
    CACHE.mkdir(exist_ok=False, parents=True)
    rows = {}
    for s in sources(index, "train") + sources(index, "validation", False):
        sid = s["sequence_id"]
        rows[sid] = derive(index, sid)
    check(len(rows) == 47 and sum(r["n"] for r in rows.values()) == 6001, "Coverage")
    save(
        RUN / "derived-index.json",
        {"recipe": RECIPE4, "sequences": rows, "test": "not_prepared_no_paths"},
    )
    verify_lock()
    save(RUN / "cache-hashes.json", hashes([*CACHE.iterdir(), *RUN.iterdir()]))
    print("47 original videos. 6001 rows retained exactly", flush=True)


def normal(index, split):
    rows = []
    counts = {}
    for s in sources(index, split):
        sid = s["sequence_id"]
        base, x = load(index, sid)
        check(
            base.metadata["split"] == split and s["label"] == 0 and len(x) > 0,
            "Non-normal observation",
        )
        rows.append(x)
        counts[sid] = len(x)
    check(len(counts) == (24 if split == "train" else 8), "Normal sequences")
    return np.concatenate(rows), counts


def fit():
    index = check_cache()
    FIT.mkdir(exist_ok=False)
    device = setup()
    save(
        FIT / "started.json",
        {
            "utc": full.now(),
            "cache_lock": sha256(RUN / "cache-hashes.json"),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "device": str(device),
            "hardware": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        },
    )
    started = time.monotonic()
    raw, counts = normal(index, "train")
    val, normals = normal(index, "validation")
    scaler = FeatureScaler.fit(raw)
    ref = FeatureScaler.load(full.FIT / "scaler.npz")
    wide = FeatureScaler.load(WIDE / "scaler.npz")
    for k in ("mean", "scale"):
        check(
            np.array_equal(getattr(scaler, k), keep_from_full(getattr(ref, k)))
            and np.array_equal(getattr(scaler, k)[:512], getattr(wide, k)),
            "Retained scaler columns",
        )
    with (FIT / "scaler.npz").open("xb") as f:
        np.savez(f, mean=scaler.mean, scale=scaler.scale)
    x, vx = scaler.transform(raw), scaler.transform(val)
    check(x.shape == (3638, 612) and vx.shape == (1427, 612), "Unexpected denominators")
    model = Autoencoder(DIM, HP["hidden_dim"], HP["latent_dim"]).to(device)
    opt = torch.optim.Adam(
        model.parameters(), lr=HP["learning_rate"], weight_decay=HP["weight_decay"]
    )
    gen = torch.Generator().manual_seed(CONFIG["seed"])
    sampler = training_sampler(counts, HP["sampling"], gen)
    loader = torch.utils.data.DataLoader(
        torch.from_numpy(x), sampler=sampler, batch_size=HP["batch_size"], generator=gen
    )
    best = stopping = float("inf")
    history = []
    stale = 0
    print("Train", x.shape, "normal Validation", vx.shape, device, flush=True)
    for epoch in range(1, HP["max_epochs"] + 1):
        model.train()
        total = 0.0
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            loss = training_reconstruction_loss(model, batch.to(device))
            check(torch.isfinite(loss), "Nonfinite training loss")
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        vl = float(reconstruction_scores(model, vx, device).mean())
        check(np.isfinite(vl), "Nonfinite normal loss")
        if vl < best:
            selected, best = epoch, vl
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if vl < stopping - HP["min_delta"]:
            stopping, stale = vl, 0
        else:
            stale += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / len(x),
                "val_normal_loss": vl,
                "best_epoch": selected,
                "stale": stale,
            }
        )
        print(epoch, round(total / len(x), 7), round(vl, 7), selected, flush=True)
        if stale >= HP["patience"]:
            break
    with (FIT / "model.pt").open("xb") as f:
        torch.save(
            {
                "method": METHOD,
                "motion_recipe": RECIPE4,
                "input_dim": DIM,
                "state_dict": state,
                "best_epoch": selected,
                "val_normal_loss": best,
            },
            f,
        )
    csv_new(FIT / "training-history.csv", history)
    save(
        FIT / "training.json",
        {
            "train": counts,
            "validation_adl": normals,
            "epochs": epoch,
            "best_epoch": selected,
            "best_loss": best,
            "parameters": sum(p.numel() for p in model.parameters()),
            "seconds": time.monotonic() - started,
            "stop": "patience" if stale >= HP["patience"] else "max_epochs",
            "scaler_columns_exact": True,
        },
    )
    verify_lock()
    save(RUN / "fit-hashes.json", hashes([RUN / "cache-hashes.json", *FIT.iterdir()]))
    print("Selected", selected, best, sha256(FIT / "model.pt"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("prepare", "train"))
    {"prepare": prepare, "train": fit}[cli.parse_args().stage]()

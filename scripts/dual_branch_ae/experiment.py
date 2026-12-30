"""Single locked, train-normal dual-branch run. No Test or deployment entry point."""

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from fall_detect.io_utils import sha256
from fall_detect.models.autoencoder import Autoencoder
from fall_detect.training.experiment import training_sampler
from fall_detect.training.scaler import FeatureScaler
from scripts.kinematic_ablation import experiment as single
from scripts.predictive_ae.fit import setup
from scripts.predictive_ae.protocol import (
    SPLIT,
    check,
    csv_new,
    gate,
    hashes,
    read,
    save,
    scoped,
    sources,
    verify_files,
)

TAG = "ur-dual-branch-ae-20261222-001"
RUN = Path("runs") / TAG
FIT = RUN / "fit"
OUT = Path("outputs") / TAG
CACHE = Path("data/cache") / TAG
QA = Path("docs/validation") / TAG
PLAN = Path("docs/ur-dual-branch-ae-20261222-plan.md")
PRIOR = Path("docs/validation") / single.TAG / "delivery.json"
ANCHOR = "d3ce69fde700a2f5d101ba8a340356638378b06f0ad752ac93688f5db3188178"
CONTROLS = ["adl-05", "adl-04"]
DEFINITION = {
    "layout": "two_arrays_same_legal_row_v1",
    "source": single.RECIPE4,
    "split": SPLIT,
    "pose_dim": 512,
    "motion_shape": [25, 4],
    "motion_order": list(single.KEPT),
    "flatten": "C",
}
RECIPE = hashlib.sha256(json.dumps(DEFINITION, sort_keys=True).encode()).hexdigest()
HP = {k: v for k, v in single.HP.items() if k not in ("hidden_dim", "latent_dim")}
CONFIG = {
    **single.CONFIG,
    "feature_recipe": RECIPE,
    "ae": {**HP, "pose": [512, 256, 64], "motion": [100, 64, 16]},
    "loss_and_score": "0.5*mean_squared_error_pose+0.5*mean_squared_error_motion",
    "model": "two_independent_mlp_one_checkpoint",
    "validation_forward_batch": 256,
    "scoring_forward_batch": 1,
    "deployment": False,
    "test": False,
}
METHOD = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()


def now():
    return datetime.now(UTC).isoformat()


class DualAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.pose = Autoencoder(*CONFIG["ae"]["pose"])
        self.motion = Autoencoder(*CONFIG["ae"]["motion"])

    def forward(self, pose, motion):
        check(
            pose.ndim == 2 and pose.shape[1] == 512 and motion.shape == (len(pose), 100),
            "Expected synchronized [N,512] and [N,100] inputs",
        )
        return self.pose(pose), self.motion(motion)


def components(model, pose, motion):
    a, b = model(pose, motion)
    p = (a - pose).square().mean(dim=1)
    m = (b - motion).square().mean(dim=1)
    return torch.stack((p, m, (p + m) * 0.5), dim=1)


@torch.inference_mode()
def predict(model, x, batch_size):
    model.eval()
    check(
        x.ndim == 2 and x.shape[1] == 612 and len(x) > 0 and batch_size in (1, 256), "Input shape"
    )
    result = (
        torch.cat(
            [
                components(model, z[:, :512].contiguous(), z[:, 512:].contiguous())
                for z in x.split(batch_size)
            ]
        )
        .cpu()
        .numpy()
    )
    check(result.shape == (len(x), 3) and np.isfinite(result).all(), "Invalid reconstruction")
    return result


def program():
    return hashes(
        [
            PLAN,
            Path("tests/test_dual_branch_ae.py"),
            *[
                Path("scripts/dual_branch_ae") / file
                for file in ("__init__.py", "experiment.py", "evaluate.py")
            ],
        ]
    )


def inputs():
    check(sha256(PRIOR) == ANCHOR, "Source delivery changed")
    delivery = read(PRIOR)
    verify_files(delivery)
    index = single.check_cache()
    previous = read(single.RUN / "lock.json")
    protected = previous["protected"] | delivery | hashes([PRIOR])
    allowed = {
        s["sequence_id"] for s in sources(index, "train") + sources(index, "validation", False)
    }
    for p in protected:
        if p.startswith("data/cache/"):
            check(
                any(Path(p).name.startswith((sid + "-", sid + ".")) for sid in allowed),
                "Outside study cache",
            )
    verify_files(protected)
    return index, protected


def verify_lock():
    lock = read(RUN / "lock.json")
    check(
        lock["id"] == TAG
        and lock["method"] == METHOD
        and lock["recipe"] == RECIPE
        and lock["definition"] == DEFINITION
        and lock["config"] == CONFIG
        and lock["program"] == program(),
        "Locked method changed",
    )
    verify_files(lock["protected"])
    return lock


def partition(x):
    check(
        x.ndim == 2
        and x.shape[1] == 612
        and x.dtype == np.float32
        and len(x) > 0
        and np.isfinite(x).all(),
        "Malformed feature row",
    )
    return x[:, :512].copy(), x[:, 512:].reshape(-1, 25, 4).copy()


def store_branches(index, s):
    sid = s["sequence_id"]
    base, x = single.load(index, sid)
    pose, motion = partition(x)
    check(
        np.array_equal(pose, base.features) and base.metadata["split"] == s["split"],
        "Source mismatch",
    )
    path = CACHE / (sid + ".npz")
    with path.open("xb") as fp:
        np.savez(fp, pose=pose, motion=motion)
    metadata = {
        "sequence_id": sid,
        "source_hash": index["sequences"][sid]["source_hash"],
        "split": s["split"],
        "recipe": RECIPE,
        "parent_recipe": single.RECIPE4,
        "rows": len(pose),
        "pose_features_sha": base.metadata["array_sha256"],
        "parent_meta_sha": sha256(single.CACHE / (sid + ".json")),
        "sha256": sha256(path),
    }
    save(path.with_suffix(".json"), metadata)
    return metadata


def load(index, sid):
    # The original helper checks the source scope before any file for sid is opened.
    base, original = single.load(index, sid)
    path = CACHE / (sid + ".npz")
    meta = read(path.with_suffix(".json"))
    check(
        (
            meta["sequence_id"],
            meta["split"],
            meta["recipe"],
            meta["parent_recipe"],
            meta["source_hash"],
            meta["rows"],
            meta["pose_features_sha"],
            meta["parent_meta_sha"],
            meta["sha256"],
        )
        == (
            sid,
            base.metadata["split"],
            RECIPE,
            single.RECIPE4,
            index["sequences"][sid]["source_hash"],
            len(original),
            base.metadata["array_sha256"],
            sha256(single.CACHE / (sid + ".json")),
            sha256(path),
        ),
        "Stale or aliased cache",
    )
    with np.load(path, allow_pickle=False) as z:
        pose, motion = z["pose"], z["motion"]
    check(
        pose.shape == (len(original), 512)
        and motion.shape == (len(original), 25, 4)
        and pose.dtype == motion.dtype == np.float32,
        "Wrong branch layout",
    )
    x = np.column_stack((pose, motion.reshape(-1, 100)))
    check(np.array_equal(x, original) and np.isfinite(x).all(), "Changed observation")
    return base, x


def prepare():
    check(not any(p.exists() for p in (RUN, OUT, CACHE)), "Write-once outputs")
    index, protected = inputs()
    check(
        read(QA / "risk.json")["passed"]
        and sha256(QA / "synthetic.xml") == read(QA / "risk.json")["sha256"],
        "Risk tests required",
    )
    RUN.mkdir(parents=True, exist_ok=False)
    save(
        RUN / "lock.json",
        {
            "id": TAG,
            "utc": now(),
            "program": program(),
            "config": CONFIG,
            "recipe": RECIPE,
            "method": METHOD,
            "definition": DEFINITION,
            "protected": protected,
            "tests": hashes([QA / "risk.json", QA / "synthetic.xml"]),
        },
    )
    save(RUN / "dataset-index.json", index)
    pilot = single.pilot(index)
    examples = pilot["source_and_selected_windows"]["samples"]
    check([m["sequence_id"] for m in examples] == CONTROLS, "Unexpected control")
    for item in examples:
        base, x = single.load(index, item["sequence_id"])
        p, m = partition(x[:3])
        check(
            np.array_equal(np.column_stack([p, m.reshape(3, -1)]), x[:3])
            and np.array_equal(p, base.features[:3]),
            "Pilot partition mismatch",
        )
        item["dual_shapes"] = [list(p.shape), list(m.shape)]
    save(RUN / "pilot.json", pilot)
    print("Strict weight parity and 6 controls passed", flush=True)
    CACHE.mkdir(parents=True, exist_ok=False)
    data = {}
    for s in sources(index, "train") + sources(index, "validation", False):
        sid = s["sequence_id"]
        data[sid] = store_branches(index, s)
        load(index, sid)
    check(len(data) == 47 and sum(v["rows"] for v in data.values()) == 6001, "Data size")
    save(
        RUN / "derived-index.json",
        {"recipe": RECIPE, "sequences": data, "test": "not_prepared_no_paths"},
    )
    verify_lock()
    save(RUN / "cache-hashes.json", hashes([*RUN.iterdir(), *CACHE.iterdir()]))
    print(
        "Prepared",
        len(data),
        "videos; preserved",
        len(protected),
        "hashes",
        RECIPE,
        METHOD,
        flush=True,
    )


def check_cache():
    lock = verify_lock()
    verify_files(lock["tests"])
    verify_files(read(RUN / "cache-hashes.json"))
    index = scoped()
    gate(index)
    allowed = {
        s["sequence_id"] for s in sources(index, "train") + sources(index, "validation", False)
    }
    check(
        read(RUN / "dataset-index.json") == index
        and set(read(RUN / "derived-index.json")["sequences"]) == allowed
        and {p.name for p in CACHE.iterdir()}
        == {sid + ext for sid in allowed for ext in (".json", ".npz")},
        "Changed cache",
    )
    return index


def normal(index, split):
    check(split in ("train", "validation"), "Out of scope")
    arrays, counts = [], {}
    for s in sources(index, split):
        sid = s["sequence_id"]
        check(s["split"] == split and s["label"] == 0 and sid not in counts, "Normal-only source")
        base, x = load(index, sid)
        check(base.metadata["split"] == split and len(x) > 0, "Wrong split")
        counts[sid] = len(x)
        arrays.append(x)
    check(len(counts) == (24 if split == "train" else 8), "Wrong number of videos")
    return np.concatenate(arrays), counts


def fit():
    index = check_cache()
    device = setup()
    check(device.type == "cuda", "Require same CUDA execution")
    FIT.mkdir(exist_ok=False)
    save(
        FIT / "started.json",
        {
            "utc": now(),
            "lock": sha256(RUN / "lock.json"),
            "cache": sha256(RUN / "cache-hashes.json"),
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name(),
            "numpy": np.__version__,
        },
    )
    started = time.monotonic()
    raw, counts = normal(index, "train")
    valid, normals = normal(index, "validation")
    check(raw.shape == (3638, 612) and valid.shape == (1427, 612), "Normal data dimensions")
    scaler = FeatureScaler.fit(raw)
    ref = FeatureScaler.load(single.FIT / "scaler.npz")
    for k in ("mean", "scale"):
        check(np.array_equal(getattr(scaler, k), getattr(ref, k)), "Train statistics changed")
    with (FIT / "scaler.npz").open("xb") as fp:
        np.savez(fp, mean=scaler.mean, scale=scaler.scale)
    x = torch.from_numpy(scaler.transform(raw))
    vx = torch.from_numpy(scaler.transform(valid)).to(device)
    model = DualAE().to(device)
    params = sum(p.numel() for p in model.parameters())
    check(params == 311092, "Capacity")
    opt = torch.optim.Adam(
        model.parameters(), lr=HP["learning_rate"], weight_decay=HP["weight_decay"]
    )
    gen = torch.Generator().manual_seed(CONFIG["seed"])
    sampler = training_sampler(counts, HP["sampling"], gen)
    loader = torch.utils.data.DataLoader(
        x, batch_size=HP["batch_size"], sampler=sampler, generator=gen
    )
    history = []
    best = stop = float("inf")
    stale = 0
    print(
        "Training",
        len(counts),
        len(x),
        "normal val",
        len(normals),
        len(vx),
        "parameters",
        params,
        flush=True,
    )
    for epoch in range(1, HP["max_epochs"] + 1):
        model.train()
        totals = torch.zeros(3, dtype=torch.float64, device=device)
        seen = 0
        for batch in loader:
            batch = batch.to(device)
            opt.zero_grad(set_to_none=True)
            errors = components(model, batch[:, :512].contiguous(), batch[:, 512:].contiguous())
            loss = errors[:, 2].mean()
            check(torch.isfinite(loss), "Training loss")
            loss.backward()
            opt.step()
            totals += errors.detach().double().sum(0)
            seen += len(batch)
        check(seen == len(x), "Training denominator")
        tr = (totals / seen).tolist()
        va = predict(model, vx, 256).astype(np.float64).mean(0).tolist()
        current = va[2]
        if current < best:
            best, selected = current, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if current < stop - HP["min_delta"]:
            stop, stale = current, 0
        else:
            stale += 1
        history.append(
            {
                "epoch": epoch,
                "train_pose": tr[0],
                "train_motion": tr[1],
                "train_loss": tr[2],
                "val_pose": va[0],
                "val_motion": va[1],
                "val_normal_loss": current,
                "best_epoch": selected,
                "stale": stale,
            }
        )
        print(epoch, round(tr[2], 7), round(current, 7), selected, stale, flush=True)
        if stale >= HP["patience"]:
            break
    with (FIT / "model.pt").open("xb") as fp:
        torch.save(
            {
                "state_dict": state,
                "method": METHOD,
                "recipe": RECIPE,
                "best_epoch": selected,
                "val_normal_loss": best,
                "input_dims": [512, 100],
            },
            fp,
        )
    csv_new(FIT / "training-history.csv", history)
    report = {
        "train": counts,
        "validation_adl": normals,
        "epochs": epoch,
        "best_epoch": selected,
        "best_loss": best,
        "parameters": params,
        "stop": "patience" if stale >= HP["patience"] else "limit",
        "seconds": time.monotonic() - started,
        "checkpoint_utc": now(),
    }
    save(FIT / "training.json", report)
    verify_lock()
    save(RUN / "fit-hashes.json", hashes([*FIT.iterdir(), RUN / "cache-hashes.json"]))
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "train"])
    (prepare if parser.parse_args().step == "prepare" else fit)()

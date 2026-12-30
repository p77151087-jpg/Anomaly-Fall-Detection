"""One locked, masked-input reconstruction experiment. Train and Validation only."""

import sys
import time
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch

from fall_detect.data.readers import read_source, source_identity
from fall_detect.io_utils import fingerprint, sha256
from fall_detect.models.autoencoder import Autoencoder
from fall_detect.pose.human import HumanPoseBackend
from fall_detect.skeleton.windows import CausalResampler, WindowBuilder
from fall_detect.training.experiment import training_sampler
from fall_detect.training.scaler import FeatureScaler
from scripts.dual_branch_ae import experiment as prior
from scripts.kinematic_ablation import experiment as parent
from scripts.kinematic_ae.features import allowed, original
from scripts.predictive_ae.fit import setup
from scripts.predictive_ae.protocol import (
    SPLIT,
    check,
    csv_new,
    hashes,
    read,
    save,
    scoped,
    sources,
    verify_files,
)

from .features import EXTRA, WIDTH, derive, mse, normalize, scaler_for_train, validate_array

TAG = "ur-shoulder-input-ae-20261222-001"
RUN, OUT, CACHE, QA = (Path(d) / TAG for d in ("runs", "outputs", "data/cache", "docs/validation"))
FIT = RUN / "fit"
SRC = Path("scripts/shoulder_input_ae")
PLAN = Path("docs/ur-shoulder-input-ae-20261222-plan.md")
TEST = Path("tests/test_shoulder_input_ae.py")
PREV = prior.QA / "delivery.json"
LAST = Path("runs/ur-adaptive-validation-20261222-001/lock.json")
DEF = {
    "prefix": parent.RECIPE4,
    "layout": "time_major_t6_through_29",
    "fields": list(EXTRA),
    "dim": WIDTH,
    "lag": [6, 3],
    "fps": 30,
    "scale": "t-lag track box height",
    "missing": "mask, train observed population z-score, missing z=0",
    "gate": "both source ids distinct and increasing, each endpoint good and both shoulders >=0.2",
    "version": 1,
}
RECIPE = fingerprint(DEF)
HP = parent.HP
CONFIG = {
    **parent.CONFIG,
    "feature_recipe": RECIPE,
    "loss_and_score": "mean squared error over observed dimensions per window",
    "shape": [WIDTH, 256, 64, 256, WIDTH],
    "deployment": False,
    "test": False,
    "score_batch": 1,
    "normal_batch": 256,
}
METHOD = fingerprint(CONFIG)


def program():
    return hashes(
        [SRC / (k + ".py") for k in ["__init__", "features", "experiment", "evaluate"]]
        + [PLAN, TEST]
    )


def lock():
    check(not any(p.exists() for p in (RUN, CACHE, OUT)), "Existing study")
    check(
        sha256(PREV) == "bd96d0ecb7b2fd3e90014a2306e6bdba6a9c0bd593d7e7ae1366e8db2796e99e"
        and sha256(LAST) == "fed7039e55159c2f1deda4c0c309ae9f4359c25cb6bda5eb9ef2fe1be91cd80e",
        "Prior pin",
    )
    index, old = prior.inputs()
    files = old | read(PREV) | read(LAST)["protected"] | hashes([PREV, LAST])
    verify_files(files)
    xml = QA / "synthetic.xml"
    suites = ElementTree.parse(xml).findall("testsuite")
    check(
        suites
        and all(
            int(s.get("tests")) > 0 and int(s.get("failures")) == int(s.get("errors")) == 0
            for s in suites
        ),
        "Synthetic failures",
    )
    check(
        index["preparation_config"]["quality"]
        == {"min_joint_confidence": 0.2, "min_valid_joints": 9, "min_good_frame_ratio": 0.8},
        "Quality",
    )
    RUN.mkdir(exist_ok=False)
    save(
        RUN / "lock.json",
        {
            "id": TAG,
            "utc": prior.now(),
            "program": program(),
            "recipe": RECIPE,
            "method": METHOD,
            "definition": DEF,
            "config": CONFIG,
            "split": SPLIT,
            "protected": files,
            "tests": hashes([xml]),
        },
    )
    save(RUN / "dataset-index.json", index)
    print("locked", sha256(RUN / "lock.json"), len(files), RECIPE, METHOD, flush=True)


def locked():
    spec = read(RUN / "lock.json")
    check(
        spec["id"] == TAG
        and spec["split"] == SPLIT
        and spec["config"] == CONFIG
        and spec["definition"] == DEF
        and spec["method"] == METHOD
        and spec["recipe"] == RECIPE
        and program() == spec["program"],
        "Experiment drift",
    )
    verify_files(spec["protected"] | spec["tests"])
    index = scoped()
    check(index == read(RUN / "dataset-index.json"), "Index changed")
    return index


def smoke(index):
    device = setup()
    cfg = index["preparation_config"]
    pilot = parent.pilot(index)
    backend = HumanPoseBackend(cfg, index["weights"], device)
    check(
        all(
            v["strict"] and v["sha256"] == index["weights"][k]["sha256"]
            for k, v in backend.load_reports.items()
        ),
        "Real pose weights",
    )
    for sample in pilot["source_and_selected_windows"]["samples"]:
        sid = sample["sequence_id"]
        check(
            sid in ("adl-05", "adl-04") and allowed(index, sid) in ("train", "validation"),
            "Control",
        )
        base, raw, keys, _ = original(index, sid)
        src = Path("data/raw/urfall") / sid
        sync = src / (sid + "-data.csv")
        check(
            source_identity(src, sync)["source_hash"] == index["sequences"][sid]["source_hash"],
            "Source changed",
        )
        backend.reset()
        rs, wb = CausalResampler(30, "bounded_jitter", 0.0), WindowBuilder(cfg)
        wanted = {(a["sample_index"], a["track_id"]): a["row"] for a in keys[:3]}
        for frame in read_source(
            src,
            sync_path=sync,
            sequence_id=sid,
            fallback_fps=cfg["data"]["fallback_fps"],
            allow_missing_timestamp_tail=cfg["data"]["allow_missing_timestamp_tail"],
        ):
            for tick in rs.push(frame, backend.predict(frame)):
                for w in wb.push(tick):
                    i = wanted.pop((w.sample_index, w.track_id), None)
                    if i is not None:
                        check(
                            w.quality == "valid"
                            and w.end_ms == keys[i]["available_at_ms"]
                            and np.array_equal(w.keypoints, raw[i]),
                            "RGB pose parity",
                        )
            if not wanted:
                break
        check(not wanted and backend.forward_verified, "Real pose controls")
        x, coords, _ = derive(index, sid, 3)
        validate_array(x)
        check(
            coords == keys[:3]
            and np.array_equal(x[:, :512], base.features[:3])
            and x.shape == (3, WIDTH),
            "Smoke features",
        )
        sample.update(
            rgb_exact=True,
            shape=list(x.shape),
            observed_shoulder_values=int(np.isfinite(x[:, 612:]).sum()),
        )
    save(RUN / "smoke.json", {"pilot": pilot, "pose": backend.load_reports, "recipe": RECIPE})
    print("6 real pilot windows verified", flush=True)


def load(index, sid):
    split = allowed(index, sid)
    base, prefix = parent.load(index, sid)
    path = CACHE / (sid + ".npz")
    meta = read(path.with_suffix(".json"))
    check(
        (
            meta["recipe"],
            meta["split_hash"],
            meta["split"],
            meta["sequence_id"],
            meta["sha256"],
            meta["parent_sha"],
        )
        == (RECIPE, SPLIT, split, sid, sha256(path), sha256(parent.CACHE / (sid + ".json")))
        and meta["records"] == read(parent.CACHE / (sid + ".json"))["records"],
        "Cache identity",
    )
    with np.load(path, allow_pickle=False) as f:
        x = f["observations"]
        check(np.array_equal(f["observed"], np.isfinite(x)), "Mask drift")
    validate_array(x)
    check(np.array_equal(x[:, :612], prefix), "Changed prefix")
    return base, x


def prepare():
    index = locked()
    check(not CACHE.exists() and not (RUN / "smoke.json").exists(), "Existing cache")
    smoke(index)
    CACHE.mkdir(exist_ok=False)
    records = {}
    for s in sources(index, "train") + sources(index, "validation", False):
        sid = s["sequence_id"]
        x, keys, pose = derive(index, sid)
        validate_array(x)
        path = CACHE / (sid + ".npz")
        with path.open("xb") as f:
            np.savez(f, observations=x, observed=np.isfinite(x))
        meta = {
            "recipe": RECIPE,
            "split_hash": SPLIT,
            "sequence_id": sid,
            "split": s["split"],
            "pose_sha": pose,
            "sha256": sha256(path),
            "parent_sha": sha256(parent.CACHE / (sid + ".json")),
            "rows": len(x),
            "missing_by_channel": np.isnan(x[:, 612:]).reshape(-1, 24, 4).sum(axis=(0, 1)).tolist(),
        }
        save(path.with_suffix(".json"), dict(**meta, records=keys))
        records[sid] = meta
        load(index, sid)
    check(len(records) == 47 and sum(v["rows"] for v in records.values()) == 6001, "Cache extent")
    save(
        RUN / "derived-index.json",
        {"recipe": RECIPE, "sequences": records, "test": "not_prepared_no_paths"},
    )
    save(RUN / "cache-hashes.json", hashes([*RUN.iterdir(), *CACHE.iterdir()]))
    print("Cache frozen", len(records), sha256(RUN / "cache-hashes.json"), flush=True)


def check_cache():
    index = locked()
    verify_files(read(RUN / "cache-hashes.json"))
    ids = {s["sequence_id"] for s in sources(index, "train") + sources(index, "validation", False)}
    check(
        set(read(RUN / "derived-index.json")["sequences"]) == ids
        and {p.name for p in CACHE.iterdir()}
        == {sid + ext for sid in ids for ext in (".json", ".npz")},
        "Extra data",
    )
    return index


def normal(index, split):
    check(split in ("train", "validation"), "Normal sets only")
    groups = {}
    for s in sources(index, split):
        sid = s["sequence_id"]
        check(s["label"] == 0 and s["split"] == split and sid not in groups, "Normal-only input")
        base, x = load(index, sid)
        check(base.metadata["split"] == split and len(x) > 0, "Unexpected split")
        groups[sid] = x
    check(len(groups) == (24 if split == "train" else 8), "Missing ADL")
    return np.concatenate(list(groups.values())), {k: len(v) for k, v in groups.items()}


@torch.inference_mode()
def validation_loss(model, z, mask):
    model.eval()
    return float(
        np.asarray(
            torch.cat(
                [mse(x, model(x), m) for x, m in zip(z.split(256), mask.split(256), strict=True)]
            )
            .cpu()
            .tolist()
        ).mean()
    )


def fit():
    check(not FIT.exists(), "Existing fit")
    index = check_cache()
    device = setup()
    train, counts = normal(index, "train")
    normal_val, val_counts = normal(index, "validation")
    check((len(train), len(normal_val)) == (3638, 1427), "Wrong sample count")
    scaler = scaler_for_train(train)
    ref = FeatureScaler.load(parent.FIT / "scaler.npz")
    check(
        all(np.array_equal(getattr(scaler, k)[:612], getattr(ref, k)) for k in ("mean", "scale")),
        "Train-only prefix",
    )
    z, observed = normalize(train, scaler)
    val, mv = [torch.as_tensor(v, device=device) for v in normalize(normal_val, scaler)]
    FIT.mkdir(exist_ok=False)
    save(
        FIT / "start.json",
        {
            "utc": prior.now(),
            "lock": sha256(RUN / "lock.json"),
            "cache": sha256(RUN / "cache-hashes.json"),
            "train": counts,
            "validation_adl": val_counts,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "device": str(device),
            "hardware": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        },
    )
    with (FIT / "scaler.npz").open("xb") as f:
        np.savez(f, mean=scaler.mean, scale=scaler.scale, train_observed=observed.sum(0))
    model = Autoencoder(WIDTH, HP["hidden_dim"], HP["latent_dim"]).to(device)
    opt = torch.optim.Adam(
        model.parameters(), lr=HP["learning_rate"], weight_decay=HP["weight_decay"]
    )
    gen = torch.Generator().manual_seed(CONFIG["seed"])
    sampler = training_sampler(counts, HP["sampling"], gen)
    dl = torch.utils.data.DataLoader(
        torch.arange(len(z)), sampler=sampler, batch_size=HP["batch_size"], generator=gen
    )
    z, observed = [torch.as_tensor(v, device=device) for v in (z, observed)]
    best = stop = float("inf")
    history = []
    ledger = []
    start = time.monotonic()
    for epoch in range(1, HP["max_epochs"] + 1):
        model.train()
        total = 0.0
        picks = []
        for ids in dl:
            picks.extend(ids.tolist())
            x = z[ids]
            opt.zero_grad(set_to_none=True)
            loss = mse(x, model(x), observed[ids]).mean()
            check(torch.isfinite(loss), "Training loss")
            loss.backward()
            opt.step()
            total += len(ids) * loss.item()
        check(len(picks) == len(train), "Sampler")
        ledger.append(picks)
        vl = validation_loss(model, val, mv)
        check(np.isfinite(vl), "Normal validation")
        if vl < best:
            selected, best = epoch, vl
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if vl < stop - HP["min_delta"]:
            stop, stale = vl, 0
        else:
            stale += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / len(train),
                "val_normal_loss": vl,
                "best_epoch": selected,
                "stale": stale,
            }
        )
        print(epoch, round(total / len(train), 7), round(vl, 7), selected, flush=True)
        if stale >= HP["patience"]:
            break
    with (FIT / "model.pt").open("xb") as f:
        torch.save(
            {
                "state_dict": state,
                "method": METHOD,
                "recipe": RECIPE,
                "shape": CONFIG["shape"],
                "best_epoch": selected,
                "val_normal_loss": best,
            },
            f,
        )
    with (FIT / "train-indices.npy").open("xb") as f:
        np.save(f, np.asarray(ledger, np.int32), allow_pickle=False)
    csv_new(FIT / "training-history.csv", history)
    save(
        FIT / "training.json",
        {
            "train": counts,
            "validation_adl": val_counts,
            "epochs": epoch,
            "best_epoch": selected,
            "best_loss": best,
            "parameters": sum(p.numel() for p in model.parameters()),
            "seconds": time.monotonic() - start,
            "stop": "patience" if stale >= HP["patience"] else "max_epochs",
        },
    )
    save(RUN / "fit-hashes.json", hashes([*FIT.iterdir(), RUN / "cache-hashes.json"]))
    print("Checkpoint frozen", selected, best, sha256(FIT / "model.pt"))


if __name__ == "__main__":
    {"lock": lock, "prepare": prepare, "train": fit}[sys.argv[1]]()

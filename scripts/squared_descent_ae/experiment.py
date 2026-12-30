"""Matched 708-D input study. Train and Validation only."""

import sys
import time
from datetime import UTC, datetime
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
from scripts.directional_ae import experiment as ref
from scripts.directional_ae.features import directional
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
from scripts.shoulder_input_ae.features import (
    WIDTH,
    derive,
    mse,
    normalize,
    scaler_for_train,
    validate_array,
)

from .features import COMMON, FIELDS, KEEP, squared, validate_squared

TAG = "ur-squared-descent-ae-20261222-001"
RUN, OUT, CACHE, QA = (Path(d) / TAG for d in ("runs", "outputs", "data/cache", "docs/validation"))
FIT = RUN / "fit"
SRC = Path("scripts/squared_descent_ae")
PLAN = Path("docs/ur-squared-descent-ae-20261222-plan.md")
TEST = Path("tests/test_squared_descent_ae.py")
PARENT = ref.QA / "delivery.json"
BASE_SHA = "1cfde872cf02166bb754b25275a5980bb22f98c69d2fe627f4a1bdcbe4cf4409"
DIAG = Path("docs/validation/ur-low-pose-diagnosis-20261222-001/delivery.json")
DIAG_SHA = "0fc58ca11142d0d9b50322d6cdb8377262eeb517d4802cd74b84ea588cea817d"
DEF = {
    **ref.DEF,
    "source": ref.RECIPE,
    "fields": list(FIELDS),
    "encoding": "directional parent with observed common_down6 squared in float32 before train-only z-score",
    "preserved": "all 684 remaining values, validity, order and time",
}
RECIPE = fingerprint(DEF)
HP = ref.HP
CONFIG = {**ref.CONFIG, "feature_recipe": RECIPE}
METHOD = fingerprint(CONFIG)


def now():
    return datetime.now(UTC).isoformat()


def program():
    return hashes(
        [SRC / (k + ".py") for k in ["__init__", "features", "experiment", "evaluate", "replay"]]
        + [PLAN, TEST]
    )


def lock():
    check(not any(p.exists() for p in (RUN, CACHE, OUT)), "Existing study")
    check(sha256(PARENT) == BASE_SHA and RECIPE != ref.RECIPE, "Parent provenance")
    index = ref.check_cache()
    protected = read(ref.RUN / "lock.json")["protected"]
    old = read(PARENT)
    check(all(protected[p] == old[p] for p in protected.keys() & old.keys()), "Prior drift")
    check(sha256(DIAG) == DIAG_SHA, "Diagnostic source")
    files = protected | old | hashes([PARENT, DIAG]) | read(DIAG)
    check(len(files) == 1529 and read(ref.RUN / "lock.json")["config"] == ref.CONFIG, "Prior scope")
    verify_files(files)
    xml = QA / "synthetic.xml"
    suites = ElementTree.parse(xml).findall("testsuite")
    check(
        suites
        and all(
            int(s.get("tests")) > 0
            and int(s.get("failures")) == int(s.get("errors")) == int(s.get("skipped")) == 0
            for s in suites
        ),
        "Risk tests incomplete",
    )
    check(
        index["preparation_config"]["quality"]
        == {"min_joint_confidence": 0.2, "min_valid_joints": 9, "min_good_frame_ratio": 0.8},
        "Changed quality",
    )
    RUN.mkdir(exist_ok=False)
    save(
        RUN / "lock.json",
        {
            "id": TAG,
            "utc": now(),
            "program": program(),
            "recipe": RECIPE,
            "method": METHOD,
            "definition": DEF,
            "config": CONFIG,
            "split": SPLIT,
            "protected": files,
            "tests": hashes([xml]),
            "baseline_manifest": BASE_SHA,
        },
    )
    save(RUN / "dataset-index.json", index)
    save(RUN / "lock-sha.json", hashes([RUN / "lock.json", RUN / "dataset-index.json"]))
    print("Locked", sha256(RUN / "lock.json"), len(files), RECIPE, METHOD, flush=True)


def locked():
    verify_files(read(RUN / "lock-sha.json"))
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
        signed, coords, _ = derive(index, sid, 3)
        _, before = ref.load(index, sid)
        check(np.array_equal(directional(signed), before[:3], equal_nan=True), "Pilot alignment")
        x = squared(before[:3])
        np.testing.assert_array_equal(x[:, COMMON], signed[:, COMMON] * signed[:, COMMON])
        validate_array(x)
        check(
            coords == keys[:3]
            and np.array_equal(x[:, :512], base.features[:3])
            and x.shape == (3, WIDTH),
            "Smoke features",
        )
        sample.update(
            rgb_exact=True,
            observed_d=int(np.isfinite(x[:, COMMON]).sum()),
            changed_d=int(np.nansum(np.abs(x[:, COMMON] - before[:3, COMMON]) > 0)),
            retained=684,
            same_mask=np.array_equal(np.isfinite(x), np.isfinite(signed)),
            shape=list(x.shape),
            observed_shoulder_values=int(np.isfinite(x[:, 612:]).sum()),
        )
    save(RUN / "smoke.json", {"pilot": pilot, "pose": backend.load_reports, "recipe": RECIPE})
    print("6 real pilot windows verified", flush=True)


def load(index, sid):
    split = allowed(index, sid)
    base, initial = ref.load(index, sid)
    path = CACHE / (sid + ".npz")
    meta = read(path.with_suffix(".json"))
    origin = ref.CACHE / (sid + ".json")
    check(
        (
            meta["recipe"],
            meta["split_hash"],
            meta["split"],
            meta["sequence_id"],
            meta["sha256"],
            meta["parent_sha"],
        )
        == (RECIPE, SPLIT, split, sid, sha256(path), sha256(origin))
        and meta["records"] == read(origin)["records"],
        "Mixed cache",
    )
    with np.load(path, allow_pickle=False) as f:
        x = f["observations"]
        check(np.array_equal(f["observed"], np.isfinite(initial)), "Mask drift")
    validate_squared(x)
    check(np.array_equal(x, squared(initial), equal_nan=True), "Unrelated feature change")
    return base, x


def prepare():
    index = locked()
    check(not CACHE.exists() and not (RUN / "smoke.json").exists(), "Existing cache")
    smoke(index)
    CACHE.mkdir(exist_ok=False)
    records = {}
    for s in sources(index, "train") + sources(index, "validation", False):
        sid = s["sequence_id"]
        _, initial = ref.load(index, sid)
        origin = ref.CACHE / (sid + ".json")
        side = read(origin)
        x = squared(initial)
        path = CACHE / (sid + ".npz")
        with path.open("xb") as f:
            np.savez(f, observations=x, observed=np.isfinite(x))
        meta = {
            "recipe": RECIPE,
            "split_hash": SPLIT,
            "sequence_id": sid,
            "split": s["split"],
            "pose_sha": side["pose_sha"],
            "sha256": sha256(path),
            "parent_sha": sha256(origin),
            "rows": len(x),
            "changed_d": int(np.nansum(np.abs(x[:, COMMON] - initial[:, COMMON]) > 0)),
            "observed_d": int(np.isfinite(initial[:, COMMON]).sum()),
            "masked": int(np.isnan(x).sum()),
        }
        save(path.with_suffix(".json"), dict(**meta, records=side["records"]))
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
    prior_scaler = FeatureScaler.load(ref.FIT / "scaler.npz")
    unchanged = KEEP
    check(
        all(
            np.array_equal(getattr(scaler, k)[unchanged], getattr(prior_scaler, k)[unchanged])
            for k in ("mean", "scale")
        ),
        "Train-only prefix",
    )
    z, observed = normalize(train, scaler)
    val, mv = [torch.as_tensor(v, device=device) for v in normalize(normal_val, scaler)]
    FIT.mkdir(exist_ok=False)
    save(
        FIT / "start.json",
        {
            "utc": now(),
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
    sampled = np.asarray(ledger, np.int32)
    signed_draws = np.load(ref.ref.FIT / "train-indices.npy", allow_pickle=False)
    common_signed = min(len(sampled), len(signed_draws))
    check(np.array_equal(sampled[:common_signed], signed_draws[:common_signed]), "Signed draws")
    orig = np.load(ref.FIT / "train-indices.npy", allow_pickle=False)
    shared = min(len(sampled), len(orig))
    check(np.array_equal(sampled[:shared], orig[:shared]), "Unpaired draws")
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
        np.save(f, sampled, allow_pickle=False)
    csv_new(FIT / "training-history.csv", history)
    save(
        FIT / "training.json",
        {
            "train": counts,
            "validation_adl": val_counts,
            "epochs": epoch,
            "matched_sampler_epochs": shared,
            "matched_signed_epochs": common_signed,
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

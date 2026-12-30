"""Locked read-only sources and write-once paths. Run from the repository root."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from fall_detect.io_utils import ContractError, sha256
from fall_detect.training.experiment import load_index

TAG = "ur-predictive-ae-20261222-001"
RUN = Path("runs") / TAG
OUT = Path("outputs") / TAG
PLAN = Path("docs/ur-predictive-ae-20261222-plan.md")
WIDE = Path("runs/ur-isotropic-wide-20261012-001")
REF = Path("outputs/isotropic-refinement-20261012") / WIDE.name
SCOPED = Path("runs/ur-temporal-gru-methods-20261012-001/dataset-index.json")
HUMAN = Path("outputs/ur-validation-human-timing-20261105-001")
PHASE = Path("outputs/ur-fall19-score-overlap-20261107-001/summary.json")
APP = Path("docs/validation/classroom-validation-20261220-001/delivery.json")
DEMO = Path("outputs/ur-fall19-shoulder-descent-20261107-001")
RECIPE = "713ee59a0853f20641cb7f664df2920359baa0734807acfa5cf86fb87a4e2f5b"
SPLIT = "0b9a0f0cf3609c478afcbbe028130c7d519e26b573135fbd739c074c68bc93c5"
STEPS = 8
SPEC = {
    "model": "linear512-128-relu-gru64-last-linear256-relu-linear512",
    "input_recipe": RECIPE,
    "split_hash": SPLIT,
    "history": STEPS,
    "horizon": 1,
    "loss_score": "target-standardized-mse",
    "seed": 42,
    "optimizer": "Adam",
    "lr": 0.001,
    "weight_decay": 0.001,
    "batch_size": 32,
    "sampling": "sequences",
    "max_epochs": 100,
    "min_delta": 1e-6,
    "patience": 10,
    "K": 3,
    "comparison": "gt",
    "objective": "balanced_sequence_accuracy",
    "checkpoint": "validation-adl-pair-mse",
    "training": "original-train-adl",
}
METHOD = hashlib.sha256(json.dumps(SPEC, sort_keys=True).encode()).hexdigest()


def check(condition, message):
    if not condition:
        raise ContractError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, data):
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as f:
        f.write(payload)


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def csv_new(path, rows, keys=None):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def hashes(paths):
    return {p.as_posix(): sha256(p) for p in sorted(set(paths))}


def verify_files(items):
    for k, v in items.items():
        check(sha256(Path(k)) == v, f"Source or output changed: {k}")


def scoped():
    check(
        sha256(SCOPED) == "6e0469f5675c9373dd1b53bb0dc5ad7990af85aae690ebe4ab559d1286f7d235",
        "Scoped source changed",
    )
    index = load_index(SCOPED)
    gate(index)
    report = index["model_load_reports"]["stgcn"]
    check(
        report["strict"] is True
        and report["sha256"] == index["weights"]["stgcn"]["sha256"]
        and index["verification"]["feature_forward"],
        "Missing strict real ST-GCN provenance",
    )
    return index


def gate(index):
    manifest = index["split_manifest"]
    check(
        index["source_kind"] == "real"
        and index["recipe_hash"] == RECIPE
        and manifest["split_hash"] == SPLIT,
        "Wrong data or feature recipe",
    )
    check(index["preparation_scope"] == ["train", "validation"], "Require scoped input")
    counts = Counter((s["split"], s["label"]) for s in manifest["sequences"])
    check(
        counts
        == {
            ("train", 0): 24,
            ("validation", 0): 8,
            ("validation", 1): 15,
            ("test", 0): 8,
            ("test", 1): 15,
        },
        "Split counts or train labels",
    )
    for s in manifest["sequences"]:
        sid = s["sequence_id"]
        r = index["sequences"][sid]
        if s["split"] == "test":
            check(
                r["status"] == "not_prepared" and not {"pose_path", "feature_path"} & r.keys(),
                "Test must have no cache paths",
            )
        else:
            check(
                r["status"] == "prepared"
                and all(
                    Path(r[k]).name.startswith(sid + "-") for k in ("pose_path", "feature_path")
                ),
                "Missing or aliased observation",
            )


def sources(index, split, normal_only=True):
    check(
        split in ("train", "validation") and (normal_only or split == "validation"),
        "Out-of-scope selection",
    )
    gate(index)
    return [
        s
        for s in index["split_manifest"]["sequences"]
        if s["split"] == split and (not normal_only or s["label"] == 0)
    ]


def protected(index):
    frozen = WIDE / "frozen-artifacts.json"
    check(
        sha256(frozen) == "93d78a0a46aceca010fb61fa759471f0fd05ec085016f476eef1c65ef0dc4335",
        "Wide source changed",
    )
    fixed = {str(WIDE / k): v for k, v in read(frozen).items()}
    app = read(APP)
    fixed.update(app)
    fixed.update(
        {str(DEMO / k): v for k, v in read(DEMO / "artifact-manifest.json")["files"].items()}
    )
    fixed.update({v["local_path"]: v["sha256"] for v in index["weights"].values()})
    for k in ("windows.csv", "events.csv", "sequences.csv"):
        p = (REF / k).as_posix()
        fixed[p] = read(PHASE)["source_sha256"][p]
    fixed[str(HUMAN / "comparisons.csv")] = read(HUMAN / "artifact-manifest.json")["files"][
        "comparisons.csv"
    ]
    verify_files(fixed)
    original = read(WIDE / "dataset-index.json")
    check(
        original["split_manifest"] == index["split_manifest"] and original["recipe_hash"] == RECIPE,
        "Original split/recipe",
    )
    files = [Path(k) for k in fixed] + [
        SCOPED,
        APP,
        PHASE,
        DEMO / "artifact-manifest.json",
        HUMAN / "artifact-manifest.json",
        PLAN,
        Path("docs/current-progress.md"),
        Path("docs/acceptance-results.md"),
    ]
    files += list(WIDE.glob("*.*"))
    # Compare only the original training and validation arrays + sidecars.
    for s in sources(index, "train") + sources(index, "validation", False):
        sid = s["sequence_id"]
        a, b = index["sequences"][sid], original["sequences"][sid]
        check(a["source_hash"] == b["source_hash"], sid)
        for key in (
            ["feature_path", "pose_path"] if s["split"] == "validation" else ["feature_path"]
        ):
            for ext in [".npz", ".json"]:
                p, q = (Path(x[key]).with_suffix(ext) for x in [a, b])
                check(p.name == q.name and sha256(p) == sha256(q), f"{sid} cache mismatch {key}")
                files.extend([p, q])
    return hashes(files)


def implementation():
    return hashes(
        [
            Path("scripts/predictive_ae") / (s + ".py")
            for s in ("__init__", "protocol", "fit", "compare")
        ]
        + [Path("tests/test_predictive_ae.py")]
        + [
            Path("src/fall_detect") / p
            for p in (
                "contracts.py",
                "io_utils.py",
                "data/cache.py",
                "data/splits.py",
                "training/experiment.py",
                "training/scaler.py",
                "models/normal_alternatives.py",
                "detection/events.py",
                "evaluation/metrics.py",
                "skeleton/windows.py",
                "skeleton/preprocessing.py",
                "visualization/cached_replay.py",
            )
        ]
    )


def verify_lock():
    lock = read(RUN / "lock.json")
    check(
        lock["method"] == METHOD and lock["spec"] == SPEC and implementation() == lock["code"],
        "Method or implementation changed",
    )
    verify_files(lock["preserved"])
    verify_files(lock["pilot"])
    return lock

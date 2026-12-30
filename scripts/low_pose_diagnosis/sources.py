"""Allow-listed Train ADL and Validation inputs, immutable parent releases."""

from pathlib import Path

import numpy as np
import torch

from fall_detect.models.autoencoder import Autoencoder
from scripts.predictive_ae.protocol import (
    check,
    gate,
    hashes,
    read,
    sha256,
    sources,
    table,
    verify_files,
)

TAG = "ur-low-pose-diagnosis-20261222-001"
BASE = "ur-shoulder-input-ae-20261222-001"
DIR = "ur-directional-ae-20261222-001"
PAIRS = {"signed": BASE, "directional": DIR}
PINS = {
    BASE: "fb307d371abd2c08f33f84957379588d1583164e1942c6be94fcae722e3b61ae",
    DIR: "1cfde872cf02166bb754b25275a5980bb22f98c69d2fe627f4a1bdcbe4cf4409",
}
QA = Path("docs/validation") / TAG
SRC = Path("scripts/low_pose_diagnosis")
REPORT = Path("docs/ur-low-pose-diagnosis-20261222.md")
OUT = Path("outputs") / TAG
CASES = ("adl-35", "fall-19")
FRAMES = {
    "adl-35": (60, 76, 90, 94, 95, 96, 97, 99, 100, 103, 105, 107, 108, 132),
    "fall-19": (33, 42, 47, 48, 49, 50, 51, 52, 53, 54),
}
GROUPS = {
    "points": slice(0, 256),
    "motion": slice(256, 512),
    "body": slice(512, 612),
    "shoulders": slice(612, 708),
}


def release_files():
    anchors = {Path("docs/validation") / name / "delivery.json": pin for name, pin in PINS.items()}
    verify_files(anchors)
    both = read(Path("docs/validation") / DIR / "delivery.json")
    verify_files(both)
    protected = read(Path("runs") / DIR / "lock.json")["protected"]
    check(
        all(
            protected[k] == v
            for k, v in read(Path("docs/validation") / BASE / "delivery.json").items()
        ),
        "Parent not contained",
    )
    check(not both.keys() & protected.keys(), "Overlapping releases")
    verify_files(protected)
    return protected | both | hashes(list(anchors))


def scope():
    index = read(Path("runs") / DIR / "dataset-index.json")
    check(index == read(Path("runs") / BASE / "dataset-index.json"), "Different data")
    gate(index)
    rows = sources(index, "train") + sources(index, "validation", False)
    items = {v["sequence_id"]: v for v in rows}
    check(
        len(items) == len(rows) == 47 and all(items[k]["split"] == "validation" for k in CASES),
        "Scope",
    )
    check([items[k]["label"] for k in CASES] == [0, 1], "Labels")
    cfg = index["preparation_config"]
    check(
        cfg["quality"]
        == {"min_joint_confidence": 0.2, "min_valid_joints": 9, "min_good_frame_ratio": 0.8}
        and cfg["skeleton"]["coordinate_normalization"] == "per_frame_isotropic"
        and [cfg["skeleton"][k] for k in ("target_fps", "window_size", "stride")] == [30, 30, 1],
        "Quality or sampling",
    )
    for name in PAIRS.values():
        loads = read(Path("runs") / name / "raw-validation/start.json")["loads"]
        check(
            all(
                loads[k]["strict"] and loads[k]["sha256"] == index["weights"][k]["sha256"]
                for k in ("detector", "pose", "stgcn")
            ),
            "Pretrained provenance",
        )
    return index, items


def permit(items, sid):
    check(
        sid in items
        and (
            items[sid]["split"] == "validation"
            or (items[sid]["split"] == "train" and items[sid]["label"] == 0)
        ),
        "Outside Train ADL / Validation",
    )


def image_files(index, items):
    files = {}
    for sid, nums in FRAMES.items():
        permit(items, sid)
        p = Path(index["sequences"][sid]["pose_path"])
        m = read(p.with_suffix(".json"))
        refs = {Path(a["path"]).name: a["sha256"] for a in m["source_identity"]["files"]}
        for n in nums:
            name = f"{sid}-cam0-rgb-{n:03d}.png"
            path = Path("data/raw/urfall") / sid / f"{sid}-cam0-rgb" / name
            files[path.as_posix()] = refs[name]
    verify_files(files)
    return files


def pair(index, items, sid):
    permit(items, sid)
    arrays = {}
    keys = None
    for kind, tag in PAIRS.items():
        p = Path("data/cache") / tag / (sid + ".npz")
        h = read(p.with_suffix(".json"))
        check(
            h["sequence_id"] == sid
            and h["split"] == items[sid]["split"]
            and h["split_hash"] == index["split_manifest"]["split_hash"]
            and h["pose_sha"] == sha256(Path(index["sequences"][sid]["pose_path"]))
            and h["recipe"] == read(Path("runs") / tag / "lock.json")["recipe"]
            and h["sha256"] == sha256(p),
            "Cache binding",
        )
        if keys is None:
            keys = h["records"]
        check(h["records"] == keys, "Timeline mismatch")
        with np.load(p, allow_pickle=False) as f:
            x = f["observations"]
            check(
                x.shape == (len(keys), 708)
                and not np.isinf(x).any()
                and np.isfinite(x[:, :612]).all()
                and np.array_equal(np.isfinite(x), f["observed"]),
                "Nonfinite or mask drift",
            )
            arrays[kind] = x
    expected = arrays["signed"].copy()
    for j in (612, 613, 614):
        col = expected[:, j::4]
        col[col < 0] = 0
    check(np.array_equal(expected, arrays["directional"], equal_nan=True), "Unpaired features")
    return keys, arrays


class Frozen:
    def __init__(self, kind, device):
        tag = PAIRS[kind]
        root = Path("runs") / tag
        lock = read(root / "lock.json")
        fit = root / "fit"
        with np.load(fit / "scaler.npz", allow_pickle=False) as scale:
            self.mean, self.sd = scale["mean"], scale["scale"]
        check(self.sd.shape == self.mean.shape == (708,) and np.all(self.sd > 0), "Scaler")
        model = torch.load(fit / "model.pt", map_location=device, weights_only=True)
        check(
            model["shape"] == [708, 256, 64, 256, 708]
            and model["recipe"] == lock["recipe"]
            and model["method"] == lock["method"],
            "Wrong checkpoint",
        )
        self.net = Autoencoder(708, 256, 64).to(device)
        self.net.load_state_dict(model["state_dict"], strict=True)
        self.net.eval().requires_grad_(False)
        self.device = device
        self.tau = read(Path("outputs") / tag / "summary.json")["new"]["threshold"]

    @torch.inference_mode()
    def decompose(self, raw):
        mask = np.isfinite(raw)
        observed = mask.sum(1)
        check((observed >= 612).all(), "Missing prefix")
        z = np.nan_to_num((raw - self.mean) / self.sd).astype(np.float32)
        v = torch.as_tensor(z, device=self.device)
        prediction = torch.cat([self.net(a) for a in v.split(1)])
        sq = (prediction - v).square().masked_fill(~torch.as_tensor(mask, device=self.device), 0)
        score = (
            (sq.sum(1) / torch.as_tensor(observed, device=self.device)).cpu().numpy().astype(float)
        )
        sq = sq.cpu().numpy().astype(float)
        check(np.isfinite(score).all(), "Bad inference")
        values = {k: sq[:, g].sum(1) / observed for k, g in GROUPS.items()}
        eps = np.max(np.abs(sum(values.values()) - score))
        check(np.allclose(sum(values.values()), score, rtol=1e-6, atol=1e-7), "Group mismatch")
        return z, score, values, float(eps)


def rows_by_id(tag, kind):
    rows = {}
    for v in table(Path("outputs") / tag / (kind + ".csv")):
        rows.setdefault(v["sequence_id"], []).append(v)
    return rows

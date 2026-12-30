"""Original legal 30-frame observations to one motion-augmented vector per endpoint."""

from pathlib import Path

import numpy as np

from fall_detect.config import project_path
from fall_detect.data.cache import load_pose_cache
from fall_detect.io_utils import sha256
from fall_detect.skeleton.windows import CausalResampler, WindowBuilder
from fall_detect.training.experiment import cache_for
from scripts.predictive_ae.protocol import RECIPE, SPLIT, check, gate, read, save

CHANNELS = (
    "vertical_displacement",
    "signed_vertical_speed",
    "spread_x_change",
    "spread_y_change",
    "relative_joint_speed",
)
DIM = 512 + 25 * len(CHANNELS)


def kinematics(windows, height):
    """Shape [n,30,13,3] with screen y increasing downwards, one image height per row."""
    pts = np.asarray(windows, dtype=np.float64)
    h = np.asarray(height, dtype=np.float64).reshape(-1, 1)
    check(
        pts.ndim == 4
        and pts.shape[1:] == (30, 13, 3)
        and len(h) == len(pts)
        and np.isfinite(pts).all()
        and np.isfinite(h).all()
        and (h > 0).all(),
        "Invalid source windows",
    )
    xy = pts[..., :2]
    conf = np.clip(pts[..., 2], 0, 1)

    def pairs(first):
        weights = conf[:, first] * conf[:, 5:]
        total = weights.sum(-1, keepdims=True)
        check((total > 0).all(), "No mutually observed joints in legal pair")
        w = (weights / total)[..., None]
        a, b = xy[:, first], xy[:, 5:]
        ma = (w * a).sum(2, keepdims=True)
        mb = (w * b).sum(2, keepdims=True)
        return w, a - ma, b - mb, (mb - ma)[:, :, 0, 1]

    w, u, v, dy = pairs(slice(0, 1))
    change = np.sqrt((w * v**2).sum(2)) - np.sqrt((w * u**2).sum(2))
    w, u, v, d5 = pairs(slice(0, 25))
    relative = np.sqrt((w * (v - u) ** 2).sum((2, 3)))
    channels = np.stack(
        (dy / h, d5 * 6 / h, change[..., 0] / h, change[..., 1] / h, relative * 6 / h), axis=-1
    )
    check(np.isfinite(channels).all(), "Nonfinite motion")
    return channels.astype(np.float32)


def allowed(index, sid):
    gate(index)
    s = next((s for s in index["split_manifest"]["sequences"] if s["sequence_id"] == sid), None)
    check(s is not None and s["split"] in ("train", "validation"), "No Test source")
    return s["split"]


def original(index, sid):
    split = allowed(index, sid)
    base = cache_for(index, sid)
    source = index["sequences"][sid]
    obs, meta = load_pose_cache(
        project_path(source["pose_path"]),
        {
            "sequence_id": sid,
            "source_hash": source["source_hash"],
            "split_hash": SPLIT,
            "recipe_hash": RECIPE,
            "source_kind": "real",
            "split": split,
        },
    )
    cfg = index["preparation_config"]
    sk = cfg["skeleton"]
    rs = CausalResampler(30, sk["resampling_hold_policy"], sk["timestamp_tolerance_ms"])
    wb = WindowBuilder(cfg)
    pending = {(r.sample_index, r.track_id): r for r in base.records}
    check(len(pending) == len(base.records) and base.features.shape[1] == 512, "Invalid wide rows")
    raw = np.empty((len(base.features), 30, 13, 3), np.float32)
    aligned = [None] * len(raw)
    for frame, poses in obs:
        for sample in rs.push(frame, poses):
            for win in wb.push(sample):
                r = pending.pop((win.sample_index, win.track_id), None)
                check(
                    r is not None
                    and (r.sequence_id, r.split, r.quality, r.start_ms, r.end_ms, r.available_at_ms)
                    == (sid, split, win.quality, win.start_ms, win.end_ms, sample.timestamp_ms),
                    "Window/quality drift",
                )
                check((win.quality == "valid") == (r.row_index is not None), "Quality drift")
                i = r.row_index
                if i is None:
                    continue
                check(
                    win.keypoints is not None and r.track_id is not None and aligned[i] is None,
                    "Invalid track or duplicate",
                )
                raw[i] = win.keypoints
                aligned[i] = {
                    "row": i,
                    "sample_index": r.sample_index,
                    "track_id": r.track_id,
                    "window_id": r.window_id,
                    "start_ms": r.start_ms,
                    "available_at_ms": r.available_at_ms,
                    "size": list(win.frame_size_wh),
                }
    check(not pending and all(aligned), "Missing original windows")
    return base, raw, aligned, meta["array_sha256"]


def derive(index, sid, folder, recipe, extractor=None):
    base, raw, keys, pose_hash = original(index, sid)
    if extractor is not None:
        diff = []
        for i in range(3):
            actual = extractor.extract_features(raw[i], keys[i]["size"])[0]
            np.testing.assert_allclose(actual, base.features[i], rtol=1e-5, atol=1e-5)
            diff.append(float(np.max(np.abs(actual - base.features[i]))))
        extra = kinematics(raw[:3], [e["size"][1] for e in keys[:3]])
        check(extra.shape == (3, 25, 5) and np.isfinite(extra).all(), "Bad motion pilot")
        return {
            "sequence_id": sid,
            "original_legal": len(keys),
            "endpoints": keys[:3],
            "stgcn_max_abs": max(diff),
            "motion_shape": list(extra.shape),
            "finite": True,
            "dim": DIM,
        }
    motion = kinematics(raw, [e["size"][1] for e in keys])
    path = folder / (sid + ".npz")
    with path.open("xb") as f:
        np.savez(f, motion=motion)
    meta = {
        "recipe": recipe,
        "original_recipe": RECIPE,
        "sequence_id": sid,
        "split": base.metadata["split"],
        "split_hash": SPLIT,
        "kind": "motion_25x5",
        "pose_sha": pose_hash,
        "base_sha": base.metadata["array_sha256"],
        "sha256": sha256(path),
        "records": keys,
    }
    save(path.with_suffix(".json"), meta)
    return {k: v for k, v in meta.items() if k != "records"} | {
        "path": path.as_posix(),
        "n": len(keys),
    }


def combined(index, sid, folder, recipe):
    split = allowed(index, sid)
    base = cache_for(index, sid)
    p = folder / (sid + ".npz")
    meta = read(p.with_suffix(".json"))
    check(
        (
            meta["recipe"],
            meta["original_recipe"],
            meta["sequence_id"],
            meta["split"],
            meta["split_hash"],
            meta["kind"],
            meta["base_sha"],
            meta["sha256"],
        )
        == (
            recipe,
            RECIPE,
            sid,
            split,
            SPLIT,
            "motion_25x5",
            base.metadata["array_sha256"],
            sha256(p),
        ),
        "Stale or aliased cache",
    )
    check(meta["pose_sha"] == sha256(Path(index["sequences"][sid]["pose_path"])), "Pose mismatch")
    valid = sorted((r for r in base.records if r.row_index is not None), key=lambda r: r.row_index)
    for a, b in zip(valid, meta["records"], strict=True):
        check(
            (a.row_index, a.sample_index, a.track_id, a.window_id, a.start_ms, a.available_at_ms)
            == tuple(
                b[k]
                for k in (
                    "row",
                    "sample_index",
                    "track_id",
                    "window_id",
                    "start_ms",
                    "available_at_ms",
                )
            ),
            "Time mismatch",
        )
    with np.load(p, allow_pickle=False) as f:
        motion = f["motion"]
    check(
        motion.shape == (len(valid), 25, 5)
        and motion.dtype == np.float32
        and np.isfinite(motion).all(),
        "Motion cache shape",
    )
    x = np.concatenate([base.features, motion.reshape(len(valid), 125)], axis=1)
    return base, x

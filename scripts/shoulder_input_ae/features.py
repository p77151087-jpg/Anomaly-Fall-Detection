"""Causal, continuous, per-track measurements. Never classify falls here."""

from pathlib import Path

import numpy as np
import torch

from fall_detect.data.cache import load_pose_cache
from fall_detect.skeleton.windows import CausalResampler
from fall_detect.training.scaler import FeatureScaler
from scripts.kinematic_ablation import experiment as parent
from scripts.kinematic_ae.features import allowed, original
from scripts.predictive_ae.protocol import RECIPE as ORIGIN
from scripts.predictive_ae.protocol import SPLIT, check, read

EXTRA = ("left_dy6", "right_dy6", "midpoint_v3", "common_down6")
WIDTH = 612 + 24 * len(EXTRA)


def shoulder_features(windows, heights, frames):
    """Shape [n,24,4]. Missing values are NaN until normalized, never learned targets."""
    x = np.asarray(windows, dtype=np.float64)
    h = np.asarray(heights, dtype=np.float64)
    f = np.asarray(frames)
    check(
        x.ndim == 4
        and x.shape[1:] == (30, 13, 3)
        and h.shape == f.shape == x.shape[:2]
        and np.isfinite(x).all()
        and np.isfinite(f).all()
        and (np.diff(f, axis=1) >= 0).all(),
        "Invalid track window",
    )
    good = (x[..., 2] >= 0.2).sum(-1) >= 9
    check((good.sum(1) >= 24).all(), "Low quality window")
    shoulders = x[:, :, 1:3]
    ok = good & (shoulders[..., 2] >= 0.2).all(-1)

    def displacement(lag):
        earlier = slice(6 - lag, 30 - lag)
        a = h[:, earlier]
        use = ok[:, earlier] & ok[:, 6:] & (f[:, earlier] < f[:, 6:]) & np.isfinite(a) & (a > 0)
        dy = shoulders[:, 6:, :, 1] - shoulders[:, earlier, :, 1]
        return np.divide(dy, a[..., None], where=use[..., None], out=np.full_like(dy, np.nan))

    long = displacement(6)
    short = displacement(3)
    return np.stack(
        (long[..., 0], long[..., 1], short.mean(-1) * 10, np.maximum(0.0, long.min(-1))), axis=-1
    ).astype(np.float32)


def context(index, sid, keys):
    split = allowed(index, sid)
    item = index["sequences"][sid]
    obs, _ = load_pose_cache(
        Path(item["pose_path"]),
        {
            "sequence_id": sid,
            "source_hash": item["source_hash"],
            "split_hash": SPLIT,
            "recipe_hash": ORIGIN,
            "source_kind": "real",
            "split": split,
        },
    )
    rs = CausalResampler(30, "bounded_jitter", 0.0)
    mapping = {}
    for frame, poses in obs:
        for tick in rs.push(frame, poses):
            for p in tick.poses:
                t = p.track_id, tick.sample_index
                check(
                    t not in mapping and p.sequence_id == sid and tick.source_frame_id is not None,
                    "Track identity",
                )
                mapping[t] = (tick.source_frame_id, float(p.bbox_xyxy[3]) - float(p.bbox_xyxy[1]))
    f, h = [], []
    for row in keys:
        j = row["sample_index"]
        seq = [mapping[row["track_id"], i] for i in range(j - 29, j + 1)]
        f.append([a[0] for a in seq])
        h.append([a[1] for a in seq])
    return np.array(h), np.array(f)


def derive(index, sid, limit=None):
    base, raw, keys, pose_hash = original(index, sid)
    _, prefix = parent.load(index, sid)
    check(
        read(parent.CACHE / f"{sid}.json")["records"] == keys
        and np.array_equal(prefix[:, :512], base.features),
        "612 alignment",
    )
    raw = raw[:limit]
    keys = keys[:limit]
    heights, frames = context(index, sid, keys)
    return (
        np.column_stack(
            (prefix[: len(keys)], shoulder_features(raw, heights, frames).reshape(len(keys), 96))
        ),
        keys,
        pose_hash,
    )


def validate_array(x):
    check(
        x.ndim == 2
        and x.shape[1] == WIDTH
        and x.dtype == np.float32
        and np.isfinite(x[:, :612]).all()
        and not np.isinf(x).any(),
        "Bad features",
    )
    extra = x[:, 612:].reshape(-1, 24, 4)
    check(
        np.array_equal(np.isnan(extra[:, :, 0]), np.isnan(extra[:, :, 1]))
        and np.array_equal(np.isnan(extra[:, :, 0]), np.isnan(extra[:, :, 3])),
        "Incomplete pair",
    )


def scaler_for_train(x):
    validate_array(x)
    prefix = FeatureScaler.fit(x[:, :612])
    y = x[:, 612:].astype(np.float64)
    check(np.isfinite(y).any(0).all(), "Empty train channel")
    scale = np.nanstd(y, axis=0)
    scale[scale == 0] = 1.0
    return FeatureScaler(np.r_[prefix.mean, np.nanmean(y, axis=0)], np.r_[prefix.scale, scale])


def normalize(x, scaler):
    validate_array(x)
    mask = np.isfinite(x)
    z = scaler.transform(np.where(mask, x, scaler.mean))
    check((z[~mask] == 0).all(), "Invalid placeholder")
    return z, mask


def errors(values, reconstructed, mask):
    check(
        values.shape == reconstructed.shape == mask.shape and mask.dtype == torch.bool,
        "Shape mismatch",
    )
    return (values - reconstructed).square().masked_fill(~mask, 0.0)


def mse(values, reconstructed, mask):
    return errors(values, reconstructed, mask).sum(1) / mask.sum(1)

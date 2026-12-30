"""Rebuild same-track samples and directly measure normalized skeleton differences."""

from pathlib import Path

import numpy as np

from fall_detect.skeleton.preprocessing import human_preprocess
from scripts.predictive_ae.audit import good_tracks
from scripts.predictive_ae.protocol import check, read

from .sources import permit


def timeline(index, items, sid):
    permit(items, sid)
    spec = index["sequences"][sid]
    p = Path(spec["pose_path"])
    meta = read(p.with_suffix(".json"))
    check(
        meta["sequence_id"] == sid
        and meta["split"] == items[sid]["split"]
        and meta["source_hash"] == spec["source_hash"],
        "Pose identity",
    )
    with np.load(p, allow_pickle=False) as f:
        pts, boxes = f["keypoints"], f["boxes"]
    lookup = {(a["source_frame_id"], a["track_id"]): i for i, a in enumerate(meta["poses"])}
    ticks = good_tracks(spec)
    tracks = {}
    for j, (ms, fid, counts) in ticks.items():
        for tid, n in counts.items():
            i = lookup[fid, tid]
            q = pts[i]
            check((q[:, 2] >= 0.2).sum() == n, "Quality count")
            tracks[tid, j] = {"ms": ms, "source": fid, "n": n, "p": q, "bbox": boxes[i]}
    return ticks, tracks


def window(tracks, track, j):
    return [tracks[track, i] for i in range(j - 29, j + 1)]


def raw_pose(seq):
    return np.stack([q["p"] for q in seq])


def velocity(a, b, lag):
    if a is None or b is None or a["source"] >= b["source"]:
        return None
    if min(a["n"], b["n"]) < 9 or any((q["p"][1:3, 2] < 0.2).any() for q in (a, b)):
        return None
    height = float(a["bbox"][3]) - float(a["bbox"][1])
    if height <= 0:
        return None
    delta = b["p"][1:3, 1].astype(float) - a["p"][1:3, 1].astype(float)
    return (
        delta.mean() * 30 / lag / height,
        max(0.0, float(delta.min())) / height,
        delta.mean() * 30 / lag,
    )


def reversals(seq):
    # A reversal reflects the estimated image order, not a verified anatomical swap.
    x = raw_pose(seq)
    offset = x[:, 1, 0] - x[:, 2, 0]
    seq_ok = np.array([a["n"] >= 9 for a in seq]) & (x[:, 1:3, 2] >= 0.2).all(1)
    change = offset[1:] * offset[:-1] < 0
    return int(change.sum()), int((change & seq_ok[1:] & seq_ok[:-1]).sum())


def summary(seq, wh, signed):
    pose = raw_pose(seq)
    count = np.array([q["n"] for q in seq])
    _, m = human_preprocess(pose, wh, normalization="per_frame_isotropic")
    delta = m[0].astype(float)
    valid = pose[:, :, 2] >= 0.2
    pairs = valid[1:] & valid[:-1]
    energy = (delta[:, :, :13] ** 2).sum(0)
    shoulder = signed[612:].reshape(24, 4)
    speeds = [velocity(seq[j - 3], seq[j], 3) for j in range(6, 30)]
    desc = [velocity(seq[j - 6], seq[j], 6) for j in range(6, 30)]

    def part(p, k):
        return np.asarray([a[k] if a is not None else np.nan for a in p])

    np.testing.assert_allclose(
        shoulder[:, 2], part(speeds, 0), atol=1e-6, rtol=1e-6, equal_nan=True
    )
    np.testing.assert_allclose(shoulder[:, 3], part(desc, 1), atol=1e-6, rtol=1e-6, equal_nan=True)

    def maximum(a):
        return float(np.nanmax(a)) if np.isfinite(a).any() else None

    nflip, nreliable = reversals(seq)
    beyond = (
        (pose[:, :, 1] >= wh[1])
        | (pose[:, :, 1] < 0)
        | (pose[:, :, 0] < 0)
        | (pose[:, :, 0] >= wh[0])
    )
    return {
        "joints_now": int(count[-1]),
        "good30": int((count >= 9).sum()),
        "joints_mean": float(count.mean()),
        "weak_joints": int((~valid).sum()),
        "off_image_joints": int(beyond.sum()),
        "box_past_bottom": sum(int(q["bbox"][3] >= wh[1]) for q in seq),
        "shoulder_pairs_v3": int(np.isfinite(shoulder[:, 2]).sum()),
        "shoulder_pairs_d6": int(np.isfinite(shoulder[:, 3]).sum()),
        "shoulder_v3_max": maximum(shoulder[:, 2]),
        "shoulder_px_s_max": maximum(part(speeds, 2)),
        "common_d6_max": maximum(shoulder[:, 3]),
        "body_v5_max": float(signed[513:612:4].max()),
        "body_v5_last": float(signed[609]),
        "body_dy_max": float(signed[512:612:4].max()),
        "order_changes": nflip,
        "reliable_changes": nreliable,
        "motion_rms_xy": float(np.sqrt(np.square(delta).mean())),
        "weak_energy_fraction": float(energy[~pairs].sum() / energy.sum())
        if energy.sum()
        else None,
        "legs_energy_fraction": float(energy[:, 9:13].sum() / energy.sum())
        if energy.sum()
        else None,
    }


def frame_rows(sid, grid, tracks):
    rows = []
    for j, (ms, fid, ns) in grid.items():
        check(set(ns) <= {1}, "New track in focus")
        z = tracks.get((1, j))
        p = z["p"] if z is not None else None
        v = velocity(tracks.get((1, j - 3)), z, 3)
        h = velocity(tracks.get((1, j - 6)), z, 6)
        prev = tracks.get((1, j - 1))
        reverse = None
        if prev is not None and p is not None:
            reverse = int((prev["p"][1, 0] - prev["p"][2, 0]) * (p[1, 0] - p[2, 0]) < 0)
        rows.append(
            {
                "sequence_id": sid,
                "tick": j,
                "ms": ms,
                "source": fid,
                "track": 1 if z else None,
                "joints": ns.get(1),
                "good": int(ns.get(1, 0) >= 9) if z else None,
                "shoulder_min_conf": float(p[1:3, 2].min()) if z else None,
                "left_shoulder_x": float(p[1, 0]) if z else None,
                "right_shoulder_x": float(p[2, 0]) if z else None,
                "midpoint_y": float(p[1:3, 1].astype(float).mean()) if z else None,
                "shoulder_order_reversal": reverse,
                "shoulder_v3": v[0] if v else None,
                "midpoint_px_s": v[2] if v else None,
                "common_d6": h[1] if h else None,
                "box_height": float(z["bbox"][3] - z["bbox"][1]) if z else None,
                "box_bottom": float(z["bbox"][3]) if z else None,
            }
        )
    return rows

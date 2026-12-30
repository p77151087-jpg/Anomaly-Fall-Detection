"""Isolate the reference center used for differencing. No threshold or event replay."""

import sys
from pathlib import Path

import numpy as np
import torch

from fall_detect.models.stgcn import HumanFeatureExtractor
from fall_detect.skeleton.preprocessing import human_preprocess
from scripts.predictive_ae.fit import setup
from scripts.predictive_ae.protocol import check, csv_new, read, save, sha256, table

from .analyze import readiness
from .influence import SUPPORT
from .observations import raw_pose, timeline, window
from .sources import CASES, OUT, PAIRS, QA, Frozen, pair


def centers(pts):
    xy = pts[:, :, :2]
    lo, hi = xy.min(1), xy.max(1)
    origin = (lo + hi) / 2
    span = (hi - lo).max(1)
    marked = pts[:, :, 2] >= 0.2
    alternative = origin.copy()
    for j, mask in enumerate(marked):
        if mask.sum() >= 9:
            p = xy[j, mask]
            alternative[j] = (p.min(0) + p.max(0)) / 2
    check((span > 0).all(), "Invalid span")
    return origin, alternative, span


def motion_only(pts):
    origin, alternative, span = centers(pts)

    # Frame quality, coordinates, confidence and scale remain unchanged.
    def moves(center):
        xy = (pts[:, :, :2] - center[:, None, :]) * (2 / span[:, None, None])
        xy = np.concatenate([xy, ((xy[:, 1] + xy[:, 2]) / 2)[:, None, :]], 1)
        return np.diff(xy, axis=0).transpose(2, 0, 1)[None].copy()

    return moves(origin), moves(alternative)


def geometry(sid, grid, tracks):
    rows = []
    for j in grid:
        if (1, j) not in tracks:
            continue
        q = tracks[1, j]
        x = q["p"]
        base, alt, span = centers(x[None])
        sh = float(x[1:3, 1].astype(float).mean())
        row = {
            "sequence_id": sid,
            "tick": j,
            "source": q["source"],
            "n": q["n"],
            "span": float(span[0]),
            "center_x": float(base[0, 0]),
            "center_y": float(base[0, 1]),
            "reference_x": float(alt[0, 0]),
            "reference_y": float(alt[0, 1]),
            "shift_norm": float(np.linalg.norm(alt - base)),
            "top_joint": int(x[:, 1].argmin()),
            "bottom_joint": int(x[:, 1].argmax()),
            "top_confidence": float(x[x[:, 1].argmin(), 2]),
            "bottom_confidence": float(x[x[:, 1].argmax(), 2]),
            "mid_y": sh,
            "mid_y_norm": 2 * (sh - float(base[0, 1])) / float(span[0]),
            "mid_y_reference": 2 * (sh - float(alt[0, 1])) / float(span[0]),
        }
        for i, n in [(9, "left_knee"), (10, "right_knee"), (11, "left_ankle"), (12, "right_ankle")]:
            row[n + "_y"] = float(x[i, 1])
            row[n + "_confidence"] = float(x[i, 2])
        rows.append(row)
    return rows


@torch.inference_mode()
def analyze():
    idx, items, _, _ = readiness()
    device = setup()
    ae = {k: Frozen(k, device) for k in PAIRS}
    ext = HumanFeatureExtractor(idx["preparation_config"], idx["weights"], device)
    check(ext.load_report["strict"], "Pretrained")
    changed, frames, images = [], [], {}
    max_err = 0.0
    # Include the same nine windows, the original and directional peaks of adl-16,
    # and three fixed windows each from the two existing feature-smoke controls.
    for sid, ends in {
        **SUPPORT,
        "adl-16": (218, 219, 220, 225, 226, 227),
        "adl-05": (),
        "adl-04": (),
    }.items():
        keys, obs = pair(idx, items, sid)
        grid, tracks = timeline(idx, items, sid)
        if sid in CASES:
            frames.extend(geometry(sid, grid, tracks))
        if sid == "adl-35":
            entry = idx["sequences"][sid]
            ident = read(Path(entry["pose_path"]).with_suffix(".json"))["source_identity"]
            pins = {Path(x["path"]).name: x["sha256"] for x in ident["files"]}
            for fid in (81, 82, 83, 84, 85, 86, 87, 88):
                p = (
                    Path("data/raw/urfall/adl-35/adl-35-cam0-rgb")
                    / f"adl-35-cam0-rgb-{fid:03d}.png"
                )
                check(sha256(p) == pins[p.name], "Wrong RGB source")
                images[p.as_posix()] = pins[p.name]
        selected = (
            [k for k in keys if k["track_id"] == 1 and k["sample_index"] in ends]
            if ends
            else keys[:3]
        )
        check(len(selected) == (len(ends) or 3), "Incomplete control")
        changes = {}
        for k in selected:
            i = k["row"]
            pts = raw_pose(window(tracks, k["track_id"], k["sample_index"]))
            orig = ext.extract_features(pts, k["size"])[0]
            check(np.array_equal(orig, obs["signed"][i, :512]), "ST-GCN parity")
            old, new = motion_only(pts)
            _, motion = human_preprocess(pts, k["size"], normalization="per_frame_isotropic")
            check(np.array_equal(old, motion), "Geometry parity")
            shifted = ext.model.mot_stream(torch.as_tensor(new, device=device)).cpu().numpy()[0]
            changes[i] = (shifted, int(np.any(centers(pts)[0] != centers(pts)[1], axis=1).sum()))
        for name, frozen in ae.items():
            x = obs[name]
            alt = x.copy()
            for i, (z, _) in changes.items():
                alt[i, 256:512] = z
            original, scores, parts, _ = frozen.decompose(x)
            mod, probe, blocks, _ = frozen.decompose(alt)
            check(
                np.array_equal(original[:, :256], mod[:, :256])
                and np.array_equal(original[:, 512:], mod[:, 512:]),
                "Non-motion drift",
            )
            anchors = {k["row"] for k in selected}
            controls = sorted(set(range(len(x))) - anchors)
            max_err = max(max_err, float(np.max(abs(probe[controls] - scores[controls]))))
            for k in selected:
                i = k["row"]
                changed.append(
                    {
                        "sequence_id": sid,
                        "split": items[sid]["split"],
                        "model": name,
                        "tick": k["sample_index"],
                        "track": k["track_id"],
                        "changed_centers": changes[i][1],
                        "original_score": float(scores[i]),
                        "probe_score": float(probe[i]),
                        "change": float(probe[i] - scores[i]),
                        "motion_before": float(parts["motion"][i]),
                        "motion_after": float(blocks["motion"][i]),
                        "motion_rms_before": float(
                            np.sqrt(np.mean(original[i, 256:512].astype(float) ** 2))
                        ),
                        "motion_rms_after": float(
                            np.sqrt(np.mean(mod[i, 256:512].astype(float) ** 2))
                        ),
                    }
                )
    check(len(changed) == 42 and max_err == 0, "Controls")
    return (
        changed,
        frames,
        {
            "original_rows": 21,
            "models": 2,
            "max_untouched_diff": max_err,
            "strict": ext.load_report,
            "extra_images": images,
            "probe_only": True,
            "run_events": False,
            "threshold_selected": False,
        },
    )


def main():
    check(sys.argv[1:] in ([], ["export"]), "Mode")
    targets = [OUT / "centering.csv", OUT / "geometry.csv", QA / "centering.json"]
    create = len(sys.argv) > 1
    if create:
        check(not any(x.exists() for x in targets), "Existing probe")
    changed, frames, meta = analyze()
    for path, rows in zip(targets[:2], [changed, frames], strict=True):
        if create:
            csv_new(path, rows)
        else:
            check(table(path) == [{k: str(v) for k, v in r.items()} for r in rows], "Control drift")
    if create:
        save(targets[2], meta)
    else:
        check(meta == read(targets[2]), "Meta drift")
    print(
        "21 frozen-input checks. Unchanged rows max absolute difference", meta["max_untouched_diff"]
    )


if __name__ == "__main__":
    main()

"""Reproduce frozen Validation outputs from original RGB. No cache lookup for scoring."""

from collections import deque
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from fall_detect.detection.events import EventState
from fall_detect.models.stgcn import HumanFeatureExtractor
from fall_detect.skeleton.preprocessing import good_frame
from scripts.kinematic_ae.features import kinematics
from scripts.predictive_ae.protocol import (
    check,
    csv_new,
    hashes,
    read,
    save,
    sources,
    verify_files,
)

from . import experiment as exp
from .features import WIDTH, mse, normalize, shoulder_features

DEST = exp.RUN / "raw-validation"


def vector(w, history, extractor):
    check(
        len(history) == 30
        and history[-1].sample_index == w.sample_index
        and all(
            t.sequence_id == w.sequence_id and t.sample_index == w.sample_index - 29 + i
            for i, t in enumerate(history)
        ),
        "Grid",
    )
    poses = [next(p for p in t.poses if p.track_id == w.track_id) for t in history]
    boxes = np.asarray([p.bbox_xyxy for p in poses], np.float32).astype(np.float64)
    h = boxes[:, 3] - boxes[:, 1]
    f = np.asarray([t.source_frame_id for t in history])
    x = w.keypoints[None, ...]
    st = extractor.extract_features(w.keypoints, w.frame_size_wh)
    body = kinematics(x, [w.frame_size_wh[1]])[:, :, :4].reshape(1, 100)
    shoulders = shoulder_features(x, h[None, :], f[None, :]).reshape(1, 96)
    return np.column_stack((st, body, shoulders))


@torch.inference_mode()
def replay(index, sid, pose, extractor, device, scaler, net, tau):
    ids = {s["sequence_id"] for s in sources(index, "validation", False)}
    check(sid in ids, "Validation only")
    cfg = index["preparation_config"]
    src = Path("data/raw/urfall") / sid
    sync = src / (sid + "-data.csv")
    identity = exp.source_identity(src, sync)
    check(
        identity["source_hash"] == index["sequences"][sid]["source_hash"], "Original RGB mismatch"
    )
    pose.reset()
    extractor.forward_verified = False
    grid = exp.CausalResampler(30, "bounded_jitter", 0.0)
    builder = exp.WindowBuilder(cfg)
    alarm = EventState(tau, 3, 1)
    history = deque(maxlen=30)
    windows, features, display = [], [], []
    decoded = 0
    start = perf_counter()
    for frame in exp.read_source(
        src,
        sync_path=sync,
        sequence_id=sid,
        fallback_fps=cfg["data"]["fallback_fps"],
        allow_missing_timestamp_tail=cfg["data"]["allow_missing_timestamp_tail"],
    ):
        check(frame.image_bgr is not None, "RGB")
        decoded += 1
        for t in grid.push(frame, pose.predict(frame)):
            history.append(t)
            good = {p.track_id for p in t.poses if good_frame(p.keypoints, cfg["quality"])}
            active = set()
            for w in builder.push(t):
                value = None
                if w.quality == "valid":
                    a = vector(w, history, extractor)
                    z, mask = [torch.as_tensor(b, device=device) for b in normalize(a, scaler)]
                    value = mse(z, net(z), mask).item()
                    features.append(a[0])
                status = alarm.update(
                    sid,
                    w.track_id,
                    t.sample_index,
                    t.timestamp_ms,
                    value,
                    w.quality if value is None else None,
                )
                if status["state"] == "suspected_fall":
                    active.add(w.track_id)
                windows.append(
                    dict(
                        sequence_id=sid,
                        track_id=w.track_id,
                        sample_index=t.sample_index,
                        available_at_ms=t.timestamp_ms,
                        quality=w.quality,
                        **status,
                    )
                )
            display.append(
                {
                    "sequence_id": sid,
                    "sample_index": t.sample_index,
                    "ms": t.timestamp_ms,
                    "source": t.source_frame_id,
                    "active_tracks": " ".join(map(str, sorted(active))),
                    "visible_tracks": " ".join(map(str, sorted(active & good))),
                    "joints": " ".join(
                        f"{p.track_id}={int((p.keypoints[:, 2] >= 0.2).sum())}" for p in t.poses
                    ),
                }
            )
    events = alarm.finish(frame.timestamp_ms)
    check(
        pose.forward_verified
        and extractor.forward_verified
        and len(display) == index["sequences"][sid]["n_samples"],
        "Incomplete replay",
    )
    return (
        {
            "sid": sid,
            "source_hash": identity["source_hash"],
            "rgb": decoded,
            "ticks": len(display),
            "windows": len(windows),
            "features": len(features),
            "events": len(events),
            "seconds": perf_counter() - start,
        },
        windows,
        events,
        display,
        np.asarray(features),
    )


def main():
    check(not DEST.exists(), "Existing replay")
    verify_files(read(exp.OUT / "result-hashes.json"))
    index = exp.check_cache()
    device = exp.setup()
    cfg = index["preparation_config"]
    pose = exp.HumanPoseBackend(cfg, index["weights"], device)
    extractor = HumanFeatureExtractor(cfg, index["weights"], device)
    loads = {**pose.load_reports, "stgcn": extractor.load_report}
    check(
        all(v["strict"] and index["weights"][k]["sha256"] == v["sha256"] for k, v in loads.items()),
        "Pretrained identity",
    )
    scaler = exp.FeatureScaler.load(exp.FIT / "scaler.npz")
    ck = torch.load(exp.FIT / "model.pt", map_location=device, weights_only=True)
    check(ck["method"] == exp.METHOD and ck["recipe"] == exp.RECIPE, "Candidate")
    net = exp.Autoencoder(WIDTH, 256, 64).to(device)
    net.load_state_dict(ck["state_dict"], strict=True)
    net.eval()
    tau = read(exp.OUT / "calibration.json")["chosen"]["threshold"]
    DEST.mkdir(exist_ok=False)
    save(
        DEST / "start.json",
        {
            "loads": loads,
            "tau": tau,
            "recipe": exp.RECIPE,
            "files": hashes(
                [
                    exp.FIT / "model.pt",
                    exp.FIT / "scaler.npz",
                    exp.OUT / "calibration.json",
                    exp.SRC / "replay.py",
                ]
            ),
        },
    )
    stats = []
    for s in sources(index, "validation", False):
        sid = s["sequence_id"]
        row, windows, events, display, features = replay(
            index, sid, pose, extractor, device, scaler, net, tau
        )
        clip = DEST / sid
        clip.mkdir()
        csv_new(clip / "windows.csv", windows)
        csv_new(clip / "display.csv", display)
        save(clip / "events.json", events)
        with (clip / "features.npy").open("xb") as f:
            np.save(f, features, allow_pickle=False)
        stats.append(row)
        print(sid, row["rgb"], row["features"], row["events"], flush=True)
    csv_new(DEST / "clips.csv", stats)
    save(DEST / "complete.json", hashes(p for p in DEST.rglob("*") if p.is_file()))


if __name__ == "__main__":
    main()

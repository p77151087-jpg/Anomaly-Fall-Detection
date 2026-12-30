"""Fresh causal inference for a Validation-only classroom session, no cached predictions."""

import base64
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from fall_detect.config import recipe_fingerprint
from fall_detect.data.readers import read_source, source_identity
from fall_detect.detection.events import EventState
from fall_detect.io_utils import sha256
from fall_detect.models.stgcn import HumanFeatureExtractor
from fall_detect.skeleton.preprocessing import good_frame
from fall_detect.skeleton.windows import CausalResampler, WindowBuilder
from fall_detect.visualization.video import EDGES
from scripts.classroom_live.engine import (
    FIELDS,
    check_source,
    load_resources,
    preset,
    thumbnail,
    validation_presets,
)
from scripts.predictive_ae.protocol import check, csv_new, read, save
from scripts.squared_descent_ae import experiment as exp
from scripts.squared_descent_ae.replay import directional, mse, normalize, signed_vector, squared

OUT = Path("outputs/classroom-ae708-live")
DELIVERY = exp.QA / "delivery.json"
PIN = "8ce66e24ce2da0972a52084951c8b0c295b3569b4e0c534a558704e383d04437"
TAU = 0.6417872905731201
MODEL = exp.FIT / "model.pt"
SCALER = exp.FIT / "scaler.npz"
CALIBRATION = exp.OUT / "calibration.json"
INDEX = exp.RUN / "dataset-index.json"
SPLIT = "0b9a0f0cf3609c478afcbbe028130c7d519e26b573135fbd739c074c68bc93c5"


def allocate(base):
    name = datetime.now(UTC).astimezone().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:10]
    path = base / name
    path.mkdir(parents=True, exist_ok=False)
    (path / "frames").mkdir()
    return path


def contract():
    check(sha256(DELIVERY) == PIN, "Changed 708-D manifest")
    files = read(DELIVERY)
    training = exp.FIT / "training.json"
    paths = [MODEL, SCALER, CALIBRATION, INDEX, training, exp.RUN / "lock.json"]
    pins = {p.as_posix(): sha256(p) for p in paths}
    check(all(files[k] == v for k, v in pins.items()), "Frozen inputs changed")
    index = read(INDEX)
    manifest = index["split_manifest"]
    locked = read(exp.RUN / "lock.json")
    fit = read(training)
    train = {
        s["sequence_id"] for s in manifest["sequences"] if s["split"] == "train" and s["label"] == 0
    }
    valid = {s["sequence_id"] for s in manifest["sequences"] if s["split"] == "validation"}
    check(
        index["source_kind"] == "real"
        and index["preparation_scope"] == ["train", "validation"]
        and manifest["split_hash"] == SPLIT == locked["split"]
        and valid == set(validation_presets())
        and len(train) == 24
        and train == set(fit["train"])
        and sum(fit["train"].values()) == 3638
        and fit["best_epoch"] == 31
        and locked["method"] == exp.METHOD
        and locked["recipe"] == exp.RECIPE
        and read(CALIBRATION)["chosen"]["threshold"] == TAU,
        "Frozen model or split drift",
    )
    cfg = index["preparation_config"]
    weights = load_resources(cfg)
    hashes = {k: v["sha256"] for k, v in weights.items()}
    check(
        hashes == {k: v["sha256"] for k, v in index["weights"].items()}
        and recipe_fingerprint(cfg, hashes) == index["recipe_hash"],
        "Pretrained weights",
    )
    sk = cfg["skeleton"]
    check(
        sk["coordinate_normalization"] == "per_frame_isotropic"
        and (sk["window_size"], sk["stride"], sk["target_fps"]) == (30, 1, 30)
        and cfg["quality"]
        == {"min_valid_joints": 9, "min_joint_confidence": 0.2, "min_good_frame_ratio": 0.8},
        "Window or quality drift",
    )
    return index, pins


def panel(sample, rows, quality):
    """Draw only the selected track's own scores. Keep rejected poses out of both overlays."""
    current = {r["track_id"]: r for r in rows}
    poses, counts, choices = [], [], []
    prio = {"suspected_fall": 3, "normal": 2, "warming_up": 1, "unknown": 0}
    w, h = sample.frame_size_wh
    for p in sample.poses:
        t = int(p.track_id)
        n = int(np.count_nonzero(p.keypoints[:, 2] >= quality["min_joint_confidence"]))
        counts.append({"id": t, "count": n})
        if not good_frame(p.keypoints, quality):
            continue
        points = [
            [round(float(x / w), 6), round(float(y / h), 6)]
            if 0 <= x < w and 0 <= y < h and conf >= quality["min_joint_confidence"]
            else None
            for x, y, conf in p.keypoints
        ]
        r = current.get(t, {})
        state = r.get("state", "warming_up")
        poses.append({"id": t, "points": points, "alert": state == "suspected_fall"})
        choices.append((prio[state], r.get("event_score") or 0, -t, t, n, state))
    if choices:
        _, _, _, track, count, state = max(choices)
        row = current.get(track, {})
        reason = row.get("reason")
    else:
        track, state, row = None, "unknown", {}
        count = max((p["count"] for p in counts), default=None)
        reason = "low_confidence" if counts else "no_person"
    return {
        "track": track,
        "joints": count,
        "counts": counts,
        "state": state,
        "reason": reason,
        "poses": poses,
        "visible": [p["id"] for p in poses if p["alert"]],
        "raw": row.get("raw_score"),
        "k3": row.get("event_score"),
    }


class Detector:
    def __init__(self, device="auto"):
        self.index, self.pins = contract()
        self.cfg = self.index["preparation_config"]
        default = exp.setup()
        self.device = default if device == "auto" else torch.device(device)
        self.pose = exp.HumanPoseBackend(self.cfg, self.index["weights"], self.device)
        self.extractor = HumanFeatureExtractor(self.cfg, self.index["weights"], self.device)
        self.loads = {**self.pose.load_reports, "stgcn": self.extractor.load_report}
        check(
            all(
                self.loads[k]["strict"]
                and self.loads[k]["sha256"] == self.index["weights"][k]["sha256"]
                for k in ("detector", "pose", "stgcn")
            ),
            "Invalid load",
        )
        self.scaler = exp.FeatureScaler.load(SCALER)
        ck = torch.load(MODEL, map_location=self.device, weights_only=True)
        check(
            ck["recipe"] == exp.RECIPE
            and ck["method"] == exp.METHOD
            and ck["best_epoch"] == 31
            and ck["shape"] == [708, 256, 64, 256, 708]
            and self.scaler.mean.shape == (708,),
            "Wrong AE",
        )
        self.net = exp.Autoencoder(708, 256, 64).to(self.device)
        self.net.load_state_dict(ck["state_dict"], strict=True)
        self.net.eval()

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def score(self, win, history):
        x = squared(directional(signed_vector(win, history, self.extractor)))
        z, mask = [torch.as_tensor(b, device=self.device) for b in normalize(x, self.scaler)]
        y = self.net(z)
        val = mse(z, y, mask).item()
        check(
            x.shape == (1, 708) and np.isfinite(val) and torch.isfinite(y).all(), "Invalid forward"
        )
        return val, x[0], y[0].cpu().numpy()

    def run(self, folder, sid, send):
        source, sync = preset(sid)
        identity = source_identity(source, sync)
        check_source(self.index, sid, identity)
        expected = self.index["sequences"][sid]["n_samples"]
        self.pose.reset()
        self.extractor.forward_verified = False
        sk = self.cfg["skeleton"]
        grid = CausalResampler(
            sk["target_fps"], sk["resampling_hold_policy"], sk["timestamp_tolerance_ms"]
        )
        builder = WindowBuilder(self.cfg)
        alarms = EventState(TAU, 3, 1)
        common = {
            "run": folder.name,
            "sid": sid,
            "expected": expected,
            "device": str(self.device),
            "threshold": TAU,
            "edges": EDGES,
            "source_hash": identity["source_hash"],
            "recipe": exp.RECIPE,
            "method": exp.METHOD,
            "output": folder.as_posix(),
        }
        send({"kind": "ready", **common})
        ticks, windows, inputs, recons, sources = [], [], [], [], []
        previous = None
        active = set()
        decoded = 0
        self.sync()
        start = time.perf_counter()
        for frame in read_source(
            source,
            sync_path=sync,
            sequence_id=sid,
            fallback_fps=self.cfg["data"]["fallback_fps"],
            allow_missing_timestamp_tail=self.cfg["data"]["allow_missing_timestamp_tail"],
        ):
            check(frame.image_bgr is not None, "RGB frame missing")
            decoded += 1
            poses = self.pose.predict(frame)
            sources.append(
                {
                    "source": frame.source_frame_id,
                    "ms": frame.timestamp_ms,
                    "poses": [{"id": int(p.track_id), "xyc": p.keypoints.tolist()} for p in poses],
                }
            )
            for t in grid.push(frame, poses):
                i = t.sample_index
                check(i == len(ticks), "Time grid discontinuity")
                rows = []
                for w in builder.push(t):
                    val = None
                    if w.quality == "valid":
                        val, x, y = self.score(w, builder.samples)
                        inputs.append(x)
                        recons.append(y)
                    status = alarms.update(
                        sid, w.track_id, i, t.timestamp_ms, val, w.quality if val is None else None
                    )
                    rows.append(
                        dict(
                            sequence_id=sid,
                            track_id=w.track_id,
                            sample_index=i,
                            available_at_ms=t.timestamp_ms,
                            quality=w.quality,
                            **status,
                        )
                    )
                windows.extend(rows)
                now = {r["track_id"] for r in rows if r["state"] == "suspected_fall"}
                starts = [{"i": i, "track": k} for k in sorted(now - active)]
                active = now
                origin = frame if frame.source_frame_id == t.source_frame_id else previous
                if t.missing:
                    image, source_time = np.zeros_like(frame.image_bgr), None
                else:
                    check(
                        origin is not None
                        and origin.source_frame_id == t.source_frame_id
                        and origin.timestamp_ms <= t.timestamp_ms + 1e-6,
                        "Causal frame mismatch",
                    )
                    image, source_time = origin.image_bgr, origin.timestamp_ms
                jpg = thumbnail(image)
                with (folder / "frames" / f"{i:05d}.jpg").open("xb") as f:
                    f.write(jpg)
                elapsed = time.perf_counter() - start
                tick = dict(
                    i=i,
                    ms=t.timestamp_ms,
                    source=t.source_frame_id,
                    source_ms=source_time,
                    decoded=decoded,
                    elapsed=elapsed,
                    fps=decoded / elapsed,
                    events=starts,
                    **panel(t, rows, self.cfg["quality"]),
                )
                ticks.append(tick)
                send({"kind": "frame", **tick, "jpg": base64.b64encode(jpg).decode("ascii")})
            previous = frame
        self.sync()
        seconds = time.perf_counter() - start
        check(
            previous is not None
            and len(ticks) == expected
            and self.pose.forward_verified
            and self.extractor.forward_verified
            and len(inputs) > 0,
            "Incomplete Validation forward",
        )
        final = alarms.finish(previous.timestamp_ms)
        check(
            sorted((e["track_id"], e["confirmed_start_ms"]) for e in final)
            == sorted((e["track"], t["ms"]) for t in ticks for e in t["events"]),
            "Event history mismatch",
        )
        csv_new(folder / "windows.csv", windows)
        csv_new(folder / "events.csv", final, FIELDS)
        save(folder / "poses.json", sources)
        save(folder / "timeline.json", ticks)
        with (folder / "vectors.npz").open("xb") as f:
            np.savez(f, x=np.asarray(inputs), reconstruction=np.asarray(recons))
        summary = dict(
            **common,
            decoded=decoded,
            samples=len(ticks),
            seconds=seconds,
            fps=decoded / seconds,
            grid_hz=sk["target_fps"],
            events=final,
            visible=[t["i"] for t in ticks if t["visible"]],
            features=len(inputs),
            windows=len(windows),
            loads=self.loads,
            pins=self.pins,
            forward={
                "pose": self.pose.forward_verified,
                "stgcn": self.extractor.forward_verified,
                "ae": len(inputs),
            },
            split=SPLIT,
            base_recipe=self.index["recipe_hash"],
            input_kind="raw_rgb_sequence",
            previous_features_used=False,
        )
        save(folder / "summary.json", summary)
        send(
            {
                "kind": "done",
                "events": len(final),
                **{
                    k: summary[k]
                    for k in ("run", "fps", "seconds", "decoded", "samples", "features")
                },
            }
        )

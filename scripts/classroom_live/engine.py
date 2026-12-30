"""Read RGB, evaluate the existing frozen components and publish synchronized display samples."""

import base64
import re
import time
import uuid
from datetime import UTC, datetime
from functools import cache

import cv2
import numpy as np

from fall_detect.config import ROOT, recipe_fingerprint
from fall_detect.data.readers import read_source, source_identity
from fall_detect.detection.events import EventState
from fall_detect.detection.shoulder_demo import ShoulderDemo
from fall_detect.io_utils import ContractError, read_json, sha256, write_csv, write_json
from fall_detect.skeleton.preprocessing import good_frame
from fall_detect.skeleton.windows import CausalResampler, WindowBuilder
from fall_detect.visualization.video import EDGES

RUN = ROOT / "runs/ur-isotropic-wide-20261012-001"
BRANCH = ROOT / "outputs/ur-fall19-shoulder-descent-20261107-001"
WEIGHTS = ROOT / "weights/sample-human-manifest.json"
OUT = ROOT / "outputs/classroom-live"
MANIFESTS = {
    RUN
    / "frozen-artifacts.json": "93d78a0a46aceca010fb61fa759471f0fd05ec085016f476eef1c65ef0dc4335",
    BRANCH
    / "artifact-manifest.json": "d7f5a663372207dcd9935e3d60e00c0fbc99dfd26f51f4c5342634c8d70c782c",
    WEIGHTS: "42ce98846dc8837f76ae70b6665de4271b44035790bd698bd492990b968aac87",
}
FIELDS = [
    "sequence_id",
    "track_id",
    "confirmed_start_ms",
    "last_active_ms",
    "end_ms",
    "peak_score",
    "end_reason",
]


def require(ok, message):
    if not ok:
        raise ContractError(message)


def validation_ids(rows):
    """Use split metadata only. Never discover classroom options by scanning raw folders."""
    ids = [row["sequence_id"] for row in rows]
    require(len(ids) == len(set(ids)), "Duplicate split entry")
    groups = {1: [], 0: []}
    for row in rows:
        if row["split"] != "validation":
            continue
        sid = row["sequence_id"]
        prefix = {1: "fall", 0: "adl"}.get(row["label"])
        require(
            prefix is not None
            and re.fullmatch(prefix + r"-[0-9]{2}", sid)
            and row["camera"] == 0
            and row["modality"] == "rgb",
            "Invalid Validation clip",
        )
        groups[row["label"]].append(sid)
    require(len(groups[1]) == 15 and len(groups[0]) == 8, "Incomplete Validation split")
    return tuple(sorted(groups[1]) + sorted(groups[0]))


@cache
def validation_presets():
    frozen = RUN / "frozen-artifacts.json"
    split = RUN / "split-manifest.json"
    require(sha256(frozen) == MANIFESTS[frozen], "Classroom manifest changed")
    require(sha256(split) == read_json(frozen)[split.name], "Classroom split changed")
    return validation_ids(read_json(split)["sequences"])


def allocate():
    OUT.mkdir(parents=True, exist_ok=True)
    folder = OUT / (
        datetime.now(UTC).astimezone().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:10]
    )
    folder.mkdir(exist_ok=False)
    (folder / "frames").mkdir()
    return folder


def preset(sid):
    require(sid in validation_presets(), "Unknown classroom sample")
    directory = ROOT / "data/raw/urfall" / sid
    return directory, directory / (sid + "-data.csv")


def load_resources(config):
    # The normal downloader/registration step updates its manifest. This viewer is read-only.
    require(ROOT / config["pose"]["weights_manifest"] == WEIGHTS, "Unexpected weights manifest")
    manifest = read_json(WEIGHTS)
    entries = {e["role"]: e for e in manifest["resources"]}
    require(set(entries) == {"pose", "detector", "detector_config", "stgcn"}, "Missing weights")
    for entry in entries.values():
        require(
            entry["recipe_id"] == config["skeleton"]["recipe_id"]
            and sha256(ROOT / entry["local_path"]) == entry["sha256"],
            "Unverified model resource",
        )
    return entries


def thumbnail(image):
    h, w = image.shape[:2]
    scale = min(1.0, 848 / w, 640 / h)
    if scale < 1:
        image = cv2.resize(
            image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 91])
    require(ok, "JPEG encoding failed")
    return buf.tobytes()


def check_source(index, sid, identity):
    require(
        sid in validation_presets()
        and any(
            r["sequence_id"] == sid and r["split"] == "validation"
            for r in index["split_manifest"]["sequences"]
        ),
        "Validation source required",
    )
    require(
        index["sequences"][sid]["source_hash"] == identity["source_hash"],
        "Original RGB or timestamps changed",
    )


def display(sample, rows, quality):
    """Never show stale or low-confidence scores. Use one current track for both meters."""
    by_id = {r["track_id"]: r for r in rows}
    interests = []
    skeletons = []
    visible = []
    for pose in sample.poses:
        track = int(pose.track_id)
        row = by_id.get(track)
        good = good_frame(pose.keypoints, quality)
        if not good:
            continue
        points = []
        w, h = sample.frame_size_wh
        for x, y, conf in pose.keypoints:
            valid = 0 <= x < w and 0 <= y < h and conf >= quality["min_joint_confidence"]
            points.append([round(float(x / w), 6), round(float(y / h), 6)] if valid else None)
        state = row["combined_state"] if row else "warming_up"
        if state == "suspected_fall":
            visible.append(track)
        priority = {"suspected_fall": 3, "normal": 2, "warming_up": 1, "unknown": 0}[state]
        interests.append(
            (priority, row["combined_k3_ratio"] or 0 if row else 0, -track, track, state, row)
        )
        skeletons.append({"id": track, "points": points, "alert": state == "suspected_fall"})
    if interests:
        _, _, _, track, state, row = max(interests)
        reason = row["quality"] if row and row["quality"] != "valid" else None
    else:
        track, state, row = None, "unknown", None
        reason = "low_confidence" if sample.poses else "no_person"
    result = {
        "track": track,
        "state": state,
        "reason": reason,
        "poses": skeletons,
        "visible": visible,
    }
    for key in ("wide_raw", "wide_k3", "shoulder_raw", "shoulder_k3"):
        result[key] = row[key] if row else None
    return result


def event_starts(rows, active, grid):
    """Keep formal events distinct from the current pose visibility mask."""
    now = set()
    opened = []
    for row in rows:
        if row["combined_state"] != "suspected_fall":
            continue
        track = row["track_id"]
        now.add(track)
        if track not in active:
            cause = [k for k in ("wide", "shoulder") if row[k + "_state"] == "suspected_fall"]
            opened.append({"i": grid, "track": track, "cause": cause})
    return now, opened


def evaluate(sample, builder, extractor, scorer, wide, shoulder):
    shoulder.observe_sample(sample)
    rows = []
    for win in builder.push(sample):
        features = (
            extractor.extract_features(win.keypoints, win.frame_size_wh)
            if win.quality == "valid"
            else None
        )
        value = float(scorer.score(features)[0]) if features is not None else None
        result = wide.update(
            win.sequence_id,
            win.track_id,
            win.sample_index,
            win.end_ms,
            value,
            win.quality if value is None else None,
        )
        shoulder.update(win, features, result)
        rows.append(shoulder.window_rows[-1])
    return rows


class Detector:
    """Only frozen network modules persist between sessions. Each clip gets fresh temporal state."""

    def __init__(self, device):
        from fall_detect.backends import create_backends
        from fall_detect.training.experiment import Scorer

        for file, digest in MANIFESTS.items():
            require(sha256(file) == digest, "Classroom model manifest changed")
        self.scorer = Scorer(RUN, device)
        cfg = self.scorer.config
        sk = cfg["skeleton"]
        require(
            self.scorer.index["source_kind"] == "real"
            and sk["window_size"] == 30
            and sk["target_fps"] == 30
            and sk["stride"] == 1
            and sk["coordinate_normalization"] == "per_frame_isotropic",
            "Unexpected model",
        )
        resources = load_resources(cfg)
        self.recipe = recipe_fingerprint(cfg, {k: r["sha256"] for k, r in resources.items()})
        require(self.recipe == self.scorer.index["recipe_hash"], "Frozen feature recipe mismatch")
        self.pose, self.extractor = create_backends(cfg, resources, self.scorer.device)
        self.loads = {**self.pose.load_reports, "stgcn": self.extractor.load_report}
        require(
            all(
                self.loads[k]["strict"] and self.loads[k]["sha256"] == resources[k]["sha256"]
                for k in ("detector", "pose", "stgcn")
            ),
            "Strict loads required",
        )

    def sync(self):
        if str(self.scorer.device).startswith("cuda"):
            import torch

            torch.cuda.synchronize(self.scorer.device)

    def run(self, folder, sid, upload, send):
        cfg = self.scorer.config
        sk = cfg["skeleton"]
        if upload is None:
            source, sync = preset(sid)
        else:
            require(
                sid == "local" and upload.parent == folder and upload.is_file(),
                "Invalid video input",
            )
            source, sync = upload, None
        identity = source_identity(source, sync)
        expected = None
        if upload is None:
            check_source(self.scorer.index, sid, identity)
            expected = self.scorer.index["sequences"][sid]["n_samples"]
        self.pose.reset()
        self.extractor.forward_verified = False
        shoulder = ShoulderDemo.from_candidate(BRANCH, self.scorer)
        wide = EventState(shoulder.wide_threshold, 3, sk["stride"])
        resampler = CausalResampler(
            sk["target_fps"], sk["resampling_hold_policy"], sk["timestamp_tolerance_ms"]
        )
        builder = WindowBuilder(cfg)
        common = {
            "run": folder.name,
            "sid": sid,
            "expected": expected,
            "device": str(self.scorer.device),
            "thresholds": [shoulder.wide_threshold, shoulder.shoulder_threshold],
            "edges": EDGES,
            "source_hash": identity["source_hash"],
            "recipe": self.recipe,
        }
        send({"kind": "ready", **common})
        timeline = []
        previous = None
        active = set()
        opened = []
        samples = 0
        decoded = 0
        self.sync()
        started = time.perf_counter()
        for frame in read_source(
            source,
            sync_path=sync,
            sequence_id=sid,
            fallback_fps=cfg["data"]["fallback_fps"],
            allow_missing_timestamp_tail=cfg["data"]["allow_missing_timestamp_tail"],
        ):
            if upload is not None:
                require(
                    frame.timestamp_ms <= 120000 and frame.sample_index < 7200,
                    "Clip longer than classroom limit",
                )
            decoded += int(frame.image_bgr is not None)
            poses = self.pose.predict(frame)
            shoulder.observe_source(frame, poses)
            for sample in resampler.push(frame, poses):
                require(sample.sample_index == samples, "Grid discontinuity")
                rows = evaluate(sample, builder, self.extractor, self.scorer, wide, shoulder)
                active, starts = event_starts(rows, active, samples)
                opened.extend(starts)
                current = display(sample, rows, cfg["quality"])
                origin = frame if sample.source_frame_id == frame.source_frame_id else previous
                if sample.missing:
                    image = np.zeros((frame.height, frame.width, 3), np.uint8)
                    source_time = None
                else:
                    require(
                        origin is not None
                        and origin.source_frame_id == sample.source_frame_id
                        and origin.timestamp_ms <= sample.timestamp_ms + 1e-6,
                        "Causal image mismatch",
                    )
                    image = origin.image_bgr
                    source_time = origin.timestamp_ms
                jpg = thumbnail(image)
                with (folder / "frames" / f"{samples:05d}.jpg").open("xb") as f:
                    f.write(jpg)
                samples += 1
                elapsed = time.perf_counter() - started
                tick = {
                    "i": sample.sample_index,
                    "ms": sample.timestamp_ms,
                    "source": sample.source_frame_id,
                    "source_ms": source_time,
                    "decoded": decoded,
                    "elapsed": elapsed,
                    "fps": decoded / elapsed,
                    "events": starts,
                    **current,
                }
                timeline.append(tick)
                send({"kind": "frame", **tick, "jpg": base64.b64encode(jpg).decode("ascii")})
            previous = frame
        self.sync()
        seconds = time.perf_counter() - started
        require(samples > 0 and decoded > 0, "Empty source")
        end = previous.timestamp_ms
        original_events = wide.finish(end)
        final = shoulder.finish(end)
        require(
            sorted((e["track_id"], e["confirmed_start_ms"]) for e in final)
            == sorted((e["track"], timeline[e["i"]]["ms"]) for e in opened),
            "History disagrees with event log",
        )
        if expected is not None:
            require(
                samples == expected
                and self.pose.forward_verified
                and self.extractor.forward_verified,
                "Incomplete validation forward",
            )
        detail = {
            "sequence_id": sid,
            "source_kind": "real",
            "source": str(source) if upload is None else "local",
            "source_identity": identity,
            "split": "demo",
            "recipe_hash": self.recipe,
            "recipe_id": sk["recipe_id"],
            "split_hash": self.scorer.index["split_manifest"]["split_hash"],
            "anomaly_model": shoulder.provenance,
        }
        shoulder.save_audit(folder / "live", detail, original_events)
        write_csv(folder / "events.csv", final, FIELDS)
        write_json(folder / "timeline.json", timeline)
        summary = {
            **common,
            "decoded": decoded,
            "samples": samples,
            "seconds": seconds,
            "fps": decoded / seconds,
            "grid_hz": sk["target_fps"],
            "events": final,
            "visible": [r["i"] for r in timeline if r["visible"]],
            "features": len(shoulder.features),
            "valid_windows": len(shoulder.features),
            "windows": len(shoulder.window_rows),
            "loads": self.loads,
            "forward": {
                "pose": self.pose.forward_verified,
                "stgcn": self.extractor.forward_verified,
            },
            "anomaly_model": shoulder.provenance,
            "input_kind": "raw_video" if upload else "raw_rgb_sequence",
            "previous_features_used": False,
        }
        write_json(folder / "summary.json", summary)
        send(
            {
                "kind": "done",
                "run": folder.name,
                "fps": summary["fps"],
                "seconds": seconds,
                "decoded": decoded,
                "samples": samples,
                "events": len(final),
                "features": summary["features"],
            }
        )

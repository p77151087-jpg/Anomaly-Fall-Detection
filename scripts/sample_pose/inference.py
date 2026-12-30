"""Replay the actual current adapter and pinned Sample entry-point operations on shared RGB."""

import hashlib
import sys
import time
from copy import copy, deepcopy
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.transforms import ToTensor

from fall_detect.contracts import PoseRecord
from fall_detect.io_utils import sha256
from fall_detect.models.weights import select_device
from fall_detect.pose.human import HumanPoseBackend
from fall_detect.skeleton.preprocessing import good_frame
from scripts.classroom_live.engine import load_resources
from scripts.predictive_ae.protocol import check, hashes, read, save

from .protocol import ARMS, IDS, RUN, frames, verify


def transform(width, height, size=384):
    ratio = size / max(width, height)
    w, h = int(width * ratio), int(height * ratio)
    return np.array([w / width, h / height]), np.array([(size - w) // 2, (size - h) // 2])


def raw_xy(xy, width, height):
    # OpenCV resizes pixel centers. No clipping of joints in the padding area.
    scale, offset = transform(width, height)
    return ((np.asarray(xy) - offset + 0.5) / scale - 0.5).astype(np.float32)


def expanded(det, margin):
    if det is None:
        return torch.empty((0, 7))
    boxes = det.clone()
    boxes[:, :2] = (boxes[:, :2] - margin).clamp(min=0)
    boxes[:, 2:4] = (boxes[:, 2:4] + margin).clamp(max=384)
    return boxes


class Raw:
    """Observe method boundaries on a private instance, without altering production code."""

    def __init__(self, net, size):
        self.model = model = copy(net)
        model.options = dict(net.options, input_height=size[0], input_width=size[1])
        model.config = dict(net.config, pose=model.options)
        model.reset()
        update = model.tracker.update

        def nms(*args):
            results = net.nms(*args)
            self.det = None if results[0] is None else results[0].clone()
            return results

        def crop(img, boxes, h, w):
            self.crops = boxes.tolist()
            return net.crop(img, boxes, h, w)

        def track(dets):
            self.accepted = len(dets)
            return update(dets)

        model.nms = nms
        model.crop = crop
        model.tracker.update = track

    def predict(self, frame):
        self.crops = []
        self.accepted = 0
        poses = self.model.predict(frame)
        return pack(self.crops, self.accepted, poses, self.model.tracker)


class Padded:
    """The attachment's main loop. Bind existing strict, frozen networks to the upstream loaders."""

    def __init__(self, net, size, margin):
        from DetectorLoader import TinyYOLOv3_onecls
        from PoseEstimateLoader import SPPE_FastPose

        self.margin = margin
        self.cfg = net.config
        self.detector = det = TinyYOLOv3_onecls.__new__(TinyYOLOv3_onecls)
        det.input_size = 384
        det.model, det.device, det.transf_fn = net.detector, net.device, ToTensor()
        det.conf_thres, det.nms = 0.45, 0.2
        self.pose = pose = SPPE_FastPose.__new__(SPPE_FastPose)
        pose.model, pose.device = net.pose, net.device
        pose.inp_h, pose.inp_w = size
        self.tracker = net.Tracker(max_age=30, n_init=3)
        self.Detection = net.Detection

    @torch.no_grad()
    def predict(self, frame, rgb, reference):
        det = self.detector.detect(rgb, need_resize=False, expand_bb=self.margin)
        observed = det if det is not None else torch.empty((0, 7))
        check(torch.equal(observed, expanded(reference, self.margin)), "Unaligned YOLO boxes")
        self.tracker.predict()
        for track in self.tracker.tracks:
            box = torch.tensor([track.to_tlbr().tolist() + [0.5, 1.0, 0.0]], dtype=torch.float32)
            det = box if det is None else torch.cat([det, box], dim=0)
        found = [] if det is None else self.pose.predict(rgb, det[:, :4], det[:, 4])
        detections = []
        scores = {}
        for pose in found:
            xy = pose["keypoints"].numpy()
            box = np.array(
                [xy[:, 0].min() - 20, xy[:, 1].min() - 20, xy[:, 0].max() + 20, xy[:, 1].max() + 20]
            )
            pts = np.concatenate((xy, pose["kp_score"].numpy()), axis=1)
            detections.append(self.Detection(box, pts, pose["kp_score"].mean().numpy()))
            scores[pts.tobytes()] = float(pose["bbox_score"])
        self.tracker.update(detections)
        results = []
        for track in self.tracker.tracks:
            if not track.is_confirmed() or track.time_since_update != 0:
                continue
            original = track.keypoints_list[-1]
            points = original.copy()
            points[:, :2] = raw_xy(points[:, :2], frame.width, frame.height)
            box = raw_xy(track.to_tlbr().reshape(2, 2), frame.width, frame.height).reshape(4)
            quality = "valid" if good_frame(points, self.cfg["quality"]) else "low_confidence"
            results.append(
                PoseRecord(
                    frame.sequence_id,
                    frame.source_frame_id,
                    frame.sample_index,
                    frame.timestamp_ms,
                    track.track_id,
                    box,
                    points,
                    (frame.width, frame.height),
                    scores[original.tobytes()],
                    quality,
                )
            )
        return pack(
            [] if det is None else det[:, :4].tolist(), len(detections), results, self.tracker
        )


def pack(crops, accepted, poses, tracker):
    obs = []
    for p in poses:
        check(p.keypoints.shape == (13, 3) and np.isfinite(p.keypoints).all(), "Invalid pose")
        obs.append(
            {
                "id": int(p.track_id),
                "points": p.keypoints.tolist(),
                "box": p.bbox_xyxy.tolist(),
                "quality": p.quality,
                "score": float(p.detection_confidence),
            }
        )
    return {
        "crops": crops,
        "after_pose_nms": accepted,
        "poses": obs,
        "tracks": [
            [int(t.track_id), bool(t.is_confirmed()), int(t.time_since_update)]
            for t in tracker.tracks
        ],
    }


def parity(frame, actual, meta, cached):
    old = meta["frames"][frame.sample_index]
    check(
        old["source_frame_id"] == frame.source_frame_id
        and old["timestamp_ms"] == frame.timestamp_ms
        and old["timestamp_estimated"] == frame.timestamp_estimated,
        "Frame identity",
    )
    rows = old["pose_indices"]
    check(len(rows) == len(actual), "Pose count differs from classroom control")
    xy = conf = 0.0
    for j, ob in zip(rows, actual, strict=True):
        check(
            meta["poses"][j]["track_id"] == ob["id"]
            and meta["poses"][j]["quality"] == ob["quality"],
            "Current track or confidence gate changed",
        )
        delta = np.abs(np.asarray(ob["points"]) - cached[j])
        xy = max(xy, float(delta[:, :2].max()))
        conf = max(conf, float(delta[:, 2].max()))
    check(xy < 0.01 and conf < 0.0001, "Unexpected current pose drift")
    return xy, conf


def collect(net, index, sid, limit=None):
    arms = {
        name: (Raw(net, (h, w)) if space == "raw" else Padded(net, (h, w), margin))
        for name, (space, h, w, margin) in ARMS.items()
    }
    cache = Path(index["sequences"][sid]["pose_path"])
    meta = read(cache.with_suffix(".json"))
    with np.load(cache, allow_pickle=False) as z:
        cached = z["keypoints"]
    output = []
    xy_max = conf_max = 0.0
    for f in islice(frames(index, sid), limit):
        check(not f.source_missing and (f.width, f.height) == (640, 480), "Unexpected RGB source")
        rgb = cv2.cvtColor(net.resize(f.image_bgr), cv2.COLOR_BGR2RGB)
        check(
            np.array_equal(rgb, net.resize(cv2.cvtColor(f.image_bgr, cv2.COLOR_BGR2RGB))),
            "Different detector inputs",
        )
        data = {"current": arms["current"].predict(f)}
        det = arms["current"].det
        xy, conf = parity(f, data["current"]["poses"], meta, cached)
        xy_max, conf_max = max(xy_max, xy), max(conf_max, conf)
        for name, arm in arms.items():
            if name == "current":
                continue
            if isinstance(arm, Raw):
                data[name] = arm.predict(f)
                check(torch.equal(expanded(arm.det, 0), expanded(det, 0)), "Detector mismatch")
            else:
                data[name] = arm.predict(f, rgb, det)
        output.append(
            {
                "fid": f.source_frame_id,
                "ms": f.timestamp_ms,
                "estimated": f.timestamp_estimated,
                "bgr_sha256": hashlib.sha256(f.image_bgr.tobytes()).hexdigest(),
                "yolo": [] if det is None else det.tolist(),
                "arms": data,
            }
        )
        if len(output) % 50 == 0:
            print(sid, len(output), flush=True)
    check(len(output) == (limit or len(meta["frames"])), "Incomplete source")
    stats = {
        "frames": len(output),
        "max_xy_delta_px": xy_max,
        "max_conf_delta": conf_max,
        "observed": {k: sum(bool(r["arms"][k]["poses"]) for r in output) for k in ARMS},
    }
    return stats, output


def run(mode):
    check(mode in ("pilot", "capture"), "Use pilot or capture")
    index = verify()
    pin = sha256(RUN / "lock.json")
    if mode == "capture":
        check(read(RUN / "pilot" / "verified.json")["lock"] == pin, "Unverified pilot")
    dest = RUN / mode
    dest.mkdir(exist_ok=False)
    start = time.monotonic()
    cfg = deepcopy(index["preparation_config"])
    device = select_device()
    resources = load_resources(cfg)
    net = HumanPoseBackend(cfg, resources, device)
    for k, v in net.load_reports.items():
        check(v["strict"] and v["sha256"] == resources[k]["sha256"], "Unverified checkpoint")
    check(
        not net.pose.training
        and not net.detector.training
        and all(not p.requires_grad for m in (net.pose, net.detector) for p in m.parameters()),
        "Weights must remain frozen",
    )
    save(
        dest / "models.json",
        {
            "reports": net.load_reports,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "device": str(device),
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
            "python": sys.version,
            "lock": pin,
        },
    )
    stats = {}
    selection = {"fall-19": 56, "adl-35": 5} if mode == "pilot" else dict.fromkeys(IDS)
    for sid, limit in selection.items():
        info, rows = collect(net, index, sid, limit)
        check(all(x > 0 for x in info["observed"].values()), "Missing real pose inference")
        save(
            dest / (sid + ".json"),
            {
                "sequence_id": sid,
                "split": "validation",
                "lock": pin,
                "source_hash": index["sequences"][sid]["source_hash"],
                "frames": rows,
            },
        )
        stats[sid] = info
        print(sid, info, round(time.monotonic() - start, 2), flush=True)
    save(
        dest / "verified.json",
        {"lock": pin, "summary": stats, "hashes": hashes(dest.glob("*.json"))},
    )


if __name__ == "__main__":
    run(sys.argv[1])

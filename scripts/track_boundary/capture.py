"""A single intervention at the crop boundary. Run from the project root with the venv."""

import hashlib
import sys
from copy import copy, deepcopy
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import torch

from fall_detect.io_utils import fingerprint, sha256
from fall_detect.models.weights import select_device
from fall_detect.pose.human import HumanPoseBackend
from scripts.classroom_live.engine import load_resources
from scripts.predictive_ae.protocol import check, hashes, read, save, verify_files
from scripts.sample_pose import protocol as prev
from scripts.sample_pose.inference import pack

TAG = "ur-track-boundary-20261222-001"
RUN, OUT, DOC = (Path(p) / TAG for p in ["runs", "outputs", "docs/validation"])
SRC = Path("scripts/track_boundary")
PLAN = Path("docs/ur-track-boundary-20261222-plan.md")
PREVIOUS = prev.DOC / "delivery.json"
PIN = "652f00717a56d2a498e320f877da9ca16f4ed4b944ec5e11072f623b4b2a1e1c"
ARMS = ("current", "boundary", "single_step")
PILOT = {"fall-19": 56, "fall-18": 52, "adl-35": 5}


def preflight():
    check(sha256(PREVIOUS) == PIN, "Old manifest changed")
    verify_files(read(PREVIOUS))
    index = prev.verify()
    check(
        prev.IDS == ("fall-19", "fall-18", "fall-30", "fall-09", "fall-08", "adl-35"),
        "Unexpected selection",
    )
    return index


def lock():
    check(not any(p.exists() for p in (RUN, OUT, DOC)), "Existing study, use the read-only audit")
    idx = preflight()
    old = read(prev.RUN / "lock.json")
    sources = hashes(
        [
            PLAN,
            SRC / "capture.py",
            SRC / "__init__.py",
            Path("tests/test_track_boundary.py"),
            PREVIOUS,
            prev.RUN / "lock.json",
            Path("scripts/predictive_ae/protocol.py"),
        ]
    )
    cfg = idx["preparation_config"]
    load_resources(cfg)
    check(
        old["pose"] == cfg["pose"]
        and cfg["pose"]["input_height"] == 256
        and cfg["pose"]["input_width"] == 192,
        "Pose control",
    )
    for p in [RUN, OUT, DOC]:
        p.mkdir(exist_ok=False)
    spec = {
        "id": TAG,
        "utc": datetime.now(UTC).isoformat(),
        "source": old["source"],
        "program": sources,
        "split": old["split_hash"],
        "pose": cfg["pose"],
        "quality": cfg["quality"],
        "skeleton": cfg["skeleton"],
        "pilot": PILOT,
        "treatment": "raw track overhang only; RGB zero on crossed sides; native context; unchanged NMS boxes",
        "control": old["recipes"]["current"],
        "disallowed": ["test_data", "training", "calibration", "scoring"],
        "protected": len(read(PREVIOUS)) + old["prior_count"],
    }
    spec["recipe"] = {k: fingerprint([k, sources, spec["control"]]) for k in ARMS}
    save(RUN / "lock.json", spec)
    print("Locked", sha256(RUN / "lock.json"), spec["protected"], flush=True)


def locked():
    idx = preflight()
    spec = read(RUN / "lock.json")
    verify_files(spec["program"])
    check(
        spec["source"] == read(prev.RUN / "lock.json")["source"]
        and spec["pilot"] == PILOT
        and spec["split"] == idx["split_manifest"]["split_hash"],
        "Input drift",
    )
    return idx


def margins(raw, w, h):
    """Only the sides actually overhanging get padding. Return L,T,R,B."""
    x, y, u, v = map(float, raw)
    sx, sy = u - x, v - y
    rate = 0.1 if sx > 100 else 0.15
    return [
        int(np.ceil(spill + extent * rate)) + 2 if spill > 0 else 0
        for spill, extent in [(-x, sx), (-y, sy), (u - w + 1, sx), (v - h + 1, sy)]
    ]


def proposals(tracks, width, height, max_age):
    out = []
    for track in tracks:
        if track.time_since_update > max_age:
            continue
        raw = np.array(track.to_tlbr(), dtype=np.float32)
        if not np.isfinite(raw).all():
            continue
        clipped = raw.clip(0, np.array([width - 1, height - 1, width - 1, height - 1], np.float32))
        if not np.all(clipped[2:] > clipped[:2] + 1):
            continue
        out.append(
            {
                "id": int(track.track_id),
                "age": int(track.time_since_update),
                "confirmed": bool(track.is_confirmed()),
                "raw": raw.tolist(),
                "clip": clipped.tolist(),
                "pad": margins(raw, width, height),
            }
        )
    return out


def compensated(crop, rgb, record, h, w):
    l, t, r, b = record["pad"]
    check(
        any((l, t, r, b)) and max(l, t, r, b) <= 2 * max(rgb.shape[:2]), "Invalid/unstable padding"
    )
    padded = cv2.copyMakeBorder(rgb, t, b, l, r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    shift = torch.tensor([l, t], dtype=torch.float32)
    full = torch.tensor([record["raw"]], dtype=torch.float32) + shift.repeat(2)
    patch, ul, br = crop(padded, full, h, w)
    lo, hi = ul[0] - shift, br[0] - shift
    check(
        torch.isfinite(patch).all()
        and torch.isfinite(lo).all()
        and torch.isfinite(hi).all()
        and torch.all(hi > lo),
        "Invalid padded crop",
    )
    return patch[0], lo, hi


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


class ObserveTracker:
    """Keep the real tracker free of callback references so its pre-state can be cloned."""

    def __init__(self, tracker):
        self.state = tracker
        self.accepted = 0
        self.proposals = []

    @property
    def tracks(self):
        return self.state.tracks

    def predict(self):
        self.state.predict()
        self.proposals = proposals(self.tracks, 640, 480, self.state.max_age)

    def update(self, dets):
        self.accepted = len(dets)
        self.state.update(dets)


class Replay:
    """Use the actual production forward. Only substitute tensors for eligible track crops."""

    def __init__(self, net, padding):
        self.net = net
        self.padding = padding
        self.model = copy(net)
        self.model.reset()
        self.model.tracker = ObserveTracker(self.model.tracker)
        self.model.crop = self.crop
        self.model.nms = self.nms

    def nms(self, *args):
        boxes = self.net.nms(*args)
        self.yolo = [] if boxes[0] is None else boxes[0].detach().cpu().tolist()
        return boxes

    def crop(self, rgb, boxes, h, w):
        self.crops = boxes.tolist()
        tracked = self.model.tracker.proposals
        check(len(boxes) == len(self.yolo) + len(tracked), "Detector/track ordering")
        before, ul, br = self.net.crop(rgb, boxes, h, w)
        self.base_digest = digest(before)
        self.detector_digest = digest(before[: len(self.yolo)])
        for i, info in enumerate(tracked, len(self.yolo)):
            check(info["clip"] == self.crops[i], "Invalid proposal position")
            info["before"] = [*ul[i].tolist(), *br[i].tolist()]
            if self.padding and any(info["pad"]):
                before[i], ul[i], br[i] = compensated(self.net.crop, rgb, info, h, w)
            info["actual"] = [*ul[i].tolist(), *br[i].tolist()]
        check(self.detector_digest == digest(before[: len(self.yolo)]), "Changed YOLO crop")
        self.actual_digest = digest(before)
        return before, ul, br

    def observe(self, f):
        self.crops = []
        self.yolo = None
        self.base_digest = self.actual_digest = None
        self.detector_digest = hashlib.sha256(b"").hexdigest()
        poses = self.model.predict(f)
        proxy = self.model.tracker
        check(
            self.yolo is not None and len(self.crops) == len(self.yolo) + len(proxy.proposals),
            "Unexpected absent detector observation",
        )
        obs = pack(self.crops, proxy.accepted, poses, proxy)
        return obs, {
            "proposals": proxy.proposals,
            "base_digest": self.base_digest,
            "actual_digest": self.actual_digest,
            "detector_digest": self.detector_digest,
        }


def collect(net, index, sid, limit):
    check(sid in prev.IDS, "Outside fixed Validation")
    old = read(prev.RUN / "capture" / (sid + ".json"))
    check(
        old["sequence_id"] == sid
        and old["split"] == "validation"
        and old["source_hash"] == index["sequences"][sid]["source_hash"],
        "Source identity",
    )
    current = Replay(net, False)
    boundary = Replay(net, True)
    single = Replay(net, True)
    result = []
    for f, ref in zip(islice(prev.frames(index, sid), limit), old["frames"][:limit], strict=True):
        check(
            not f.source_missing
            and (f.width, f.height) == (640, 480)
            and f.source_frame_id == ref["fid"]
            and f.timestamp_ms == ref["ms"]
            and f.timestamp_estimated == ref["estimated"]
            and hashlib.sha256(f.image_bgr.tobytes()).hexdigest() == ref["bgr_sha256"],
            "Frame alignment",
        )
        single.model.tracker = ObserveTracker(deepcopy(current.model.tracker.state))
        arms, meta = {}, {}
        for arm, model in zip(ARMS, (current, boundary, single), strict=True):
            arms[arm], meta[arm] = model.observe(f)
            check(model.yolo == ref["yolo"], "Detector changed")
        check(arms["current"] == ref["arms"]["current"], "Frozen control drift")
        check(len({m["detector_digest"] for m in meta.values()}) == 1, "Detector tensor drift")
        a, b = meta["current"], meta["single_step"]
        check(
            a["base_digest"] == b["base_digest"]
            and [q["raw"] for q in a["proposals"]] == [q["raw"] for q in b["proposals"]],
            "Unequal prior state",
        )
        if not any(any(p["pad"]) for p in a["proposals"]):
            check(arms["current"] == arms["single_step"] and a == b, "Non-boundary drift")
        result.append({**{k: v for k, v in ref.items() if k != "arms"}, "arms": arms, "meta": meta})
        if len(result) % 100 == 0:
            print(sid, len(result), flush=True)
    check(all(m.model.forward_verified for m in [current, boundary, single]), "Missing forward")
    return result


def run(mode):
    check(mode in ("pilot", "capture"), "Expected pilot or capture")
    idx = locked()
    cfg = idx["preparation_config"]
    pin = sha256(RUN / "lock.json")
    dest = RUN / mode
    if mode == "capture":
        pilot = read(RUN / "pilot/verified.json")
        check(pilot["lock"] == pin and set(pilot["counts"]) == set(PILOT), "Missing pilot")
        verify_files(pilot["files"])
    dest.mkdir(exist_ok=False)
    device = select_device()
    assets = load_resources(cfg)
    net = HumanPoseBackend(cfg, assets, device)
    for role, model in (("pose", net.pose), ("detector", net.detector)):
        rep = net.load_reports[role]
        check(
            rep["strict"]
            and rep["sha256"] == assets[role]["sha256"]
            and not model.training
            and not any(p.requires_grad for p in model.parameters()),
            "Strict frozen models required",
        )
    save(
        dest / "weights.json",
        {
            "reports": net.load_reports,
            "torch": torch.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "device": str(device),
            "python": sys.version,
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        },
    )
    counts = {}
    for sid, limit in (PILOT if mode == "pilot" else dict.fromkeys(prev.IDS)).items():
        rows = collect(net, idx, sid, limit)
        if mode == "capture" and sid in PILOT:
            check(
                rows[: PILOT[sid]] == read(RUN / "pilot" / f"{sid}.json")["frames"], "Pilot changed"
            )
        counts[sid] = {
            "frames": len(rows),
            "changes": {
                k: sum(f["meta"][k]["actual_digest"] != f["meta"][k]["base_digest"] for f in rows)
                for k in ARMS
            },
        }
        if mode == "pilot" and sid in ("fall-19", "fall-18"):
            check(counts[sid]["changes"]["boundary"] > 0, "No padded pilot crop")
        print(sid, counts[sid], flush=True)
        save(
            dest / (sid + ".json"),
            {
                "sid": sid,
                "lock": pin,
                "split": "validation",
                "source_hash": idx["sequences"][sid]["source_hash"],
                "frames": rows,
            },
        )
    save(
        dest / "verified.json",
        {"lock": pin, "counts": counts, "files": hashes(dest.glob("*.json"))},
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["lock"]:
        lock()
    else:
        run(sys.argv[1])

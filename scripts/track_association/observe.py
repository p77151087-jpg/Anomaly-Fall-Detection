"""Collect the unchanged upstream associations on raw Validation frames."""

import hashlib
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import torch

from fall_detect.io_utils import sha256
from fall_detect.models.weights import select_device
from fall_detect.pose.human import HumanPoseBackend
from scripts.classroom_live.engine import load_resources
from scripts.predictive_ae.protocol import check, hashes, read, save, verify_files
from scripts.track_boundary.capture import ObserveTracker
from scripts.track_scale import capture as scale
from scripts.track_scale.capture import ScaleReplay, prev

TAG = "ur-track-association-20261222-001"
RUN, OUT, DOC = (Path(p) / TAG for p in ("runs", "outputs", "docs/validation"))
SRC = Path("scripts/track_association")
BASE = scale.DOC / "delivery.json"
PIN = "53695ee39def87d4b6074495768666d74b4d3aaacd2b380999002b2e6c448f7b"
IDS = prev.IDS


def scope():
    check(sha256(BASE) == PIN, "Old delivery changed")
    verify_files(read(BASE))
    return scale.locked()


def backend(idx, path):
    device = select_device()
    cfg = idx["preparation_config"]
    assets = load_resources(cfg)
    net = HumanPoseBackend(cfg, assets, device)
    check(
        net.load_reports == read(scale.RUN / "capture/weights.json")["reports"], "Changed weights"
    )
    for role, model in (("detector", net.detector), ("pose", net.pose)):
        rep = net.load_reports[role]
        check(
            rep["strict"]
            and rep["sha256"] == assets[role]["sha256"]
            and not model.training
            and not any(p.requires_grad for p in model.parameters()),
            "Model drift",
        )
    save(
        path / "weights.json",
        {
            "reports": net.load_reports,
            "torch": torch.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "device": str(device),
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        },
    )
    return net


def before(tracker, dets):
    matches, lost, new = tracker._match(dets)
    tracks = [
        {
            "id": int(t.track_id),
            "confirmed": bool(t.is_confirmed()),
            "age": int(t.time_since_update),
            "box": t.to_tlbr().tolist(),
        }
        for t in tracker.tracks
    ]
    contacts = [
        {"box": d.tlbr.tolist(), "points": d.keypoints.tolist(), "score": float(d.confidence)}
        for d in dets
    ]
    return {
        "tracks": tracks,
        "dets": contacts,
        "matched": [[int(i), int(j)] for i, j in matches],
        "lost": [int(i) for i in lost],
        "unmatched": [int(j) for j in new],
    }


class Probe(ObserveTracker):
    def update(self, dets):
        self.event = before(self.state, dets)
        super().update(dets)


def paired(idx, sid, limit=None):
    check(sid in IDS, "Outside six Validation clips")
    base = read(scale.RUN / "capture" / (sid + ".json"))
    check(
        base["sid"] == sid
        and base["split"] == "validation"
        and base["source_hash"] == idx["sequences"][sid]["source_hash"],
        "Source",
    )
    for n, (f, ref) in enumerate(
        zip(islice(prev.frames(idx, sid), limit), base["frames"][:limit], strict=True), 1
    ):
        check(
            not f.source_missing
            and f.source_frame_id == n == ref["fid"]
            and (f.width, f.height) == (640, 480)
            and f.timestamp_ms == ref["ms"]
            and f.timestamp_estimated == ref["estimated"]
            and hashlib.sha256(f.image_bgr.tobytes()).hexdigest() == ref["bgr_sha256"],
            "Raw source",
        )
        yield f, ref


def main():
    check(not any(p.exists() for p in (RUN, OUT, DOC)), "Study exists")
    idx = scope()
    RUN.mkdir(exist_ok=False)
    dest = RUN / "observation"
    dest.mkdir(exist_ok=False)
    net = backend(idx, dest)
    files = hashes([SRC / "observe.py", SRC / "__init__.py", BASE, scale.RUN / "lock.json"])
    save(
        dest / "scope.json",
        {
            "id": TAG,
            "utc": datetime.now(UTC).isoformat(),
            "mode": "unchanged scale only",
            "source": read(scale.RUN / "lock.json")["source"],
            "program": files,
        },
    )
    for sid in IDS:
        rep = ScaleReplay(net, True)
        rep.model.tracker = Probe(rep.model.tracker.state)
        frames = []
        for f, ref in paired(idx, sid):
            obs, meta = rep.observe(f)
            check(
                obs == ref["arms"]["scale"]
                and meta == ref["meta"]["scale"]
                and rep.yolo == ref["yolo"],
                "Frozen scale changed",
            )
            frames.append(
                {"fid": ref["fid"], "bgr_sha256": ref["bgr_sha256"], **rep.model.tracker.event}
            )
        check(rep.model.forward_verified, "Missing pose")
        save(dest / (sid + ".json"), {"sid": sid, "split": "validation", "frames": frames})
        print(sid, len(frames), flush=True)
    save(dest / "verified.json", {"ids": IDS, "files": hashes(dest.glob("*.json"))})


if __name__ == "__main__":
    main()

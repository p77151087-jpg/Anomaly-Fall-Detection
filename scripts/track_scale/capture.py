"""Isolated control of human pose search scale. Run from project root."""

import hashlib
import sys
from copy import deepcopy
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
from scripts.track_boundary import capture as prior
from scripts.track_boundary.capture import Replay, digest, prev
from scripts.track_boundary.measure import count_visible

TAG = "ur-track-scale-20261222-001"
RUN, OUT, DOC = (Path(p) / TAG for p in ("runs", "outputs", "docs/validation"))
PLAN = Path("docs/ur-track-scale-20261222-plan.md")
SRC = Path("scripts/track_scale")
BASE = prior.DOC / "delivery.json"
PIN = "b39bc9d78ab7f3d5f1be29a6ba7830b3c87de16fe0df8709e66cf301032771ba"
ARMS = ("current", "scale", "single_step")
PILOT = {"fall-18": 52, "fall-19": 56, "fall-09": 155, "adl-35": 5}
MAX_AGE = 30


def preflight():
    check(sha256(BASE) == PIN, "Previous sealed study changed")
    verify_files(read(BASE))
    idx = prior.locked()
    cfg = idx["preparation_config"]
    check(
        cfg["pose"]["track_max_age"] == MAX_AGE and cfg["pose"]["use_track_proposals"],
        "Unexpected tracker",
    )
    return idx


def lock():
    check(not any(p.exists() for p in [RUN, OUT, DOC]), "Existing study. Use read-only audit")
    idx = preflight()
    old = read(prior.RUN / "lock.json")
    cfg = idx["preparation_config"]
    check(all(old[k] == cfg[k] for k in ("pose", "quality", "skeleton")), "Changed contract")
    files = hashes(
        [
            BASE,
            PLAN,
            SRC / "__init__.py",
            SRC / "capture.py",
            Path("tests/test_track_scale.py"),
            prior.RUN / "lock.json",
        ]
    )
    spec = {
        "id": TAG,
        "utc": datetime.now(UTC).isoformat(),
        "program": files,
        "source": old["source"],
        "split": old["split"],
        "pilot": PILOT,
        "pose": cfg["pose"],
        "quality": cfg["quality"],
        "skeleton": cfg["skeleton"],
        "protected": len(read(BASE)) + old["protected"],
        "control": old["recipe"]["current"],
        "floor_ratio": 1.0,
        "reference": "last confirmed fresh valid pose with >=9 visible joints, age 2..30, same track",
        "intervention": "track crop + decode corners only, native clipped NMS boxes",
        "disallowed": ["test_data", "training", "calibration", "scoring"],
    }
    spec["recipe"] = {k: fingerprint([k, spec["control"], files]) for k in ARMS}
    for p in (RUN, OUT, DOC):
        p.mkdir(exist_ok=False)
    save(RUN / "lock.json", spec)
    print("Locked", sha256(RUN / "lock.json"), spec["protected"])


def locked():
    idx = preflight()
    spec = read(RUN / "lock.json")
    verify_files(spec["program"])
    check(
        spec["source"] == read(prior.RUN / "lock.json")["source"]
        and spec["split"] == idx["split_manifest"]["split_hash"]
        and spec["floor_ratio"] == 1
        and spec["pilot"] == PILOT,
        "Contract drift",
    )
    return idx


def refresh(refs, arm, fid):
    """Executed after the current observation. Keep dimensions, never joints."""
    live = {i for i, ok, _ in arm["tracks"] if ok}
    active = {i: r for i, r in refs.items() if i in live and 0 < fid - r[0] < MAX_AGE}
    for p in arm["poses"]:
        check([p["id"], True, 0] in arm["tracks"], "Old observation")
        if p["quality"] == "valid" and count_visible(p) >= 9:
            x, y, u, v = p["box"]
            check(np.isfinite(p["box"]).all() and u > x and v > y, "Bad reference")
            active[p["id"]] = (fid, u - x, v - y)
    return active


def search_area(p, ref, fid, enabled):
    """Apply the floor in raw image space before clipping. Keep baseline bytes on no-op."""
    if ref is not None:
        check(ref[0] < fid and min(ref[1:]) > 0 and np.isfinite(ref).all(), "Noncausal reference")
    if not enabled or ref is None or not p["confirmed"] or not 2 <= fid - ref[0] <= MAX_AGE:
        return p["clip"].copy()
    x, y, u, v = p["raw"]
    dx, dy = max(0, ref[1] - (u - x)) / 2, max(0, ref[2] - (v - y)) / 2
    return np.array(
        [max(0, x - dx), max(0, y - dy), min(639, u + dx), min(479, v + dy)], dtype=np.float32
    ).tolist()


class ScaleReplay(Replay):
    def __init__(self, net, enabled):
        super().__init__(net, False)
        self.enabled = enabled
        self.refs = {}
        self.fid = 0

    def crop(self, rgb, boxes, h, w):
        self.crops = boxes.tolist()
        props = self.model.tracker.proposals
        n = len(self.yolo)
        check(len(boxes) == n + len(props), "Crop ordering")
        raw, ul, br = self.net.crop(rgb, boxes, h, w)
        self.base_digest = digest(raw)
        self.detector_digest = digest(raw[:n])
        for i, p in enumerate(props, n):
            check(p["clip"] == self.crops[i], "Changed NMS proposal")
            ref = self.refs.get(p["id"])
            p["ref"] = list(ref) if ref else None
            p["search"] = search_area(p, ref, self.fid, self.enabled)
            p["before"] = [*ul[i].tolist(), *br[i].tolist()]
            if p["search"] != p["clip"]:
                patch, a, b = self.net.crop(
                    rgb, torch.tensor([p["search"]], dtype=boxes.dtype), h, w
                )
                raw[i], ul[i], br[i] = patch[0], a[0], b[0]
            p["actual"] = [*ul[i].tolist(), *br[i].tolist()]
        check(
            self.crops == boxes.tolist() and self.detector_digest == digest(raw[:n]),
            "Unexpected NMS/detector change",
        )
        check(all(torch.isfinite(t).all() for t in (raw, ul, br)), "Nonfinite crop")
        self.actual_digest = digest(raw)
        return raw, ul, br

    def observe(self, frame):
        self.fid = frame.source_frame_id
        out, meta = super().observe(frame)
        self.refs = refresh(self.refs, out, self.fid)
        return out, meta


def active(meta):
    return any(p["clip"] != p["search"] for p in meta["proposals"])


def collect(net, idx, sid, limit):
    check(sid in prev.IDS, "Outside fixed Validation selection")
    ref = read(prior.RUN / "capture" / (sid + ".json"))
    check(
        ref["sid"] == sid
        and ref["split"] == "validation"
        and ref["source_hash"] == idx["sequences"][sid]["source_hash"],
        "Old source",
    )
    control, candidate, step = [ScaleReplay(net, k != "current") for k in ARMS]
    rows = []
    for img, base in zip(islice(prev.frames(idx, sid), limit), ref["frames"][:limit], strict=True):
        check(
            not img.source_missing
            and (img.width, img.height) == (640, 480)
            and img.source_frame_id == base["fid"] == len(rows) + 1
            and img.timestamp_ms == base["ms"]
            and img.timestamp_estimated == base["estimated"]
            and hashlib.sha256(img.image_bgr.tobytes()).hexdigest() == base["bgr_sha256"],
            "RGB mismatch",
        )
        step.model.tracker = prior.ObserveTracker(deepcopy(control.model.tracker.state))
        step.refs = control.refs.copy()
        arms, meta = {}, {}
        for k, replay in zip(ARMS, (control, candidate, step), strict=True):
            arms[k], meta[k] = replay.observe(img)
            check(
                replay.yolo == base["yolo"]
                and meta[k]["detector_digest"] == base["meta"]["current"]["detector_digest"],
                "Detector changed",
            )
        a, b = meta["current"], meta["single_step"]
        check(
            arms["current"] == base["arms"]["current"]
            and a["base_digest"] == base["meta"]["current"]["actual_digest"],
            "Control drift",
        )
        check(
            a["base_digest"] == b["base_digest"]
            and [(p["raw"], p["ref"]) for p in a["proposals"]]
            == [(p["raw"], p["ref"]) for p in b["proposals"]],
            "Unequal pre-state",
        )
        if not active(b):
            check(arms["single_step"] == arms["current"] and a == b, "Single-step no-op drift")
        rows.append(
            {
                **{k: base[k] for k in ("fid", "ms", "estimated", "bgr_sha256", "yolo")},
                "arms": arms,
                "meta": meta,
            }
        )
        if len(rows) % 100 == 0:
            print(sid, len(rows), flush=True)
    check(all(r.model.forward_verified for r in (control, candidate, step)), "Missing forward")
    return rows


def run(mode):
    check(mode in ("pilot", "capture"), "Unknown mode")
    path = RUN / mode
    check(not path.exists(), "Existing capture")
    idx = locked()
    pin = sha256(RUN / "lock.json")
    if mode == "capture":
        cert = read(RUN / "pilot/verified.json")
        check(
            cert["lock"] == pin and set(cert["counts"]) == set(PILOT) and cert["passed"],
            "Pilot required",
        )
        verify_files(cert["files"])
    path.mkdir(exist_ok=False)
    cfg = idx["preparation_config"]
    assets = load_resources(cfg)
    device = select_device()
    net = HumanPoseBackend(cfg, assets, device)
    for role, model in (("pose", net.pose), ("detector", net.detector)):
        rep = net.load_reports[role]
        check(
            rep["strict"]
            and rep["sha256"] == assets[role]["sha256"]
            and not model.training
            and not any(p.requires_grad for p in model.parameters()),
            "Missing frozen weights",
        )
    check(net.load_reports == read(prior.RUN / "capture/weights.json")["reports"], "Weights drift")
    save(
        path / "weights.json",
        {
            "reports": net.load_reports,
            "device": str(device),
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "python": sys.version,
        },
    )
    counts = {}
    for sid, n in (PILOT if mode == "pilot" else dict.fromkeys(prev.IDS)).items():
        rows = collect(net, idx, sid, n)
        if mode == "capture" and sid in PILOT:
            check(
                rows[: PILOT[sid]] == read(RUN / "pilot" / (sid + ".json"))["frames"], "Pilot drift"
            )
        counts[sid] = {
            "frames": len(rows),
            "interventions": {k: sum(active(f["meta"][k]) for f in rows) for k in ARMS},
        }
        print(sid, counts[sid], flush=True)
        save(
            path / (sid + ".json"),
            {
                "sid": sid,
                "split": "validation",
                "lock": pin,
                "source_hash": idx["sequences"][sid]["source_hash"],
                "frames": rows,
            },
        )
    check(
        sum(v["frames"] for v in counts.values())
        == (sum(PILOT.values()) if mode == "pilot" else 791),
        "Capture length",
    )
    check(
        all(
            0 < counts["fall-18"]["interventions"][k] < counts["fall-18"]["frames"]
            for k in ("single_step", "scale")
        ),
        "No active control",
    )
    save(
        path / "verified.json",
        {"lock": pin, "passed": True, "counts": counts, "files": hashes(path.glob("*.json"))},
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["lock"]:
        lock()
    else:
        check(len(sys.argv) == 2, "Expected lock, pilot, capture")
        run(sys.argv[1])

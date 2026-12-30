"""Run the four fixed policies on original RGB without changing production code."""

import sys
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from fall_detect.io_utils import fingerprint, sha256
from scripts.predictive_ae.protocol import check, hashes, read, save, verify_files
from scripts.track_association import capture as prev
from scripts.track_association.capture import ControlledTracker, clear, related
from scripts.track_association.observe import IDS, backend, paired
from scripts.track_boundary.capture import digest, proposals
from scripts.track_boundary.measure import iou
from scripts.track_scale.capture import ScaleReplay

TAG = "ur-adaptive-crop-20261222-001"
RUN, OUT, DOC = (Path(p) / TAG for p in ("runs", "outputs", "docs/validation"))
SRC = Path("scripts/adaptive_crop")
PLAN = Path("docs/ur-adaptive-crop-20261222-plan.md")
BASE = prev.DOC / "delivery.json"
BASE_PIN = "13a263cec825a13f1b6ce8d2013a0753254395d41ac94c6dffbfe4657cd991fe"
ARMS = ("local_readout", "parallel_readout", "local_feedback", "parallel_feedback")
PILOT = {"fall-09": 176, "fall-18": 52, "fall-30": 60, "fall-19": 56, "adl-35": 5}
RULE = {
    "visible": 9,
    "confidence": 0.2,
    "box_iou": 0.5,
    "no_collision": True,
    "allow_detector": False,
    "association": prev.RULE,
}


def preflight():
    check(sha256(BASE) == BASE_PIN, "Previous manifest")
    verify_files(read(BASE))
    idx = prev.locked()
    cfg = idx["preparation_config"]
    check(
        cfg["quality"]
        == {"min_joint_confidence": 0.2, "min_valid_joints": 9, "min_good_frame_ratio": 0.8}
        and cfg["skeleton"]["window_size"] == 30
        and cfg["skeleton"]["stride"] == 1
        and cfg["skeleton"]["coordinate_normalization"] == "per_frame_isotropic",
        "Quality drift",
    )
    return idx


def lock():
    check(not any(p.exists() for p in (RUN, OUT, DOC)), "Existing study")
    idx = preflight()
    earlier = read(prev.RUN / "lock.json")
    src = hashes(
        [
            SRC / "__init__.py",
            SRC / "capture.py",
            Path("tests/test_adaptive_crop.py"),
            BASE,
            prev.RUN / "lock.json",
            PLAN,
        ]
    )
    spec = {
        "id": TAG,
        "utc": datetime.now(UTC).isoformat(),
        "source": earlier["source"],
        "split": idx["split_manifest"]["split_hash"],
        "pilot": PILOT,
        "program": src,
        "protected": earlier["protected"] + len(read(BASE)),
        "control": earlier["recipe"]["associate"],
        "original": earlier["controls"]["current"],
        "arms": ARMS,
        "rule": RULE,
        "recipe": {
            k: fingerprint(
                [k, src, RULE, earlier["recipe"]["associate"], earlier["controls"]["current"]]
            )
            for k in ARMS
        },
        "disallowed": [
            "training",
            "threshold_change",
            "test_data",
            "calibration",
            "scoring",
            "deploy",
        ],
    }
    for p in (RUN, OUT, DOC):
        p.mkdir(exist_ok=False)
    save(RUN / "lock.json", spec)
    print("Locked", sha256(RUN / "lock.json"), spec["protected"])


def locked():
    idx = preflight()
    spec = read(RUN / "lock.json")
    verify_files(spec["program"])
    check(
        spec["source"] == read(prev.RUN / "lock.json")["source"]
        and spec["split"] == idx["split_manifest"]["split_hash"]
        and spec["arms"] == list(ARMS)
        and spec["pilot"] == PILOT
        and spec["rule"] == RULE,
        "Lock drift",
    )
    return idx


def init(net):
    obj = ScaleReplay(net, True)
    obj.model.tracker = ControlledTracker(obj.model.tracker.state, "associate")
    return obj


def fork(rep, cls=ScaleReplay):
    """Clone only state. Weights stay frozen and shared."""
    obj = cls(rep.net, True)
    obj.model.tracker = ControlledTracker(deepcopy(rep.model.tracker.state), "associate")
    obj.refs = rep.refs.copy()
    return obj


class Retry(ScaleReplay):
    def crop(self, rgb, boxes, h, w):
        _arr, _lo, _hi = super().crop(rgb, boxes, h, w)
        check(not self.yolo and len(boxes) == 1, "Retry must be track only")
        (p,) = self.model.tracker.proposals
        patch, a, b = self.net.crop(rgb, torch.tensor([self.area], dtype=boxes.dtype), h, w)
        check(all(torch.isfinite(t).all() for t in (patch, a, b)), "Bad retry")
        p["search"] = self.area
        p["actual"] = [*a[0].tolist(), *b[0].tolist()]
        self.actual_digest = digest(patch)
        return patch, a, b


def predict_original(obj):
    state = deepcopy(obj.model.tracker.state)
    state.predict()
    return {
        "count": len(state.tracks),
        "proposals": proposals(state.tracks, 640, 480, state.max_age),
    }


def snapshot(obj, img, yolo, detector_digest):
    obs, meta = obj.observe(img)
    check(obj.yolo == yolo and meta["detector_digest"] == detector_digest, "Detector drift")
    check(
        all(np.isfinite(p["points"]).all() and len(p["points"]) == 13 for p in obs["poses"]),
        "Invalid pose",
    )
    return {"obs": obs, "meta": meta, "event": obj.model.tracker.event}


def sole(m):
    return m["confirmed"] and m["age"] == 1


def single(step):
    ev = step["event"]
    obs = step["obs"]
    if (
        len(ev["tracks"]) != 1
        or not sole(ev["tracks"][0])
        or len(ev["dets"]) != 1
        or ev["final"] != [[0, 0]]
        or ev["fallback"]
    ):
        return False
    tid = ev["tracks"][0]["id"]
    return (
        obs["tracks"] == [[tid, True, 0]]
        and len(obs["poses"]) == 1
        and obs["poses"][0]["id"] == tid
    )


def target(step, shadow, kind):
    check(kind in ("local", "parallel"), "Unknown box source")
    props = step["meta"]["proposals"]
    if len(props) != 1 or len(step["obs"]["crops"]) != 1 or not single(step):
        return None, "not_single"
    p = props[0]
    if not sole(p) or p["search"] == p["clip"]:
        return None, "no_expansion"
    if step["obs"]["poses"][0]["quality"] == "valid":
        return None, "already_good"
    if kind == "local":
        return p["clip"], "try"
    if shadow["count"] != 1 or len(shadow["proposals"]) != 1 or not sole(shadow["proposals"][0]):
        return None, "ambiguous_shadow"
    other = shadow["proposals"][0]["clip"]
    if iou(p["clip"], other) < 0.5:
        return None, "different_area"
    return other, "try"


def judge(base, alt):
    check(
        base["event"]["tracks"] == alt["event"]["tracks"]
        and base["obs"]["crops"] == alt["obs"]["crops"]
        and base["meta"]["base_digest"] == alt["meta"]["base_digest"],
        "Different pre-state",
    )
    if not single(alt):
        return "unmatched"
    pose = alt["obs"]["poses"][0]
    pts = pose["points"]
    if pose["quality"] != "valid" or sum(map(clear, pts)) < 9:
        return "low_visibility"
    xy = [tuple(p[:2]) for p in pts if p[2] >= 0.2]
    if len(set(xy)) != len(xy):
        return "coincident"
    if not related(base["event"]["dets"][0], alt["event"]["dets"][0])["duplicate"]:
        return "identity"
    return "accepted"


def output(dec, feedback):
    main = dec["main"]
    if dec["reason"] != "accepted":
        return main
    alt = dec["retry"]
    if feedback:
        return alt
    # Keep the unmodified track, including the original Kalman measurement.
    out = deepcopy(main)
    dst = out["obs"]["poses"][0]
    src = alt["obs"]["poses"][0]
    for field in ("points", "quality", "score"):
        dst[field] = src[field]
    out["meta"] = alt["meta"]
    return out


def choose(main, pre, img, shadow, kind):
    area, reason = target(main, shadow, kind)
    retry = None
    candidate = None
    if area is not None:
        candidate = fork(pre, Retry)
        candidate.area = area
        retry = snapshot(candidate, img, [], main["meta"]["detector_digest"])
        reason = judge(main, retry)
    return {"main": main, "retry": retry, "reason": reason, "area": area}, candidate


def collect(idx, net, sid, n):
    check(sid in IDS, "Outside six Validation clips")
    orig = ScaleReplay(net, False)
    control = init(net)
    active = {}
    base = read(prev.RUN / "capture" / (sid + ".json"))
    check(base["sid"] == sid and base["split"] == "validation", "Prior identity")
    frames = []
    for (img, ref), past in zip(paired(idx, sid, n), base["frames"][:n], strict=True):
        check(
            ref["fid"] == past["fid"] and ref["bgr_sha256"] == past["bgr_sha256"],
            "Baseline alignment",
        )
        shadow = predict_original(orig)
        # Both proposals are fixed before the original tracker sees this frame's detections.
        oo, om = orig.observe(img)
        check(
            oo == ref["arms"]["current"]
            and om == ref["meta"]["current"]
            and orig.yolo == ref["yolo"]
            and shadow["proposals"]
            == [
                {k: p[k] for k in ("id", "age", "confirmed", "raw", "clip", "pad")}
                for p in om["proposals"]
            ],
            "Original replay",
        )
        initial = fork(control)
        base_step = snapshot(control, img, ref["yolo"], om["detector_digest"])
        check(
            base_step["obs"] == past["arms"]["associate"]
            and base_step["meta"] == past["meta"]["associate"]
            and base_step["event"] == past["events"]["associate"],
            "Control replay",
        )
        # Readout shares the control. Feedback branches separate at their first accepted update.
        states = {"control": base_step}
        attempts = {}
        for kind in ("local", "parallel"):
            d, c = choose(base_step, initial, img, shadow, kind)
            attempts[kind + "_readout"] = d
            if kind in active:
                state = active[kind]
                pre = fork(state)
                ordinary = snapshot(state, img, ref["yolo"], om["detector_digest"])
                states[kind] = ordinary
                d, c = choose(ordinary, pre, img, shadow, kind)
            if d["reason"] == "accepted":
                active[kind] = c
            attempts[kind + "_feedback"] = d
        row = {z: ref[z] for z in ("fid", "ms", "estimated", "bgr_sha256", "yolo")}
        row.update(shadow=shadow, states=states, policies={})
        for k, d in attempts.items():
            which = (
                k.split("_")[0]
                if k.endswith("_feedback") and k.split("_")[0] in states
                else "control"
            )
            check(d["main"] is states[which], "Policy routing")
            row["policies"][k] = dict(state=which, **{z: d[z] for z in ("reason", "area", "retry")})
        frames.append(row)
    check(orig.model.forward_verified and control.model.forward_verified, "Missing strict forwards")
    return frames


def run(mode):
    check(mode in ("pilot", "capture"), "Unknown mode")
    dest = RUN / mode
    check(not dest.exists(), "Existing observation set")
    idx = locked()
    pin = sha256(RUN / "lock.json")
    if mode == "capture":
        pilot = read(RUN / "pilot/verified.json")
        check(
            pilot["lock"] == pin and set(pilot["counts"]) == set(PILOT) and pilot["passed"],
            "Pilot missing",
        )
        verify_files(pilot["files"])
    dest.mkdir(exist_ok=False)
    net = backend(idx, dest)
    counts = {}
    for sid, n in (PILOT if mode == "pilot" else dict.fromkeys(IDS)).items():
        rows = collect(idx, net, sid, n)
        if mode == "capture" and sid in PILOT:
            check(
                rows[: PILOT[sid]] == read(RUN / "pilot" / (sid + ".json"))["frames"],
                "Pilot mismatch",
            )
        counts[sid] = {"frames": len(rows)}
        for k in ARMS:
            decisions = [f["policies"][k] for f in rows]
            counts[sid][k] = {
                "attempted": sum(x["retry"] is not None for x in decisions),
                "accepted": sum(x["reason"] == "accepted" for x in decisions),
            }
        print(sid, counts[sid], flush=True)
        save(
            dest / (sid + ".json"),
            {
                "sid": sid,
                "split": "validation",
                "lock": pin,
                "source_hash": idx["sequences"][sid]["source_hash"],
                "frames": rows,
            },
        )
    check(
        sum(x["frames"] for x in counts.values())
        == (sum(PILOT.values()) if mode == "pilot" else 791),
        "Wrong length",
    )
    check(
        all(counts["fall-09"][k]["attempted"] > 0 for k in ARMS),
        "No crop attempts",
    )
    save(
        dest / "verified.json",
        {"lock": pin, "passed": True, "counts": counts, "files": hashes(dest.glob("*.json"))},
    )


if __name__ == "__main__":
    check(len(sys.argv) == 2, "Expected lock, pilot or capture")
    if sys.argv[1] == "lock":
        lock()
    else:
        run(sys.argv[1])

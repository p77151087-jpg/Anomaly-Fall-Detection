"""Technical repair only. Resume normal ScaleReplay after a successful one-frame retry."""

import sys
from datetime import UTC, datetime
from pathlib import Path

from fall_detect.io_utils import fingerprint, sha256
from scripts.predictive_ae.protocol import check, hashes, read, save, verify_files

from .capture import (
    ARMS,
    IDS,
    PILOT,
    RUN,
    SRC,
    ScaleReplay,
    backend,
    choose,
    fork,
    init,
    paired,
    predict_original,
    prev,
    snapshot,
)
from .capture import locked as original_locked

LOCK = RUN / "repair-lock.json"
TEST = Path("tests/test_adaptive_feedback.py")
FIRST = "134e2bd137fc56ad5e2d3c50610d8f9755677258c05526f617d5f99650b142e4"


def resume(candidate):
    # The accepted tracker and refreshed reference survive, not the temporary crop override.
    return fork(candidate, ScaleReplay)


def lock():
    check(
        not LOCK.exists() and not (RUN / "pilot_v2").exists() and not (RUN / "capture").exists(),
        "Repair exists",
    )
    original_locked()
    check(
        sha256(RUN / "lock.json") == FIRST
        and [p.name for p in (RUN / "pilot").iterdir()] == ["weights.json"],
        "First attempt changed",
    )
    src = hashes([SRC / "execute.py", TEST, RUN / "lock.json", RUN / "pilot/weights.json"])
    spec = read(RUN / "lock.json")
    save(
        LOCK,
        dict(
            **{k: spec[k] for k in ("source", "split", "arms", "pilot", "rule", "protected")},
            program=src,
            utc=datetime.now(UTC).isoformat(),
            initial=FIRST,
            failed="pilot. ContractError Retry must be track only. Retry instance reused for next frame. No clip committed.",
            change="Resume standard ScaleReplay via cloned accepted tracker and reference on next frame. No rule changes.",
            recipe={k: fingerprint([spec["recipe"][k], src]) for k in ARMS},
        ),
    )
    print("Repair locked", sha256(LOCK), flush=True)


def locked():
    idx = original_locked()
    cfg = read(LOCK)
    verify_files(cfg["program"])
    old = read(RUN / "lock.json")
    check(
        cfg["initial"] == FIRST == sha256(RUN / "lock.json")
        and all(
            cfg[k] == old[k] for k in ("source", "split", "arms", "rule", "pilot", "protected")
        ),
        "Repair drift",
    )
    return idx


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
                active[kind] = resume(c)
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
    check(mode in ("pilot_v2", "capture"), "Unknown mode")
    dest = RUN / mode
    check(not dest.exists(), "Existing observation set")
    idx = locked()
    pin = sha256(LOCK)
    if mode == "capture":
        pilot = read(RUN / "pilot_v2/verified.json")
        check(
            pilot["lock"] == pin and set(pilot["counts"]) == set(PILOT) and pilot["passed"],
            "Pilot missing",
        )
        verify_files(pilot["files"])
    dest.mkdir(exist_ok=False)
    net = backend(idx, dest)
    counts = {}
    for sid, n in (PILOT if mode == "pilot_v2" else dict.fromkeys(IDS)).items():
        rows = collect(idx, net, sid, n)
        if mode == "capture" and sid in PILOT:
            check(
                rows[: PILOT[sid]] == read(RUN / "pilot_v2" / (sid + ".json"))["frames"],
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
        == (sum(PILOT.values()) if mode == "pilot_v2" else 791),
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
    check(len(sys.argv) == 2, "Expected lock, pilot_v2 or capture")
    if sys.argv[1] == "lock":
        lock()
    else:
        run(sys.argv[1])

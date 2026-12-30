"""Bounded duplicate-birth and current-frame association controls. No demo edits."""

import sys
from datetime import UTC, datetime
from math import dist
from pathlib import Path

from fall_detect.io_utils import fingerprint, sha256
from scripts.predictive_ae.protocol import check, hashes, read, save, verify_files
from scripts.track_boundary.capture import ObserveTracker
from scripts.track_boundary.measure import iou
from scripts.track_scale.capture import ScaleReplay

from .observe import BASE, DOC, IDS, OUT, RUN, SRC, backend, before, paired, scale, scope

ARMS = ("suppress", "associate")
PILOT = {"fall-09": 170, "fall-18": 52, "fall-30": 60, "fall-19": 56, "adl-35": 5}
PLAN = Path("docs/ur-track-association-20261222-plan.md")
PROBE = RUN / "observation"
OBS_PIN = "970340606c040fb3c3d9956e1c230a442c89074ddbcbc4bb0f3021be7dd521f7"
RULE = {
    "track_iou": 0.3,
    "pair_iou": 0.5,
    "min_score": 0.4,
    "min_conf": 0.2,
    "min_near": 3,
    "near_fraction": 0.1,
    "core": [1, 2, 7, 8],
}


def preflight():
    idx = scope()
    check(sha256(PROBE / "verified.json") == OBS_PIN, "Observation changed")
    verify_files(read(PROBE / "verified.json")["files"])
    verify_files(read(PROBE / "scope.json")["program"])
    return idx


def lock():
    check(
        not (RUN / "lock.json").exists() and not DOC.exists() and not OUT.exists(), "Existing study"
    )
    idx = preflight()
    old = read(scale.RUN / "lock.json")
    src = hashes(
        [
            SRC / "__init__.py",
            SRC / "observe.py",
            SRC / "capture.py",
            PLAN,
            Path("tests/test_track_association.py"),
            BASE,
            PROBE / "verified.json",
            scale.RUN / "lock.json",
        ]
    )
    spec = {
        "id": RUN.name,
        "utc": datetime.now(UTC).isoformat(),
        "program": src,
        "source": old["source"],
        "split": idx["split_manifest"]["split_hash"],
        "pilot": PILOT,
        "protected": old["protected"] + len(read(BASE)),
        "controls": {k: old["recipe"][k] for k in ("current", "scale")},
        "rule": RULE,
        "recipe": {k: fingerprint([src, RULE, k, old["recipe"]["scale"]]) for k in ARMS},
        "disallowed": ["test_data", "fit", "calibration", "scoring", "deploy"],
    }
    DOC.mkdir(exist_ok=False)
    OUT.mkdir(exist_ok=False)
    save(RUN / "lock.json", spec)
    print("Locked", sha256(RUN / "lock.json"), spec["protected"], flush=True)


def locked():
    idx = preflight()
    s = read(RUN / "lock.json")
    verify_files(s["program"])
    check(
        s["pilot"] == PILOT
        and s["source"] == read(scale.RUN / "lock.json")["source"]
        and s["split"] == idx["split_manifest"]["split_hash"]
        and s["rule"] == RULE,
        "Lock mismatch",
    )
    return idx


def clear(p):
    x, y, c = p
    return c >= RULE["min_conf"] and 0 <= x < 640 and 0 <= y < 480


def related(a, b):
    threshold = min(dist(d["box"][:2], d["box"][2:]) for d in (a, b)) * RULE["near_fraction"]
    overlap = iou(a["box"], b["box"])
    common = [
        i
        for i, (p, q) in enumerate(zip(a["points"], b["points"], strict=True))
        if clear(p) and clear(q)
    ]
    near = [i for i in common if dist(a["points"][i][:2], b["points"][i][:2]) <= threshold]
    duplicate = (
        overlap >= RULE["pair_iou"]
        and len(near) >= RULE["min_near"]
        and 2 * len(near) > len(common)
        and any(i in RULE["core"] for i in near)
    )
    return {
        "pair_iou": overlap,
        "tolerance": threshold,
        "common": common,
        "near": near,
        "duplicate": duplicate,
    }


def resolve(event, mode):
    check(mode in ARMS, "Invalid control")
    candidates = event["dets"]
    matches = dict(event["matched"])
    decisions = []
    for j in event["unmatched"]:
        b = candidates[j]
        if b["score"] < RULE["min_score"]:
            continue
        eligible = [
            n for n, t in enumerate(event["tracks"]) if iou(t["box"], b["box"]) >= RULE["track_iou"]
        ]
        if len(eligible) != 1:
            continue
        i = eligible[0]
        t = event["tracks"][i]
        if not t["confirmed"] or t["age"] != 1 or i not in matches:
            continue
        a = matches[i]
        pair = related(candidates[a], b)
        if not pair["duplicate"]:
            continue

        def rank(d, track=t):
            return (sum(clear(p) for p in d["points"]), d["score"], iou(track["box"], d["box"]))

        original, other = rank(candidates[a]), rank(b)
        replace = mode == "associate" and other > original
        decisions.append(
            dict(
                **pair,
                track_index=i,
                track=t["id"],
                original=a,
                competitor=j,
                original_rank=list(original),
                competitor_rank=list(other),
                keep=j if replace else a,
                drop=a if replace else j,
                swapped=replace,
            )
        )
    return [
        d for d in decisions if sum(v["track_index"] == d["track_index"] for v in decisions) == 1
    ]


def same_match(event, decisions, actual, kept):
    expected = dict(event["matched"])
    for d in decisions:
        expected[d["track_index"]] = d["keep"]
    m, lost, new = actual
    return (
        expected == {int(i): kept[j] for i, j in m}
        and set(event["lost"]) == set(lost)
        and set(event["unmatched"]) - {d["competitor"] for d in decisions} == {kept[j] for j in new}
    )


class ControlledTracker(ObserveTracker):
    def __init__(self, state, mode):
        super().__init__(state)
        self.mode = mode
        check(state.max_iou_dist == 0.7 and state.n_init == 3, "Tracker threshold drift")

    def update(self, dets):
        self.accepted = len(dets)  # count after pose NMS, before any association filter
        event = before(self.state, dets)
        decisions = resolve(event, self.mode)
        kept = [j for j in range(len(dets)) if j not in {d["drop"] for d in decisions}]
        actual = self.state._match([dets[j] for j in kept])
        fallback = not same_match(event, decisions, actual, kept)
        if fallback:
            kept = list(range(len(dets)))
            actual = self.state._match(dets)
        self.event = dict(
            **event,
            decisions=decisions,
            fallback=fallback,
            kept=kept,
            final=[[int(i), kept[j]] for i, j in actual[0]],
            births=[kept[j] for j in actual[2] if dets[kept[j]].confidence >= 0.4],
        )
        self.state.update([dets[j] for j in kept])


def collect(idx, net, sid, n):
    check(sid in IDS, "Outside fixed selection")
    baseline = read(PROBE / (sid + ".json"))["frames"][:n]
    replays = {}
    for k in ARMS:
        rep = ScaleReplay(net, True)
        rep.model.tracker = ControlledTracker(rep.model.tracker.state, k)
        replays[k] = rep
    same = {k: True for k in ARMS}
    frames = []
    for (img, ref), base in zip(paired(idx, sid, n), baseline, strict=True):
        check(
            img.source_frame_id == base["fid"] and base["bgr_sha256"] == ref["bgr_sha256"],
            "Observation identity",
        )
        arms, meta, events = {}, {}, {}
        for k, replay in replays.items():
            obs, m = replay.observe(img)
            event = replay.model.tracker.event
            check(
                replay.yolo == ref["yolo"]
                and m["detector_digest"] == ref["meta"]["scale"]["detector_digest"],
                "Changed detector",
            )
            if same[k]:
                check(
                    m == ref["meta"]["scale"]
                    and all(
                        event[z] == base[z]
                        for z in ("tracks", "dets", "matched", "lost", "unmatched")
                    ),
                    "Unexpected pre-intervention change",
                )
                if event["decisions"] and not event["fallback"]:
                    same[k] = False
                else:
                    check(obs == ref["arms"]["scale"], "No-op drift")
            arms[k], meta[k], events[k] = obs, m, event
        frames.append(
            {
                **{z: ref[z] for z in ("fid", "ms", "estimated", "bgr_sha256", "yolo")},
                "arms": arms,
                "meta": meta,
                "events": events,
            }
        )
    check(all(rep.model.forward_verified for rep in replays.values()), "Missing forward")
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
            events = [row["events"][k] for row in rows]
            counts[sid][k] = {
                "actions": sum(len(ev["decisions"]) for ev in events if not ev["fallback"]),
                "swaps": sum(
                    d["swapped"] for ev in events if not ev["fallback"] for d in ev["decisions"]
                ),
                "fallback": sum(ev["fallback"] for ev in events),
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
        counts["fall-09"]["suppress"]["actions"] > 0
        and counts["fall-09"]["associate"]["swaps"] > 0,
        "Required operations not observed",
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

"""Independent pixel, tracking, pose-selection, quality and clock replay. No neural inference."""

import math
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from fall_detect.io_utils import sha256
from fall_detect.models.weights import import_upstream
from fall_detect.skeleton.preprocessing import HUMAN13_NAMES
from scripts.predictive_ae.protocol import check, hashes, read, save, table, verify_files
from scripts.sample_pose.audit import validate_grid
from scripts.track_association.audit import check_crops, overlap, replay
from scripts.track_association.observe import paired, scale
from scripts.track_scale.audit import check_reference, input_digests

from .capture import ARMS, DOC, IDS, OUT, PILOT, PLAN, RUN, SRC, prev
from .execute import LOCK, TEST, locked
from .gallery import DIMS, FPS, MARKS, ORDER, POS, VIDEO, VIEW, panel
from .measure import ALL, PIN, data
from .viewer import content

MANIFEST = DOC / "delivery.json"
REPORT = Path("docs/ur-adaptive-crop-20261222.md")
INPUTS = OUT / "window-inputs.csv"
AUDIT = DOC / "audit.json"


def one(x):
    obs, ev = x["obs"], x["event"]
    if len(ev["tracks"]) != 1 or len(ev["dets"]) != 1 or ev["fallback"]:
        return False
    t = ev["tracks"][0]
    return (
        t["confirmed"]
        and t["age"] == 1
        and ev["final"] == [[0, 0]]
        and obs["tracks"] == [[t["id"], True, 0]]
        and len(obs["poses"]) == 1
        and obs["poses"][0]["id"] == t["id"]
    )


def allowed(main, shadow, k):
    pp = main["meta"]["proposals"]
    if not one(main) or len(main["obs"]["crops"]) != 1 or len(pp) != 1:
        return None
    p = pp[0]
    if p["clip"] == p["search"] or not p["confirmed"] or p["age"] != 1:
        return None
    if sum(c >= 0.2 for _, _, c in main["obs"]["poses"][0]["points"]) >= 9:
        return None
    if k.startswith("local_"):
        return p["clip"]
    if shadow["count"] != 1 or len(shadow["proposals"]) != 1:
        return None
    other = shadow["proposals"][0]
    if other["confirmed"] and other["age"] == 1 and overlap(other["clip"], p["clip"]) >= 0.5:
        return other["clip"]
    return None


def classify(main, alt):
    if not one(alt):
        return "unmatched"
    a, b = [s["event"]["dets"][0] for s in (main, alt)]
    pts = np.array([a["points"], b["points"]])
    xy = pts[:, :, :2]
    rel = pts[:, :, 2] >= 0.2
    visible = rel & (xy >= 0).all(2) & (xy < [640, 480]).all(2)
    if int(visible[1].sum()) < 9:
        return "low_visibility"
    if len(np.unique(xy[1, rel[1]], axis=0)) != int(rel[1].sum()):
        return "coincident"
    shared = visible.all(0)
    threshold = min(np.linalg.norm(np.subtract(x["box"][:2], x["box"][2:])) for x in (a, b)) / 10
    near = shared & (np.linalg.norm(xy[0] - xy[1], axis=1) <= threshold)
    if (
        overlap(a["box"], b["box"]) < 0.5
        or near.sum() < max(3, shared.sum() // 2 + 1)
        or not near[[1, 2, 7, 8]].any()
    ):
        return "identity"
    return "accepted"


def track_step(tracker, step, csv=None):
    ev = step["event"]
    sig = lambda pairs: "|".join(f"{ev['tracks'][i]['id']}={j}" for i, j in pairs)
    proposed = {
        "original": sig(ev["matched"]),
        "final": sig(ev["final"]),
        "births": "|".join(map(str, ev["births"])),
        "unmatched": "|".join(map(str, ev["unmatched"])),
        "post_nms": str(len(ev["dets"])),
        "actions": str(len(ev["decisions"])),
        "swaps": str(sum(d["swapped"] for d in ev["decisions"])),
        "fallback": "0",
    }
    if csv is not None:
        check(all(csv[j] == v for j, v in proposed.items()), "CSV associations")
    replay(
        tracker,
        "associate",
        {"events": {"associate": ev}, "arms": {"associate": step["obs"]}},
        proposed,
    )
    return tracker


def verify_frame(sid, f, j, rows, tracker, opts, img, logs, choices, counts, active):
    expected = [
        {a: p[a] for a in ("id", "confirmed", "age", "raw", "clip", "pad")}
        for p in f["meta"]["current"]["proposals"]
    ]
    check(
        f["shadow"]
        == {
            "count": len(rows[j - 1]["arms"]["current"]["tracks"]) if j else 0,
            "proposals": expected,
        },
        "Shadow pre-state",
    )
    check(set(f["states"]) == {"control", *active}, "Unexpected state share")
    fid = j + 1
    for path, main in f["states"].items():
        branch = "associate" if path == "control" else path + "_feedback"
        meta = main["meta"]
        n = len(f["yolo"])
        check(
            main["obs"]["crops"][:n] == f["arms"]["current"]["crops"][:n]
            and meta["detector_digest"] == f["meta"]["current"]["detector_digest"],
            "Detector inputs",
        )
        for p in meta["proposals"]:
            check_reference(p, fid, rows[:j], branch)
        if any(p["clip"] != p["search"] for p in meta["proposals"]):
            check_crops(img, opts, main["obs"], meta, n)
            counts["protected_crop"] += 1
        else:
            check(meta["base_digest"] == meta["actual_digest"], "Unexpected pixels")
    ctrl = f["states"]["control"]
    for k in ("associate", *ARMS):
        main = ctrl
        feedback = k.endswith("_feedback")
        keep = False
        pre = tracker[k]
        retry = None
        if k in ARMS:
            d = f["policies"][k]
            path = k.split("_")[0] if feedback else ""
            check(d["state"] == (path if path in active else "control"), "Unexpected routing")
            main = f["states"][d["state"]]
            area = allowed(main, f["shadow"], k)
            retry = d["retry"]
            check(
                d["area"] == area and (area is None) == (retry is None), "Unexpected intervention"
            )
            if retry is not None:
                check(
                    retry["event"]["tracks"] == main["event"]["tracks"]
                    and retry["obs"]["crops"] == main["obs"]["crops"]
                    and retry["meta"]["base_digest"] == main["meta"]["base_digest"]
                    and retry["meta"]["proposals"][0]["search"] == area,
                    "Retry pre-state",
                )
                check_crops(img, opts, retry["obs"], retry["meta"], 0)
                reason = classify(main, retry)
                rec = choices.pop((sid, k, fid))
                check(
                    reason == d["reason"] == rec["reason"]
                    and int(rec["accepted"]) == (reason == "accepted"),
                    "Quality decision",
                )
                for label, step in (("base", main), ("retry", retry)):
                    poses = step["obs"]["poses"]
                    pts = poses[0]["points"] if len(poses) == 1 else []
                    check(
                        int(rec[label + "_inside"])
                        == sum(c >= 0.2 and 0 <= x < 640 and 0 <= y < 480 for x, y, c in pts)
                        and int(rec[label + "_confidence_count"])
                        == sum(c >= 0.2 for _, _, c in pts),
                        "Candidate counts",
                    )
                    if pts:
                        check(
                            pts[5][2] == float(rec[label + "_wrist"])
                            and pts[11][2] == float(rec[label + "_ankle"]),
                            "Joint scores",
                        )
                keep = reason == "accepted"
                counts["retry"] += 1
                counts["accepted"] += int(keep)
                alternative = track_step(
                    deepcopy(pre), retry, logs[sid, k, fid] if feedback and keep else None
                )
                if keep and feedback:
                    active.add(path)
            else:
                check(d["reason"] != "accepted", "Fabricated selection")
        use_retry = feedback and keep
        normal = track_step(pre, main, None if use_retry else logs[sid, k, fid])
        tracker[k] = alternative if use_retry else normal
        chosen = retry if keep else main
        state = retry if use_retry else main
        check(
            f["meta"][k] == chosen["meta"]
            and f["events"][k] == state["event"]
            and f["arms"][k]["tracks"] == state["obs"]["tracks"],
            "Feedback policy",
        )
        for pose, observed, actual in zip(
            f["arms"][k]["poses"], chosen["obs"]["poses"], state["obs"]["poses"], strict=True
        ):
            check(
                pose["box"] == actual["box"]
                and all(pose[q] == observed[q] for q in ("id", "points", "quality", "score"))
                and (pose["quality"] == "valid")
                == (sum(c >= 0.2 for _, _, c in pose["points"]) >= 9),
                "Whole pose or confidence",
            )
        counts["main"] += 1


def check_video(video, frame, sid, f):
    ok, bgr = video.read()
    check(ok and bgr.shape[:2] == DIMS[::-1], "Video decode")
    diff = []
    for left, k in zip(POS, ORDER, strict=True):
        expected = cv2.cvtColor(np.asarray(panel(frame.image_bgr, f, k)), cv2.COLOR_RGB2BGR)
        diff.append(cv2.absdiff(bgr[138:522, left : left + 512], expected).mean())
    if f["fid"] in MARKS[sid]:
        img = Image.open(VIEW / f"{sid}-{f['fid']:03d}.png")
        check(
            cv2.absdiff(bgr, cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)).mean() < 8,
            "Screenshot",
        )
    check(max(diff) < 8, "Video panel drift")
    return float(max(diff))


def check_sources():
    idx = locked()
    spec = read(LOCK)
    initial = read(RUN / "lock.json")
    check(
        sha256(LOCK) == PIN
        and len(set(spec["recipe"].values()) | {initial["control"], initial["original"]}) == 6,
        "Lock changed",
    )
    for mode in ("pilot_v2", "capture"):
        cert = read(RUN / mode / "verified.json")
        check(
            cert["lock"] == PIN
            and cert["passed"]
            and set(cert["counts"]) == set(PILOT if mode == "pilot_v2" else IDS),
            "Invalid stage",
        )
        verify_files(cert["files"])
        reports = read(RUN / mode / "weights.json")["reports"]
        check(
            reports == read(scale.RUN / "capture/weights.json")["reports"]
            and all(v["strict"] for v in reports.values()),
            "Strict weights",
        )
    for name in ("measure", "gallery"):
        verify_files(read(OUT / (name + ".json"))["files"])
    check((VIEW / "index.html").read_text(encoding="utf8") == content(), "Viewer content")
    ui = read(DOC / "ui-check.json")
    check(
        ui["offline"]
        and ui["playback"]
        and not ui["errors"]
        and ui["hits"] == [[s, n] for s in IDS for n in MARKS[s]],
        "UI coverage",
    )
    risk = ET.parse(DOC / "risk-final.xml").find("testsuite")
    check(
        int(risk.get("tests")) == 155
        and all(int(risk.get(k)) == 0 for k in ("skipped", "errors", "failures")),
        "Risk tests",
    )
    return idx, spec, cert


def annotate(rows):
    refs = [x for x in table(scale.OUT / "human.csv") if x["arm"] == "current"]
    entries = table(OUT / "human.csv")
    check(len(refs) == 13 and len(entries) == 78, "Human controls")
    for x in entries:
        (r,) = [v for v in refs if all(v[g] == x[g] for g in ("group", "fid", "joint"))]
        (p,) = rows[int(x["fid"]) - 1]["arms"][x["arm"]]["poses"]
        xy = p["points"][HUMAN13_NAMES.index(x["joint"])][:2]
        d = math.dist(xy, [float(r["reviewed_x"]), float(r["reviewed_y"])])
        check(
            abs(d - float(x["distance_px"])) < 1e-8 and abs(d - float(r["distance_px"])) < 1e-6,
            "Changed human distance",
        )


def inspect_clip(sid, rows, tables, history, digests):
    def select(n, k):
        return [v for v in tables[n] if v["sid"] == sid and v["arm"] == k]

    valid = {}
    good = {}
    details = {}
    inputs = {}
    for k in ALL:
        ticks = select("samples", k)
        ends = select("endpoints", k)
        raw = select("frames", k)
        legal = validate_grid(sid, k, rows, ticks, ends, raw)
        h = input_digests(sid, k, rows, ticks, history)
        digests.extend(h)
        inputs[k] = {
            (x["tick"], x["track"]): (x["observed"], x["position"], x["motion"]) for x in h
        }
        (clip,) = select("clips", k)
        (tr,) = select("tracking", k)
        valid[k] = {i + 29 for i, v in enumerate(legal) if v}
        good[k] = {int(x["tick"]) for x in ends if int(x["valid_good"])}
        check(
            len(h) == sum(legal) == int(clip["valid"])
            and len(good[k]) == int(clip["valid_with_good_now"])
            and all(
                sum(int(x[z]) for x in raw) == int(clip[z])
                for z in ("good", "inside_good", "actions", "swaps", "offscreen_reliable")
            ),
            "Clip count",
        )
        for f, x in zip(rows, raw, strict=True):
            pts = [p["points"] for p in f["arms"][k]["poses"]]
            vis = [
                [z[:2] for z in p if z[2] >= 0.2 and 0 <= z[0] < 640 and 0 <= z[1] < 480]
                for p in pts
            ]
            clear = [[tuple(z[:2]) for z in p if z[2] >= 0.2] for p in pts]
            check(
                sum(len(p) for p in clear) - sum(len(p) for p in vis)
                == int(x["offscreen_reliable"])
                and int(x["inside_good"]) == any(len(p) >= 9 for p in vis)
                and int(x["collisions"])
                == sum(len(p) >= 9 and len(set(p)) < len(p) for p in clear),
                "Visibility",
            )
            check(
                int(x["tracks"]) == len(pts)
                and [len(p) for p in vis]
                == [int(y.split(":")[1]) for y in x["visible_by_track"].split("|") if y],
                "Track lengths",
            )
        trks = [f["arms"][k]["tracks"] for f in rows]
        multi = [i for i, t in enumerate(trks, 1) if sum(c and age == 0 for _, c, age in t) > 1]
        live = [i for i, t in enumerate(trks, 1) if len(t) > 1]
        concurrent = [i for i, t in enumerate(trks, 1) if sum(age == 0 for _, _, age in t) > 1]
        gaps = [i for i, t in enumerate(trks, 1) if i >= 3 and [1, True, 0] not in t]
        ser = lambda a: "|".join(map(str, sorted(a)))
        check(
            ser(multi) == tr["fresh_confirmed_fids"]
            and ser(live) == tr["live_multiple_fids"]
            and ser(concurrent) == tr["fresh_including_tentative_fids"]
            and len(multi) == int(clip["multi"]),
            "Duplicate counts",
        )
        details[k] = {
            "valid": len(valid[k]),
            "valid_good": len(good[k]),
            "multi": multi,
            "main_gaps": gaps,
            "active_including_tentative": concurrent,
        }

        if k in ARMS:
            (d,) = select("deltas", k)
            both = inputs["associate"].keys() & inputs[k].keys()
            changed = {q[0] for q in both if inputs[k][q] != inputs["associate"][q]}
            check(
                len(both) == int(d["common"]) and len(both) - len(changed) == int(d["same"]),
                "Preservation",
            )
            sets = {
                "added": valid[k] - valid["associate"],
                "lost": valid["associate"] - valid[k],
                "lost_original": valid["current"] - valid[k],
                "added_now": good[k] - good["associate"],
                "lost_now": good["associate"] - good[k],
                "lost_original_now": good["current"] - good[k],
                "retained_gain": (valid["associate"] - valid["current"]) & valid[k],
                "changed": changed,
                "main_gaps": gaps,
            }
            check(all(ser(v) == d[q] for q, v in sets.items()), "Delta")
            if sid != "fall-09":
                check(
                    inputs[k] == inputs["associate"]
                    and all(
                        f["arms"][k] == f["arms"]["associate"]
                        and f["meta"][k] == f["meta"]["associate"]
                        for f in rows
                    ),
                    "Control changed",
                )
            else:
                check(
                    not multi
                    and not gaps
                    and valid[k] == set(range(31, 185))
                    and sets["added"] == set(range(154, 175))
                    and 150 in good[k],
                    "Target",
                )
                check(
                    sets["lost_now"] == ({152} if k == "parallel_feedback" else set())
                    and concurrent == ([166, 167] if k == "parallel_feedback" else [166]),
                    "Guard",
                )
            if sid in ("fall-18", "fall-30"):
                check(
                    sets["retained_gain"]
                    == ({47, 48, 49} if sid == "fall-18" else set(range(57, 70))),
                    "Retention",
                )
            details[k]["same"] = int(d["same"])
        if sid == "fall-09":
            focused = select("focus", k)
            check(len(focused) == 32, "Focus range")
            for index, u in enumerate(focused, 145):
                sample = ticks[index - 29 : index + 1]
                weak = [int(x["tick"]) for x in sample if int(x["good"]) == 0]
                check(
                    index == int(u["tick"])
                    and int(u["seen"]) == 30
                    and 30 - len(weak) == int(u["good"])
                    and ser(weak) == u["low_ticks"]
                    and int(u["valid"]) == (index in valid[k])
                    and int(u["valid_good"]) == (index in good[k]),
                    "Focus",
                )
                if 154 <= index <= 174:
                    check(
                        int(u["good"])
                        == (
                            23
                            if k in ("current", "associate")
                            else 25
                            if k.startswith("local")
                            else 24
                        ),
                        "Quality count",
                    )
            if k == "local_readout":
                check(
                    [int(x["visible_best"]) for x in raw[148:150]] == [9, 9]
                    and good[k] & set(range(154, 175)) == set(range(155, 175)),
                    "Quality recovery",
                )
        for x in select("intervals", k):
            key = "ms" if x["axis"] == "clock_ms" else "source"
            inside = [v for v in ends if float(x["start"]) <= float(v[key]) <= float(x["end"])]
            check(
                len(inside) == int(x["scheduled"])
                and all(
                    sum(int(v[a]) for v in inside) == int(x[a]) for a in ("valid", "valid_good")
                ),
                "Interval",
            )
        for x, y in zip(ends, [z for z in tables["comparison"] if z["sid"] == sid], strict=True):
            check(
                all(x[a] == y[a] for a in ("ms", "tick", "source"))
                and all(x[a] == y[k + "_" + a] for a in ("valid", "valid_good", "status")),
                "Comparison",
            )

    return details


def audit():
    idx, spec, _cert = check_sources()
    torch.set_num_threads(1)
    import_upstream(idx["preparation_config"])
    from Track.Tracker import Tracker

    measured = read(OUT / "measure.json")
    tables = {
        n: table(OUT / (n + ".csv"))
        for n in (
            "frames",
            "endpoints",
            "samples",
            "history",
            "association",
            "selection",
            "tracking",
            "clips",
            "comparison",
            "deltas",
            "focus",
            "intervals",
        )
    }
    history = {(x["sid"], x["arm"], int(x["tick"]), int(x["track"])): x for x in tables["history"]}
    logs = {(x["sid"], x["arm"], int(x["fid"])): x for x in tables["association"]}
    choices = {(x["sid"], x["arm"], int(x["fid"])): x for x in tables["selection"]}
    check(
        len(logs) == len(tables["association"]) == 3955
        and len(choices) == len(tables["selection"])
        and len(history) == len(tables["history"]) == 3720,
        "Key uniqueness",
    )
    video = cv2.VideoCapture(str(VIDEO))
    check(video.isOpened() and video.get(cv2.CAP_PROP_FPS) == FPS, "Video")
    gallery = read(OUT / "gallery.json")
    details = {}
    errors = []
    counts = Counter()
    digests = []
    for sid in IDS:
        rows = data(sid)
        if sid in PILOT:
            check(
                read(RUN / "capture" / (sid + ".json"))["frames"][: PILOT[sid]]
                == read(RUN / "pilot_v2" / (sid + ".json"))["frames"],
                "Pilot drift",
            )
        check(len(errors) == gallery["offsets"][sid], "Video alignment")
        tracker = {k: Tracker(n_init=3, max_age=30) for k in ("associate", *ARMS)}
        active = set()
        for j, (f, (img, ref)) in enumerate(zip(rows, paired(idx, sid), strict=True)):
            check(
                f["bgr_sha256"] == ref["bgr_sha256"]
                and f["ms"] == ref["ms"]
                and f["fid"] == ref["fid"],
                "RGB",
            )
            verify_frame(
                sid,
                f,
                j,
                rows,
                tracker,
                idx["preparation_config"]["pose"],
                img,
                logs,
                choices,
                counts,
                active,
            )
            errors.append(check_video(video, img, sid, f))
        if sid == "fall-19":
            annotate(rows)
        details[sid] = inspect_clip(sid, rows, tables, history, digests)
        print(sid, "checked", flush=True)
    check(len(errors) == 791 and not video.read()[0] and not history and not choices, "Extra data")
    video.release()
    inputs = [{k: str(v) for k, v in x.items()} for x in digests]
    check(inputs == table(INPUTS), "Window digests")
    check(
        [v for v in inputs if v["arm"] in ("current", "associate")]
        == [
            v for v in table(prev.OUT / "window-inputs.csv") if v["arm"] in ("current", "associate")
        ],
        "Input baseline",
    )
    for k in ALL:
        ct = measured["totals"][k]
        check(
            all(
                sum(int(x[col]) for x in tables["clips"] if x["arm"] == k) == v
                for col, v in ct.items()
            )
            and (ct["scheduled"], ct["samples"], ct["rgb"]) == (620, 794, 791),
            "Denominators",
        )
    candidates = []
    for i, k in enumerate(ARMS):
        scores = measured["gates"][k]
        rank = [
            sum(v[k]["valid"] for v in details.values()),
            sum(v[k]["valid_good"] for v in details.values()),
            sum(v[k]["same"] for v in details.values()),
            -i,
        ]
        bad = {key for key, val in scores["checks"].items() if not val}
        check(
            rank == scores["rank"]
            and bad == ({"track", "protected"} if k == "parallel_feedback" else set())
            and scores["passed"] == (not bad),
            "Decision",
        )
        if not bad:
            candidates.append((rank, k))
    check(max(candidates)[1] == measured["expand"] == "local_readout", "Rank")
    return {
        "lock": PIN,
        "protected": spec["protected"],
        "tests": 155,
        "pilot": sum(PILOT.values()),
        "frames": len(errors),
        "frame_records": len(tables["frames"]),
        "replayed": dict(counts),
        "endpoints": len(tables["endpoints"]),
        "window_inputs": len(inputs),
        "max_panel_mae": round(max(errors), 4),
        "clips": details,
        "expand": measured["expand"],
    }


def files():
    paths = [
        REPORT,
        PLAN,
        Path("tests/test_adaptive_crop.py"),
        TEST,
    ]
    for directory in (RUN, OUT, DOC, SRC):
        paths.extend(
            p
            for p in directory.rglob("*")
            if p.is_file() and p != MANIFEST and "__pycache__" not in p.parts
        )
    return paths


def main():
    args = sys.argv[1:]
    check(
        args in ([], ["record"], ["seal"]),
        "Expected record, seal, or no arguments for verification",
    )
    if args == ["seal"]:
        check(
            not MANIFEST.exists()
            and all(
                p.is_file()
                for p in (
                    REPORT,
                    AUDIT,
                    INPUTS,
                    DOC / "current-progress.md",
                    DOC / "acceptance-results.md",
                )
            ),
            "Incomplete or already sealed",
        )
        save(MANIFEST, hashes(files()))
        print("Sealed", len(read(MANIFEST)), sha256(MANIFEST))
        return
    if not args:
        manifest = read(MANIFEST)
        check(set(manifest) == {p.as_posix() for p in files()}, "Delivery scope")
        verify_files(manifest)
    else:
        check(INPUTS.exists() and not AUDIT.exists() and not MANIFEST.exists(), "Cannot overwrite")

    result = audit()
    if args:
        save(AUDIT, result)
    else:
        check(result == read(AUDIT), "Audit mismatch")
        print(
            "Verified", len(manifest), "sealed files and", result["protected"], "prior references"
        )
    print(
        result["window_inputs"],
        "legal inputs",
        result["endpoints"],
        "endpoints",
        result["replayed"],
        result["expand"],
    )


if __name__ == "__main__":
    main()

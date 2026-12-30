"""Recheck geometry, identity, time, track histories, paired skeleton inputs and media."""

import hashlib
import math
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from PIL import Image

from fall_detect.io_utils import sha256
from fall_detect.skeleton.preprocessing import HUMAN13_NAMES, human_preprocess
from scripts.predictive_ae.protocol import check, csv_new, hashes, read, save, table, verify_files
from scripts.sample_pose.audit import validate_grid
from scripts.track_boundary.audit import crop_bounds

from .capture import ARMS, DOC, OUT, PILOT, PLAN, RUN, SRC, locked, prev, prior
from .gallery import DIMS, DUP, FPS, MARKS, ORDER, POS, VIDEO, VIEW, panel
from .measure import CONT, PIN_LOCK, data
from .viewer import content

REPORT = Path("docs/ur-track-scale-20261222.md")
MANIFEST = DOC / "delivery.json"
AUDIT = DOC / "audit.json"
INPUTS = OUT / "window-inputs.csv"


def check_reference(p, fid, history, arm):
    # Recover reference directly from past frames, without the replay's state cache.
    track = p["id"]
    ref = None
    for t in reversed(history[-30:]):
        past = t["arms"]["current" if arm == "single_step" else arm]
        if not any(i == track and confirmed for i, confirmed, _ in past["tracks"]):
            break
        found = next((q for q in past["poses"] if q["id"] == track), None)
        if (
            found
            and sum(c >= 0.2 and 0 <= x < 640 and 0 <= y < 480 for x, y, c in found["points"]) >= 9
        ):
            x, y, u, v = found["box"]
            ref = [t["fid"], u - x, v - y]
            break
    check(p["ref"] == ref, "Reference mismatch")
    x, y, u, v = p["raw"]
    check([max(x, 0), max(y, 0), min(u, 639), min(v, 479)] == p["clip"], "Raw clipping")
    rect = p["clip"]
    if arm != "current" and p["confirmed"] and ref and 2 <= fid - ref[0] <= 30:
        cx, cy = (u + x) / 2, (y + v) / 2
        w, h = max(u - x, ref[1]) / 2, max(v - y, ref[2]) / 2
        rect = [max(0, cx - w), max(0, cy - h), min(639, cx + w), min(479, cy + h)]
    check(np.allclose(rect, p["search"], atol=0.00007, rtol=0), "Unexpected center or floor")
    for field, base in (("before", p["clip"]), ("actual", p["search"])):
        check(
            np.allclose(p[field], crop_bounds(base, 479), atol=0.00008, rtol=0), "Context changed"
        )


def check_frame(sid, f, ref, history, props):
    fid = f["fid"]
    check(
        all(f[k] == ref[k] for k in ("fid", "estimated", "ms", "yolo", "bgr_sha256"))
        and f["arms"]["current"] == ref["arms"]["current"],
        "Baseline",
    )
    for k in ARMS:
        m = f["meta"][k]
        arm = f["arms"][k]
        n = len(f["yolo"])
        check(
            arm["crops"][:n] == ref["arms"]["current"]["crops"][:n]
            and m["detector_digest"] == ref["meta"]["current"]["detector_digest"],
            "Detector",
        )
        changed = False
        for p, rect in zip(m["proposals"], arm["crops"][n:], strict=True):
            check(rect == p["clip"] and p["age"] <= 30, "Changed NMS box")
            check_reference(p, fid, history, k)
            v = props.pop((sid, k, fid, p["id"]))
            for key in ("raw", "clip", "search", "before", "actual"):
                x, y, u, b = p[key]
                check(
                    [float(v[f"{key}_{a}"]) for a in ("x1", "y1", "x2", "y2", "w", "h")]
                    == [x, y, u, b, u - x, b - y],
                    "Proposal export",
                )
            check(int(v["protected"]) == (p["search"] != p["clip"]), "Intervention export")
            changed |= p["search"] != p["clip"]
        check(changed == (m["base_digest"] != m["actual_digest"]), "Unexpected tensor change")
        confirmed = {i for i, ok, age in arm["tracks"] if ok and age == 0}
        check(
            confirmed == {p["id"] for p in arm["poses"]} and len(confirmed) == len(arm["poses"]),
            "Not a fresh pose",
        )
    a, b = f["meta"]["current"], f["meta"]["single_step"]
    check(
        a["base_digest"] == b["base_digest"] == ref["meta"]["current"]["base_digest"]
        and [p["raw"] for p in a["proposals"]] == [p["raw"] for p in b["proposals"]],
        "Pre-state",
    )
    if a["actual_digest"] == b["actual_digest"]:
        check(f["arms"]["current"] == f["arms"]["single_step"], "Single-step baseline drift")


def geometry_checks(sid, rows, raw, summary):
    checks = {}
    for k in ARMS:
        for f, x in zip(rows, raw[k], strict=True):
            poses = f["arms"][k]["poses"]
            counts = []
            for p in poses:
                pts = p["points"]
                check(len(pts) == 13 and np.isfinite(pts).all(), "Non-finite skeleton")
                clear = sum(z >= 0.2 for _, _, z in pts)
                visible = sum(z >= 0.2 and 0 <= a < 640 and 0 <= b < 480 for a, b, z in pts)
                check((clear >= 9) == (p["quality"] == "valid"), "Confidence")
                counts.append((clear, visible))
            check(
                int(x["fid"]) == f["fid"]
                and len(poses) == int(x["tracks"])
                and any(a >= 9 for a, b in counts) == int(x["good"])
                and any(b >= 9 for a, b in counts) == int(x["inside_good"])
                and int(x["offscreen_reliable"]) == sum(a - b for a, b in counts),
                "Frame quality",
            )
        if sid in ("fall-18", "fall-19"):
            lo, hi = {"fall-18": (46, 52), "fall-19": (47, 61)}[sid]
            check(
                sum(int(x["inside_good"]) for x in raw[k][lo - 1 : hi]) == summary["focus"][sid][k],
                "Range",
            )
        if k in CONT:
            checks[k] = [f["fid"] for f in rows if len(f["arms"][k]["poses"]) > 1]
    return checks


def annotation_checks(rows, summary):
    refs = [v for v in table(prior.OUT / "human.csv") if v["arm"] == "current"]
    current = table(OUT / "human.csv")
    check(len(refs) == 13 and len(current) == 39, "Review count")
    groups = defaultdict(list)
    for r in refs:
        for arm in ARMS:
            (x,) = [
                v
                for v in current
                if v["arm"] == arm
                and all(v[k] == r[k] for k in ("fid", "group", "joint", "reviewed_x", "reviewed_y"))
            ]
            (pose,) = rows[int(x["fid"]) - 1]["arms"][arm]["poses"]
            px, py, q = pose["points"][HUMAN13_NAMES.index(x["joint"])]
            dist = math.hypot(px - float(x["reviewed_x"]), py - float(x["reviewed_y"]))
            check(
                abs(dist - float(x["distance_px"])) < 1e-8
                and abs(dist - float(r["distance_px"])) < 1e-5
                and float(x["confidence"]) == q,
                "Human distances",
            )
            groups[x["group"], arm].append(dist)
    for (g, k), v in groups.items():
        saved = summary["human"][g][k]
        check(len(v) == saved["n"] and abs(mean(v) - saved["mean_px"]) < 1e-8, "Mean distance")


def input_digests(sid, k, rows, ticks, history):
    seq = [int(t["source"]) for t in ticks]
    masked = []
    for i, frame in enumerate(seq):
        if i < 29:
            continue
        src = seq[i - 29 : i + 1]
        obs = [{p["id"]: p for p in rows[s - 1]["arms"][k]["poses"]} for s in src]
        for tid in sorted(set.union(*(set(x) for x in obs))):
            v = history.pop((sid, k, i, tid))
            present = [tid in x for x in obs]
            missing = [s for s, ok in zip(src, present, strict=True) if not ok]
            good = sum(tid in x and sum(c >= 0.2 for _, _, c in x[tid]["points"]) >= 9 for x in obs)
            valid = not missing and good >= 24
            check(
                v["missing_sources"] == "|".join(map(str, missing))
                and int(v["seen"]) == sum(present)
                and int(v["source"]) == frame
                and int(v["good"]) == good
                and int(v["valid"]) == valid,
                "Per-track history",
            )
            if valid:
                points = np.asarray([x[tid]["points"] for x in obs], np.float32)
                pos, motion = human_preprocess(
                    points, (640, 480), normalization="per_frame_isotropic"
                )
                digest = lambda x: hashlib.sha256(x.tobytes()).hexdigest()
                masked.append(
                    {
                        "sid": sid,
                        "arm": k,
                        "tick": i,
                        "source": frame,
                        "track": tid,
                        "observed": digest(points),
                        "position": digest(pos),
                        "motion": digest(motion),
                    }
                )
    return masked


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
    spec = read(RUN / "lock.json")
    check(
        sha256(RUN / "lock.json") == PIN_LOCK and len(set(spec["recipe"].values())) == 3,
        "Lock changed",
    )
    for mode in ("pilot", "capture"):
        cert = read(RUN / mode / "verified.json")
        check(
            cert["lock"] == PIN_LOCK
            and cert["passed"]
            and set(cert["counts"]) == set(PILOT if mode == "pilot" else prev.IDS),
            "Invalid stage",
        )
        verify_files(cert["files"])
        reports = read(RUN / mode / "weights.json")["reports"]
        check(
            reports == read(prior.RUN / "capture/weights.json")["reports"]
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
        and ui["hits"] == [[s, n] for s in prev.IDS for n in MARKS[s]],
        "UI coverage",
    )
    risk = ET.parse(DOC / "risk.xml").find("testsuite")
    check(
        int(risk.get("tests")) == 100
        and all(int(risk.get(k)) == 0 for k in ("skipped", "errors", "failures")),
        "Risk tests",
    )
    return idx, spec, cert


def audit():
    idx, spec, cert = check_sources()
    summary = read(OUT / "measure.json")
    tables = {
        n: table(OUT / (n + ".csv"))
        for n in (
            "proposals",
            "frames",
            "samples",
            "endpoints",
            "history",
            "clips",
            "comparison",
            "changes",
            "tracking",
        )
    }
    props = {(v["sid"], v["arm"], int(v["fid"]), int(v["track"])): v for v in tables["proposals"]}
    history = {(v["sid"], v["arm"], int(v["tick"]), int(v["track"])): v for v in tables["history"]}
    check(
        len(props) == len(tables["proposals"]) and len(history) == len(tables["history"]),
        "Nonunique keys",
    )
    check(
        all(
            x["sid"] in prev.IDS and x["arm"] in CONT
            for t in ("endpoints", "samples", "history", "clips")
            for x in tables[t]
        ),
        "Series scope",
    )
    video = cv2.VideoCapture(str(VIDEO))
    check(video.isOpened() and video.get(cv2.CAP_PROP_FPS) == FPS, "No video")
    errors = []
    digests = []
    results = {}
    gallery = read(OUT / "gallery.json")
    for sid in prev.IDS:
        rows = data(sid)
        refs = read(prior.RUN / "capture" / (sid + ".json"))["frames"]
        if sid in PILOT:
            check(
                rows[: PILOT[sid]] == read(RUN / "pilot" / (sid + ".json"))["frames"],
                "Pilot prefix",
            )
        check(len(errors) == gallery["offsets"][sid], "Offset")
        for j, (f, ref, img) in enumerate(zip(rows, refs, prev.frames(idx, sid), strict=True)):
            check(
                img.source_frame_id == f["fid"] == j + 1
                and hashlib.sha256(img.image_bgr.tobytes()).hexdigest() == f["bgr_sha256"],
                "Source identity",
            )
            check_frame(sid, f, ref, rows[:j], props)
            errors.append(check_video(video, img, sid, f))
        if sid == "fall-19":
            annotation_checks(rows, summary)

        def select(name, arm, s=sid):
            return [v for v in tables[name] if v["sid"] == s and v["arm"] == arm]

        raw = {k: select("frames", k) for k in ARMS}
        multi = geometry_checks(sid, rows, raw, summary)
        for k in ARMS:
            check(
                sum(int(x["changed_crop"]) for x in raw[k])
                == cert["counts"][sid]["interventions"][k],
                "Treatment count",
            )
        hashes_by_arm = []
        for k in CONT:
            ticks = select("samples", k)
            ends = select("endpoints", k)
            legal = validate_grid(sid, k, rows, ticks, ends, raw[k])
            inp = input_digests(sid, k, rows, ticks, history)
            digests.extend(inp)
            hashes_by_arm.append(
                {(v["tick"], v["track"]): (v["observed"], v["position"], v["motion"]) for v in inp}
            )
            (clip,) = select("clips", k)
            (tr,) = select("tracking", k)
            check(
                len(inp) == sum(legal) == int(clip["valid"])
                and sum(int(x["valid_good"]) for x in ends) == int(clip["valid_with_good_now"])
                and sum(int(x["good"]) for x in raw[k]) == int(clip["good"]),
                "Clip",
            )
            check(
                tr["fresh_confirmed_fids"] == "|".join(map(str, multi[k]))
                and len(multi[k]) == int(clip["multi"]),
                "Double track",
            )
            if k == "current":
                check(clip in table(prior.OUT / "clips.csv"), "Different baseline")
        a, b = hashes_by_arm
        joint = a.keys() & b.keys()
        results[sid] = {
            "common": len(joint),
            "identical": sum(a[j] == b[j] for j in joint),
            "gained": len(b.keys() - a.keys()),
            "lost": len(a.keys() - b.keys()),
            "multiple": multi,
        }
        comparison = [v for v in tables["comparison"] if v["sid"] == sid]
        for x, y, z in zip(
            select("endpoints", "current"), select("endpoints", "scale"), comparison, strict=True
        ):
            check(
                all(x[q] == y[q] == z[q] for q in ("tick", "ms", "source"))
                and int(z["delta_valid"]) == int(y["valid"]) - int(x["valid"])
                and int(z["delta_now"]) == int(y["valid_good"]) - int(x["valid_good"]),
                "Comparison",
            )
    check(
        not video.read()[0] and len(errors) == 791 and not props and not history,
        "Missing or extra rows",
    )
    video.release()
    check(
        tables["changes"]
        == [v for v in tables["comparison"] if int(v["delta_now"]) or int(v["delta_valid"])],
        "Change log",
    )
    check(
        tuple(results["fall-09"]["multiple"]["scale"]) == DUP
        and results["fall-19"]["identical"] == 23,
        "Findings",
    )
    for k in ARMS:
        items = [x for x in tables["frames"] if x["arm"] == k]
        count = summary["totals"][k]
        check(
            len(items) == count["rgb"] == 791
            and all(
                sum(int(v[q]) for v in items) == count[q]
                for q in ("good", "inside_good", "offscreen_reliable", "changed_crop", "protected")
            ),
            "Source totals",
        )
        if k in CONT:
            ends = [x for x in tables["endpoints"] if x["arm"] == k]
            check(
                len(ends) == count["scheduled"] == 620
                and all(sum(int(v[q]) for v in ends) == count[q] for q in ("valid", "valid_good")),
                "Endpoint totals",
            )
    check(
        not summary["expand"]
        and summary["conditions"]
        == {
            "net_valid_positive": True,
            "per_clip_valid": False,
            "per_clip_valid_now": False,
            "focus_visible": True,
            "no_extra_multi": False,
            "manual": True,
        },
        "Stop rule",
    )
    return {
        "lock": PIN_LOCK,
        "protected": spec["protected"],
        "pilot": sum(PILOT.values()),
        "frames": len(errors),
        "poses_checked": len(tables["frames"]),
        "proposals": len(tables["proposals"]),
        "endpoints": len(tables["endpoints"]),
        "histories": len(tables["history"]),
        "window_inputs": len(digests),
        "max_panel_mae": round(max(errors), 4),
        "clips": results,
        "tests": 100,
        "expand": False,
    }, digests


def files():
    paths = [
        REPORT,
        PLAN,
        Path("tests/test_track_scale.py"),
        Path("tests/test_track_scale_metrics.py"),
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
        check(
            not INPUTS.exists() and not AUDIT.exists() and not MANIFEST.exists(), "Cannot overwrite"
        )
    result, digests = audit()
    if args:
        csv_new(INPUTS, digests)
        save(AUDIT, result)
    else:
        check(
            result == read(AUDIT)
            and table(INPUTS) == [{k: str(v) for k, v in x.items()} for x in digests],
            "Delivery mismatch",
        )
        print(
            "Verified",
            len(manifest),
            "new artifacts and",
            result["protected"],
            "protected references",
        )
    print(result)


if __name__ == "__main__":
    main()

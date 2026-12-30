"""Read-only replay audit by default. No model construction, training or scoring."""

import hashlib
import math
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from PIL import Image

from fall_detect.io_utils import sha256
from fall_detect.skeleton.preprocessing import HUMAN13_NAMES
from scripts.predictive_ae.protocol import check, hashes, read, save, table, verify_files
from scripts.sample_pose.audit import validate_grid

from .capture import ARMS, DOC, OUT, PILOT, PLAN, RUN, SRC, locked, prev
from .gallery import DIM, FPS, KEYS, ORDER, POS, VIDEO, VIEW, panel
from .measure import CONT, PIN_LOCK, data
from .viewer import content

AUDIT = DOC / "audit.json"
MANIFEST = DOC / "delivery.json"
REPORT = Path("docs/ur-track-boundary-20261222.md")


def crop_bounds(rect, bottom):
    x, y, u, v = rect
    dx, dy = u - x, v - y
    rate = 0.10 if dx > 100 else 0.15
    left, top = max(0, x - dx * rate), max(0, y - dy * rate)
    return [
        left,
        top,
        max(left + 5, min(639, u + dx * rate)),
        max(top + 5, min(bottom, v + dy * rate)),
    ]


def geometry(f, ref, csv_map, sid):
    for key in ("fid", "ms", "estimated", "bgr_sha256", "yolo"):
        check(f[key] == ref[key], "Baseline mismatch " + key)
    check(f["arms"]["current"] == ref["arms"]["current"], "Baseline tensors or tracker drift")
    main, step = f["meta"]["current"], f["meta"]["single_step"]
    check(main["base_digest"] == step["base_digest"], "Single step before treatment")
    check(
        all(
            {k: v for k, v in a.items() if k != "actual"}
            == {k: v for k, v in b.items() if k != "actual"}
            for a, b in zip(main["proposals"], step["proposals"], strict=True)
        ),
        "Unmatched proposals",
    )
    if not any(any(p["pad"]) for p in main["proposals"]):
        check(
            main == step and f["arms"]["current"] == f["arms"]["single_step"],
            "Unexpected intervention",
        )
    n = len(f["yolo"])
    for k in ARMS:
        meta = f["meta"][k]
        arm = f["arms"][k]
        check(
            meta["detector_digest"] == main["detector_digest"]
            and arm["crops"][:n] == ref["arms"]["current"]["crops"][:n],
            "Detector changed",
        )
        active = False
        for p, box in zip(meta["proposals"], arm["crops"][n:], strict=True):
            record = csv_map.pop((sid, k, f["fid"], p["id"]))
            x, y, u, v = p["raw"]
            check(
                x >= 0
                and y >= 0
                and u <= 639
                and min(479, v) > y + 1
                and u > x + 1
                and p["age"] <= 30,
                "Unexpected geometry",
            )
            clipped = [x, y, u, min(479, v)]
            check(clipped == p["clip"] == box, "NMS box")
            pad = (
                math.ceil((v - 479) + (v - y) * (0.10 if u - x > 100 else 0.15)) + 2
                if v > 479
                else 0
            )
            check(p["pad"] == [0, 0, 0, pad], "Wrong side or extent")
            used = bool(k != "current" and pad)
            active |= used
            for field, values in (
                ("raw", p["raw"]),
                ("clip", clipped),
                ("before", crop_bounds(clipped, 479)),
                ("actual", crop_bounds(p["raw"], 479 + pad) if used else crop_bounds(clipped, 479)),
            ):
                expected = [float(record[field + "_" + col]) for col in ("x1", "y1", "x2", "y2")]
                check(
                    expected == p[field]
                    and all(abs(a - b) < 0.00008 for a, b in zip(expected, values, strict=True)),
                    "Crop context",
                )
            check(int(record["padded"]) == used and float(record["raw_h"]) == v - y, "Proposal CSV")
        check(
            active == (meta["actual_digest"] != meta["base_digest"]),
            "Unexpected pixel intervention",
        )


def points_and_jitter(sid, rows, raw, by_joint):
    for k in ARMS:
        for f, x in zip(rows, raw[k], strict=True):
            poses = f["arms"][k]["poses"]
            clear, visible = [], []
            for p in poses:
                pts = p["points"]
                check(
                    [p["id"], True, 0] in f["arms"][k]["tracks"]
                    and len(pts) == 13
                    and np.isfinite(pts).all(),
                    "Stale or non-finite",
                )
                clear.append(sum(s >= 0.2 for _, _, s in pts))
                visible.append(sum(s >= 0.2 and 0 <= a < 640 and 0 <= b < 480 for a, b, s in pts))
            check(
                int(x["fid"]) == f["fid"]
                and int(x["good"]) == (max(clear, default=0) >= 9)
                and int(x["inside_good"]) == (max(visible, default=0) >= 9)
                and int(x["tracks"]) == len(poses)
                and int(x["offscreen_reliable"]) == sum(clear) - sum(visible),
                "Frame checks",
            )
    deltas = []
    for j, name in enumerate(HUMAN13_NAMES):
        delta = []
        for t in range(2, len(rows)):
            obs = [[s["arms"][k]["poses"] for k in CONT] for s in rows[t - 2 : t + 1]]
            if not all(len(pair) == 1 for pairset in obs for pair in pairset):
                continue
            if any(len({pairset[i][0]["id"] for pairset in obs}) > 1 for i in (0, 1)):
                continue
            v = np.array([[z[0]["points"][j] for z in pairset] for pairset in obs])
            if not all(s >= 0.2 and 0 <= x < 640 and 0 <= y < 480 for x, y, s in v.reshape(-1, 3)):
                continue
            delta.append(np.linalg.norm(np.diff(v[:, :, :2], n=2, axis=0)[0], axis=1))
        m = by_joint[sid, name]
        check(int(m["triples"]) == len(delta), "Triple count")
        if delta:
            for i, k in enumerate(CONT):
                check(
                    abs(float(np.median(np.array(delta)[:, i])) - float(m[k + "_second_diff_px"]))
                    < 0.0001,
                    "Motion displacement",
                )
            deltas.extend(delta)
    return {
        "triples": len(deltas),
        "median_px": np.median(deltas, axis=0).round(4).tolist(),
        "p90_px": np.percentile(deltas, 90, axis=0).round(4).tolist(),
    }


def annotations(rows, summary):
    refs = [x for x in table(prev.OUT / "human.csv") if x["arm"] == "current"]
    observations = table(OUT / "human.csv")
    check(len(refs) == 13 and len(observations) == 39, "Review size")
    errors = {}
    for ref in refs:
        j = HUMAN13_NAMES.index(ref["joint"])
        for arm in ARMS:
            f = rows[int(ref["fid"]) - 1]
            x, y, _ = f["arms"][arm]["poses"][0]["points"][j]
            err = math.hypot(x - float(ref["reviewed_x"]), y - float(ref["reviewed_y"]))
            (rec,) = [
                p
                for p in observations
                if p["arm"] == arm
                and all(
                    ref[z] == p[z] for z in ("group", "fid", "joint", "reviewed_x", "reviewed_y")
                )
            ]
            check(abs(float(rec["distance_px"]) - err) < 1e-8, "Annotation correspondence")
            errors.setdefault((ref["group"], arm), []).append(err)
    for (group, arm), vals in errors.items():
        m = summary["human"][group][arm]
        check(len(vals) == m["n"] and abs(mean(vals) - m["mean_px"]) < 1e-8, "Group mean")
    check(
        all(mean(errors[g, "current"]) < mean(errors[g, "boundary"]) for g in summary["human"]),
        "Manual guard changed",
    )


def media_check(decoder, frame, sid, row):
    ok, img = decoder.read()
    check(ok and img.shape[:2] == DIM[::-1], "Decode")
    fid = row["fid"]
    errs = []
    for x, k in zip(POS, ORDER, strict=True):
        expected = cv2.cvtColor(np.asarray(panel(frame.image_bgr, row, k)), cv2.COLOR_RGB2BGR)
        errs.append(cv2.absdiff(img[140:612, x : x + 512], expected).mean())
    if fid in KEYS[sid]:
        key = cv2.cvtColor(np.asarray(Image.open(VIEW / f"{sid}-{fid:03d}.png")), cv2.COLOR_RGB2BGR)
        check(cv2.absdiff(img, key).mean() < 8, "Keyframe / replay mismatch")
    check(max(errs) < 8, f"Wrong source image in panel {sid} {fid}")
    return float(max(errs))


def audit():
    idx = locked()
    spec = read(RUN / "lock.json")
    check(
        sha256(RUN / "lock.json") == PIN_LOCK and len(set(spec["recipe"].values())) == 3,
        "Lock mismatch",
    )
    for mode in ("pilot", "capture"):
        cert = read(RUN / mode / "verified.json")
        check(
            cert["lock"] == PIN_LOCK
            and set(cert["counts"]) == set(PILOT if mode == "pilot" else prev.IDS),
            "Capture scope",
        )
        verify_files(cert["files"])
        reports = read(RUN / mode / "weights.json")["reports"]
        check(
            reports == read(prev.RUN / "capture/models.json")["reports"]
            and all(reports[k]["strict"] for k in ("pose", "detector")),
            "Weights",
        )
    summary = read(OUT / "measure.json")
    gallery = read(OUT / "gallery.json")
    for m in (summary, gallery):
        verify_files(m["files"])
    check((VIEW / "index.html").read_text(encoding="utf-8") == content(), "Stale viewer")
    ui = read(DOC / "ui-check.json")
    check(
        not ui["errors"]
        and ui["offline"]
        and ui["playback"]
        and ui["hits"] == [[sid, k] for sid in prev.IDS for k in KEYS[sid]],
        "Offline review",
    )
    unit = ET.parse(DOC / "risk.xml").find("testsuite")
    check(
        all(int(unit.get(k)) == 0 for k in ("errors", "failures", "skipped"))
        and int(unit.get("tests")) == 75,
        "Risk tests",
    )
    tables = {
        k: table(OUT / (k + ".csv"))
        for k in (
            "frames",
            "samples",
            "endpoints",
            "clips",
            "proposals",
            "joints",
            "intervals",
            "changed_endpoints",
        )
    }
    props = {(p["sid"], p["arm"], int(p["fid"]), int(p["track"])): p for p in tables["proposals"]}
    joints = {(p["sid"], p["joint"]): p for p in tables["joints"]}
    check(len(props) == len(tables["proposals"]) and len(joints) == 78, "Duplicate keys")
    check(
        all(
            p["sid"] in prev.IDS and p["arm"] in (ARMS if name == "frames" else CONT)
            for name in ("frames", "samples", "endpoints", "clips")
            for p in tables[name]
        ),
        "Invalid time series scope",
    )
    video = cv2.VideoCapture(str(VIDEO))
    check(video.isOpened() and video.get(cv2.CAP_PROP_FPS) == FPS, "Video FPS")
    results, errs, deltas = {}, [], []
    for sid in prev.IDS:
        rows = data(sid)
        hist = read(prev.RUN / "capture" / (sid + ".json"))["frames"]
        if sid in PILOT:
            check(
                rows[: PILOT[sid]] == read(RUN / "pilot" / (sid + ".json"))["frames"],
                "Pilot replay mismatch",
            )
        check(gallery["offsets"][sid] == len(errs), "Seek offsets")
        for f, ref, img in zip(rows, hist, prev.frames(idx, sid), strict=True):
            check(hashlib.sha256(img.image_bgr.tobytes()).hexdigest() == f["bgr_sha256"], "Raw SHA")
            geometry(f, ref, props, sid)
            errs.append(media_check(video, img, sid, f))
        if sid == "fall-19":
            annotations(rows, summary)

        def select(name, arm, clip=sid):
            return [x for x in tables[name] if x["sid"] == clip and x["arm"] == arm]

        raw = {k: select("frames", k) for k in ARMS}
        result = {"motion": points_and_jitter(sid, rows, raw, joints)}
        for arm in ARMS:
            src = raw[arm]
            row = {
                "rgb": len(src),
                "good": sum(int(x["good"]) for x in src),
                "inside_good": sum(int(x["inside_good"]) for x in src),
                "multi": sum(int(x["tracks"]) > 1 for x in src),
                "active": sum(int(x["changed_crop"]) for x in src),
                "offscreen": sum(int(x["offscreen_reliable"]) for x in src),
            }
            check(row["active"] == cert["counts"][sid]["changes"][arm], "Activation total")
            for part in select("intervals", arm):
                if part["part"] == "focus":
                    a, b = {"fall-18": (46, 52), "fall-19": (47, 61)}[sid]
                    ok = sum(int(x["inside_good"]) for x in src[a - 1 : b])
                    check(
                        ok == int(part["inside_good"]) == summary["focus"][sid][arm], "Focus range"
                    )
            if arm in CONT:
                ticks, ends = select("samples", arm), select("endpoints", arm)
                legal = validate_grid(sid, arm, rows, ticks, ends, src)
                row.update(
                    samples=len(ticks),
                    scheduled=len(ends),
                    valid=sum(legal),
                    valid_with_good_now=sum(int(x["valid_good"]) for x in ends),
                )
                (clip,) = select("clips", arm)
                check(
                    all(
                        int(clip[c]) == row[c]
                        for c in (
                            "rgb",
                            "samples",
                            "good",
                            "multi",
                            "scheduled",
                            "valid",
                            "valid_with_good_now",
                        )
                    ),
                    "Clip totals",
                )
                if arm == "current":
                    check(clip in table(prev.OUT / "clips.csv"), "Sealed comparator changed")
            result[arm] = row
        results[sid] = result
        for x, y in zip(*(select("endpoints", k) for k in CONT), strict=True):
            if x["valid"] != y["valid"] or x["valid_good"] != y["valid_good"]:
                check(x["tick"] == y["tick"] and x["valid"] >= "1", "Endpoint alignment")
                deltas.append(
                    (
                        sid,
                        x["tick"],
                        x["source"],
                        x["valid"],
                        y["valid"],
                        x["valid_good"],
                        y["valid_good"],
                        y["status"],
                    )
                )
    check(
        not props and not video.read()[0] and len(errs) == gallery["frames"] == 791,
        "Proposal or video length",
    )
    video.release()
    cols = [
        "sid",
        "tick",
        "source",
        "current_valid",
        "boundary_valid",
        "current_valid_good",
        "boundary_valid_good",
        "boundary_status",
    ]
    check(
        deltas == [tuple(v[c] for c in cols) for v in tables["changed_endpoints"]],
        "Endpoint differences",
    )
    totals = {k: dict(sum((Counter(v[k]) for v in results.values()), Counter())) for k in ARMS}
    check(
        [totals[k]["scheduled"] for k in CONT] == [620, 620]
        and [totals[k]["valid"] for k in CONT] == [510, 501]
        and len(deltas) == 10,
        "Primary outcome",
    )
    check(
        not summary["expand"]
        and not any(summary["conditions"].values())
        and totals["boundary"]["multi"] == 16
        and totals["current"].get("multi", 0) == 0
        and all(x["current"] == x["boundary"] for x in summary["focus"].values()),
        "Preregistered decision",
    )
    return {
        "lock": PIN_LOCK,
        "protected": spec["protected"],
        "pilot": sum(PILOT.values()),
        "frames": len(errs),
        "proposals": len(tables["proposals"]),
        "windows": len(tables["endpoints"]),
        "totals": totals,
        "clips": results,
        "max_video_panel_mae": round(max(errs), 4),
        "keyframes": len(ui["hits"]),
        "risk_tests": 75,
        "expand": False,
    }


def files():
    items = [
        PLAN,
        REPORT,
        Path("tests/test_track_boundary.py"),
        Path("tests/test_boundary_metrics.py"),
    ]
    for folder in (RUN, OUT, DOC, SRC):
        items.extend(
            p
            for p in folder.rglob("*")
            if p.is_file() and p != MANIFEST and "__pycache__" not in p.parts
        )
    return items


def main():
    args = sys.argv[1:]
    check(args in ([], ["record"], ["seal"]), "Read-only audit or explicit archive creation")
    if args == ["record"]:
        result = audit()
        save(AUDIT, result)
    elif args == ["seal"]:
        check(
            all(
                p.is_file()
                for p in (DOC / "current-progress.md", DOC / "acceptance-results.md", REPORT, AUDIT)
            ),
            "Missing report",
        )
        check(not MANIFEST.exists(), "Already sealed")
        save(MANIFEST, hashes(files()))
        print("Sealed", sha256(MANIFEST))
        return
    else:
        manifest = read(MANIFEST)
        verify_files(manifest)
        check(set(manifest) == {p.as_posix() for p in files()}, "Manifest coverage changed")
        result = audit()
        check(result == read(AUDIT), "Recorded audit changed")
        print(
            "Verified", len(manifest), "new files and", result["protected"], "protected references"
        )
    print(
        "Verified",
        result["frames"],
        "source frames,",
        result["windows"],
        "window decisions,",
        result["proposals"],
        "proposals",
    )
    print(result["totals"])


if __name__ == "__main__":
    main()

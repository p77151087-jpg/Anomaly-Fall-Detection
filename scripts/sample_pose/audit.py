"""Read-only cross-check, independent source time search, track intersection and pixel audit."""

import hashlib
import json
import math
import sys
import tempfile
import xml.etree.ElementTree as ET
from bisect import bisect_right
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from fall_detect.io_utils import sha256
from scripts.predictive_ae.protocol import check, hashes, read, save, table, verify_files

from .protocol import ARMS, DOC, IDS, OUT, RUN, SRC, frames, verify

DEST = OUT / "comparison"
CAP = RUN / "capture"


def validate_grid(sid, arm, rows, ticks, ends, raw):
    times = [r["ms"] for r in rows]
    n = math.floor(times[-1] * 0.03 + 1e-7) + 1
    check(len(ticks) == n and len(ends) == n - 29 and len(raw) == len(times), "Denominators")
    history = []
    for i, row in enumerate(rows):
        states = {}
        clear = visible = loose = 0
        for p in row["arms"][arm]["poses"]:
            xy = np.asarray(p["points"])
            confidence = xy[:, 2] >= 0.2
            view = (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] < 640) & (xy[:, 1] < 480)
            states[p["id"]] = sum(confidence) >= 9
            clear += int(sum(confidence))
            visible += int(sum(confidence & view)) if states[p["id"]] else 0
            loose += int(sum((xy[:, 2] > 0.05) & view))
            check(np.isfinite(xy).all() and (np.ptp(xy[:, :2], axis=0) > 1e-8).all(), "Degenerate")
        r = raw[i]
        check(
            (
                int(r["fid"]),
                float(r["ms"]),
                int(r["good"]),
                int(r["reliable"]),
                int(r["demo_dots"]),
                int(r["loose_dots"]),
            )
            == (row["fid"], row["ms"], any(states.values()), clear, visible, loose),
            "Source quality",
        )
        history.append(states)
    trace = []
    legal = []
    for i, t in enumerate(ticks):
        ms = i * 1000 / 30
        j = bisect_right(times, ms + 1e-7) - 1
        check(
            0 <= ms - times[j] + 1.0e-7 <= 50.000001
            and int(t["tick"]) == i
            and abs(float(t["ms"]) - ms) < 1.0e-7
            and int(t["source"]) == rows[j]["fid"]
            and bool(int(t["good"])) == any(history[j].values()),
            "Causal selection",
        )
        trace.append(history[j])
        if i < 29:
            continue
        window = trace[-30:]
        tracks = set.union(*(set(d) for d in window))
        stable = set.intersection(*(set(d) for d in window))
        qualified = {tid for tid in stable if sum(d[tid] for d in window) >= 24}
        reasons = {
            str(tid): (
                "valid" if tid in qualified else "low_confidence" if tid in stable else "track_gap"
            )
            for tid in tracks
        }
        end = ends[i - 29]
        check(
            int(end["tick"]) == i
            and end["source"] == t["source"]
            and abs(float(end["ms"]) - ms) < 1.0e-7
            and int(end["valid"]) == bool(qualified)
            and int(end["valid_count"]) == len(qualified)
            and int(end["valid_good"]) == any(window[-1][tid] for tid in qualified)
            and dict(s.split(":") for s in end["status"].split("|")) == reasons,
            f"Window mismatch {sid} {arm} {i}",
        )
        legal.append(bool(qualified))
    return legal


def audit_video(index, web):
    decoder = cv2.VideoCapture(str(DEST / "comparison.mp4"))
    check(decoder.isOpened() and decoder.get(cv2.CAP_PROP_FPS) == 15.0, "Cannot decode MP4")
    diffs = []
    try:
        for sid in IDS:
            rows = read(CAP / (sid + ".json"))["frames"]
            for row, frame, item in zip(
                rows, frames(index, sid), web["clips"][sid]["rows"], strict=True
            ):
                check(
                    hashlib.sha256(frame.image_bgr.tobytes()).hexdigest() == row["bgr_sha256"],
                    "Different source",
                )
                ok, pixels = decoder.read()
                check(ok and pixels.shape == (680, 1952, 3), "MP4 length or layout")
                jpg = cv2.imdecode(
                    np.fromfile(DEST / "frames" / f"{sid}-{item['fid']}.jpg", np.uint8), 1
                )
                check(jpg.shape == (480, 640, 3), "Invalid viewer image")
                # Each panel must contain this frame. Tolerate annotation lines and lossy codecs.
                thumb = cv2.resize(frame.image_bgr, (160, 120), interpolation=cv2.INTER_AREA)
                for vis in (jpg, *(pixels[103:583, x : x + 640] for x in (8, 656, 1304))):
                    small = cv2.resize(vis, (160, 120), interpolation=cv2.INTER_AREA)
                    diffs.append(float(cv2.absdiff(thumb, small).mean()))
                check(
                    item["fid"] == frame.source_frame_id and item["ms"] == frame.timestamp_ms,
                    "Viewer timestamp",
                )
                for k in ("current", "sample"):
                    p = row["arms"][k]["poses"]
                    check(item[k]["pts"] == (p[0]["points"] if p else []), "Viewer joints")
        check(not decoder.read()[0], "Additional frame")
    finally:
        decoder.release()
    check(max(diffs) < 18, "Unexpected panel pixels")
    return {"frames": len(diffs) // 4, "fps": 15, "max_thumbnail_mae": max(diffs)}


def replay():
    # Compare the post-boundary-fix calculations to every original CSV, without touching it.
    from . import measure

    with tempfile.TemporaryDirectory(prefix="pose-tables-") as tmp:
        folder = Path(tmp)
        with patch.object(measure, "OUT", folder):
            measure.main()
        check(
            {p.name: sha256(p) for p in folder.glob("*.csv")}
            == {Path(p).name: value for p, value in read(OUT / "measure.json")["files"].items()},
            "CSV changed after edge fix",
        )


def audit():
    index = verify()
    pin = sha256(RUN / "lock.json")
    for group in [RUN / "pilot", CAP]:
        val = read(group / "verified.json")
        check(val["lock"] == pin, "Lock mismatch")
        verify_files(val["hashes"])
        load = read(group / "models.json")["reports"]
        for k in ("pose", "detector"):
            check(
                load[k]["strict"] is True and load[k]["sha256"] == index["weights"][k]["sha256"],
                "Strict loads",
            )
        check(
            all(r["max_xy_delta_px"] == r["max_conf_delta"] == 0 for r in val["summary"].values()),
            "Current cache mismatch",
        )
    for sid, n in (("fall-19", 56), ("adl-35", 5)):
        check(
            read(RUN / "pilot" / (sid + ".json"))["frames"]
            == read(CAP / (sid + ".json"))["frames"][:n],
            "Pilot/full drift",
        )
    measure = read(OUT / "measure.json")
    check(
        measure["lock"] == pin
        and measure["capture"] == sha256(CAP / "verified.json")
        and measure["program"] == sha256(DOC / "measure-initial.py.txt"),
        "Metric provenance",
    )
    verify_files(measure["files"])
    verify_files(read(OUT / "comparison.json")["files"])
    check(
        sha256(SRC / "gallery.py") == read(OUT / "comparison.json")["program"]
        and sha256(SRC / "viewer.html") == sha256(DEST / "index.html"),
        "Viewer source drift",
    )
    web = json.loads(
        (DEST / "data.js").read_text(encoding="utf8").removeprefix("const study=")[:-1]
    )
    check(tuple(web["clips"]) == IDS, "Viewer scope")
    raw, ticks, ends, stats = (
        table(OUT / (k + ".csv")) for k in ("frames", "samples", "endpoints", "clips")
    )
    check([len(raw), len(ticks), len(ends), len(stats)] == [3955, 3970, 3100, 30], "Scope")
    counts = {}
    for sid in IDS:
        rows = read(CAP / (sid + ".json"))["frames"]
        check(len(web["clips"][sid]["rows"]) == len(rows), "Viewer length")
        counts[sid] = {}
        for arm in ARMS:
            f, t, w, q = (
                [r for r in table_rows if r["sid"] == sid and r["arm"] == arm]
                for table_rows in (raw, ticks, ends, stats)
            )
            values = validate_grid(sid, arm, rows, t, w, f)
            check(
                len(q) == 1
                and int(q[0]["valid"]) == sum(values)
                and int(q[0]["good"]) == sum(int(r["good"]) for r in f),
                "Totals",
            )
            counts[sid][arm] = sum(values)
            if arm == "current":
                base = values
            if arm == "sample":
                paired = Counter(zip(base, values, strict=True))
                check(sum(paired.values()) == len(w), "Pair drift")
                counts[sid]["gain"] = paired[(False, True)]
                counts[sid]["loss"] = paired[(True, False)]
    for item in table(OUT / "human.csv"):
        if item["distance_px"]:
            err = math.hypot(
                float(item["x"]) - float(item["reviewed_x"]),
                float(item["y"]) - float(item["reviewed_y"]),
            )
            check(math.isclose(err, float(item["distance_px"])), "Point distance")
        else:
            check(int(item["tracks"]) != 1, "Dropped point")
    replay()
    video = audit_video(index, web)
    ui = read(DOC / "viewer-final/checks.json")
    check(len(ui["views"]) == 18 and ui["playback"] and not ui["errors"], "Viewer QA")
    check(ET.parse(DOC / "risk-02.xml").find("testsuite").attrib["failures"] == "0", "Tests")
    results = {
        "lock": pin,
        "source_frame_count": len(raw) // 5,
        "causal_samples": len(ticks) // 5,
        "endpoints": len(ends) // 5,
        "verified_arm_endpoints": len(ends),
        "counts": counts,
        "totals": {k: sum(v[k] for v in counts.values()) for k in [*ARMS, "gain", "loss"]},
        "csv_replay_equal": True,
        "protected": read(RUN / "lock.json")["prior_count"],
        "video": video,
        "viewer_modes": len(ui["views"]),
        "test_data": False,
        "fit": False,
        "anomaly_inference": False,
    }
    print(json.dumps(results, indent=2))
    return results


def deliver():
    paths = [
        *(p for top in [RUN, OUT, DOC] for p in top.rglob("*") if p.is_file()),
        *SRC.glob("*.py"),
        SRC / "viewer.html",
        Path("tests/test_sample_pose_metrics.py"),
        Path("tests/test_sample_pose_comparison.py"),
        Path("docs/ur-sample-pose-20261222-plan.md"),
        Path("docs/ur-sample-pose-20261222.md"),
    ]
    check(
        all(
            (DOC / p).is_file()
            for p in ("audit.json", "current-progress.md", "acceptance-results.md")
        ),
        "Evidence incomplete",
    )
    save(DOC / "delivery.json", hashes(paths))


if __name__ == "__main__":
    if sys.argv[1:] == ["record"]:
        save(DOC / "audit.json", audit())
    elif sys.argv[1:] == ["seal"]:
        deliver()
    else:
        check(not sys.argv[1:], "Use no arguments to verify")
        verify_files(read(DOC / "delivery.json"))
        check(audit() == read(DOC / "audit.json"), "Audit drift")
        print("OK", sha256(DOC / "delivery.json"))

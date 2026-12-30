"""Read-only verification of a complete classroom browser pass. No network or model calls."""

import argparse
import csv
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from fall_detect.io_utils import read_json, sha256
from scripts.validate_shoulder_demo import independent_events, number, rows

from .verify import LIVE, ROOT, check

LABEL = "classroom-validation-20261220-001"
BASE = ROOT / "outputs" / LABEL
QA = ROOT / "docs/validation" / LABEL
PREVIOUS = ROOT / "outputs/ur-shoulder-demo-20261112-001"
WIDE = ROOT / "runs/ur-isotropic-wide-20261012-001"
THRESHOLDS = [0.5341113805770874, 0.18564587694466197]


def protected():
    lock = read_json(QA / "input-lock.json")
    with zipfile.ZipFile(BASE / "original-viewer.zip") as archive:
        for file, expected in lock["original_sources"].items():
            check(hashlib.sha256(archive.read(file)).hexdigest() == expected, file)
    for file, expected in lock["preserved"].items():
        check(sha256(ROOT / file) == expected, file)
    return len(lock["preserved"])


def render_check(tick, ui, frame, poses, joints, window_map, reference, p, sid):
    i = tick["i"]
    time = tick["ms"]
    check(
        abs(time - i * 1000 / 30) < 1e-6
        and frame["timestamp_ms"] == tick["source_ms"] <= time + 1e-6,
        (sid, i, "time"),
    )
    check(tick["fps"] == tick["decoded"] / tick["elapsed"], (sid, i, "processing rate"))
    check(
        tick["source"] == frame["source_frame_id"] and ui[6].endswith("#" + str(tick["source"])),
        (sid, i, "source"),
    )
    check(
        ui[0].startswith(f"{i + 1} / ")
        and ui[1] == f"{time / 1000:.3f} s"
        and ui[2] == tick["state"],
        (sid, i, "panel"),
    )
    src = (
        ROOT
        / "data/raw/urfall"
        / sid
        / (sid + "-cam0-rgb")
        / f"{sid}-cam0-rgb-{tick['source']:03}.png"
    )
    img = cv2.imdecode(np.fromfile(src, dtype=np.uint8), 1)
    check(
        img.shape == (480, 640, 3)
        and cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 91])[1].tobytes()
        == (p / "frames" / f"{i:05d}.jpg").read_bytes(),
        (sid, i, "RGB preview"),
    )
    good = {
        poses[k]["track_id"]: joints[k]
        for k in frame["pose_indices"]
        if np.isfinite(joints[k]).all() and (joints[k, :, 2] >= 0.2).sum() >= 9
    }
    check(set(good) == {z["id"] for z in tick["poses"]}, (sid, i, "quality"))
    for pose in tick["poses"]:
        for (x, y, c), xy in zip(good[pose["id"]], pose["points"], strict=True):
            if c >= 0.2 and 0 <= x < 640 and 0 <= y < 480:
                check(
                    xy is not None
                    and abs(xy[0] * 640 - x) < 0.001
                    and abs(xy[1] * 480 - y) < 0.001,
                    (sid, i, "keypoint"),
                )
            else:
                check(xy is None, (sid, i, "mask"))
    current = {
        int(k) for k, r in window_map.items() if k and r["combined_state"] == "suspected_fall"
    }
    visible = current.intersection(good)
    check(
        visible
        == set(tick["visible"])
        == {z["id"] for z in tick["poses"] if z["alert"]}
        == reference,
        (sid, i, "visible IDs"),
    )
    check(bool(visible) == ui[3] == (tick["state"] == "suspected_fall"), (sid, i, "alert"))
    check((tick["track"] in good) if good else tick["track"] is None, (sid, i, "displayed ID"))
    if visible:
        check(tick["track"] in visible, (sid, i, "priority"))
    chosen = window_map.get(str(tick["track"]), {})
    for j, key in enumerate(["wide_k3", "shoulder_k3", "wide_raw", "shoulder_raw"]):
        value = number(chosen.get(key))
        check(tick[key] == value, (sid, i, key))
        if j < 2:
            check(
                (ui[j + 4] == "—" if value is None else abs(float(ui[j + 4]) - value) < 5.01e-8),
                (sid, i, key, "UI"),
            )
    return bool(visible)


def audit(sid, label, browser, index, prior):
    report = read_json(browser / (sid + ".json"))
    name = report["run"]
    check(re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{10}", name), sid)
    p = LIVE / name
    old = PREVIOUS / ("pilot" if sid in ("fall-19", "adl-35") else "validation")
    check(report["sid"] == sid and report["preview_ok"] and min(report["review_pixels"]) > 0, sid)
    check(
        sha256(browser / (sid + ".png")) == report["screenshot_sha256"]
        and sha256(browser / (sid + "-display.json")) == report["display_sha256"]
        and sha256(p / "summary.json") == report["summary_sha256"],
        sid,
    )
    ui = read_json(browser / (sid + "-display.json"))
    meta = read_json(p / "live-poses.json")
    s = read_json(p / "summary.json")
    ticks = read_json(p / "timeline.json")
    check(
        s["run"] == name
        and s["sid"] == sid
        and s["input_kind"] == "raw_rgb_sequence"
        and s["previous_features_used"] is False
        and s["device"] == "cuda",
        sid,
    )
    check(
        s["thresholds"] == THRESHOLDS
        and s["grid_hz"] == 30
        and s["recipe"] == index["recipe_hash"]
        and s["source_hash"]
        == index["sequences"][sid]["source_hash"]
        == meta["source_identity"]["source_hash"],
        sid,
    )
    check(
        s["forward"] == {"pose": True, "stgcn": True}
        and all(
            s["loads"][k]["strict"] and s["loads"][k]["sha256"] == index["weights"][k]["sha256"]
            for k in ("pose", "stgcn", "detector")
        ),
        sid,
    )
    check(
        s["expected"]
        == s["samples"]
        == len(ticks)
        == len(ui)
        == report["streamed"]
        == int(prior["frames"])
        and s["decoded"] == len(meta["frames"])
        and s["fps"] == s["decoded"] / s["seconds"],
        sid,
    )
    for suffix in (
        "-poses.npz",
        "-features.npz",
        "-windows.csv",
        "-wide-events.csv",
        "-events.csv",
    ):
        actual = p / ("events.csv" if suffix == "-events.csv" else "live" + suffix)
        check(sha256(actual) == sha256(old / (sid + suffix)), (sid, suffix))
    win = rows(p / "live-windows.csv")
    events = rows(p / "events.csv")
    with np.load(p / "live-features.npz", allow_pickle=False) as f:
        check(f["features"].shape == (s["features"], 512) and np.isfinite(f["features"]).all(), sid)
    check(
        s["features"] == sum(w["quality"] == "valid" for w in win) > 0 and len(win) == s["windows"],
        sid,
    )
    independent = independent_events(win, s["thresholds"], meta["frames"][-1]["timestamp_ms"])
    check(len(independent) == len(events) == len(s["events"]) == int(prior["event_count"]), sid)
    for ex, rec, summary in zip(independent, events, s["events"], strict=True):
        for k, v in ex.items():
            check(str(v) == rec[k] == str(summary[k]), (sid, k, v, rec[k]))
    reference = defaultdict(set)
    for r in rows(old / (sid + ".csv")):
        if r["state"] == "suspected_fall":
            reference[int(r["sample_index"])].add(int(r["track_id"]))
    by_time = defaultdict(dict)
    for w in win:
        at = int(w["sample_index"])
        check(w["sequence_id"] == sid and w["track_id"] not in by_time[at], sid)
        by_time[at][w["track_id"]] = w
    check(set(by_time) == set(range(29, len(ticks))), sid)
    with np.load(p / "live-poses.npz", allow_pickle=False) as d:
        joints = d["keypoints"]
    frame_map = {f["source_frame_id"]: f for f in meta["frames"]}
    visible = []
    starts = []
    for i, (t, u) in enumerate(zip(ticks, ui, strict=True)):
        check(i == t["i"], sid)
        if render_check(
            t, u, frame_map[t["source"]], meta["poses"], joints, by_time[i], reference[i], p, sid
        ):
            visible.append(i)
        for e in t["events"]:
            r = by_time[i][str(e["track"])]
            reason = [k for k in ("wide", "shoulder") if r[k + "_state"] == "suspected_fall"]
            check(e["i"] == i and reason == e["cause"], sid)
            starts.append((t["ms"], e["track"]))
    check(starts == [(x["confirmed_start_ms"], int(x["track_id"])) for x in independent], sid)
    check(visible == s["visible"] and len(visible) == int(prior["current_alert_frames"]), sid)
    if visible:
        check(visible[0] == report["review_index"], sid)
    valid = len({r["sample_index"] for r in win if r["quality"] == "valid"})
    prediction = (
        "fall" if events else "normal" if any(r["combined_k3_ratio"] for r in win) else "unknown"
    )
    return {
        "id": sid,
        "class": "fall" if label else "normal",
        "prediction": prediction,
        "events": len(events),
        "first_event_s": round(starts[0][0] / 1000, 6) if starts else "",
        "first_visible_s": round(visible[0] / 30, 6) if visible else "",
        "visible_samples": len(visible),
        "rgb": s["decoded"],
        "samples": len(ui),
        "track_windows": len(win),
        "features": s["features"],
        "valid_endpoints": valid,
        "scheduled": len(ticks) - 29,
        "seconds": round(s["seconds"], 6),
        "fps": round(s["fps"], 3),
        "language": report["language"],
        "run": name,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--browser", type=Path, default=BASE / "browser-03")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    ids = read_json(args.browser / "menu.json")["ids"]
    idx = read_json(WIDE / "dataset-index.json")
    val = {
        r["sequence_id"]: r["label"]
        for r in read_json(WIDE / "split-manifest.json")["sequences"]
        if r["split"] == "validation"
    }
    prev = {r["sequence_id"]: r for r in rows(PREVIOUS / "validation-sequences.csv")}
    check(len(ids) == len(val) == 23 and set(ids) == set(val) == set(prev), "Validation coverage")
    results = [audit(s, val[s], args.browser, idx, prev[s]) for s in ids]
    check(len({r["run"] for r in results}) == 23, "distinct runs")
    counts = Counter(r["class"] + "_" + r["prediction"] for r in results)
    totals = {
        k: sum(r[k] for r in results)
        for k in (
            "events",
            "visible_samples",
            "rgb",
            "samples",
            "features",
            "track_windows",
            "valid_endpoints",
            "scheduled",
            "seconds",
        )
    }
    print("Verified all RGB, browser and event records", counts, totals, flush=True)
    checked = protected()
    stats = {
        "cases": len(results),
        "counts": dict(counts),
        "totals": totals,
        "aggregate_fps": round(totals["rgb"] / totals["seconds"], 3),
        "min_fps": min(r["fps"] for r in results),
        "max_fps": max(r["fps"] for r in results),
        "old_files_unchanged": checked,
        "matching_reference_artifacts": 5 * len(results),
        "evidence": "real_end_to_end",
        "retrained": False,
        "new_test_evaluation": False,
    }
    if args.save:
        with (QA / "clips.csv").open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        with (QA / "summary.json").open("x", encoding="utf8") as f:
            json.dump(stats, f, indent=2)
    elif (QA / "summary.json").exists():
        check(read_json(QA / "summary.json") == stats, "summary")
        check(
            rows(QA / "clips.csv") == [{k: str(v) for k, v in r.items()} for r in results], "clips"
        )
    print(stats)


if __name__ == "__main__":
    main()

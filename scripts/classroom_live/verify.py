"""Read-only replay audit. Does not load a model, fit or evaluate any additional footage."""

import argparse
import csv
import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from fall_detect.io_utils import read_json, sha256

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "outputs/classroom-live"
QA = ROOT / "docs/validation/classroom-live-20261220-001"
REFERENCE = ROOT / "outputs/ur-shoulder-demo-20261112-001/pilot"
PASSES = {
    "service": ["20261220-153105-f0480a1719", "20261220-153132-a5e1e84b42"],
    "browser": ["20261220-153649-79f8bc7adb", "20261220-153716-93aa2b4b06"],
}
FILE_PASS = "20261220-154128-71deb8caa6"


def check(ok, what):
    if not ok:
        raise ValueError(what)


def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def assets():
    original = read_json(QA / "protected.json")
    for name, h in original.items():
        check(sha256(ROOT / name) == h, name)
    return len(original)


def audit(directory, sid):
    p = LIVE / directory
    s = read_json(p / "summary.json")
    ticks = read_json(p / "timeline.json")
    windows = rows(p / "live-windows.csv")
    events = rows(p / "events.csv")
    meta = read_json(p / "live-poses.json")
    check(s["sid"] == sid and s["run"] == directory and not s["previous_features_used"], directory)
    check(
        all(s["loads"][k]["strict"] for k in ("detector", "pose", "stgcn"))
        and s["forward"] == {"pose": True, "stgcn": True},
        "strict loads and forward",
    )
    check(
        s["samples"] == len(ticks)
        and s["decoded"] == len(meta["frames"])
        and s["fps"] == s["decoded"] / s["seconds"]
        and s["seconds"] >= ticks[-1]["elapsed"],
        "throughput",
    )
    check(s["thresholds"] == [0.5341113805770874, 0.18564587694466197], "threshold drift")
    check(len(windows) == len(ticks) - 29 == s["windows"], "one track in two examples")
    with np.load(p / "live-features.npz", allow_pickle=False) as data:
        f = data["features"]
        check(f.shape == (s["features"], 512) and np.isfinite(f).all(), "features")
    with np.load(p / "live-poses.npz", allow_pickle=False) as data:
        poses = data["keypoints"]
    check(len(f) == sum(v["quality"] == "valid" for v in windows), "feature count")
    if sid == "local":
        check(
            sha256(p / "input.mp4") == sha256(LIVE / "file-input-check-001/validation-rgb.mp4"),
            "MP4 input",
        )
        check(s["input_kind"] == "raw_video", "MP4 decoder")
        stream = cv2.VideoCapture(str(p / "input.mp4"))
        source = [stream.read()[1] for _ in range(s["decoded"])]
        stream.release()
    else:
        check(
            sid in ("fall-19", "adl-35") and s["input_kind"] == "raw_rgb_sequence",
            "only approved raw inputs",
        )
        for suffix in (
            "-windows.csv",
            "-features.npz",
            "-poses.npz",
            "-events.csv",
            "-wide-events.csv",
        ):
            verify = REFERENCE / (sid + suffix)
            fresh = p / ("live" + suffix if suffix != "-events.csv" else "events.csv")
            check(sha256(verify) == sha256(fresh), str(fresh))
        prev = read_json(REFERENCE / (sid + ".json"))
        check(
            prev["source_identity"] == meta["source_identity"]
            and prev["recipe_hash"] == s["recipe"],
            "source or recipe",
        )
        previous = rows(REFERENCE / (sid + ".csv"))
        check(len(previous) == len(ticks), "grid length")
        paths = sorted((ROOT / "data/raw/urfall" / sid / (sid + "-cam0-rgb")).glob("*.png"))
        source = [cv2.imdecode(np.fromfile(file, dtype=np.uint8), 1) for file in paths]
    check(len(source) == s["decoded"], "source count")
    frame_map = {v["source_frame_id"]: v for v in meta["frames"]}
    histories = [deque(maxlen=3), deque(maxlen=3)]
    expected = []
    visible = []
    was = False
    peaks = [0.0, 0.0]
    for i, t in enumerate(ticks):
        check(
            t["i"] == i
            and abs(i / 30 * 1000 - t["ms"]) < 1e-5
            and t["fps"] == t["decoded"] / t["elapsed"],
            "time and FPS",
        )
        if sid != "local":
            check(
                t["state"] == previous[i]["state"]
                and str(t["source"] or "") == previous[i]["source_frame_id"],
                ("state/source", sid, i),
            )
        if t["source"] is not None:
            frame = frame_map[t["source"]]
            check(t["source_ms"] == frame["timestamp_ms"] <= t["ms"] + 1e-6, ("causal", sid, i))
            image = source[frame["sample_index"]]
            joints = [poses[k] for k in frame["pose_indices"]]
        else:
            image = np.zeros((480, 640, 3), np.uint8)
            joints = []
        check(
            cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 91])[1].tobytes()
            == (p / "frames" / f"{i:05d}.jpg").read_bytes(),
            ("source JPEG", i),
        )
        good = [j for j in joints if np.isfinite(j).all() and int((j[:, 2] >= 0.2).sum()) >= 9]
        check(len(good) == len(t["poses"]), ("quality gate", i))
        for coords, pose in zip(good, t["poses"], strict=True):
            for (x, y, c), pt in zip(coords, pose["points"], strict=True):
                if 0 <= x < 640 and 0 <= y < 480 and c >= 0.2:
                    check(
                        pt is not None and max(abs(pt[0] * 640 - x), abs(pt[1] * 480 - y)) < 0.001,
                        ("overlay", i),
                    )
                else:
                    check(pt is None, ("invalid joint", i))
        active = False
        reasons = []
        if i >= 29:
            row = windows[i - 29]
            check(int(row["sample_index"]) == i, ("window", i))
            for j, key in enumerate(("wide", "shoulder")):
                raw = float(row[key + "_raw"]) if row[key + "_raw"] else None
                if raw is None:
                    histories[j].clear()
                else:
                    histories[j].append(raw)
                k3 = min(histories[j]) if len(histories[j]) == 3 else None
                check(
                    k3 == (float(row[key + "_k3"]) if row[key + "_k3"] else None),
                    ("K3", sid, i, key),
                )
                check(
                    t[key + "_k3"] == (k3 if good else None)
                    and t[key + "_raw"] == (raw if good else None),
                    ("scores", sid, i, key),
                )
                if k3 is not None:
                    peaks[j] = max(peaks[j], k3)
                    if k3 > s["thresholds"][j]:
                        active = True
                        reasons.append(key)
            check(active == (row["combined_state"] == "suspected_fall"), ("independent OR", i))
        if active and not was:
            expected.append(t["ms"])
            check(len(t["events"]) == 1 and t["events"][0]["cause"] == reasons, "alert cause")
        else:
            check(not t["events"], "extra event")
        was = active
        if good and active:
            visible.append(i)
        check(
            bool(good and active)
            == bool(t["visible"])
            == (t["state"] == "suspected_fall")
            == any(x["alert"] for x in t["poses"]),
            ("visible alert", sid, i),
        )
    check(
        visible == s["visible"]
        and expected
        == [float(e["confirmed_start_ms"]) for e in events]
        == [e["confirmed_start_ms"] for e in s["events"]],
        ("event records", sid),
    )
    if sid == "adl-35":
        check(not visible and not events and peaks[0] == s["thresholds"][0], "equality")
    if sid == "fall-19":
        check(visible == list(range(45, 52)) and expected == [1500.0], "fall trigger")
    return {
        k: s[k]
        for k in (
            "sid",
            "run",
            "decoded",
            "samples",
            "seconds",
            "fps",
            "features",
            "windows",
            "visible",
            "source_hash",
            "recipe",
            "input_kind",
        )
    } | {
        "start_ms": expected,
        "k3_max": peaks,
        "sha256": sha256(p / "summary.json"),
        "raw_display_pairs_verified": len(ticks),
        "matches_previous_pose_feature_window_event_bytes": sid != "local" or None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    results = {
        key: [
            audit(directory, sid)
            for directory, sid in zip(names, ("fall-19", "adl-35"), strict=True)
        ]
        for key, names in PASSES.items()
    }
    results["file_smoke"] = audit(FILE_PASS, "local")
    results["protected_files"] = assets()
    report = QA / "real-verification.json"
    if args.save:
        with report.open("x", encoding="utf8") as dest:
            json.dump(results, dest, ensure_ascii=False, allow_nan=False, indent=2)
    elif report.exists():
        check(read_json(report) == results, "report changed")
    print(
        "Verified raw frames, poses, K3, thresholds, events, FPS and protected files",
        results["protected_files"],
    )


if __name__ == "__main__":
    main()

"""Read-only audit of the saved 708-D browser run. No network or model execution."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from fall_detect.io_utils import sha256

TAG = "classroom-squared-20261222-001"
BASE = Path("outputs") / TAG / "batch-01"
QA = Path("docs/validation") / TAG
OLD = Path("docs/validation/classroom-validation-20261220-001/clips.csv")
SQ = "ur-squared-descent-ae-20261222-001"
RUN = Path("runs") / SQ
OFF = Path("outputs") / SQ
TAU = 0.6417872905731201
RAW = RUN / "raw-validation"
TOL = 1e-5


def check(ok, where):
    if not ok:
        raise ValueError(str(where))


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def table(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_files(files):
    for name, digest in files.items():
        check(sha256(Path(name)) == digest, name)


def number(value):
    return float(value) if value not in (None, "") else None


def diff(a, b):
    a, b = number(a), number(b)
    check((a is None) == (b is None), ("missing", a, b))
    if a is None:
        return 0.0
    check(abs(a - b) <= TOL and (a > TAU) == (b > TAU), ("value", a, b))
    return abs(a - b)


def recompute(p, scaler, rows, sid):
    with np.load(p / "vectors.npz", allow_pickle=False) as data:
        x, y = data["x"], data["reconstruction"]
    gold = np.load(RAW / sid / "features.npy", allow_pickle=False)
    obs = np.isfinite(x)
    check(
        x.shape == y.shape == (len(rows), 708)
        and np.isfinite(y).all()
        and obs[:, :512].all()
        and not np.isinf(x).any()
        and np.array_equal(gold, x, equal_nan=True),
        ("features", sid),
    )
    z = ((np.where(obs, x, scaler["mean"]) - scaler["mean"]) / scaler["scale"]).astype(np.float32)
    err = np.where(obs, (z - y) ** 2, 0).sum(axis=1, dtype=np.float64) / obs.sum(1)
    return max(diff(v, row["raw_score"]) for v, row in zip(err, rows, strict=True))


def verify_windows(sid, windows, formal, events, reference, end_ms):
    history = defaultdict(list)
    open_events = {}
    result = []
    by_time = defaultdict(dict)
    max_abs = 0.0

    def close(track, at, why):
        if track in open_events:
            result.append({**open_events.pop(track), "end_ms": at, "end_reason": why})

    for w, b in zip(windows, formal, strict=True):
        keys = ("track_id", "sample_index", "sequence_id", "available_at_ms", "state", "reason")
        check(all(w[k] == b[k] for k in keys) and w["sequence_id"] == sid, (sid, "reference"))
        max_abs = max(
            max_abs, diff(w["raw_score"], b["raw_score"]), diff(w["event_score"], b["event_score"])
        )
        i = int(w["sample_index"])
        t = int(w["track_id"]) if w["track_id"] else None
        raw = number(w["raw_score"])
        at = float(w["available_at_ms"])
        check(abs(at - i * 1000 / 30) < 1e-6 and t not in by_time[i], (sid, i, "clock"))
        by_time[i][t] = w
        h = history[t]
        if h and h[-1][0] + 1 != i:
            close(t, at, "time_gap")
            h.clear()
        check((raw is not None) == (w["quality"] == "valid"), "valid window")
        if raw is None:
            h.clear()
        else:
            h.append((i, raw))
        k3 = min(x[1] for x in h[-3:]) if len(h) >= 3 else None
        state = (
            "unknown"
            if raw is None
            else "warming_up"
            if k3 is None
            else "suspected_fall"
            if k3 > TAU
            else "normal"
        )
        check(number(w["event_score"]) == k3 and w["state"] == state, (sid, i, "k3"))
        if state == "suspected_fall":
            e = open_events.setdefault(
                t, {"sequence_id": sid, "track_id": t, "confirmed_start_ms": at, "peak_score": raw}
            )
            e["peak_score"] = max(raw, e["peak_score"])
            e["last_active_ms"] = at
        else:
            close(t, at, w["quality"] if raw is None else "low_score")
    for t in list(open_events):
        close(t, end_ms, "sequence_end")
    for a, b, c in zip(result, events, reference, strict=True):
        for k, v in a.items():
            if k == "peak_score":
                check(v == float(b[k]) and abs(v - float(c[k])) <= TOL, ("peak", sid))
            else:
                check(str(v) == b[k] == c[k], (sid, k, v, b[k], c[k]))
    return by_time, max_abs


def frame_check(sid, p, tick, frame, ui, rows, ref, tally):
    i = tick["i"]
    source = tick["source"]
    check(
        frame["source"] == source
        and frame["ms"] == tick["source_ms"] <= tick["ms"] + 1e-6
        and abs(tick["ms"] - i * 1000 / 30) < 1e-6
        and tick["fps"] == tick["decoded"] / tick["elapsed"],
        (sid, i, "time"),
    )
    src = Path("data/raw/urfall") / sid / (sid + "-cam0-rgb") / f"{sid}-cam0-rgb-{source:03d}.png"
    img = cv2.imdecode(np.fromfile(src, dtype=np.uint8), 1)
    check(
        img.shape == (480, 640, 3)
        and cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 91])[1].tobytes()
        == (p / "frames" / f"{i:05d}.jpg").read_bytes(),
        (sid, i, "RGB"),
    )
    pts = {v["id"]: np.array(v["xyc"], np.float32) for v in frame["poses"]}
    count = {k: int((a[:, 2] >= 0.2).sum()) for k, a in pts.items()}
    good = {k for k, v in count.items() if v >= 9 and np.isfinite(pts[k]).all()}
    check(
        {v["id"]: v["count"] for v in tick["counts"]} == count
        and good == {v["id"] for v in tick["poses"]},
        (sid, i, "joints"),
    )
    for pose in tick["poses"]:
        for (x, y, c), shown in zip(pts[pose["id"]], pose["points"], strict=True):
            if c >= 0.2 and 0 <= x < 640 and 0 <= y < 480:
                check(
                    shown and abs(shown[0] * 640 - x) < 0.001 and abs(shown[1] * 480 - y) < 0.001,
                    (sid, i, "joint position"),
                )
            else:
                check(shown is None, (sid, i, "hidden keypoint"))
    active = {k for k, v in rows.items() if v["state"] == "suspected_fall"}
    visible = active & good
    check(
        i == int(ref["sample_index"])
        and active == set(map(int, ref["active_tracks"].split()))
        and visible
        == set(map(int, ref["visible_tracks"].split()))
        == set(tick["visible"])
        == {v["id"] for v in tick["poses"] if v["alert"]},
        (sid, i, "visible"),
    )
    track = tick["track"]
    check(track in good if good else track is None, (sid, i, "selected track"))
    check(not visible or track in visible, (sid, i, "alert priority"))
    row = rows.get(track, {}) if track is not None else {}
    joints = count[track] if track else max(count.values(), default=None)
    state = row.get("state", "warming_up") if good else "unknown"
    check(
        tick["joints"] == joints
        and ui[8] == ("—" if joints is None else f"{joints} / 13")
        and ui[14] == (joints or 0)
        and ui[2] == state == tick["state"]
        and bool(visible) == ui[3] == ui[12] == (ui[13] == "4px")
        and ui[6].endswith("#" + str(source))
        and ui[11] == str(tally),
        (sid, i, "chrome"),
    )
    check(ui[7].endswith("#" + str(track)) if track else ui[7] == "", (sid, i, "track"))
    check(
        ui[0].startswith(f"{i + 1} / ")
        and ui[1] == f"{tick['ms'] / 1000:.3f} s"
        and ui[10] == f"{TAU:.7f}",
        (sid, i, "browser time"),
    )
    check(
        ui[9] == "—" if tick["decoded"] < 3 else abs(float(ui[9]) - tick["fps"]) < 0.00501,
        (sid, i, "fps"),
    )
    for k, field, shown in [("k3", "event_score", ui[4]), ("raw", "raw_score", ui[5])]:
        value = number(row.get(field))
        check(
            tick[k] == value
            and (shown == "—" if value is None else abs(float(shown) - value) < 5.01e-8),
            (sid, i, k),
        )
    return bool(active), bool(visible)


def audit_clip(sid, meta, prior, scaler, windows, events, display, seq):
    browser = BASE / "browser"
    receipt = read(browser / f"{sid}.json")
    p = BASE / "sessions" / receipt["run"]
    s = read(p / "summary.json")
    check(
        receipt["sid"] == s["sid"] == sid
        and receipt["run"] == s["run"]
        and receipt["preview_ok"]
        and sha256(p / "summary.json") == receipt["summary_sha256"]
        and sha256(browser / f"{sid}.png") == receipt["screenshot_sha256"]
        and sha256(browser / f"{sid}-display.json") == receipt["display_sha256"],
        sid,
    )
    check(
        s["input_kind"] == "raw_rgb_sequence"
        and not s["previous_features_used"]
        and s["device"] == "cuda"
        and s["threshold"] == TAU
        and s["grid_hz"] == 30
        and s["source_hash"] == meta["sequences"][sid]["source_hash"]
        and s["split"] == meta["split_manifest"]["split_hash"]
        and s["base_recipe"] == meta["recipe_hash"]
        and s["recipe"] == read(RUN / "lock.json")["recipe"]
        and s["method"] == read(RUN / "lock.json")["method"]
        and s["fps"] == s["decoded"] / s["seconds"]
        and s["forward"] == {"pose": True, "stgcn": True, "ae": s["features"]},
        (sid, "model"),
    )
    check_files(s["pins"])
    check(
        all(
            s["loads"][k]["strict"] and s["loads"][k]["sha256"] == meta["weights"][k]["sha256"]
            for k in ("detector", "pose", "stgcn")
        ),
        "pretrained",
    )
    poses = read(p / "poses.json")
    frames = {v["source"]: v for v in poses}
    check(len(poses) == len(frames) == s["decoded"] == int(prior["rgb"]), (sid, "decoded"))
    ticks = read(p / "timeline.json")
    screens = read(browser / f"{sid}-display.json")
    win = table(p / "windows.csv")
    final = table(p / "events.csv")
    for event, row in zip(s["events"], final, strict=True):
        check(all(str(event[k]) == row[k] for k in event), ("event summary", sid))
    valid = [w for w in win if w["raw_score"]]
    check(
        len(ticks)
        == s["samples"]
        == s["expected"]
        == receipt["streamed"]
        == len(screens)
        == int(prior["samples"])
        and len(win) == s["windows"] == int(prior["track_windows"])
        and len(valid) == s["features"] == int(prior["features"]),
        (sid, "count"),
    )
    mse_diff = recompute(p, scaler, valid, sid)
    by_time, score_diff = verify_windows(sid, win, windows, final, events, poses[-1]["ms"])
    check(set(by_time) == set(range(29, len(ticks))), (sid, "schedule"))
    covered = len({a["sample_index"] for a in valid})
    k3 = [w for w in win if w["event_score"]]
    score = max((float(w["event_score"]) for w in k3), default=None)
    check(
        len(by_time) == int(seq["n_scheduled_endpoints"])
        and covered == int(seq["n_valid_endpoints"])
        and len({w["sample_index"] for w in k3}) == int(seq["n_k3_endpoints"]),
        (sid, "coverage"),
    )
    check(
        diff(score, seq["sequence_score"]) <= TOL
        and (bool(final) == (score is not None and score > TAU)),
        sid,
    )
    active, visible, starts = [], [], []
    for i, (tick, ui, ref) in enumerate(zip(ticks, screens, display, strict=True)):
        check(tick["i"] == i and ui[0] == f"{i + 1} / {len(ticks)}", (sid, i))
        starts.extend((ev["track"], tick["ms"]) for ev in tick["events"])
        yes, seen = frame_check(
            sid, p, tick, frames[tick["source"]], ui, by_time.get(i, {}), ref, len(starts)
        )
        if yes:
            active.append(i)
        if seen:
            visible.append(i)
    check(
        sorted(starts)
        == sorted((int(a["track_id"]), float(a["confirmed_start_ms"])) for a in final)
        and s["visible"] == visible
        and len(active) == int(seq["active_ticks"])
        and len(visible) == int(seq["visible_ticks"])
        and len(final) == int(seq["events"]),
        (sid, "event totals"),
    )
    recorded = ticks[active[0]]["ms"] if active else None
    first = ticks[visible[0]]["ms"] if visible else None
    check(
        recorded == number(seq["first_alarm_ms"]) and first == number(seq["first_visible_ms"]),
        (sid, "times"),
    )
    selected = receipt["review_index"]
    if visible or active:
        check(selected == (visible or active)[0], (sid, "review"))
    else:
        check(ticks[selected]["k3"] == max(v["k3"] for v in ticks if v["k3"] is not None), sid)
    check((receipt["review_pixels"][1] > 0) == bool(ticks[selected]["poses"]), (sid, "overlay"))
    outcome = (
        "unknown"
        if score is None
        else ("T" if int(seq["label"]) == int(bool(final)) else "F") + ("P" if final else "N")
    )
    check(
        outcome == seq["outcome"] and int(seq["label"]) == int(sid.startswith("fall-")),
        (sid, "classification"),
    )
    return {
        "id": sid,
        "outcome": outcome,
        "events": len(final),
        "first_s": recorded / 1000 if recorded is not None else "",
        "first_visible_s": first / 1000 if first is not None else "",
        "visible_ticks": len(visible),
        "active_ticks": len(active),
        "first_event_joints": ticks[active[0]]["joints"] if active else "",
        "first_event_k3": min(
            float(w["event_score"])
            for w in by_time[active[0]].values()
            if w["state"] == "suspected_fall"
        )
        if active
        else "",
        "peak_k3": score,
        "threshold": TAU,
        "combo_first_s": prior["first_event_s"],
        "combo_visible_ticks": int(prior["visible_samples"]),
        "combo_events": int(prior["events"]),
        "rgb": len(frames),
        "samples": len(ticks),
        "windows": len(win),
        "features": len(valid),
        "valid_endpoints": covered,
        "scheduled": len(by_time),
        "k3_endpoints": int(seq["n_k3_endpoints"]),
        "seconds": s["seconds"],
        "fps": s["fps"],
        "browser_seconds": receipt["browser_seconds"],
        "max_abs_vs_raw_replay": receipt["parity"]["max_abs"],
        "max_abs_vs_formal": score_diff,
        "max_abs_mse": mse_diff,
        "lang": receipt["language"],
        "run": s["run"],
    }


def audit():
    lock = read(BASE / "start.json")
    check_files(lock["protected"])
    check_files(lock["code"])
    check_files(read(BASE / "complete.json"))
    meta = read(RUN / "dataset-index.json")
    ids = {
        r["sequence_id"] for r in meta["split_manifest"]["sequences"] if r["split"] == "validation"
    }
    menu = read(BASE / "browser/menu.json")
    check(
        read(BASE / "pilot.json")["gate"] == "pass"
        and lock["order"] == menu["order"]
        and lock["order"][:2] == ["fall-19", "adl-35"]
        and len(lock["order"]) == len(ids) == 23
        and set(lock["order"]) == ids == set(menu["ids"]),
        "split",
    )
    tables = {k: table(OFF / f"new-{k}.csv") for k in ("windows", "display", "events", "sequences")}
    old = {r["id"]: r for r in table(OLD)}
    seq = {r["sequence_id"]: r for r in tables["sequences"]}
    check(set(old) == set(seq) == ids, "missing reference")
    clips = []
    with np.load(RUN / "fit/scaler.npz", allow_pickle=False) as scaler:
        for sid in menu["ids"]:
            rows = [
                [v for v in tables[k] if v["sequence_id"] == sid]
                for k in ("windows", "events", "display")
            ]
            clips.append(audit_clip(sid, meta, old[sid], scaler, *rows, seq[sid]))
    check(
        len({c["run"] for c in clips}) == len(list((BASE / "sessions").iterdir())) == 23, "sessions"
    )
    counts = Counter(c["outcome"] for c in clips)
    tp, tn, fp, fn, unk = [counts[k] for k in ("TP", "TN", "FP", "FN", "unknown")]
    sums = {
        k: sum(r[k] for r in clips)
        for k in (
            "rgb",
            "samples",
            "windows",
            "features",
            "valid_endpoints",
            "scheduled",
            "k3_endpoints",
            "events",
            "active_ticks",
            "visible_ticks",
            "seconds",
            "browser_seconds",
            "combo_events",
            "combo_visible_ticks",
        )
    }
    peaks = {
        k: max(r[k] for r in clips)
        for k in ("max_abs_vs_raw_replay", "max_abs_vs_formal", "max_abs_mse")
    }
    deltas = [
        r["first_s"] - float(r["combo_first_s"])
        for r in clips
        if r["first_s"] and r["combo_first_s"]
    ]
    summary = {
        "browser": menu["version"],
        "n": len(clips),
        "protected": len(lock["protected"]),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "unknown": unk,
        "accuracy_all": (tp + tn) / 23,
        "accuracy_evaluable": (tp + tn) / (23 - unk),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "recall": tp / 15,
        "precision": tp / (tp + fp),
        "visible_falls": sum(
            1 for r in clips if r["id"].startswith("fall-") and r["visible_ticks"]
        ),
        "visible_adl": sum(1 for r in clips if r["id"].startswith("adl-") and r["visible_ticks"]),
        "logged_only": [r["id"] for r in clips if r["events"] and not r["visible_ticks"]],
        "repeats": [r["id"] for r in clips if r["events"] > 1],
        "coverage": sums["valid_endpoints"] / sums["scheduled"],
        "fps": sums["rgb"] / sums["seconds"],
        "min_fps": min(c["fps"] for c in clips),
        "max_fps": max(c["fps"] for c in clips),
        "paired_n": len(deltas),
        "median_delta_s": float(np.median(deltas)),
        "earlier": sum(v < -1e-6 for v in deltas),
        "same": sum(abs(v) <= 1e-6 for v in deltas),
        "later": sum(v > 1e-6 for v in deltas),
        **sums,
        **peaks,
    }
    return clips, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    clips, summary = audit()
    out = QA / "clips.csv"
    result = QA / "summary.json"
    if args.record:
        check(not any(p.exists() for p in (out, result, QA / "delivery.json")), "Existing result")
        with out.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(clips[0]))
            writer.writeheader()
            writer.writerows(clips)
        with result.open("x", encoding="utf8") as f:
            json.dump(summary, f, indent=2, allow_nan=False)
    check(
        table(out) == [{k: str(v) for k, v in c.items()} for c in clips]
        and read(result) == summary,
        "Changed result",
    )
    if (QA / "delivery.json").exists():
        check_files(read(QA / "delivery.json"))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

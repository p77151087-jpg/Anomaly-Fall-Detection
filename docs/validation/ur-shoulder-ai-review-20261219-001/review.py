"""Bounded AI review of four existing UR Validation clips. No inference, no human signature."""

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

QA = Path(__file__).resolve().parent
ROOT = QA.parents[2]
OUT = ROOT / "outputs" / QA.name
OLD = ROOT / "outputs/ur-shoulder-display-review-20261112-002"
DEMO = ROOT / "outputs/ur-shoulder-demo-20261112-001"
BUNDLE_SHA = "5016aaa198fc928fe998ac432c8385b7b04beda5571baaef201f21b88d5de890"
MANIFEST_SHA = "16a9eb292a8f14b7d781b2600e5ce92dbb036668e9120e904bd24958c42f41c4"
RESULT = "shoulder-four-clips-ai-review.json"
ALERT = "suspected_fall"
THRESHOLDS = {"wide": 0.5341113805770874, "shoulder": 0.18564587694466197}
# Qualitative AI observations based on the indicated decoded sample indices.
# These are fixed review notes, not the output of another learned model.
NOTES = {
    "fall-19": (
        [0, 22, 32, 36, 40, 42, 44, 45, 47, 49, 51, 52, 57, 61, 77, 99],
        "same_person_misaligned",
        (
            "向前行走後上身急降，首警示時已前傾。框仍跟著本人，手腳連線在軀幹附近交疊錯位。"
            "第 45 原幀保留 wrong_or_drift。1.733 秒後當前狀態不可判定，事件紀錄仍保留。"
        ),
        "觀察到前傾，骨架仍有錯位",
    ),
    "fall-09": (
        [
            0,
            60,
            110,
            126,
            129,
            132,
            134,
            136,
            137,
            139,
            141,
            143,
            144,
            145,
            150,
            153,
            163,
            176,
            177,
            184,
        ],
        "same_person_plausible",
        (
            "雙膝彎曲、重心下降，手臂伸向地面。首警示的軀幹及屈膝走向大致相符。"
            "首警示仍在人工開始時刻的可能範圍。5.900 秒已在地面附近，身體部分出框，"
            "第二筆事件不能當成第二次跌倒。"
        ),
        "屈膝下墜，隨後雙手撐地",
    ),
    "fall-18": (
        [0, 13, 21, 28, 32, 34, 36, 38, 39, 40, 41, 42, 43, 45, 50, 64],
        "same_person_plausible",
        (
            "由椅上前撲，首警示時身體接近水平。軀幹、髖膝走向大致相符，手部靠近下緣，"
            "無法確認接觸瞬間。警示與最早可能落地僅差 1 毫秒，不能據此宣稱提前預警。"
            "1.433 秒仍有 AE 訊號，當前骨架信心不足。"
        ),
        "從椅上前撲，手部接近畫面下緣",
    ),
    "fall-30": (
        [0, 15, 28, 35, 38, 40, 43, 45, 46, 47, 48, 49, 50, 51, 53, 55, 56, 57, 60, 69],
        "uncertain",
        (
            "離椅前傾，手臂快速向下。追蹤框在同一人，動態模糊、手部出框及肢段重疊，"
            "難確認完整骨架。1.867 秒的第二筆事件只更新紀錄，當時骨架信心不足。"
        ),
        "離椅後前傾，部分關節難確認",
    ),
}


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(obj):
    return hashlib.sha256(
        json.dumps(
            obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


def sources():
    manifest = OLD / "artifact-manifest.json"
    check(digest(manifest) == MANIFEST_SHA, manifest)
    for name, expected in load(manifest)["files"].items():
        check(digest(OLD / name) == expected, name)
    bundle = load(OLD / "review-bundle.json")
    check(
        bundle["bundle_sha256"]
        == BUNDLE_SHA
        == canonical({k: v for k, v in bundle.items() if k != "bundle_sha256"}),
        "wrong bundle",
    )
    check([c["sequence_id"] for c in bundle["clips"]] == list(NOTES), "wrong selection")
    hashes = load(OLD / "sources.json")["files"]
    contract = load(DEMO / "contract-v2.json")
    check(contract["thresholds"] == list(THRESHOLDS.values()), "thresholds changed")
    check(contract["pixel_mae_limit"] == 8, "pixel contract changed")
    check(all(contract["entries"][s]["split"] == "validation" for s in NOTES), "split")
    for clip in bundle["clips"]:
        sid = clip["sequence_id"]
        check(clip["split"] == "validation" and clip["fps"] == 30, sid)
        check(
            clip["video"] == f"media/{sid}.mp4"
            and digest(OLD / clip["video"]) == clip["video_sha256"],
            sid,
        )
        ref = clip["inherited_annotation"]
        check(canonical(ref) == clip["reference_sha256"], sid)
        check(digest(ROOT / ref["source_path"]) == ref["source_sha256"], sid)
    # Only the four sets of CSV and their known contract are needed for this recheck.
    for p in [DEMO / "contract-v2.json", *[p for sid in NOTES for p in csv_paths(sid)]]:
        check(digest(p) == hashes[str(p.relative_to(ROOT))], p)
    return bundle


def csv_paths(sid):
    folder = DEMO / ("pilot" if sid == "fall-19" else "validation")
    return [
        folder / (sid + ext)
        for ext in (".csv", "-events.csv", "-windows.csv", "-actions.csv", "-display.csv")
    ]


def near(a, b):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-7)


def recompute_windows(sid, windows, length):
    check(len(windows) == length - 29, sid)
    rings = {name: [] for name in THRESHOLDS}
    hits = {}
    for i, row in enumerate(windows, 29):
        check(
            row["sequence_id"] == sid
            and row["track_id"] == "1"
            and int(row["sample_index"]) == i
            and near(row["available_at_ms"], i * 1000 / 30),
            i,
        )
        positive = []
        ratios = []
        for name, limit in THRESHOLDS.items():
            raw = row[name + "_raw"]
            ring = rings[name]
            if raw:
                check(row["quality"] == "valid" and math.isfinite(float(raw)), i)
                ring.append(float(raw))
                del ring[:-3]
            else:
                ring.clear()
            k3 = min(ring) if len(ring) == 3 else None
            recorded = row[name + "_k3"]
            check((float(recorded) if recorded else None) == k3, (sid, i, name))
            if k3 is not None:
                ratios.append(k3 / limit)
                if k3 > limit:
                    positive.append(name)
            check((row[name + "_state"] == ALERT) == (name in positive), (sid, i, name))
        ratio = row["combined_k3_ratio"]
        check((near(max(ratios), ratio) if ratios else not ratio), (sid, i))
        check(bool(positive) == (row["combined_state"] == ALERT), (sid, i))
        if positive:
            hits[i] = "+".join(positive)
    return hits


# Independently render reference glyphs, without running the model/demo.
STATE_TEXT = {
    "normal": "normal",
    ALERT: "alert",
    "unknown": "unavailable (pose / tracking)",
    "warming_up": "collecting motion",
}
GREY = (182, 193, 202)
RED = (103, 101, 255)
AMBER = (96, 207, 245)


def template(state, start):
    panel = np.full((116, 320, 3), (26, 21, 17), np.uint8)

    def line(msg, y, scale, color=GREY, weight=1):
        while cv2.getTextSize(msg, 0, scale, weight)[0][0] > 296 and scale > 0.18:
            scale -= 0.02
        cv2.putText(panel, msg, (14, y), 0, scale, color, weight, cv2.LINE_AA)

    line("AE + SHOULDER EVENTS", 19, 0.44)
    if start is None:
        line("NO EVENT YET", 49, 0.65, GREY, 2)
    else:
        line("ALERT RECORDED", 49, 0.65, RED, 2)
        line(f"ID 1 | event at {start / 1000:.2f}s", 72, 0.44, AMBER)
    line("Current: " + STATE_TEXT[state], 97, 0.40)
    return panel.astype(np.float32)


def match(frame, state, start, templates):
    panel = frame[:116, 320:].astype(np.float32)
    delta = np.abs(panel - templates[state, start])
    mae = float(delta[8:108, 10:].mean())
    check(mae < 8, ("right header", mae))
    red = panel[30:56, 14:312]
    colored = (red[:, :, 2] > 150) & (red[:, :, 2] > red[:, :, 1] * 1.5)
    check((int(colored.sum()) > 30) == (start is not None), "history red")

    def distance(key, sub):
        return np.abs(panel[sub] - templates[key][sub]).mean()

    observed = min(STATE_TEXT, key=lambda s: distance((s, None), np.s_[84:103, 14:312]))
    when = min(
        (x for s, x in templates if s == "normal"),
        key=lambda t: distance(("normal", t), np.s_[56:79, 14:312]),
    )
    check((observed, when) == (state, start), ("current/history", observed, when, state, start))
    return round(mae, 5)


def audit_clip(clip):
    sid = clip["sequence_id"]
    states, events, windows, actions, history = map(read_csv, csv_paths(sid))
    times = [float(e["confirmed_start_ms"]) for e in events]
    hits = recompute_windows(sid, windows, len(states))
    check([i for i in hits if i - 1 not in hits] == [round(t * 0.03) for t in times], sid)
    check(len(events) == len(clip["events"]), sid)
    for event, reference in zip(events, clip["events"], strict=True):
        begin = round(float(event["confirmed_start_ms"]) * 0.03)
        last = begin
        while last + 1 in hits:
            last += 1
        check(event["sequence_id"] == sid and event["track_id"] == "1", sid)
        check(near(last * 1000 / 30, event["last_active_ms"]), sid)
        check(
            all(
                event[k] == v if k == "end_reason" else near(event[k], v)
                for k, v in reference.items()
            ),
            sid,
        )
        check(
            near(
                max(float(windows[i - 29]["combined_k3_ratio"]) for i in range(begin, last + 1)),
                event["peak_score"],
            ),
            sid,
        )
    check(clip["first_alarm_ms"] == times[0], sid)
    templates = {(s, t): template(s, t) for s in STATE_TEXT for t in [None, *times]}
    capture = cv2.VideoCapture(str(OLD / clip["video"]))
    check(capture.isOpened() and near(capture.get(cv2.CAP_PROP_FPS), 30), sid)
    rows = []
    visible, withheld = [], []
    for i, (r, a, h, b) in enumerate(zip(states, actions, history, clip["timeline"], strict=True)):
        for row in [r, a, h, b]:
            check(int(row["sample_index"]) == i and near(row["timestamp_ms"], i * 1000 / 30), i)
        check(str(b["source_frame_id"]) == r["source_frame_id"] == a["source_frame_id"], i)
        check(a["track_id"] == r["track_id"] and a["pose_good"] in ("True", "False"), i)
        good = a["pose_good"] == "True"
        state = r["state"]
        expected_state = "warming_up" if i < 29 else windows[i - 29]["combined_state"]
        check(state == b["state"] == (expected_state if good else "unknown"), (sid, i))
        if state == ALERT:
            visible.append(i)
        if i in hits and not good:
            check(state == "unknown" and r["reason"] == "low_confidence", i)
            withheld.append(i)
        past = [start for start in times if start <= float(r["timestamp_ms"])]
        latest = past[-1] if past else None
        check(len(past) == int(h["history_event_count"]), i)
        check(
            (float(h["history_event_start_ms"]) if h["history_event_start_ms"] else None) == latest
            and h["history_track_id"] == ("1" if past else ""),
            i,
        )
        ok, frame = capture.read()
        check(ok and frame.shape == (596, 640, 3), i)
        mae = match(frame, state, latest, templates)
        rows.append(
            {
                "sequence_id": sid,
                "sample_index": i,
                "source_frame_id": r["source_frame_id"],
                "sample_ms": round(float(r["timestamp_ms"]), 6),
                "action": a["label"],
                "pose_good": good,
                "active_branch": hits.get(i, ""),
                "current": state,
                "reason": r["reason"],
                "history_events": len(past),
                "last_event_ms": latest,
                "panel_mae": mae,
            }
        )
    check(not capture.read()[0], sid)
    capture.release()
    check(
        len(visible) == clip["current_alert_frames"] and visible[0] == round(times[0] * 0.03), sid
    )
    fi = visible[0]
    ref = clip["inherited_annotation"]
    if sid == "fall-19":
        pose = next(
            x
            for x in read_csv(ROOT / ref["source_path"])
            if int(x["source_frame_id"]) == int(states[fi]["source_frame_id"])
        )
        check(
            pose["phase"] == ref["phase_at_first_alert"] == "transition"
            and pose["pose_check"] == ref["pose_at_first_alert"] == "wrong_or_drift",
            sid,
        )
        relation = "transition"
    else:
        source = next(x for x in load(ROOT / ref["source_path"]) if x["sequence_id"] == sid)
        check(all(ref[k] == source[k] for k in ("onset_bounds_ms", "impact_bounds_ms")), sid)
        lo, hi = ref["onset_bounds_ms"]
        check(lo <= times[0] < ref["impact_bounds_ms"][0], sid)
        relation = (
            "onset_uncertainty" if times[0] <= hi else "between_latest_onset_and_earliest_impact"
        )
    indices, pose_opinion, text, short = NOTES[sid]
    check(fi in indices and all(0 <= k < len(rows) for k in indices), sid)
    check(actions[fi]["observation_frame_id"] == states[fi]["source_frame_id"], sid)
    first_end = fi
    while first_end + 1 in visible:
        first_end += 1
    summary = {
        "sequence_id": sid,
        "split": "validation",
        "video_sha256": clip["video_sha256"],
        "reference_sha256": clip["reference_sha256"],
        "inherited_annotation": ref,
        "ai_visual_sample_indices": indices,
        "ai_judgments": {
            "timing_relation": "during_fall",
            "subject_pose": pose_opinion,
            "notes": text,
            "display_clarity": "slow_only",
            "display_clarity_basis": "AI replay recommendation only",
            "brief": short,
        },
        "reference_relation": relation,
        "first_alarm_ms": times[0],
        "first_alarm_sample_index": fi,
        "first_source_frame_id": int(states[fi]["source_frame_id"]),
        "first_observation_ms": float(actions[fi]["available_at_ms"]),
        "first_action": actions[fi]["label"],
        "first_trigger": hits[fi],
        "first_visible_span_frames": first_end - fi + 1,
        "events": [
            {
                **event,
                "start_branch": hits[round(event["confirmed_start_ms"] * 0.03)],
                "current_alert_at_start": round(event["confirmed_start_ms"] * 0.03) in visible,
            }
            for event in clip["events"]
        ],
        "frames": len(rows),
        "window_rows": len(windows),
        "fused_active_samples": len(hits),
        "current_alert_indices": visible,
        "withheld_active_indices": withheld,
        "panel_max_mae": max(r["panel_mae"] for r in rows),
    }
    return summary, rows


def audit():
    bundle = sources()
    frames, clips = [], []
    for clip in bundle["clips"]:
        summary, rows = audit_clip(clip)
        frames.extend(rows)
        clips.append(summary)
    totals = {
        "frames": len(frames),
        "window_rows": sum(c["window_rows"] for c in clips),
        "event_count": sum(len(c["events"]) for c in clips),
        "visible_event_starts": sum(
            e["current_alert_at_start"] for c in clips for e in c["events"]
        ),
        "active_samples": sum(c["fused_active_samples"] for c in clips),
        "current_alert_frames": sum(len(c["current_alert_indices"]) for c in clips),
        "withheld_samples": sum(len(c["withheld_active_indices"]) for c in clips),
        "panel_max_mae": max(c["panel_max_mae"] for c in clips),
    }
    check(
        totals["frames"] == 420
        and totals["current_alert_frames"] == 31
        and totals["active_samples"] == 33
        and totals["event_count"] == 6,
        totals,
    )
    report = {
        "schema": "ur_shoulder_display_ai_review_v1",
        "review_id": QA.name,
        "annotation_origin": "ai_assisted_visual_review",
        "human_attested": False,
        "review_scope": "validation_display_only",
        "new_temporal_ground_truth": False,
        "model_or_metrics_changed": False,
        "training": False,
        "test_access": False,
        "bundle_sha256": BUNDLE_SHA,
        "source_manifest_sha256": MANIFEST_SHA,
        "note": "原人工參照唯讀。AI 抽幀判讀動作與骨架，逐幀比對右側欄位。慢放為觀看建議，未測試真人閱讀速度。",
        "thresholds": THRESHOLDS,
        "totals": totals,
        "clips": clips,
    }
    return report, frames


def main():
    check(sys.argv[1:] in (["check"], ["save"], ["verify"]), "use check, save or verify")
    stage = sys.argv[1]
    if stage == "save":
        check(not OUT.exists(), "refuse to overwrite review directory")
    report, rows = audit()
    if stage == "save":
        OUT.mkdir(exist_ok=False)
        with (OUT / RESULT).open("x", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
        with (OUT / "frame-audit.csv").open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    if stage in ("save", "verify"):
        check(load(OUT / RESULT) == report, "review changed")
        check(
            read_csv(OUT / "frame-audit.csv")
            == [{k: "" if v is None else str(v) for k, v in row.items()} for row in rows],
            "CSV changed",
        )
    print(json.dumps(report["totals"]))


if __name__ == "__main__":
    main()

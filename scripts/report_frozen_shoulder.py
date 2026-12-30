"""Summarize the sealed paired comparison without importing a model or scoring any input."""

import argparse
import csv
import io
import json
import statistics
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from scipy.stats import binomtest

if __package__:
    from . import verify_frozen_shoulder as audit
else:
    import verify_frozen_shoulder as audit

OUT = audit.OUT
ROOT = audit.ROOT


def paired(seq, archived, windows, display, thresholds):
    sid = seq["sequence_id"]
    truth = int(seq["label"])
    old, new = int(archived["prediction"]), int(seq["prediction"])
    active = [r for r in windows if r["combined_state"] == audit.ALERT]
    first = min(active, key=lambda a: int(a["sample_index"]), default=None)
    branch, sources, refs = "", [], []
    if first:
        branch = "+".join(k for k in ("wide", "shoulder") if first[k + "_state"] == audit.ALERT)
        idx = int(first["sample_index"])
        triplet = [
            a
            for a in windows
            if idx - 2 <= int(a["sample_index"]) <= idx and a["track_id"] == first["track_id"]
        ]
        audit.check(len(triplet) == 3, sid)
        sources = [r["source_frame_id"] for r in triplet]
        refs = [r["reference_source_frame_id"] for r in triplet]
    old_ms = audit.num(archived["first_alarm_ms"])
    new_ms = audit.num(seq["first_alarm_ms"])
    ae_peak = max(float(r["wide_raw"]) for r in windows if r["wide_raw"])
    shoulder = max(float(r["shoulder_k3"]) for r in windows if r["shoulder_k3"])
    audit.check(
        audit.equal(shoulder, seq["shoulder_k3_max"])
        and audit.equal(archived["sequence_score"], seq["wide_score"])
        and int(seq["wide_current_alert_frames"])
        == sum(bool(json.loads(d["wide_visible_tracks"])) for d in display),
        sid,
    )
    return {
        "sequence_id": sid,
        "truth": "Fall" if truth else "ADL",
        "wide_outcome": ("T" if old == truth else "F") + ("P" if old else "N"),
        "combined_outcome": ("T" if new == truth else "F") + ("P" if new else "N"),
        "change": "same" if old == new else ("recovered" if new == truth else "new_error"),
        "wide_raw_max": ae_peak,
        "wide_raw_above_threshold": sum(
            bool(r["wide_raw"]) and float(r["wide_raw"]) > thresholds["wide_threshold"]
            for r in windows
        ),
        "wide_k3_max": seq["wide_score"],
        "shoulder_k3_max": shoulder,
        "shoulder_k3_margin": shoulder - thresholds["shoulder_threshold"],
        "combined_peak_ratio": seq["sequence_score"],
        "wide_first_ms": old_ms,
        "combined_first_ms": new_ms,
        "earlier_ms": old_ms - new_ms if old_ms is not None and new_ms is not None else None,
        "first_branch": branch,
        "first_track": first["track_id"] if first else None,
        "first_k3_reference_ids": "|".join(refs),
        "first_k3_source_ids": "|".join(sources),
        "first_shoulder_k3": first["shoulder_k3"] if first else None,
        "wide_k3_endpoints": len({r["sample_index"] for r in windows if r["wide_k3"]}),
        "shoulder_k3_endpoints": seq["shoulder_k3_endpoints"],
        "wide_active_ticks": sum(r["wide_state"] == audit.ALERT for r in windows),
        "combined_active_ticks": len(active),
        **{
            k: seq[k]
            for k in (
                "n_valid_endpoints",
                "n_scheduled_endpoints",
                "window_coverage",
                "event_count",
                "wide_current_alert_frames",
                "current_alert_frames",
                "first_current_alert_ms",
            )
        },
    }


def samples(row, lock):
    """Index only six raw stills per changed decision. Verify identity without decoding."""
    sid = row["sequence_id"]
    prefix = f"data/cache/ur-human-isotropic-001/poses/{sid}-"
    (source,) = [k for k in lock["source_sha256"] if k.startswith(prefix) and k.endswith(".json")]
    pose = audit.read(ROOT / source)
    audit.check(pose["sequence_id"] == sid and pose["split"] == "test", sid)
    start = int(row["first_k3_source_ids"].split("|")[-1])
    anchor = int(row["first_k3_reference_ids"].split("|")[-1])
    frame_ids = [start - 16, anchor, start, start + 6, start + 15, start + 36]
    for i, frame_id in enumerate(frame_ids):
        frame_id = min(len(pose["frames"]), max(1, frame_id))
        meta = pose["frames"][frame_id - 1]
        file = pose["source_identity"]["files"][frame_id - 1]
        rel = Path("data/raw/urfall") / sid / file["path"]
        audit.check(
            meta["source_frame_id"] == frame_id and audit.sha(ROOT / rel) == file["sha256"], rel
        )
        yield {
            "sequence_id": sid,
            "combined_first_ms": row["combined_first_ms"],
            "position": ("before", "reference", "alarm_source", "after1", "after2", "after3")[i],
            "source_frame_id": frame_id,
            "source_timestamp_ms": meta["timestamp_ms"],
            "file": rel.as_posix(),
            "sha256": file["sha256"],
        }


def measures(data, grid, windows):
    shifts = [s["earlier_ms"] for s in data if s["earlier_ms"] is not None]
    wins = [s["sequence_id"] for s in data if s["change"] == "recovered"]
    losses = [s["sequence_id"] for s in data if s["change"] == "new_error"]
    reasons = {}
    for r in windows:
        reasons.setdefault((r["sequence_id"], r["sample_index"]), set()).add(r["quality"])
    missed = Counter("+".join(sorted(v)) for v in reasons.values() if "valid" not in v)
    info = {
        "recovered": wins,
        "new_errors": losses,
        "paired_first_alarms": len(shifts),
        "earlier": sum(x > 0 for x in shifts),
        "unchanged": shifts.count(0),
        "later": sum(x < 0 for x in shifts),
        "median_earlier_ms": statistics.median(shifts),
        "missed_endpoints": dict(missed),
        "exploratory_mcnemar_exact_two_sided": binomtest(len(wins), len(wins) + len(losses)).pvalue,
    }
    for name, event_file, key, alert in [
        ("wide", "wide-events.csv", "wide_visible_tracks", "wide_state"),
        ("combined", "events.csv", "visible_tracks", "combined_state"),
    ]:
        events = audit.rows(OUT / event_file)
        visible = {
            (r["sequence_id"], r["timestamp_ms"], str(t)) for r in grid for t in json.loads(r[key])
        }
        hidden = [
            (e["sequence_id"], e["confirmed_start_ms"])
            for e in events
            if (e["sequence_id"], e["confirmed_start_ms"], e["track_id"]) not in visible
        ]
        active = {(r["sequence_id"], r["sample_index"]) for r in windows if r[alert] == audit.ALERT}
        audit.check(len(active) == sum(r[alert] == audit.ALERT for r in windows), name)
        info[name] = {
            "events": len(events),
            "hidden_event_starts": hidden,
            "videos_with_multiple_events": sum(
                n > 1 for n in Counter(e["sequence_id"] for e in events).values()
            ),
            "active_ticks": len(active),
            "visible_ticks": sum(bool(json.loads(r[key])) for r in grid),
            "videos_with_visible_alarms": len({r[0] for r in visible}),
        }
    return info


def matrix(old, new):
    im = Image.new("RGB", (1500, 810), "#f4f7fa")
    draw = ImageDraw.Draw(im)

    def label(x, y, txt, size, color="#132e45", bold=False, align="mm"):
        font = ImageFont.truetype("C:/Windows/Fonts/msjh" + ("bd" if bold else "") + ".ttc", size)
        draw.text((x, y), txt, font=font, fill=color, anchor=align)

    label(65, 61, "原 23 支 Test 影片的判定結果", 43, bold=True, align="lm")
    label(
        66,
        121,
        "UR-FALL  /  " + new["protocol_id"] + "    ·    每支影片計一次",
        25,
        "#45637a",
        align="lm",
    )
    for x, title, record in [(60, "wide AE", old), (770, "wide AE ＋ 雙肩下移", new)]:
        draw.rounded_rectangle((x, 165, x + 670, 711), 23, fill="white", outline="#d8e0ea", width=2)
        label(x + 32, 217, title, 33, bold=True, align="lm")
        label(
            x + 634,
            217,
            f"可判定 {record['n_evaluable']} / {record['n_total']}",
            22,
            "#496578",
            align="rm",
        )
        for j, head in enumerate(["判為正常", "發出警示"]):
            label(x + 288 + 228 * j, 297, head, 24, bold=True)
        for i, row in enumerate(record["outcomes_with_unknown"]):
            label(x + 92, 393 + 142 * i, ["正常  8", "跌倒  15"][i], 25, bold=True)
            for j, value in enumerate(row[:2]):
                cx, cy = x + 288 + 228 * j, 393 + 142 * i
                fill, ink = (
                    ("#d9efea", "#0b6054")
                    if i == j
                    else (("#ffe5d6", "#9c361c") if value else ("#f0f4f8", "#577183"))
                )
                draw.rounded_rectangle((cx - 108, cy - 65, cx + 108, cy + 65), 10, fill=fill)
                label(cx, cy - 13, str(value), 49, ink, True)
                label(cx, cy + 35, [["正確排除", "誤報"], ["漏報", "正確檢出"]][i][j], 21, ink)
        label(
            x + 334,
            654,
            f"Accuracy  {record['operational_accuracy']:.2%}      "
            f"Fall F1  {record['sequence_fall_f1']:.4f}",
            27,
            bold=True,
        )
    label(
        750, 761, "兩版均可判定 23 / 23 支   ·   影片判對不代表警示時間已獲人工確認", 24, "#45637a"
    )
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def markdown(old, new, data, details):
    lines = [
        "# 凍結 wide AE 與雙肩下移的 Test 配對評估",
        "",
        f"2026-12-19　｜　`{new['protocol_id']}`　｜　計分單位為影片",
        "",
        "![相同影片上的兩版混淆矩陣](confusion-matrix.png)",
        "",
        "| 版本 | 整體 Accuracy | 可判定 Accuracy | Fall Precision | Fall Recall | Fall F1 | 誤報 | 漏報 | unknown |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in [("wide AE", old), ("wide AE＋雙肩", new)]:
        tp, fp, fn, tn = (m[k] for k in ("TP", "FP", "FN", "TN"))
        lines.append(
            f"| {name} | {tp + tn}/{m['n_total']} ({m['operational_accuracy']:.2%}) "
            f"| {tp + tn}/{m['n_evaluable']} ({m['sequence_accuracy']:.2%}) "
            f"| {tp}/{tp + fp} ({m['sequence_fall_precision']:.2%}) "
            f"| {tp}/{tp + fn} ({m['sequence_fall_recall']:.2%}) "
            f"| {2 * tp}/{2 * tp + fp + fn} ({m['sequence_fall_f1']:.4f}) "
            f"| {fp} | {fn} | {m['n_unknown']} |"
        )
    lines += [
        "",
        "兩版均可判定全部 8 支正常及 15 支跌倒，兩版的全跌倒 Recall 與二元 Recall 相同。",
        f"共同有效窗口覆蓋率 {new['window_coverage']:.2%}。雙肩只在合格窗口上計算，兩路各自連續三窗達標再聯集。",
        "",
        "## 改變判定的影片",
        "",
        "| 影片 | wide → 合併 | AE 單窗最高 | AE K3 最高 | 雙肩 K3 最高 | 首警示（秒） |",
        "|---|---|---|---|---|---|",
    ]
    for s in data:
        if s["change"] != "same":
            lines.append(
                f"| {s['sequence_id']} | {s['wide_outcome']} → {s['combined_outcome']} "
                f"| {s['wide_raw_max']:.6f} | {float(s['wide_k3_max']):.6f} "
                f"| {s['shoulder_k3_max']:.9f} | {s['combined_first_ms'] / 1000:.3f} |"
            )
    lines += [
        "",
        f"原漏報的 {len(details['recovered'])} 支均由雙肩補回。合併版漏報 0 支、無法判定 0 支。",
        "新增誤報 adl-14 在下蹲時雙肩下移略過門檻，首次連續三格包含同一對來源影格重複使用。保留原判定。",
        (
            f"兩版皆檢出的 {details['paired_first_alarms']} 支中，{details['earlier']} 支提早、"
            f"{details['unchanged']} 支持平，中位提早 {details['median_earlier_ms'] / 1000:.3f} 秒。"
        ),
        "",
        (
            "本次使用凍結的真實骨架與 ST-GCN 快取，每片完成一次 AE 推論與雙肩合併。"
            "無重訓或調參。Test 曾用於先前評估，按序列切分且未保證人物隔離。"
            "小樣本結果不能直接外推到新場域，分數不可解讀為機率。"
            "時間為影片內的警示位置，沒有人工跌倒或落地時間真值。顯示條件以時間格回放核對，未重製 Test 影片。"
        ),
        "",
        (
            "[逐片比較](paired-comparison.csv) · [事件](events.csv) · [完整分析與限制]"
            "(../../docs/ur-wide-shoulder-test-20261219.md) · [凍結證據](lock.json)"
        ),
    ]
    return "\n".join(lines) + "\n"


def csv_bytes(rows):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode("utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-once", action="store_true", help="Create new reports exclusively")
    args = parser.parse_args()
    verification = audit.main()
    audit.check(
        verification["max_wide_score_delta"] == verification["changed_wide_window_states"] == 0
        and not verification["changed_wide_predictions_or_first_times"]
        and verification["same_wide_event_intervals_and_reasons"],
        "Archived wide mismatch",
    )
    lock = audit.read(OUT / "lock.json")
    prior = ROOT / lock["old_wide_test"]
    old, new = [audit.read(d / "metrics.json") for d in (prior, OUT)]
    audit.check(old["n_unknown"] == new["n_unknown"] == 0, "Report only for fully scored cohort")
    archived = {r["sequence_id"]: r for r in audit.rows(prior / "sequence-results.csv")}
    grid, windows = [audit.rows(OUT / k) for k in ("display-grid.csv", "window-results.csv")]
    ww, dd = audit.groups(windows), audit.groups(grid)
    data = []
    for r in audit.rows(OUT / "sequence-results.csv"):
        sid = r["sequence_id"]
        data.append(paired(r, archived[sid], ww[sid], dd[sid], lock["branch"]))
    details = measures(data, grid, windows)
    frames = [f for r in data if r["change"] != "same" for f in samples(r, lock)]
    details["verified_rgb_samples"] = len(frames)
    details["intervals_95pct_exact_independent_video_assumption"] = {}
    for metric, k, n in (
        ("accuracy", new["TP"] + new["TN"], new["n_total"]),
        ("recall", new["TP"], new["TP"] + new["FN"]),
        ("false_positive_rate", new["FP"], new["FP"] + new["TN"]),
    ):
        details["intervals_95pct_exact_independent_video_assumption"][metric] = list(
            binomtest(k, n).proportion_ci()
        )

    def dump(obj):
        return (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()

    reports = {
        audit.QA / "independent-verification.json": dump(verification),
        OUT / "paired-comparison.csv": csv_bytes(data),
        OUT / "case-samples.csv": csv_bytes(frames),
        OUT / "paired-diagnostics.json": dump(details),
        OUT / "confusion-matrix.png": matrix(old, new),
        OUT / "evaluation-summary.md": markdown(old, new, data, details).encode(),
    }
    if args.save_once:
        audit.check(not any(p.exists() for p in reports), "No overwrites permitted")
        for p, content in reports.items():
            with p.open("xb") as f:
                f.write(content)
    for path, content in reports.items():
        audit.check(path.read_bytes() == content, path)
    print(json.dumps(details, ensure_ascii=False))


if __name__ == "__main__":
    main()

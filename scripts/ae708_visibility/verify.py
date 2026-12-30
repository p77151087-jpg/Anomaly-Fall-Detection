"""Offline verification of the new display against the sealed classroom run."""

import argparse
import csv
import json
from pathlib import Path
from xml.etree import ElementTree

from fall_detect.io_utils import sha256
from scripts.squared_live.verify import check, check_files, read, table

PREV = "classroom-squared-20261222-001"
OLD = Path("outputs") / PREV / "batch-01"
PIN = Path("docs/validation") / PREV / "delivery.json"
DIGEST = "96346b539c7a3ce2662cfdc0de626210a2c737d01df1817d53f65dd70398331f"
TAG = "ae708-visibility-20261222-001"
OUT = Path("outputs") / TAG
QA = Path("docs/validation") / TAG
FOCUS = ("fall-30", "fall-18", "fall-19")
TAU = 0.6417872905731201


def stable(row):
    return {k: v for k, v in row.items() if k not in {"elapsed", "fps"}}


def session(base, sid):
    return base / "sessions" / read(base / "browser" / f"{sid}.json")["run"]


def audit_notice(folder, sid, ticks, events):
    """Check the record with event CSV timestamps, not the page's emitted notifications."""
    states = read(folder / f"{sid}-notice.json")
    entries = sorted(
        (round(float(e["confirmed_start_ms"]) * 0.03), int(e["track_id"])) for e in events
    )
    marked = red = held = 0
    for t, shown in zip(ticks, states, strict=True):
        i = t["i"]
        check(
            shown["red"] == bool(t["visible"]) and shown["position"] == f"{i + 1} / {len(ticks)}",
            (sid, i, "overlay"),
        )
        red += shown["red"]
        eligible = [a for a in entries if a[0] <= i]
        if not eligible:
            check(
                shown["state"] == "idle"
                and not shown["displayed"]
                and shown["onset"] is None
                and not shown["stamp"],
                (sid, i, "premature alert"),
            )
            continue
        first, k = eligible[-1]
        onset = ticks[first]
        counts = {p["id"]: p["count"] for p in onset["counts"]}
        check(
            shown["state"] == "recorded"
            and shown["displayed"]
            and shown["onset"] == str(first)
            and shown["track"] == str(k)
            and shown["stamp"] == f"{onset['ms'] / 1000:.3f} s"
            and shown["visible"] == str(k in onset["visible"]).lower()
            and f"{counts[k]}/13" in shown["detail"]
            and not shown["slow"],
            (sid, i, "notice"),
        )
        marked += 1
        held += not shown["red"]
    checks = []
    if sid in FOCUS or sid == "fall-09":
        for j, (i, track) in enumerate(entries):
            log = read(folder / f"{sid}-review-{j}.json")
            review = log["samples"]
            paused = log["paused"]
            check(
                [int(v["position"].split("/")[0]) - 1 for v in review] == list(range(i - 24, i + 1))
                and paused["displayed"]
                and paused["onset"] == str(i)
                and paused["track"] == str(track)
                and paused["position"] == f"{i + 1} / {len(ticks)}"
                and paused["red"] == bool(ticks[i]["visible"])
                and paused["slow"]
                and log["duration_ms"] == review[-1]["clock"] - review[0]["clock"],
                (sid, "review order"),
            )
            for v, t in zip(review, ticks[i - 24 : i + 1], strict=True):
                check(v["red"] == bool(t["visible"]), (sid, t["i"], "replay quality"))
            pause = paused["clock"] - review[-1]["clock"]
            check(
                2800 <= log["duration_ms"] <= 5900 and pause >= (2000 if sid in FOCUS else 400),
                (sid, pause),
            )
            checks.append(
                {
                    "id": sid,
                    "event": j + 1,
                    "track": track,
                    "at_s": round(ticks[i]["ms"] / 1000, 3),
                    "frames": len(review),
                    "duration_s": round(log["duration_ms"] / 1000, 3),
                    "still_paused_after_s": round(pause / 1000, 3),
                    "red_at_pause": paused["red"],
                    "prior_speed": log["restored_speed"],
                }
            )
    return red, marked, held, checks


def audit_clip(base, sid, old_row):
    folder = base / "browser"
    p = session(base, sid)
    old = session(OLD, sid)
    for filename in ["poses.json", "windows.csv", "events.csv", "vectors.npz"]:
        check(sha256(p / filename) == sha256(old / filename), (sid, filename))
    meta = read(p / "summary.json")
    old_meta = read(old / "summary.json")
    for key in (
        "sid",
        "source_hash",
        "recipe",
        "method",
        "threshold",
        "split",
        "base_recipe",
        "device",
        "events",
        "features",
        "windows",
        "samples",
        "decoded",
        "visible",
        "loads",
        "forward",
        "pins",
        "input_kind",
    ):
        check(meta[key] == old_meta[key], (sid, key))
    check(
        meta["device"] == "cuda"
        and not meta["previous_features_used"]
        and meta["input_kind"] == "raw_rgb_sequence"
        and meta["threshold"] == TAU
        and meta["fps"] == meta["decoded"] / meta["seconds"],
        sid,
    )
    ticks = read(p / "timeline.json")
    old_ticks = read(old / "timeline.json")
    ui = read(folder / f"{sid}-display.json")
    for t, b, v in zip(ticks, old_ticks, ui, strict=True):
        check(
            stable(t) == stable(b)
            and v[2] == t["state"]
            and v[3] == bool(t["visible"]) == (v[13] == "4px")
            and t["fps"] == t["decoded"] / t["elapsed"],
            (sid, t["i"], "timeline"),
        )
        for n, key in [(4, "k3"), (5, "raw")]:
            check(
                v[n] == "—" if t[key] is None else abs(float(v[n]) - t[key]) < 5.01e-8,
                (sid, t["i"], key),
            )
        frame = f"{t['i']:05d}.jpg"
        check(sha256(p / "frames" / frame) == sha256(old / "frames" / frame), (sid, frame))
    events = table(p / "events.csv")
    check(len(events) == int(old_row["events"]), (sid, "events"))
    red, marked, held, checks = audit_notice(folder, sid, ticks, events)
    check(red == int(old_row["visible_ticks"]) and (marked > 0) == bool(events), sid)
    raw = [v for v in table(p / "windows.csv") if v["event_score"]]
    prediction = any(float(v["event_score"]) > TAU for v in raw)
    check(prediction == bool(events) and raw, (sid, "prediction"))
    label = sid.startswith("fall-")
    outcome = ("T" if label == prediction else "F") + ("P" if prediction else "N")
    check(outcome == old_row["outcome"], (sid, "outcome"))
    first = min((float(a["confirmed_start_ms"]) for a in events), default=None)
    return {
        "id": sid,
        "outcome": outcome,
        "events": len(events),
        "first_s": "" if first is None else round(first / 1000, 3),
        "red_before": int(old_row["visible_ticks"]),
        "red_now": red,
        "record_ticks": marked,
        "record_without_red": held,
        "samples": len(ticks),
        "rgb": meta["decoded"],
        "valid_windows": meta["features"],
        "windows": meta["windows"],
        "seconds": meta["seconds"],
        "fps": meta["fps"],
        "run": p.name,
    }, checks


def audit(base):
    check(sha256(PIN) == DIGEST, "old delivery")
    check_files(read(PIN))
    check_files(read(OLD / "complete.json"))
    check_files(read(OLD / "start.json")["protected"])
    start = read(base / "start.json")
    check(start["mode"] == "raw_rgb" and start["old_delivery"] == DIGEST, "wrong scope")
    check_files(start["code"])
    check_files(read(base / "complete.json"))
    fixture = OUT / "fixture-03"
    check_files(read(fixture / "complete.json"))
    check(
        read(fixture / "start.json")["code"] == start["code"]
        and not (fixture / "sessions").exists(),
        "fixture",
    )
    clips = table(PIN.parent / "clips.csv")
    ids = [v["id"] for v in clips]
    check(
        len(set(ids)) == len(ids) == 23
        and set(ids) == set(start["order"])
        and list(FOCUS) + ["adl-35"] == start["order"][:4] == read(base / "pilot.json")["ids"]
        and len(list((base / "sessions").iterdir())) == 23,
        "pass count",
    )
    rows, review = [], []
    for item in clips:
        row, tests = audit_clip(base, item["id"], item)
        rows.append(row)
        review.extend(tests)

    def total(k):
        return sum(row[k] for row in rows)

    xml = ElementTree.parse(QA / "risk-final.xml").find("testsuite")
    check(all(int(xml.get(k)) == 0 for k in ["errors", "failures", "skipped"]), "tests")
    result = {
        "batch": base.as_posix(),
        "unchanged": len(rows),
        "risk_tests": int(xml.get("tests")),
        "old_protected": len(read(OLD / "start.json")["protected"]),
        "old_batch_files": len(read(OLD / "complete.json")),
        "new_batch_files": len(read(base / "complete.json")),
        "n": len(rows),
        "detected_falls": sum(r["outcome"] == "TP" for r in rows),
        "correct_adl": sum(r["outcome"] == "TN" for r in rows),
        "unknown": 0,
        "red_falls": sum(bool(r["red_now"]) for r in rows if r["id"].startswith("fall-")),
        "record_falls": sum(bool(r["record_ticks"]) for r in rows if r["id"].startswith("fall-")),
        "record_adl": sum(bool(r["record_ticks"]) for r in rows if r["id"].startswith("adl-")),
        **{
            k: total(k)
            for k in (
                "events",
                "red_before",
                "red_now",
                "record_ticks",
                "record_without_red",
                "samples",
                "rgb",
                "valid_windows",
                "windows",
                "seconds",
            )
        },
        "fps": total("rgb") / total("seconds"),
        "review": review,
    }
    return rows, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--batch", type=Path, default=OUT / "raw-01")
    args = parser.parse_args()
    rows, result = audit(args.batch)
    path = QA / "clips.csv"
    summary = QA / "summary.json"
    if args.record:
        check(
            not any(f.exists() for f in [path, summary, QA / "delivery.json"]), "existing results"
        )
        with path.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with summary.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
    check(
        table(path) == [{k: str(v) for k, v in row.items()} for row in rows]
        and read(summary) == result,
        "CSV contents",
    )
    if (QA / "delivery.json").exists():
        check_files(read(QA / "delivery.json"))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

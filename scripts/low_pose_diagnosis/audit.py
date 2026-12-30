"""Independent table audit. Default verifies the sealed delivery and both parent manifests."""

import math
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from scripts.predictive_ae.protocol import check, hashes, read, save, sha256, table, verify_files

from .continuity import records
from .sources import GROUPS, OUT, PAIRS, QA, REPORT, SRC, release_files, scope

SEAL = QA / "delivery.json"
RESULT = QA / "tables.json"


def close(a, b, atol=1e-6):
    check(math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=atol), "Numeric mismatch")


def verify_tables():
    old = release_files()
    _, items = scope()
    stats = read(QA / "verification.json")
    meta = read(QA / "centering.json")
    sensitivity = read(QA / "sensitivity.json")
    images = stats["inspected_source_sha256"] | meta["extra_images"]
    verify_files(images)
    check(len(old) == 1494 and len(images) == 32 and len(items) == 47, "Source counts")
    check(
        not any(stats[k] for k in ("test_evaluated", "fit", "calibrated", "demo_changed")), "Scope"
    )
    check(
        sensitivity["strict_stgcn"]["strict"]
        and sensitivity["strict_stgcn"] == meta["strict"]
        and sensitivity["motion_batch_max_abs"]
        == sensitivity["mse_control_max_abs"]
        == meta["max_untouched_diff"]
        == 0,
        "Probe parity",
    )
    sustained = table(OUT / "sustained-descent.csv")
    check(sustained == [{k: str(v) for k, v in row.items()} for row in records()], "Continuity")
    for row in sustained:
        check(
            float(row["common_d6_min"]) == min(float(row[f"d6_{i}"]) for i in range(3)),
            "Endpoint triplet",
        )
    windows = table(OUT / "windows.csv")
    roll = table(OUT / "peaks.csv")
    peaks = {(a["sequence_id"], a["model"]): a for a in roll}
    check(len(peaks) == len(roll) == 94, "Peaks")
    clips = defaultdict(dict)
    for row in windows:
        sid = row["sequence_id"]
        check(
            (row["split"], int(row["label"])) == (items[sid]["split"], items[sid]["label"]),
            "Split change",
        )
        key = int(row["track"]), int(row["tick"])
        check(
            key not in clips[sid]
            and int(row["good30"]) >= 24
            and 612 <= int(row["observed"]) <= 708,
            "Bad window",
        )
        clips[sid][key] = row
    check(clips.keys() == items.keys() and len(windows) == 6001, "Window scope")
    by_video = table(OUT / "video-context.csv")
    check(
        len(by_video) == 47 and {a["sequence_id"] for a in by_video} == set(items),
        "Per-clip population",
    )
    for v in by_video:
        rows = clips[v["sequence_id"]].values()
        for key in ("common_d6_max", "motion_rms_z", "body_v5_max", "shoulder_v3_max"):
            check(float(v[key]) == max(float(a[key]) for a in rows if a[key]), "Maxima")
    results = {}
    for name, tag in PAIRS.items():
        parent = Path("outputs") / tag
        tau = read(parent / "summary.json")["new"]["threshold"]
        seq = table(parent / "new-sequences.csv")
        by_id = {a["sequence_id"]: a for a in seq}
        check(
            len(seq) == len(by_id) == 23
            and set(by_id) == {k for k, a in items.items() if a["split"] == "validation"},
            "Validation IDs",
        )
        events = table(parent / "new-events.csv")
        truth = {
            (a["sequence_id"], int(a["track_id"]), int(a["sample_index"])): a
            for a in table(parent / "new-windows.csv")
            if a["raw_score"]
        }
        check(len(truth) == 2363, "Originals")
        cm = Counter()
        active = {}
        event_runs = []
        n_windows = n_k3 = n_sched = 0
        for sid, rows in clips.items():
            best = -math.inf
            run = []
            valid, k3, when = set(), set(), []
            prior = None
            for (tr, tick), a in sorted(rows.items()):
                value = float(a[name + "_raw"])
                check(
                    math.isfinite(value) and value >= 0 and float(a[name + "_tau"]) == tau, "Score"
                )
                close(sum(float(a[name + "_" + k]) for k in GROUPS), value)
                if prior != (tr, tick - 1):
                    run = []
                prior = tr, tick
                run = (run + [value])[-3:]
                k = min(run) if len(run) == 3 else None
                check(a[name + "_k3"] == ("" if k is None else str(k)), "Rolling min")
                if k is not None:
                    best = max(best, k)
                    k3.add(tick)
                if sid not in by_id:
                    continue
                valid.add(tick)
                orig = truth.pop((sid, tr, tick))
                check(
                    value == float(orig["raw_score"]) and a[name + "_k3"] == orig["event_score"],
                    "Official score",
                )
                on = k is not None and k > tau
                check(on == (orig["state"] == "suspected_fall"), "Strict comparison")
                if on:
                    ms = float(a["ms"])
                    active.setdefault((sid, tick), set()).add(str(tr))
                    when.append(ms)
                    if event_runs and event_runs[-1][:3] == [sid, tr, tick - 1]:
                        event_runs[-1][2] = tick
                        event_runs[-1][-1] = ms
                    else:
                        event_runs.append([sid, tr, tick, ms, ms])
            peak = peaks[sid, name]
            triple = [
                rows[int(peak["track"]), t]
                for t in range(int(peak["first"]), int(peak["last"]) + 1)
            ]
            low = min(triple, key=lambda a: float(a[name + "_raw"]))
            check(
                len(triple) == 3
                and low["tick"] == peak["limiting_tick"]
                and float(low[name + "_raw"]) == best == float(peak["peak_k3"]),
                "Bottleneck",
            )
            close(float(peak["margin"]), best - tau)
            for k in GROUPS:
                check(low[name + "_" + k] == peak["limiting_" + k], "Attribution")
            if sid not in by_id:
                continue
            b = by_id[sid]
            label = items[sid]["label"]
            outcome = ("T" if (best > tau) == bool(label) else "F") + ("P" if best > tau else "N")
            check(
                not b["unknown_reason"]
                and outcome == b["outcome"]
                and float(b["sequence_score"]) == best,
                "Decision",
            )
            check(
                int(b["n_valid_endpoints"]) == len(valid) and int(b["n_k3_endpoints"]) == len(k3),
                "Count once per tick",
            )
            check(
                (min(when) if when else None)
                == (float(b["first_alarm_ms"]) if b["first_alarm_ms"] else None),
                "Alarm time",
            )
            cm[outcome] += 1
            n_windows += len(valid)
            n_k3 += len(k3)
            n_sched += int(b["n_scheduled_endpoints"])
        check(not truth and (n_sched, n_windows, n_k3) == (2710, 2287, 2237), "Coverage")
        check(
            sorted((a, b, c, d) for a, b, _, c, d in event_runs)
            == sorted(
                (
                    a["sequence_id"],
                    int(a["track_id"]),
                    float(a["confirmed_start_ms"]),
                    float(a["last_active_ms"]),
                )
                for a in events
            ),
            "Event intervals",
        )
        visible = set()
        for a in table(parent / "new-display.csv"):
            sid = a["sequence_id"]
            current = active.pop((sid, int(a["sample_index"])), set())
            check(
                current == set(a["active_tracks"].split())
                and set(a["visible_tracks"].split()) <= current,
                "Display",
            )
            if a["visible_tracks"] and items[sid]["label"]:
                visible.add(sid)
        check(not active and len(visible) == 12, "Displayed falls")
        tp, tn, fp, fn = (cm[k] for k in ("TP", "TN", "FP", "FN"))
        check(
            (tp, tn, fp, fn) == ((15, 7, 1, 0) if name == "signed" else (14, 8, 0, 1)), "Confusion"
        )
        results[name] = {
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "unknown": 0,
            "accuracy": (tp + tn) / 23,
            "fall_f1": 2 * tp / (2 * tp + fp + fn),
            "events": len(events),
            "visible_falls": len(visible),
        }
    probes = table(OUT / "influence.csv")
    check(len(probes) == 2088, "Probe extent")
    for a in probes:
        q = clips[a["sequence_id"]][1, int(a["window_end"])]
        check(q[a["model"] + "_raw"] == a["control"], "Probe anchor")
        close(sum(float(a["change_" + k]) for k in GROUPS), a["change_total"], 1e-5)
    centers = table(OUT / "centering.csv")
    check(len(centers) == 42, "21 centers by 2 models")
    for a in centers:
        q = clips[a["sequence_id"]][int(a["track"]), int(a["tick"])]
        check(a["original_score"] == q[a["model"] + "_raw"], "Center anchor")
        close(float(a["probe_score"]) - float(a["original_score"]), a["change"])
    common = table(OUT / "common-channel.csv")
    check(len(common) == 798, "Shoulder cases")
    for a in common:
        q = clips[a["sequence_id"]][int(a["track"]), int(a["tick"])]
        n = int(q["observed"])
        check(a["d6_true"] == q["common_d6_max"] and n == int(a["n_observed"]), "Channel alignment")
        for k, size in zip(GROUPS, (256, 256, 100, n - 612), strict=True):
            close(float(a[k + "_mse_observed"] or 0) * size / n, q[a["model"] + "_" + k])
    return {
        "parents_verified": len(old),
        "rgb_pins": len(images),
        "valid_track_windows": 2363,
        "valid_endpoints": 2287,
        "k3_endpoints": 2237,
        "scheduled": 2710,
        "validation": results,
    }


def assets():
    qa = [
        QA / k
        for k in (
            "verification.json",
            "sensitivity.json",
            "centering.json",
            "tables.json",
            "synthetic.xml",
            "synthetic-final.xml",
            "current-progress.md",
            "acceptance-results.md",
        )
    ]
    files = [
        REPORT,
        Path("tests/test_low_pose_diagnosis.py"),
        *qa,
        *SRC.glob("*.py"),
        *OUT.glob("*.csv"),
        *OUT.glob("*.png"),
    ]
    check(len(files) == 34 and all(a.is_file() for a in files), "Delivery")
    for doc in (REPORT, *qa[-2:]):
        for ref in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            check((doc.parent / ref).is_file(), "Broken link " + ref)
    xml = ET.parse(QA / "synthetic-final.xml")
    cases = xml.findall(".//testcase")
    check(
        len(cases) == 55
        and not any(xml.findall(".//" + v) for v in ("error", "failure", "skipped")),
        "Synthetic",
    )
    return files


def main():
    mode = sys.argv[1:]
    check(mode in ([], ["capture"], ["seal"]), "Mode")
    if mode:
        check(not SEAL.exists(), "Sealed")
    data = verify_tables()
    if mode == ["capture"]:
        save(RESULT, data)
    else:
        check(data == read(RESULT), "Counts")
        manifest = hashes(assets())
        if mode:
            save(SEAL, manifest)
        check(manifest == read(SEAL), "Manifest")
        print("Verified", len(manifest), "assets. Delivery SHA-256", sha256(SEAL))
    print(data)


if __name__ == "__main__":
    main()

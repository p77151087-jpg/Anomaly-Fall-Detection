"""Paired accounting on captured outputs. Scores and thresholds remain immutable."""

from collections import Counter, defaultdict
from statistics import median

from scripts.adaptive_validation.protocol import IDS, MODES, OUT, RUN, live, locked
from scripts.predictive_ae.protocol import (
    HUMAN,
    PHASE,
    check,
    csv_new,
    read,
    save,
    table,
    verify_files,
)
from scripts.sample_pose.measure import measure
from scripts.track_boundary.measure import augment
from scripts.track_scale.measure import tracking, tracking_summary

ARMS = ("current", "adaptive")
HEADS = ("wide", "pair")
FULL = RUN / "forward"


def changes(a, b):
    return b - a if a is not None and b is not None else None


def verify_capture():
    spec = locked()
    verify_files(read(RUN / "complete.json"))
    for p in [RUN / "smoke/fall-09"] + [FULL / sid for sid in IDS]:
        info = read(p / "complete.json")
        verify_files(info["files"])
        check(len({x["mode"] for x in info["runs"]}) == 4, "Incomplete pairing")
    return spec


def quality(sid, arm, raw, config, store):
    q, frames, _, ends = measure(sid, raw, arm, config)
    for f, row in zip(frames, raw, strict=True):
        augment(f, row, arm)
        tracking(row, arm, f)
        d = row["decision"]
        f["retry"] = d["reason"] if d else ""
        f["suppressed"] = (
            len(d["main"]["event"]["decisions"]) if d and not d["main"]["event"]["fallback"] else 0
        )
        f["fallback"] = int(d["main"]["event"]["fallback"]) if d else 0
        f["protected_input"] = sum(
            p["search"] != p["clip"]
            for p in (d["main"]["meta"] if d else row["meta"][arm])["proposals"]
        )
    tr = tracking_summary(sid, arm, raw)
    q.update(
        inside_good=sum(f["inside_good"] for f in frames),
        overlap_05=sum((f["max_pair_iou"] or 0) >= 0.5 for f in frames),
        attempts=sum(bool(row["decision"] and row["decision"]["retry"]) for row in raw),
        accepted=sum(f["retry"] == "accepted" for f in frames),
        **{k: sum(f[k] for f in frames) for k in ("protected_input", "suppressed", "fallback")},
        **{k: tr[k] for k in ("fresh_including_tentative", "simultaneous_good", "live_multiple")},
        track_windows=sum(len(x["status"].split("|")) for x in ends),
        track_valid=sum(x["valid_count"] for x in ends),
    )
    store["quality"].append(q)
    store["frames"].extend(frames)
    store["endpoints"].extend(ends)
    store["tracks"].append(tr)
    return q, frames, ends


def compare_quality(sid, both):
    a, af, ae = both["current"]
    b, bf, be = both["adaptive"]
    result = {"sid": sid, "rgb": a["rgb"], "scheduled": a["scheduled"]}

    def pairs(first, second, columns, key):
        for x in columns:
            plus, minus = [], []
            for i, j in zip(first, second, strict=True):
                check(i[key] == j[key] and i["ms"] == j["ms"], "Not aligned")
                if bool(i[x]) != bool(j[x]):
                    (plus if j[x] else minus).append(str(i[key]))
            result.update(
                {
                    x + "_gain": len(plus),
                    x + "_loss": len(minus),
                    x + "_gain_ids": "|".join(plus),
                    x + "_loss_ids": "|".join(minus),
                }
            )

    pairs(af, bf, ["good", "inside_good"], "fid")
    pairs(ae, be, ["valid", "valid_good"], "tick")
    for k in (
        "good",
        "inside_good",
        "valid",
        "valid_with_good_now",
        "track_valid",
        "multi",
        "no_pose",
        "overlap_05",
        "fresh_including_tentative",
    ):
        result[k + "_before"] = a[k]
        result[k + "_after"] = b[k]
        result[k + "_delta"] = b[k] - a[k]
    return result


def confusion(pairs):
    counts = Counter(pairs)
    tp, tn, fp, fn, uf, un = (
        counts[k] for k in [(1, 1), (0, 0), (0, 1), (1, 0), (1, None), (0, None)]
    )

    def div(a, b):
        return a / b if b else None

    n = tp + tn + fp + fn
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "unknown_fall": uf,
        "unknown_adl": un,
        "known": n,
        "total": n + un + uf,
        "correct": tp + tn,
        "accuracy": div(tp + tn, n + un + uf),
        "accuracy_binary": div(tp + tn, n),
        "precision": div(tp, tp + fp),
        "recall": div(tp, tp + fn + uf),
        "recall_binary": div(tp, tp + fn),
        "f1_binary": div(2 * tp, 2 * tp + fp + fn),
        "f1": div(2 * tp, 2 * tp + fp + fn + uf),
    }


def label_for(alarm, scored):
    return 1 if alarm else 0 if scored else None


def bounds(sid, raw):
    stamps = {x["fid"]: x["ms"] for x in raw}
    if sid == "fall-19":
        times = read(PHASE)["fall19_phase_ranges_ms"]
        check(
            times["transition"] == [stamps[33], stamps[61]]
            and times["ground"] == [stamps[62], stamps[100]],
            "Phase mismatch",
        )
        return {
            "type": "phase",
            "start": stamps[33],
            "onset_end": stamps[61],
            "impact_start": stamps[62],
            "end": stamps[100],
        }
    for row in read(HUMAN / "human-review-original.json")["clips"]:
        if row["sequence_id"] == sid:
            check(
                row["reviewed"] and all(row[k]["status"] == "bounded" for k in ["onset", "impact"]),
                "Bad annotation",
            )
            a, b, c, d = [
                stamps[i] for k in ["onset", "impact"] for i in row[k]["bounds_frame_ids"]
            ]
            return {"type": "interval", "start": a, "onset_end": b, "impact_start": c, "end": d}
    return None


def phase(time, ann):
    if time is None or not ann:
        return None
    if time < ann["start"]:
        return "before"
    if time > ann["end"]:
        return "after"
    if ann["type"] == "phase":
        return (
            "transition"
            if time <= ann["onset_end"]
            else "ground"
            if time >= ann["impact_start"]
            else "boundary"
        )
    if ann["onset_end"] <= time <= ann["impact_start"]:
        return "core"
    return "onset_range" if time < ann["onset_end"] else "impact_range"


def cause(row):
    return "+".join(k for k in HEAD_KEYS if row[k + "_state"] == "suspected_fall")


HEAD_KEYS = ("wide", "shoulder")


def video(sid, mode, q, raw, store):
    path = FULL / sid / mode
    bench = read(path / "timing.json")
    ticks = read(path / "display.json")
    rows = table(path / "windows.csv")
    check(bench["features"] == q["track_valid"] and len(rows) == q["track_windows"], "Coverage")
    events = sorted(table(path / "events.csv"), key=lambda x: float(x["confirmed_start_ms"]))
    active = [x for x in rows if x["combined_state"] == "suspected_fall"]
    onset = [x for x in ticks if x["visible"]]
    first = float(events[0]["confirmed_start_ms"]) if events else None
    view = onset[0]["ms"] if onset else None
    k3 = [float(x["combined_k3_ratio"]) for x in rows if x["combined_k3_ratio"]]
    pred = label_for(events, k3)
    truth = int(sid.startswith("fall"))
    ann = bounds(sid, raw)
    visible_events = 0
    for event in events:
        a, b = (float(event[k]) for k in ["confirmed_start_ms", "last_active_ms"])
        hits = [
            x
            for x in active
            if x["track_id"] == event["track_id"] and a <= float(x["available_at_ms"]) <= b
        ]
        seen = [
            ticks[int(x["sample_index"])]
            for x in hits
            if int(x["track_id"]) in ticks[int(x["sample_index"])]["visible"]
        ]
        visible_events += bool(seen)
        store["events"].append(
            dict(
                mode=mode,
                **event,
                trigger=cause(hits[0]),
                active=len(hits),
                visible=len(seen),
                first_source=hits[0]["source_frame_id"],
                first_visible_ms=seen[0]["ms"] if seen else None,
                phase=phase(a, ann),
            )
        )
    if ann:
        store["timing-human"].append(
            dict(
                sid=sid,
                mode=mode,
                **ann,
                first_alarm_ms=first,
                alarm_phase=phase(first, ann),
                first_visible_ms=view,
                visible_phase=phase(view, ann),
                active_in_outer=sum(
                    ann["start"] <= float(x["available_at_ms"]) <= ann["end"] for x in active
                ),
                visible_in_outer=sum(ann["start"] <= x["ms"] <= ann["end"] for x in onset),
            )
        )
    for row in rows:
        store["windows"].append(dict(mode=mode, **row))
    for t in ticks:
        store["display"].append(
            dict(sid=sid, mode=mode, **{k: v for k, v in t.items() if k != "poses"})
        )
    return dict(
        **bench,
        label=truth,
        prediction=pred if pred is not None else "unknown",
        correct=int(pred == truth),
        good=q["good"],
        valid=q["valid"],
        scheduled=q["scheduled"],
        valid_good=q["valid_with_good_now"],
        max_ratio=max(k3, default=None),
        trigger=cause(active[0]) if active else None,
        first_alarm_ms=first,
        first_visible_ms=view,
        visual_delay_ms=changes(first, view),
        visible_events=visible_events,
        active_ticks=len({x["sample_index"] for x in active}),
        visible_ticks=len(onset),
        k3_endpoints=len({x["sample_index"] for x in rows if x["combined_k3_ratio"]}),
    )


def aggregate(clips):
    rows = []
    for mode in MODES:
        group = [x for x in clips if x["mode"] == mode]
        check([x["sid"] for x in group] == list(IDS), "Wrong denominator")
        stats = confusion(
            (x["label"], None if x["prediction"] == "unknown" else x["prediction"]) for x in group
        )
        sums = {
            k: sum(x[k] for x in group)
            for k in (
                "rgb",
                "seconds",
                "samples",
                "features",
                "track_windows",
                "scheduled",
                "good",
                "valid",
                "valid_good",
                "k3_endpoints",
                "events",
                "visible_events",
                "active_ticks",
                "visible_ticks",
            )
        }
        rows.append(
            dict(
                mode=mode,
                **stats,
                **sums,
                fps=sums["rgb"] / sums["seconds"],
                median_fps=median(x["fps"] for x in group),
                min_fps=min(x["fps"] for x in group),
                max_fps=max(x["fps"] for x in group),
                at_30=sum(x["fps"] >= 30 for x in group),
                visible_falls=sum(x["label"] and x["visible_ticks"] > 0 for x in group),
                false_alarms="|".join(
                    x["sid"] for x in group if not x["label"] and x["prediction"] == 1
                ),
                misses="|".join(x["sid"] for x in group if x["label"] and x["prediction"] == 0),
                unknown="|".join(x["sid"] for x in group if x["prediction"] == "unknown"),
            )
        )
    return rows


def compare(sid, head, clips):
    data = {x["mode"]: x for x in clips if x["sid"] == sid}
    result = {"sid": sid, "model": head}
    for k in (
        "prediction",
        "events",
        "visible_events",
        "active_ticks",
        "visible_ticks",
        "first_alarm_ms",
        "first_visible_ms",
        "trigger",
        "max_ratio",
        "fps",
        "valid",
        "valid_good",
    ):
        a, b = [data[arm + "-" + head][k] for arm in ARMS]
        result[k + "_before"] = a
        result[k + "_after"] = b
        if k not in ("prediction", "trigger"):
            result[k + "_delta"] = changes(a, b)
    return result


def summarize(store, sid, config):
    both = {}
    for arm in ARMS:
        raw = read(FULL / sid / (arm + "-pair") / "observations.json")
        both[arm] = quality(sid, arm, raw, config, store)
        for head in HEADS:
            mode = arm + "-" + head
            store["clips"].append(video(sid, mode, both[arm][0], raw, store))
    store["quality-changes"].append(compare_quality(sid, both))
    for head in HEADS:
        store["changes"].append(compare(sid, head, store["clips"]))


def main():
    spec = verify_capture()
    cfg = read(live.RUN / "dataset-index.json")["preparation_config"]
    store = defaultdict(list)
    for sid in IDS:
        summarize(store, sid, cfg)
    store["metrics"] = aggregate(store["clips"])
    for key, rows in store.items():
        csv_new(OUT / (key + ".csv"), rows)
    save(
        OUT / "summary.json",
        {
            "split": spec["split"],
            "recipes": spec["recipes"],
            "metrics": store["metrics"],
            "quality": store["quality-changes"],
            "changes": store["changes"],
        },
    )
    for x in store["metrics"]:
        print(x["mode"], x["correct"], x["events"], x["visible_events"], round(x["fps"], 3))


if __name__ == "__main__":
    main()

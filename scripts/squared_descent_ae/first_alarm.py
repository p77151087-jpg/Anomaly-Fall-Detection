"""Describe the squared AE's first confirmation on each Fall and the same row in both baselines.

No threshold search or model forward pass. These are standardized masked MSE contributions.
"""

import sys
from statistics import median

from scripts.predictive_ae.protocol import check, csv_new, read, table, verify_files

from .experiment import OUT, ref


def collect():
    verify_files(read(OUT / "result-hashes.json"))
    roots = {"signed": ref.ref.OUT, "directional": ref.OUT, "squared": OUT}
    observed = {}
    for name, root in roots.items():
        rows = table(root / "residuals.csv")
        observed[name] = {
            (a["sequence_id"], int(a["track_id"]), int(a["sample_index"])): a for a in rows
        }
        check(len(rows) == len(observed[name]) == 2363, "Duplicate rows")
    events = table(OUT / "new-events.csv")
    points = table(OUT / "new-windows.csv")
    tau = read(OUT / "summary.json")["new"]["threshold"]
    results = []
    for clip in sorted(table(OUT / "new-sequences.csv"), key=lambda a: a["sequence_id"]):
        if clip["label"] != "1" or not clip["first_alarm_ms"]:
            continue
        sid = clip["sequence_id"]
        event = min(
            (a for a in events if a["sequence_id"] == sid),
            key=lambda a: float(a["confirmed_start_ms"]),
        )
        tid = int(event["track_id"])
        check(clip["first_alarm_ms"] == event["confirmed_start_ms"], "Event onset")
        hits = [
            a
            for a in points
            if a["sequence_id"] == sid
            and a["track_id"] == str(tid)
            and a["available_at_ms"] == event["confirmed_start_ms"]
        ]
        check(len(hits) == 1 and hits[0]["state"] == "suspected_fall", "Event identity")
        end = int(hits[0]["sample_index"])
        trio = [(sid, tid, t) for t in range(end - 2, end + 1)]
        low = min(trio, key=lambda k: float(observed["squared"][k]["raw_score"]))
        score = float(observed["squared"][low]["raw_score"])
        check(score == float(hits[0]["event_score"]) and score > tau, "Bottleneck")
        row = {
            "sequence_id": sid,
            "track": tid,
            "ms": clip["first_alarm_ms"],
            "first": end - 2,
            "end": end,
            "limiting_tick": low[2],
            "threshold": tau,
            "margin": score - tau,
        }
        for name, lookup in observed.items():
            r = lookup[low]
            check(
                all(
                    r[q] == observed["squared"][low][q]
                    for q in ("row", "available_at_ms", "observed")
                ),
                "Pairing",
            )
            d = float(r["common_down6_squared" if name == "squared" else "common_down6"])
            total = float(r["raw_score"])
            check(0 <= d <= total and total > 0, "Positive error")
            row.update({name + "_mse": total, name + "_common": d, name + "_fraction": d / total})
        results.append(row)
    check(len(results) == 15, "First TP count")
    return results


def main():
    check(sys.argv[1:] in ([], ["export"]), "Mode")
    path = OUT / "first-alarm-attribution.csv"
    rows = collect()
    if sys.argv[1:]:
        csv_new(path, rows)
    check(table(path) == [{k: str(v) for k, v in row.items()} for row in rows], "Attribution drift")
    for name in ("signed", "directional", "squared"):
        print(name, "same-window median fraction", median(row[name + "_fraction"] for row in rows))
    print("Share over half", [r["sequence_id"] for r in rows if r["squared_fraction"] > 0.5])


if __name__ == "__main__":
    main()

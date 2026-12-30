"""Read-only paired analysis of identical temporal support after freezing all three experiments."""

from collections import defaultdict
from itertools import groupby

import numpy as np

from scripts.predictive_ae.audit import grouped
from scripts.predictive_ae.protocol import check, csv_new, read, table, verify_files

from .experiment import OUT, ref


def three_windows(rows, tid, end):
    triple = [rows[tid, j] for j in range(end - 2, end + 1)]
    y = [float(r["raw_score"]) for r in triple]
    result = {"k3": min(y), "mean_score": float(np.mean(y))}
    for name in ("pose", "body", "common_down6"):
        result[name] = float(
            np.mean([float(r[name] if name in r else r["common_down6_squared"]) for r in triple])
        )
    result["shoulders"] = result["mean_score"] - result["pose"] - result["body"]
    result["shoulder_share"] = result["shoulders"] / result["mean_score"]
    return result


def main():
    verify_files(read(OUT / "result-hashes.json"))
    summary = read(OUT / "summary.json")
    source = {"signed": ref.ref.OUT, "directional": ref.OUT, "new": OUT}
    windows = {k: grouped(table(p / "new-windows.csv")) for k, p in source.items()}
    residual = {k: grouped(table(p / "residuals.csv")) for k, p in source.items()}
    stats, aligned, focus = [], [], []
    for pair in table(OUT / "comparison.csv"):
        sid = pair["sequence_id"]
        obs = {}
        peaks = {}
        for key in source:
            w = windows[key][sid]
            obs[key] = {(int(r["track_id"]), int(r["sample_index"])): r for r in residual[key][sid]}
            tau = summary[key]["threshold"]
            best = max((r for r in w if r["event_score"]), key=lambda r: float(r["event_score"]))
            tid, j = int(best["track_id"]), int(best["sample_index"])
            peak = float(best["event_score"])
            peaks[key] = (tid, j)
            check(peak == float(pair[key + "_sequence_score"]), "Peak mismatch")
            groups = defaultdict(list)
            for a in w:
                if a["raw_score"] and float(a["raw_score"]) > tau:
                    groups[a["track_id"]].append(int(a["sample_index"]))
            longest = max(
                (
                    len(list(g))
                    for seq in groups.values()
                    for _, g in groupby(enumerate(seq), lambda z: z[1] - z[0])
                ),
                default=0,
            )
            check((longest >= 3) == (peak > tau), "Above-threshold run")
            stats.append(
                {
                    "sequence_id": sid,
                    "model": key,
                    "outcome": pair[key],
                    "peak_track": tid,
                    "peak_tick": j,
                    "peak_ms": best["available_at_ms"],
                    "peak_k3": peak,
                    "threshold": tau,
                    "margin": peak - tau,
                    "ratio": peak / tau,
                    "above_windows": sum(map(len, groups.values())),
                    "longest_run": longest,
                }
            )
        check(
            obs["signed"].keys() == obs["directional"].keys() == obs["new"].keys(),
            "Support mismatch",
        )
        for p in obs["signed"]:
            check(
                all(
                    obs["signed"][p][k] == obs["directional"][p][k] == obs["new"][p][k]
                    for k in ("available_at_ms", "observed", "row")
                ),
                "Unpaired observations",
            )
        if sid in {"fall-19", "adl-16", "adl-35", "fall-30", "fall-18", "fall-09"}:
            grid = {
                name: {
                    (int(q["track_id"] or 0), int(q["sample_index"])): q
                    for q in win[sid]
                    if q["raw_score"]
                }
                for name, win in windows.items()
            }
            display = {
                name: {
                    int(q["sample_index"]): q
                    for q in table(root / "new-display.csv")
                    if q["sequence_id"] == sid
                }
                for name, root in source.items()
            }
            pose = {
                int(a["sample_index"]): a
                for a in table(ref.RUN / "raw-validation" / sid / "display.csv")
            }
            for tr, j in sorted(obs["new"]):
                joints = dict(x.split("=") for x in pose[j]["joints"].split())
                row = {
                    "sequence_id": sid,
                    "track": tr,
                    "tick": j,
                    "source": pose[j]["source"],
                    "ms": pose[j]["ms"],
                    "joints": int(joints[str(tr)]),
                }
                for key in source:
                    a = grid[key][tr, j]
                    part = obs[key][tr, j]
                    col = "common_down6_squared" if key == "new" else "common_down6"
                    score = float(part["raw_score"])
                    ctr = float(part[col])
                    check(score == float(a["raw_score"]) and ctr <= score + 1.0e-6, "Paired errors")
                    vis = str(tr) in display[key][j]["visible_tracks"].split()
                    active = a["state"] == "suspected_fall"
                    check(vis == (active and row["joints"] >= 9), "Display condition")
                    row.update(
                        {
                            key + "_mse": score,
                            key + "_common_contribution": ctr,
                            key + "_common_fraction": ctr / score if score else None,
                            key + "_k3": a["event_score"],
                            key + "_threshold": summary[key]["threshold"],
                            key + "_active": int(active),
                            key + "_visible": int(vis),
                        }
                    )
                focus.append(row)
        for reference, (track, tick) in peaks.items():
            a = {
                "sequence_id": sid,
                "anchor": reference,
                "track": track,
                "first_tick": tick - 2,
                "last_tick": tick,
            }
            for name in source:
                z = three_windows(obs[name], track, tick)
                check(z["k3"] <= float(pair[name + "_sequence_score"]), "Not a global maximum")
                if name == reference:
                    check(z["k3"] == float(pair[name + "_sequence_score"]), "Wrong peak")
                a.update({name + "_" + k: v for k, v in z.items()})
            aligned.append(a)
    check(len(stats) == len(aligned) == 69, "Missing clips")
    check(
        len([a for a in focus if a["sequence_id"] == "fall-19" and a["tick"] in (49, 50, 51)]) == 3,
        "Missing focus",
    )
    csv_new(OUT / "focus.csv", focus)
    csv_new(OUT / "diagnostics.csv", stats)
    csv_new(OUT / "paired-peaks.csv", aligned)


if __name__ == "__main__":
    main()

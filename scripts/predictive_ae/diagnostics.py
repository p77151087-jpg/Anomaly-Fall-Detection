"""Read the frozen per-window traces to distinguish missing history from low scores."""

from collections import defaultdict

from .protocol import OUT, check, csv_new, read, table, verify_files


def diagnostics():
    verify_files(read(OUT / "result-hashes.json"))
    saved = read(OUT / "summary.json")
    observed = defaultdict(dict)
    for model in ("wide", "predictive"):
        for r in table(OUT / f"{model}-windows.csv"):
            key = (r["track_id"], int(r["sample_index"]))
            rows = observed[r["sequence_id"]].setdefault(model, {})
            check(key not in rows, "Duplicate observation")
            rows[key] = r
    result = []
    for clip in table(OUT / "comparison.csv"):
        sid = clip["sequence_id"]
        wide = observed[sid]["wide"]
        new = observed[sid]["predictive"]
        check(wide.keys() == new.keys(), "Unmatched timeline")
        result_row = {"sequence_id": sid, "wide": clip["wide"], "predictive": clip["predictive"]}
        for name, ww in (("wide", wide), ("predictive", new)):
            cutoff = saved[name]["threshold"]
            legal = [w for w in ww.values() if w["raw_score"]]
            k3 = [w for w in ww.values() if w["event_score"]]
            active = [w for w in ww.values() if w["state"] == "suspected_fall"]
            peak = max((float(w["event_score"]) for w in k3), default=None)
            result_row.update(
                {
                    name + "_" + k: v
                    for k, v in {
                        "raw_count": len(legal),
                        "first_raw_s": float(legal[0]["available_at_ms"]) / 1000 if legal else None,
                        "last_raw_s": float(legal[-1]["available_at_ms"]) / 1000 if legal else None,
                        "raw_max": max((float(w["raw_score"]) for w in legal), default=None),
                        "raw_gt_count": sum(float(w["raw_score"]) > cutoff for w in legal),
                        "raw_gt_sample_indices": " ".join(
                            w["sample_index"] for w in legal if float(w["raw_score"]) > cutoff
                        ),
                        "first_k3_s": float(k3[0]["available_at_ms"]) / 1000 if k3 else None,
                        "k3_count": len(k3),
                        "k3_peak": peak,
                        "cutoff": cutoff,
                        "peak_over_cutoff": peak / cutoff if peak is not None else None,
                        "alarm_count": len(active),
                        "first_alarm_s": clip[name + "_s"],
                        "first_visible_s": clip[name + "_visible_s"],
                    }.items()
                }
            )
        alarm_keys = [k for k, w in wide.items() if w["state"] == "suspected_fall"]
        result_row["wide_active_with_predictive_k3"] = sum(
            bool(new[k]["event_score"]) for k in alarm_keys
        )
        result_row["wide_active_missing_predictive_k3"] = sum(
            not new[k]["event_score"] for k in alarm_keys
        )
        result.append(result_row)
    check(len(result) == 23, "Not the original full Validation")
    return result


if __name__ == "__main__":
    csv_new(OUT / "diagnostics.csv", diagnostics())

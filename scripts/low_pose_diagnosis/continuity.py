"""Describe consecutive physical observations at legal endpoints, without event decisions."""

import sys
from collections import defaultdict

import numpy as np

from scripts.predictive_ae.protocol import check, csv_new, table

from .sources import OUT, pair, release_files, scope


def spans(rows):
    """Each key is (track, current tick). Never fill missing data or use a past value twice."""
    return {
        (track, j): min(rows[(track, j - i)] for i in range(3))
        for track, j in sorted(rows)
        if all((track, j - i) in rows and np.isfinite(rows[track, j - i]) for i in range(3))
    }


def records():
    idx, items = scope()
    endpoints = defaultdict(dict)
    for w in table(OUT / "windows.csv"):
        endpoints[w["sequence_id"]][int(w["track"]), int(w["tick"])] = w
    check(items.keys() == endpoints.keys(), "Clip identity")
    result = []
    for sid, item in items.items():
        keys, features = pair(idx, items, sid)
        # The final column corresponds to the current endpoint, not the maximum of its history.
        raw = {
            (a["track_id"], a["sample_index"]): float(v)
            for a, v in zip(keys, features["signed"][:, -1], strict=True)
        }
        check(raw.keys() == endpoints[sid].keys(), "Missing endpoint")
        values = spans(raw)
        check(values, "No measured span")
        tr, j = max(values, key=values.get)
        seq = [endpoints[sid][tr, k] for k in range(j - 2, j + 1)]
        result.append(
            {
                "sequence_id": sid,
                "split": item["split"],
                "label": item["label"],
                "measured_triples": len(values),
                "track": tr,
                "first": j - 2,
                "last": j,
                "common_d6_min": values[tr, j],
                **{f"d6_{i}": raw[tr, j - 2 + i] for i in range(3)},
                "ending_joints": seq[-1]["joints_now"],
                "signed_k3_same_time": seq[-1]["signed_k3"],
                "directional_k3_same_time": seq[-1]["directional_k3"],
            }
        )
    return result


def main():
    check(sys.argv[1:] in ([], ["export"]), "Mode")
    path = OUT / "sustained-descent.csv"
    create = len(sys.argv) > 1
    if create:
        check(not path.exists(), "Existing table")
    release_files()
    rows = records()
    if create:
        csv_new(path, rows)
    check(table(path) == [{k: str(v) for k, v in row.items()} for row in rows], "Continuity drift")
    print("Checked continuous observations in", len(rows), "videos without classification.")


if __name__ == "__main__":
    main()

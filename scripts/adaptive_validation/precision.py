"""Diagnose historical rounding without changing a single live score or prediction."""

from pathlib import Path

import numpy as np

from scripts.adaptive_validation.protocol import DOC, IDS, RUN, live
from scripts.predictive_ae.protocol import check, read, save, table


def verify():
    idx = read(live.RUN / "dataset-index.json")
    old = {
        (x["sequence_id"], x["sample_index"], x["track_id"]): x
        for x in table(live.BRANCH / "validation-windows.csv")
    }
    n = 0
    poses = 0
    errors = [0.0, 0.0, 0.0]
    for sid in IDS:
        folder = RUN / "forward" / sid / "current-pair"
        src, _ = live.preset(sid)
        check(src.name == sid and sid in live.validation_presets(), "Validation only")
        p = Path(idx["sequences"][sid]["pose_path"])
        meta = read(p.with_suffix(".json"))
        check(meta["sequence_id"] == sid and meta["split"] == "validation", "Legacy split")
        with np.load(p, allow_pickle=False) as cache:
            boxes = cache["boxes"]
            pts = cache["keypoints"]
        observed = {
            (r["fid"], a["id"]): a
            for r in read(folder / "observations.json")
            for a in r["arms"]["current"]["poses"]
        }
        check(
            len(observed) == len(boxes) == len(pts) == len(meta["poses"])
            and boxes.dtype == np.float32,
            "Mismatch",
        )
        poses += len(boxes)
        for i, a in enumerate(meta["poses"]):
            rec = observed[a["source_frame_id"], a["track_id"]]
            check(
                np.array_equal(np.float32(rec["box"]), boxes[i])
                and np.array_equal(rec["points"], pts[i]),
                "Original pose",
            )
        for w in table(folder / "windows.csv"):
            if not w["shoulder_raw"]:
                continue
            tid = int(w["track_id"])
            a = observed[int(w["reference_source_frame_id"]), tid]
            b = observed[int(w["source_frame_id"]), tid]
            diff = min(b["points"][j][1] - a["points"][j][1] for j in (1, 2))
            y0, y1 = np.float32(a["box"])[[1, 3]]
            ref = float(old[sid, w["sample_index"], w["track_id"]]["shoulder_raw"])
            for j, h in enumerate(
                [a["box"][3] - a["box"][1], float(y1 - y0), float(y1) - float(y0)]
            ):
                errors[j] = max(errors[j], abs(ref - max(0.0, diff / h)))
            n += 1
    return {
        "poses": poses,
        "scored": n,
        "all_points_and_cast_boxes_match": True,
        "maximum_absolute_error": dict(
            zip(
                ["live_height", "cached_float32_difference", "cached_float64_difference"],
                errors,
                strict=True,
            )
        ),
    }


if __name__ == "__main__":
    results = verify()
    print(results)
    save(DOC / "precision.json", results)

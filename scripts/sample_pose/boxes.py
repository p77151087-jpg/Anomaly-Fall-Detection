"""Check pre-crop proposal provenance and group fall-19 endpoints by causal source frame."""

import numpy as np

from scripts.predictive_ae.protocol import check, csv_new, read, table, verify_files

from .measure import CAP, PAIR, data
from .protocol import IDS, OUT


def intersection(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return width * height


def main():
    verify_files(read(CAP / "verified.json")["hashes"])
    verify_files(read(OUT / "measure.json")["files"])
    rows = []
    for sid in IDS:
        for f in data(sid):
            n = len(f["yolo"])
            for k in PAIR:
                a = f["arms"][k]
                # Reconstruct each detector box in its own native space and check the crop prefix.
                seen = np.array(a["crops"][:n], np.float32).reshape(n, 4)
                expected = np.asarray([b[:4] for b in f["yolo"]], np.float32).reshape(n, 4)
                if k == "current":
                    expected[:, [1, 3]] -= 48
                    expected /= 0.6
                    expected += [-5, -5, 5, 5]
                    expected = expected.clip(0, [639, 479, 639, 479])
                else:
                    expected = (expected + [-10, -10, 10, 10]).clip(0, 384)
                np.testing.assert_allclose(seen, expected, atol=0.0001, rtol=0)
                props = a["crops"][n:]
                prop = props[0] if len(props) == 1 else None
                separate = (
                    int(all(intersection(d, prop) == 0 for d in seen)) if n and prop else None
                )
                scale = 1 if k == "current" else 0.6
                rows.append(
                    {
                        "sid": sid,
                        "arm": k,
                        "fid": f["fid"],
                        "ms": f["ms"],
                        "detectors": n,
                        "tracking_proposals": len(props),
                        "all_det_disjoint_from_single_proposal": separate,
                        "proposal_width_raw_px": (prop[2] - prop[0]) / scale if prop else None,
                        "proposal_height_raw_px": (prop[3] - prop[1]) / scale if prop else None,
                        "post_nms": a["after_pose_nms"],
                        "fresh_confirmed": len(a["poses"]),
                    }
                )
    out = []
    endpoints = table(OUT / "endpoints.csv")
    for arm in PAIR:
        for label, lo, hi in (("upright", 1, 32), ("transition", 33, 61), ("ground", 62, 100)):
            pts = [
                r
                for r in endpoints
                if r["sid"] == "fall-19" and r["arm"] == arm and lo <= int(r["source"]) <= hi
            ]
            out.append(
                {
                    "arm": arm,
                    "phase": label,
                    "start_fid": lo,
                    "end_fid": hi,
                    "scheduled": len(pts),
                    "valid": sum(int(r["valid"]) for r in pts),
                    "valid_good": sum(int(r["valid_good"]) for r in pts),
                }
            )
        check(sum(r["scheduled"] for r in out if r["arm"] == arm) == 71, "Frame partition")
    csv_new(OUT / "proposals.csv", rows)
    csv_new(OUT / "source-phases.csv", out)
    print(len(rows), out)


if __name__ == "__main__":
    main()

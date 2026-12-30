"""Post-hoc leave-one-transition-out diagnostic. Never classify modified examples."""

import sys

import numpy as np
import torch

from fall_detect.models.stgcn import HumanFeatureExtractor
from fall_detect.skeleton.preprocessing import human_preprocess
from scripts.predictive_ae.fit import setup
from scripts.predictive_ae.protocol import check, csv_new, read, save, table

from .analyze import readiness
from .observations import raw_pose, timeline, window
from .sources import OUT, PAIRS, QA, Frozen, pair

# Both models use exactly these original observations. Include each model's peak support.
SUPPORT = {"adl-35": (103, 104, 105, 107, 108, 109), "fall-19": (51, 52, 53)}
LIMBS = {
    "all": list(range(14)),
    "head_torso": [0, 1, 2, 7, 8, 13],
    "arms": [3, 4, 5, 6],
    "legs": [9, 10, 11, 12],
}


def leave_out(sequence, group):
    check(tuple(sequence.shape) == (1, 2, 29, 14) and group in LIMBS, "Wrong grid")
    shifted = sequence.repeat(29, 1, 1, 1)
    for i in range(29):
        shifted[i, :, i, LIMBS[group]] = 0
    return shifted


@torch.inference_mode()
def analyze():
    idx, items, _, _ = readiness()
    device = setup()
    net = {k: Frozen(k, device) for k in PAIRS}
    extractor = HumanFeatureExtractor(idx["preparation_config"], idx["weights"], device)
    check(extractor.load_report["strict"], "Strict pretrained required")
    model = extractor.model.eval()
    results = []
    max_abs = 0.0
    self_delta = 0.0
    for sid, ticks in SUPPORT.items():
        keys, arr = pair(idx, items, sid)
        _, tracks = timeline(idx, items, sid)
        for tick in ticks:
            k = next(q for q in keys if q["sample_index"] == tick and q["track_id"] == 1)
            tid = k["track_id"]
            seq = window(tracks, tid, tick)
            x = raw_pose(seq)
            initial = extractor.extract_features(x, k["size"])[0]
            check(
                extractor.forward_verified
                and np.array_equal(arr["signed"][k["row"], :512], initial),
                "Source mismatch",
            )
            _, step = human_preprocess(x, k["size"], normalization="per_frame_isotropic")
            steps = torch.as_tensor(step, device=device)
            # Every row has at most one transition altered in the motion stream only.
            # Process one row at a time, matching the archived forward pass exactly.
            variants = torch.cat([steps] + [leave_out(steps, key) for key in LIMBS])
            y = torch.cat([model.mot_stream(v) for v in variants.split(1)]).cpu().numpy()
            check(y.shape == (117, 256) and np.isfinite(y).all(), "Motion stream layout")
            max_abs = max(max_abs, float(abs(y[0] - initial[256:]).max()))
            check(np.array_equal(y[0], initial[256:]), "Unmodified motion drift")
            for name, frozen in net.items():
                base = arr[name][k["row"]]
                buf = np.repeat(base[None, :], len(y), axis=0)
                buf[:, 256:512] = y
                # Sum over identical shapes to the published per-clip reduction.
                n = len(arr[name])
                chunks = []
                for start in range(0, len(buf), n):
                    xpart = buf[start : start + n]
                    batch = np.repeat(base[None, :], n, axis=0)
                    batch[: len(xpart)] = xpart
                    chunks.append(frozen.decompose(batch))
                scores = np.concatenate([v[1] for v in chunks])[: len(buf)]
                blocks = {
                    field: np.concatenate([v[2][field] for v in chunks])[: len(buf)]
                    for field in chunks[0][2]
                }
                check(np.array_equal(buf[0], base, equal_nan=True), "Control feature drift")
                _, official, _, _ = frozen.decompose(arr[name])
                self_delta = max(self_delta, abs(float(scores[0] - official[k["row"]])))
                check(self_delta == 0, "Unmodified control mismatch")
                for group_id, group in enumerate(LIMBS):
                    for i in range(29):
                        pos = 1 + group_id * 29 + i
                        q0, q1 = seq[i], seq[i + 1]
                        other = step[0, :, i, LIMBS[group]]
                        check(other.shape == (len(LIMBS[group]), 2), "Step layout")
                        joint = LIMBS[group][int(np.argmax(np.sum(other**2, axis=1)))]
                        confidence = (
                            min(float(q["p"][joint, 2]) for q in (q0, q1)) if joint < 13 else None
                        )
                        results.append(
                            {
                                "sequence_id": sid,
                                "model": name,
                                "window_end": tick,
                                "group": group,
                                "transition_end": tick - 28 + i,
                                "from_source": q0["source"],
                                "to_source": q1["source"],
                                "peak_joint": joint,
                                "min_confidence": confidence,
                                "movement_norm": float(np.linalg.norm(other)),
                                "control": float(scores[0]),
                                "change_total": float(scores[pos] - scores[0]),
                                **{
                                    "change_" + key: float(v[pos] - v[0])
                                    for key, v in blocks.items()
                                },
                            }
                        )
    check(len(results) == 9 * 2 * 29 * 4, "Missing intervention")
    meta = {
        "eligible_windows": 9,
        "n_models": 2,
        "groups": LIMBS,
        "diagnostic_rows": len(results),
        "strict_stgcn": extractor.load_report,
        "unaltered_512_exact": True,
        "motion_batch_max_abs": max_abs,
        "mse_control_max_abs": self_delta,
        "evaluated_perturbed_events": False,
        "changed_cache": False,
    }
    return results, meta


def main():
    check(sys.argv[1:] in ([], ["export"]), "Mode")
    target = OUT / "influence.csv"
    info = QA / "sensitivity.json"
    create = len(sys.argv) > 1
    if create:
        check(not target.exists() and not info.exists(), "Refuse replacement")
    rows, meta = analyze()
    if create:
        csv_new(target, rows)
        save(info, meta)
    else:
        check(
            table(target) == [{k: "" if v is None else str(v) for k, v in r.items()} for r in rows]
            and read(info) == meta,
            "Diagnostic change",
        )
    print(meta)


if __name__ == "__main__":
    main()

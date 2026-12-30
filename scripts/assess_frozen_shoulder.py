"""Single-use, hash-bound UR-FALL assessment of the existing wide + shoulder demo."""

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from fall_detect.data.cache import load_pose_cache
from fall_detect.detection.events import score_sequence
from fall_detect.detection.shoulder_demo import ShoulderDemo
from fall_detect.evaluation.metrics import sequence_metrics
from fall_detect.io_utils import ContractError, fingerprint, read_json, sha256
from fall_detect.skeleton.preprocessing import good_frame
from fall_detect.skeleton.windows import CausalResampler, WindowBuilder
from fall_detect.training.experiment import Scorer, cache_for
from fall_detect.visualization.cached_replay import CachedDisplayReplay

ROOT = Path(__file__).resolve().parents[1]
TAG = "ur-wide-shoulder-test-20261219-001"
OUT = ROOT / "outputs" / TAG
QA = ROOT / "docs/validation" / TAG
RUN = ROOT / "runs/ur-isotropic-wide-20261012-001"
CUE = ROOT / "outputs/ur-fall19-shoulder-descent-20261107-001"
DEMO = ROOT / "outputs/ur-shoulder-demo-20261112-001"
OLD = ROOT / "outputs/ur-isotropic-wide-test-20261012-001"
PLAN = ROOT / "docs/ur-wide-shoulder-test-20261219-plan.md"
SPLIT = "0b9a0f0cf3609c478afcbbe028130c7d519e26b573135fbd739c074c68bc93c5"
RECIPE = "713ee59a0853f20641cb7f664df2920359baa0734807acfa5cf86fb87a4e2f5b"
AE = 0.5341113805770874
SHOULDER = 0.18564587694466197
CONTROLS = ["fall-19", "adl-35"]
ALERT = "suspected_fall"


def require(ok, message):
    if not ok:
        raise ContractError(str(message))


def now():
    return datetime.now(UTC).isoformat()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def save(path, obj):
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)
    with path.open("x", encoding="utf-8") as f:
        f.write(data + "\n")


def table(path, rows, fields=None):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def checked_cohort(index):
    m = index["split_manifest"]
    require(
        index["source_kind"] == "real"
        and index["recipe_hash"] == RECIPE
        and index.get("preparation_scope") is None
        and m["split_hash"] == SPLIT
        and m["protocol_id"] == "urfall-cam0-rgb-sequence-v1",
        "Wrong data contract",
    )
    entries = m["sequences"]
    require(len({s["sequence_id"] for s in entries}) == 70, "Duplicate/missing videos")
    require(
        Counter((s["split"], s["label"]) for s in entries)
        == {
            ("train", 0): 24,
            ("validation", 0): 8,
            ("validation", 1): 15,
            ("test", 0): 8,
            ("test", 1): 15,
        },
        "Original UR split required",
    )
    test = [s for s in entries if s["split"] == "test"]
    require(
        all(
            s["camera"] == 0
            and s["modality"] == "rgb"
            and index["sequences"][s["sequence_id"]]["status"] == "prepared"
            for s in test
        ),
        "Unprepared or different camera",
    )
    return test


def check_model(scorer):
    test = checked_cohort(scorer.index)
    require(read_json(RUN / "split-manifest.json") == scorer.index["split_manifest"], "split")
    require(
        not scorer.model.training
        and not any(p.requires_grad for p in scorer.model.parameters())
        and scorer.device.type == "cuda",
        "Frozen CUDA scorer required",
    )
    branch = ShoulderDemo.from_candidate(CUE, scorer)
    require(
        (branch.wide_threshold, branch.shoulder_threshold) == (AE, SHOULDER), "Changed threshold"
    )
    cfg = scorer.config
    sk = cfg["skeleton"]
    require(
        (sk["window_size"], sk["stride"], sk["coordinate_normalization"], sk["target_fps"])
        == (30, 1, "per_frame_isotropic", 30)
        and cfg["anomaly_score"]["mode"] == "mse"
        and cfg["quality"]
        == {"min_joint_confidence": 0.2, "min_valid_joints": 9, "min_good_frame_ratio": 0.8},
        "Settings",
    )
    training = read_json(RUN / "sources.json")
    for group, key in [
        ("train", "train_feature_hashes"),
        ("validation", "val_normal_feature_hashes"),
    ]:
        allowed = {
            s["sequence_id"]
            for s in scorer.index["split_manifest"]["sequences"]
            if s["split"] == group and s["label"] == 0
        }
        require(set(training[key]) == allowed, key)
    return test, branch.provenance


def snapshot(scorer, test):
    anchors = {
        RUN
        / "frozen-artifacts.json": "93d78a0a46aceca010fb61fa759471f0fd05ec085016f476eef1c65ef0dc4335",
        CUE
        / "artifact-manifest.json": "d7f5a663372207dcd9935e3d60e00c0fbc99dfd26f51f4c5342634c8d70c782c",
        DEMO
        / "contract-v2.json": "beab01c8c6c0e100c4ec63df84737bad25d0eaf154a43b02e08fd0b8a867a3f6",
        DEMO
        / "validation-acceptance.json": "effbf2a8e95da13b2972e630c2aa0ac963f9d7b6e7bc54dbeb8eb6f87011c501",
        OLD / "metrics.json": "f174c36c75545a853d30b84453d5b90f57f3029e12984c5674fb3bba88c6d0ac",
    }
    for path, expected in anchors.items():
        require(sha256(path) == expected, path)
    require(
        read_json(OLD / "metrics.json")["artifact_hashes"]
        == read_json(RUN / "frozen-artifacts.json"),
        "Historical wide mismatch",
    )
    for base, values in [
        (ROOT, read_json(DEMO / "contract-v2.json")["implementation_sha256"]),
        (CUE, read_json(CUE / "artifact-manifest.json")["files"]),
    ]:
        for name, digest in values.items():
            require(sha256(base / name) == digest, name)
    files = set(anchors)
    for directory in [RUN, OLD, CUE]:
        files.update(p for p in directory.rglob("*") if p.is_file())
    files.update(
        ROOT / name for name in read_json(DEMO / "contract-v2.json")["implementation_sha256"]
    )
    files.update(
        [
            PLAN,
            Path(__file__).resolve(),
            ROOT / "scripts/verify_frozen_shoulder.py",
            ROOT / "tests/test_frozen_shoulder_assessment.py",
            DEMO / "validation-sequences.csv",
        ]
    )
    files.update(
        ROOT / "src/fall_detect" / name
        for name in (
            "data/cache.py",
            "data/splits.py",
            "models/autoencoder.py",
            "models/weights.py",
            "skeleton/windows.py",
            "skeleton/preprocessing.py",
            "detection/events.py",
            "contracts.py",
            "recipes.py",
            "config.py",
            "training/experiment.py",
            "training/residual.py",
            "training/scaler.py",
            "visualization/cached_replay.py",
            "visualization/action_status.py",
            "evaluation/metrics.py",
            "io_utils.py",
        )
    )
    index = scorer.index
    require(
        index["verification"]["feature_forward"] and index["model_load_reports"]["stgcn"]["strict"],
        "Real feature provenance required",
    )
    for role, weight in index["weights"].items():
        path = ROOT / weight["local_path"]
        require(
            sha256(path) == weight["sha256"]
            and weight["verification"]["real_forward"]
            and (role == "detector_config" or weight["verification"]["strict_load"]),
            role,
        )
        files.add(path)
    chain = [index]
    for tag in ["ur-sample-human-s1-001", "ur-sample-human-s5-001"]:
        p = ROOT / "data/cache" / tag / "dataset-index.json"
        require(sha256(p) == chain[-1]["provenance"]["pose_reuse_index_sha256"], tag)
        child = read_json(p)
        require(
            child["split_manifest"]["split_hash"] == SPLIT
            and all(
                child["weights"][k]["sha256"] == v["sha256"] for k, v in index["weights"].items()
            ),
            tag,
        )
        files.add(p)
        chain.append(child)
    require(chain[-1]["verification"]["pose_forward"], "Original Pose evidence")
    for sid in CONTROLS + [r["sequence_id"] for r in test]:
        entry = index["sequences"][sid]
        f = ROOT / entry["feature_path"]
        files.update([f, f.with_suffix(".json")])
        refs = [ROOT / d["sequences"][sid]["pose_path"] for d in chain]
        for i, p in enumerate(refs):
            files.update([p, p.with_suffix(".json")])
            if i:
                src = read_json(refs[i - 1].with_suffix(".json"))["reused_pose_only"]
                require(
                    sha256(p) == sha256(refs[0]) == src["pose_array_sha256"]
                    and sha256(p.with_suffix(".json")) == src["pose_metadata_sha256"]
                    and chain[i]["recipe_hash"] == src["original_recipe_hash"],
                    sid,
                )
    return {relative(p): sha256(p) for p in sorted(files)}


def load_inputs(scorer, sid, split):
    index = scorer.index
    entry = index["sequences"][sid]
    cache = cache_for(index, sid)
    meta = cache.metadata
    require(
        meta["split"] == split
        and meta["window_size"] == 30
        and meta["stride"] == 1
        and meta["limit_frames"] is None
        and cache.features.shape == (entry["valid_features"], 512),
        sid,
    )
    observed, _ = load_pose_cache(
        ROOT / entry["pose_path"],
        {
            "source_kind": "real",
            "sequence_id": sid,
            "source_hash": entry["source_hash"],
            "split": split,
            "split_hash": SPLIT,
            "recipe_hash": RECIPE,
            "recipe_id": index["recipe_id"],
            "limit_frames": None,
        },
    )
    sk = scorer.config["skeleton"]
    sampler = CausalResampler(30, sk["resampling_hold_policy"], sk["timestamp_tolerance_ms"])
    samples = [s for frame, poses in observed for s in sampler.push(frame, poses)]
    require(
        len(samples) == entry["n_samples"] == meta["n_samples"]
        and all(s.sequence_id == sid and s.sample_index == i for i, s in enumerate(samples)),
        sid,
    )
    builder = WindowBuilder(scorer.config)
    by_sample = [builder.push(s) for s in samples]
    pairs = {}
    records = {(r.sample_index, r.track_id): r for r in cache.records}
    for windows in by_sample:
        for w in windows:
            key = (w.sample_index, w.track_id)
            record = records[key]
            require(
                record.split == split
                and w.quality == record.quality
                and w.start_ms == record.start_ms
                and w.end_ms == record.end_ms == record.available_at_ms
                and (w.keypoints is not None) == (record.row_index is not None),
                (sid, key),
            )
            pairs[key] = (w, record)
    require(len(pairs) == len(cache.records), sid)
    return cache, samples, pairs


def summarize(sid, wide, windows, events, display, end_ms):
    peak = max((r["event_score"] for r in windows if r["event_score"] is not None), default=None)
    first = min((e["confirmed_start_ms"] for e in events), default=None)
    prediction = None if peak is None else int(peak > 1)
    require(bool(events) == (prediction == 1) and (wide["prediction"] != 1 or prediction == 1), sid)
    visible = [row["timestamp_ms"] for row in display if row["visible_tracks"]]
    return {
        "sequence_id": sid,
        "prediction": prediction,
        "sequence_score": peak,
        "unknown_reason": None if peak is not None else "no_legal_event_score",
        "first_alarm_ms": first,
        "n_scheduled_endpoints": wide["n_scheduled_endpoints"],
        "n_valid_endpoints": wide["n_valid_endpoints"],
        "window_coverage": wide["window_coverage"],
        "event_count": len(events),
        "first_current_alert_ms": min(visible, default=None),
        "current_alert_frames": len(visible),
        "wide_prediction": wide["prediction"],
        "wide_score": wide["sequence_score"],
        "wide_first_alarm_ms": wide["first_alarm_ms"],
        "wide_current_alert_frames": sum(bool(r["wide_visible_tracks"]) for r in display),
        "shoulder_k3_max": max(
            (w["shoulder_k3"] for w in windows if w["shoulder_k3"] is not None), default=None
        ),
        "shoulder_k3_endpoints": len(
            {w["sample_index"] for w in windows if w["shoulder_k3"] is not None}
        ),
        "n_samples": len(display),
        "source_end_ms": end_ms,
    }


def score_once(scorer, sid, inputs):
    cache, samples, pairs = inputs
    branch = ShoulderDemo.from_candidate(CUE, scorer)
    # Only one AE pass. Its own branch is also the check against the archived wide run.
    scores = scorer.score(cache.features)
    wide, base, wide_events = score_sequence(cache, scores, AE)
    lookup = {(r["sample_index"], r["track_id"]): r for r in base}
    gates = [CachedDisplayReplay(scorer.config, tau) for tau in (AE, SHOULDER)]
    windows, display = [], []
    for s in samples:
        branch.observe_sample(s)
        wide_at, shoulder_at = [], []
        for w, r in pairs.get(s.sample_index, []):
            a = lookup[s.sample_index, w.track_id]
            features = (
                None if r.row_index is None else cache.features[r.row_index : r.row_index + 1]
            )
            result = branch.update(w, features, a)
            row = branch.window_rows[-1]
            require(row["row_index"] == r.row_index, (sid, s.sample_index))
            wide_at.append(a)
            shoulder_at.append(
                {
                    "sequence_id": sid,
                    "track_id": r.track_id,
                    "sample_index": r.sample_index,
                    "available_at_ms": r.available_at_ms,
                    "raw_score": row["shoulder_raw"],
                    "event_score": row["shoulder_k3"],
                    "state": row["shoulder_state"],
                    "reason": row["shoulder_reason"],
                }
            )
            windows.append({**row, "window_id": r.window_id, "end_ms": r.end_ms, **result})
        tracks = []
        for gate, rows in zip(gates, [wide_at, shoulder_at], strict=True):
            _, visible = gate.step(s, rows)
            tracks.append(sorted(k for k, v in visible.items() if v["state"] == ALERT))
        display.append(
            {
                "sequence_id": sid,
                "sample_index": s.sample_index,
                "timestamp_ms": s.timestamp_ms,
                "source_frame_id": s.source_frame_id,
                "good_tracks": sorted(
                    p.track_id for p in s.poses if good_frame(p.keypoints, scorer.config["quality"])
                ),
                "wide_visible_tracks": tracks[0],
                "shoulder_visible_tracks": tracks[1],
                "visible_tracks": sorted(set(tracks[0]) | set(tracks[1])),
            }
        )
    end = cache.metadata["end_ms"]
    events = sorted(branch.finish(end), key=lambda e: (e["confirmed_start_ms"], e["track_id"]))
    summary = summarize(sid, wide, windows, events, display, end)
    return {
        "summary": summary,
        "windows": windows,
        "events": events,
        "display": display,
        "wide_events": wide_events,
    }


def grouped(inputs):
    cache, samples, pairs = inputs
    groups = {}
    for (sample, _), pair in pairs.items():
        groups.setdefault(sample, []).append(pair)
    return cache, samples, groups


def freeze():
    require(not OUT.exists(), "Existing lock or evaluation. Use the read-only verifier.")
    scorer = Scorer(RUN, device="cuda")
    test, provenance = check_model(scorer)
    hashes = snapshot(scorer, test)
    controls = []
    for sid in CONTROLS:
        inputs = grouped(load_inputs(scorer, sid, "validation"))
        result = score_once(scorer, sid, inputs)["summary"]
        require(
            (
                result["prediction"],
                result["first_alarm_ms"],
                result["current_alert_frames"],
                result["event_count"],
            )
            == ((1, 1500.0, 7, 1) if sid == "fall-19" else (0, None, 0, 0)),
            sid,
        )
        controls.append(result)
    require(hashes == snapshot(scorer, test), "Source changed during preflight")
    lock = {
        "id": TAG,
        "locked_at_utc": now(),
        "method": "wide + shoulder, independent K3, strict gt, per-track OR",
        "test_passes_authorized": 1,
        "training": False,
        "recalibration": False,
        "prior_test_seen": True,
        "split_hash": SPLIT,
        "recipe_hash": RECIPE,
        "test": test,
        "quality": scorer.config["quality"],
        "skeleton": scorer.config["skeleton"],
        "branch": provenance,
        "old_wide_test": relative(OLD),
        "run": relative(RUN),
        "run_hashes": read_json(RUN / "frozen-artifacts.json"),
        "config_hash": fingerprint(scorer.config),
        "protocol_id": scorer.index["split_manifest"]["protocol_id"],
        "validation_controls": controls,
        "runtime": {
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "python": sys.version,
            "numpy": np.__version__,
            "batch_size": 1,
        },
        "source_sha256": hashes,
    }
    OUT.mkdir(exist_ok=False)
    path = OUT / "lock.json"
    save(path, lock)
    save(QA / "lock-sha256.json", {"sha256": sha256(path), "id": TAG})
    path.chmod(0o444)
    (QA / "lock-sha256.json").chmod(0o444)
    print(
        json.dumps(
            {"sha256": sha256(path), "controls": controls, "sources": len(hashes)},
            ensure_ascii=False,
        )
    )


def before_start(folder):
    require(
        not (folder / "started.json").exists() and not (folder / "per-sequence").exists(),
        "This one-pass assessment is already reserved or complete; verification only.",
    )


def reserve(folder, digest):
    before_start(folder)
    save(folder / "started.json", {"lock_sha256": digest, "started_at_utc": now()})
    (folder / "per-sequence").mkdir(exist_ok=False)


def evaluate():
    before_start(OUT)
    lock = read_json(OUT / "lock.json")
    seal = sha256(OUT / "lock.json")
    require(seal == read_json(QA / "lock-sha256.json")["sha256"], "Lock changed")
    scorer = Scorer(RUN, device="cuda")
    test, provenance = check_model(scorer)
    require(
        lock["id"] == TAG
        and test == lock["test"]
        and lock["branch"] == provenance
        and lock["source_sha256"] == snapshot(scorer, test),
        "Changed frozen input",
    )
    # Validate all cache identities, grids and masks before the very first Test forward pass.
    prepared = {
        s["sequence_id"]: grouped(load_inputs(scorer, s["sequence_id"], "test")) for s in test
    }
    reserve(OUT, seal)
    results = []
    for s in test:
        sid = s["sequence_id"]
        result = score_once(scorer, sid, prepared.pop(sid))
        result["summary"]["label"] = s["label"]
        save(OUT / "per-sequence" / (sid + ".json"), result)
        results.append(result)
        print(f"scored {len(results)}/23 {sid}", flush=True)
    require(not prepared and snapshot(scorer, test) == lock["source_sha256"], "Inputs changed")
    rows = [result["summary"] for result in results]
    metrics = {
        **sequence_metrics(rows),
        "source_kind": "real",
        "split": "test",
        "lock_sha256": seal,
        "training_epochs": 0,
        "calibrations": 0,
        "test_passes": 1,
        "wide_run": relative(RUN),
        "artifact_hashes": lock["run_hashes"],
        "config_hash": lock["config_hash"],
        "protocol_id": lock["protocol_id"],
        "split_hash": SPLIT,
        "recipe_hash": RECIPE,
        "branch": provenance,
        "event_score": "max(wide_K3/AE_threshold, shoulder_K3/shoulder_threshold)",
        "raw_score": "max of available raw scores divided by their own thresholds",
        "prior_test_seen": True,
        "reused_pose_and_stgcn": True,
    }
    save(OUT / "metrics.json", metrics)
    table(OUT / "sequence-results.csv", rows)
    table(
        OUT / "outcomes-with-unknown.csv",
        [
            {"truth": name, **dict(zip(metrics["outcome_columns"], counts, strict=True))}
            for name, counts in zip(
                metrics["outcome_rows"], metrics["outcomes_with_unknown"], strict=True
            )
        ],
    )
    event_fields = [
        "sequence_id",
        "track_id",
        "confirmed_start_ms",
        "last_active_ms",
        "end_ms",
        "peak_score",
        "end_reason",
    ]
    for key, name in [
        ("windows", "window-results"),
        ("events", "events"),
        ("wide_events", "wide-events"),
        ("display", "display-grid"),
    ]:
        flat = [r for d in results for r in d[key]]
        table(OUT / (name + ".csv"), flat, event_fields if key.endswith("events") else None)
    save(
        OUT / "completed.json",
        {
            "completed_at_utc": now(),
            "lock_sha256": seal,
            "videos": len(rows),
            "ae_inferences_by_sequence": {r["sequence_id"]: 1 for r in rows},
            "original_hashes_unchanged": True,
            "files": {
                p.relative_to(OUT).as_posix(): sha256(p)
                for p in sorted(OUT.rglob("*"))
                if p.is_file()
            },
        },
    )
    print(json.dumps(metrics["outcomes_with_unknown"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "evaluate"])
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        evaluate()

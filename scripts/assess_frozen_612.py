"""One explicitly authorized holdout pass, with a separate index and a write-once seal."""

import argparse
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from fall_detect.detection.events import score_sequence
from fall_detect.evaluation.metrics import sequence_metrics
from fall_detect.io_utils import sha256
from fall_detect.models.autoencoder import Autoencoder
from fall_detect.skeleton.preprocessing import good_frame
from fall_detect.training.experiment import load_index
from fall_detect.training.scaler import FeatureScaler
from fall_detect.visualization.cached_replay import CachedDisplayReplay
from scripts.assess_frozen_shoulder import checked_cohort, load_inputs
from scripts.kinematic_ablation import experiment as trained
from scripts.kinematic_ae.features import kinematics
from scripts.predictive_ae.fit import setup
from scripts.predictive_ae.protocol import (
    RECIPE,
    SPLIT,
    WIDE,
    check,
    csv_new,
    gate,
    hashes,
    read,
    save,
    table,
    verify_files,
)

TAG = "ur-kinematic-ablation-test-20261222-001"
OUT = Path("outputs") / TAG
QA = Path("docs/validation") / TAG
CACHE = Path("data/cache") / TAG
PLAN = Path("docs/ur-kinematic-ablation-test-20261222-plan.md")
FROZEN = Path("docs/validation") / trained.TAG / "delivery.json"
HYBRID = Path("outputs/ur-wide-shoulder-test-20261219-001")
REFERENCE = Path("docs/validation") / HYBRID.name / "delivery-manifest.json"
THRESHOLD = 0.5594862699508667
CONTROLS = ("adl-35", "fall-19", "fall-09")
ANCHORS = {
    FROZEN: "d3ce69fde700a2f5d101ba8a340356638378b06f0ad752ac93688f5db3188178",
    REFERENCE: "92099ae9ba18b23ea0b549d69769d8c0654d116ac1b9e1e6c4d36230b6b7d10c",
    trained.FIT / "model.pt": "07bcc28bcab91983a8b870826cbe21e27780a7f3c40e4fe45e09eae2c687e658",
    trained.FIT / "scaler.npz": "ccbf764100d547acc9d11280c78019f561a72549e7914fe6e2d6717930ab1095",
    trained.OUT
    / "calibration.json": "c1e2e24ed7fec982fe047007e00c407ceda32fe7ba73848161075c660dd61b42",
    HYBRID / "lock.json": "5168c13575a722fec347d7a65964630514b66f1fa7ffdaa03398f64f7536293d",
    WIDE / "dataset-index.json": "cdd111c3fd7608e3bfdcd71c569fc03206e60e6fd2518ce937306db19a993562",
}
SCORE_FILES = [PLAN, Path("scripts/assess_frozen_612.py"), Path("tests/test_frozen_612.py")]


def now():
    return datetime.now(UTC).isoformat()


def sources():
    protected = {p.as_posix(): d for p, d in ANCHORS.items()}
    verify_files(protected)
    previous = read(HYBRID / "lock.json")
    for manifest in (
        read(FROZEN),
        read(REFERENCE)["files"],
        read(trained.RUN / "lock.json")["protected"],
        previous["source_sha256"],
    ):
        for path, digest in manifest.items():
            check(protected.setdefault(path, digest) == digest, "Conflicting hash: " + path)
    verify_files(protected)
    return protected, previous


def check_contract(index, scoped, previous, training, calibration):
    gate(scoped)
    test = checked_cohort(index)
    manifest = index["split_manifest"]
    check(
        manifest == scoped["split_manifest"] and test == previous["test"],
        "Original cohort mismatch",
    )
    for sid, entry in index["sequences"].items():
        check(
            entry["source_hash"] == scoped["sequences"][sid]["source_hash"],
            "Changed original observation",
        )
    cfg = index["preparation_config"]
    for key in ("quality", "skeleton", "demo"):
        check(cfg[key] == scoped["preparation_config"][key], "Changed settings")
    check(
        cfg["skeleton"] == previous["skeleton"] and cfg["quality"] == previous["quality"],
        "Different input",
    )
    normal = {s["sequence_id"] for s in manifest["sequences"] if s["split"] == "train"}
    val = {
        s["sequence_id"]: s["label"] for s in manifest["sequences"] if s["split"] == "validation"
    }
    check(
        set(training["train"]) == normal
        and sum(training["train"].values()) == 3638
        and training["best_epoch"] == 55
        and training["parameters"] == 347300
        and set(training["validation_adl"]) == {k for k, v in val.items() if v == 0},
        "Wrong fit",
    )
    check(
        len(calibration["input"]) == 23
        and {s["sequence_id"]: s["label"] for s in calibration["input"]} == val
        and calibration["objective"] == "balanced_sequence_accuracy"
        and calibration["chosen"]["threshold"] == THRESHOLD,
        "Wrong calibration",
    )
    return test


def real_sources(index, protected, cohort):
    st = index["model_load_reports"]["stgcn"]
    check(
        st["strict"]
        and st["sha256"] == index["weights"]["stgcn"]["sha256"]
        and index["verification"]["feature_forward"],
        "ST-GCN provenance",
    )
    for role, item in index["weights"].items():
        check(
            protected[Path(item["local_path"]).as_posix()] == item["sha256"]
            and item["verification"]["real_forward"]
            and (role == "detector_config" or item["verification"]["strict_load"]),
            role,
        )
    for item in cohort:
        sid = item["sequence_id"]
        for key in ("pose_path", "feature_path"):
            p = Path(index["sequences"][sid][key])
            check(
                p.name.startswith(sid + "-")
                and p.as_posix() in protected
                and p.with_suffix(".json").as_posix() in protected,
                "Unsealed cache " + sid,
            )


def model_bundle():
    device = setup()
    check(device.type == "cuda", "CUDA required for saved single-window mode")
    state = torch.load(trained.FIT / "model.pt", map_location="cpu", weights_only=True)
    check(
        (state["input_dim"], state["motion_recipe"], state["method"], state["best_epoch"])
        == (612, trained.RECIPE4, trained.METHOD, 55),
        "Checkpoint identity",
    )
    model = Autoencoder(612, 256, 64)
    model.load_state_dict(state["state_dict"], strict=True)
    scaler = FeatureScaler.load(trained.FIT / "scaler.npz")
    check(scaler.mean.shape == (612,), "Scaler dimension")
    return model.to(device).eval().requires_grad_(False), scaler, device


def align(index, item):
    sid = item["sequence_id"]
    check(
        item["split"] in ("validation", "test") and item in index["split_manifest"]["sequences"],
        "Wrong input",
    )
    source = SimpleNamespace(index=index, config=index["preparation_config"])
    cache, samples, pairs = load_inputs(source, sid, item["split"])
    legal = sorted(
        ((record.row_index, win) for win, record in pairs.values() if record.row_index is not None),
        key=lambda v: v[0],
    )
    n = len(cache.features)
    check(
        cache.metadata["stride"] == 1 and n > 0 and [idx for idx, _ in legal] == list(range(n)),
        "Row identity",
    )
    pts = np.stack([win.keypoints for _, win in legal])
    heights = [win.frame_size_wh[1] for _, win in legal]
    motion = trained.strip_channel(kinematics(pts, heights))
    x = np.column_stack((cache.features, motion.reshape(n, 100)))
    check(
        x.shape == (n, 612) and x.dtype == np.float32 and np.isfinite(x).all(), "Invalid 612D input"
    )
    return cache, samples, x


@torch.inference_mode()
def reconstruct(bundle, x):
    model, scaler, device = bundle
    values = torch.from_numpy(scaler.transform(x)).to(device)
    outputs, scores = [], []
    for v in values:
        pred = model(v[None])
        scores.append((v[None] - pred).square().mean().item())
        outputs.append(pred[0])
    y = torch.stack(outputs).cpu().numpy()
    check(
        y.shape == x.shape and np.isfinite(y).all() and np.isfinite(scores).all(),
        "Invalid model output",
    )
    return y, scores


def assess(cfg, item, prepared, bundle):
    c, samples, x = prepared
    sid = item["sequence_id"]
    check(
        c.metadata["sequence_id"] == sid and c.metadata["split"] == item["split"], "Video identity"
    )
    y, scores = reconstruct(bundle, x)
    row, windows, events = score_sequence(c, scores, THRESHOLD, 3)
    events.sort(key=lambda e: (e["confirmed_start_ms"], e["track_id"]))
    grouped = defaultdict(list)
    records = {(r.sample_index, r.track_id): r for r in c.records}
    for w in windows:
        record = records[w["sample_index"], w["track_id"]]
        w.update(row_index=record.row_index, quality=record.quality)
        grouped[w["sample_index"]].append(w)
    display = []
    replay = CachedDisplayReplay(cfg, THRESHOLD)
    for sample in samples:
        updates = grouped.pop(sample.sample_index, [])
        _, visible = replay.step(sample, updates)
        active = sorted(u["track_id"] for u in updates if u["state"] == "suspected_fall")
        shown = sorted(k for k, v in visible.items() if v["state"] == "suspected_fall")
        good = sorted(p.track_id for p in sample.poses if good_frame(p.keypoints, cfg["quality"]))
        check(set(shown) == set(active).intersection(good), "Display state")
        display.append(
            {
                "sequence_id": sid,
                "sample_index": sample.sample_index,
                "timestamp_ms": sample.timestamp_ms,
                "source_frame_id": sample.source_frame_id,
                "good_tracks": good,
                "active_tracks": active,
                "visible_tracks": shown,
            }
        )
    check(not grouped and bool(events) == (row["prediction"] == 1), "Missing tick or event")
    label = item["label"]
    pred = row["prediction"]
    outcome = "unknown" if pred is None else (("TN", "FP"), ("FN", "TP"))[label][pred]
    visible = [d["timestamp_ms"] for d in display if d["visible_tracks"]]
    row.update(
        label=label,
        outcome=outcome,
        event_count=len(events),
        n_samples=len(display),
        first_alarm_ms=events[0]["confirmed_start_ms"] if events else None,
        first_visible_ms=visible[0] if visible else None,
        visible_ticks=len(visible),
        active_ticks=sum(bool(d["active_tracks"]) for d in display),
        n_k3_endpoints=len({w["sample_index"] for w in windows if w["event_score"] is not None}),
        raw_max=max(scores),
        raw_over=sum(s > THRESHOLD for s in scores),
        source_end_ms=c.metadata["end_ms"],
    )
    return {"summary": row, "windows": windows, "events": events, "display": display}, y


def controls(scoped, bundle):
    refs = table(trained.OUT / "four-windows.csv")
    summary = {v["sequence_id"]: v for v in table(trained.OUT / "four-sequences.csv")}
    evidence = []
    for sid in CONTROLS:
        item = next(s for s in scoped["split_manifest"]["sequences"] if s["sequence_id"] == sid)
        check(item["split"] == "validation", "Only validation controls")
        data = align(scoped, item)
        _, original = trained.load(scoped, sid)
        np.testing.assert_array_equal(data[2], original)
        res, _ = assess(scoped["preparation_config"], item, data, bundle)
        for w, ref in zip(
            res["windows"], (w for w in refs if w["sequence_id"] == sid), strict=True
        ):
            for key in (
                "raw_score",
                "event_score",
                "available_at_ms",
                "track_id",
                "sample_index",
                "state",
                "reason",
            ):
                check(("" if w[key] is None else str(w[key])) == ref[key], (sid, key))
        row = res["summary"]
        for key in (
            "sequence_score",
            "first_alarm_ms",
            "first_visible_ms",
            "visible_ticks",
            "active_ticks",
            "outcome",
        ):
            check(("" if row[key] is None else str(row[key])) == summary[sid][key], (sid, key))
        evidence.append(
            {
                "sequence_id": sid,
                "exact_windows": len(res["windows"]),
                "valid": len(original),
                "first_alarm_ms": row["first_alarm_ms"],
                "outcome": row["outcome"],
            }
        )
    return evidence


def context():
    protected, prior = sources()
    original = read(trained.RUN / "lock.json")
    check(
        original["settings"] == trained.CONFIG
        and original["method"] == trained.METHOD
        and original["definition"] == trained.DEFINITION
        and original["recipe"] == trained.RECIPE4,
        "Locked recipe",
    )
    scoped = load_index(trained.RUN / "dataset-index.json")
    index = load_index(WIDE / "dataset-index.json")
    test = check_contract(
        index,
        scoped,
        prior,
        read(trained.FIT / "training.json"),
        read(trained.OUT / "calibration.json"),
    )
    real_sources(index, protected, test)
    return protected, scoped, index, test


def freeze():
    check(not OUT.exists() and not CACHE.exists(), "Existing run")
    protected, scoped, index, test = context()
    code = hashes(SCORE_FILES)
    bundle = model_bundle()
    validation = controls(scoped, bundle)
    verify_files(code)
    lock = {
        "id": TAG,
        "locked_utc": now(),
        "source": trained.TAG,
        "prior_test_seen": True,
        "authorized_passes": 1,
        "training": False,
        "recalibration": False,
        "deployment": False,
        "protocol": index["split_manifest"]["protocol_id"],
        "split_hash": SPLIT,
        "test": test,
        "source_index": (WIDE / "dataset-index.json").as_posix(),
        "base_recipe": RECIPE,
        "recipe": trained.RECIPE4,
        "method": trained.METHOD,
        "definition": trained.DEFINITION,
        "score": "MSE all 612 standardized dimensions",
        "threshold": THRESHOLD,
        "calibration": (trained.OUT / "calibration.json").as_posix(),
        "best_epoch": 55,
        "checkpoint": (trained.FIT / "model.pt").as_posix(),
        "scaler": (trained.FIT / "scaler.npz").as_posix(),
        "k": 3,
        "comparison": "gt",
        "preparation": index["preparation_config"],
        "controls": validation,
        "runtime": runtime(),
        "protected": protected,
        "code": code,
    }
    OUT.mkdir(exist_ok=False)
    save(OUT / "lock.json", lock)
    save(QA / "seal.json", hashes([OUT / "lock.json", QA / "synthetic.xml"]))
    print("Frozen", len(protected), sha256(OUT / "lock.json"), validation)


def runtime():
    return {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "python": sys.version,
        "numpy": np.__version__,
        "batch_size": 1,
    }


def verify_seal():
    seal = read(QA / "seal.json")
    check(
        set(seal) == {(OUT / "lock.json").as_posix(), (QA / "synthetic.xml").as_posix()},
        "Wrong seal",
    )
    verify_files(seal)
    lock = read(OUT / "lock.json")
    check(
        lock["id"] == TAG
        and lock["authorized_passes"] == 1
        and lock["code"] == hashes(SCORE_FILES)
        and lock["threshold"] == THRESHOLD
        and lock["method"] == trained.METHOD
        and lock["recipe"] == trained.RECIPE4
        and lock["k"] == 3
        and lock["comparison"] == "gt",
        "Seal changed",
    )
    return lock


def reserve(folder, seal):
    check(not (folder / "completed.json").exists(), "Already completed")
    save(folder / "started.json", {"start_utc": now(), "lock_sha256": seal, "test_passes": 1})


def evaluate():
    check(
        not CACHE.exists() and {p.name for p in OUT.iterdir()} == {"lock.json"}, "Single use only"
    )
    lock = verify_seal()
    protected, _, index, test = context()
    bundle = model_bundle()
    check(
        lock["runtime"] == runtime()
        and protected == lock["protected"]
        and test == lock["test"]
        and lock["preparation"] == index["preparation_config"],
        "Evaluation drift",
    )
    # No model call for Test before all input identities, timelines, and shapes pass.
    prepared = {s["sequence_id"]: align(index, s) for s in test}
    check(len(prepared) == 23, "Missing Test inputs")
    verify_seal()
    seal = sha256(OUT / "lock.json")
    CACHE.mkdir(exist_ok=False)
    parts = OUT / "per-sequence"
    parts.mkdir(exist_ok=False)
    reserve(OUT, seal)
    for s in test:
        sid = s["sequence_id"]
        clip = prepared.pop(sid)
        result, y = assess(index["preparation_config"], s, clip, bundle)
        p = CACHE / (sid + ".npz")
        with p.open("xb") as fp:
            np.savez(fp, features=clip[2], reconstruction=y)
        save(
            parts / (sid + ".json"),
            dict(
                **result,
                split="test",
                recipe=trained.RECIPE4,
                array_sha256=sha256(p),
                lock_sha256=seal,
                source_hash=index["sequences"][sid]["source_hash"],
            ),
        )
        print(sid, len(y), result["summary"]["outcome"], flush=True)
    save(
        OUT / "completed.json",
        {
            "end_utc": now(),
            "test_passes": 1,
            "n_sequences": len(test),
            "lock_sha256": seal,
            "files": hashes([*CACHE.glob("*.npz"), *parts.glob("*.json"), OUT / "started.json"]),
        },
    )
    print("Inference complete. Aggregate using saved data only.")


def export():
    lock = verify_seal()
    done = read(OUT / "completed.json")
    check(
        done["lock_sha256"] == sha256(OUT / "lock.json")
        and done["n_sequences"] == 23
        and not (OUT / "metrics.json").exists(),
        "Incomplete or already exported",
    )
    verify_files(done["files"])
    clips = [read(OUT / "per-sequence" / (s["sequence_id"] + ".json")) for s in lock["test"]]
    rows = [c["summary"] for c in clips]
    metrics = sequence_metrics(rows)
    metrics.update(
        split="test",
        split_hash=SPLIT,
        method=trained.METHOD,
        threshold=THRESHOLD,
        recipe=trained.RECIPE4,
        test_passes=1,
        lock_sha256=done["lock_sha256"],
        source=trained.TAG,
        training_epochs=0,
        calibrations=0,
        prior_test_seen=True,
    )
    for k in (
        "event_count",
        "n_scheduled_endpoints",
        "n_valid_endpoints",
        "n_k3_endpoints",
        "n_samples",
        "active_ticks",
        "visible_ticks",
    ):
        metrics[k] = sum(r[k] for r in rows)
    for k in ("FP", "FN", "unknown"):
        metrics[k + "_ids"] = [r["sequence_id"] for r in rows if r["outcome"] == k]
    metrics["visible_falls"] = sum(
        r["label"] == 1 and r["first_visible_ms"] is not None for r in rows
    )
    csv_new(OUT / "sequence-results.csv", rows)
    for key, filename in (
        ("windows", "window-results"),
        ("events", "events"),
        ("display", "display-grid"),
    ):
        records = [r for clip in clips for r in clip[key]]
        fields = (
            [
                "sequence_id",
                "track_id",
                "confirmed_start_ms",
                "last_active_ms",
                "peak_score",
                "end_ms",
                "end_reason",
            ]
            if key == "events"
            else None
        )
        csv_new(OUT / (filename + ".csv"), records, fields)
    save(OUT / "metrics.json", metrics)
    save(
        OUT / "result-hashes.json",
        hashes([*OUT.glob("*.csv"), OUT / "metrics.json", OUT / "completed.json"]),
    )
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = {"freeze": freeze, "evaluate": evaluate, "export": export}
    parser.add_argument("step", choices=actions)
    actions[parser.parse_args().step]()

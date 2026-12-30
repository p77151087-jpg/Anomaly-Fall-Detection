"""Synthetic contracts. No reads of any study inputs or outputs."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from conftest import sample

from fall_detect.contracts import FeatureCache, FeatureRecord
from fall_detect.io_utils import ContractError
from scripts import assess_frozen_squared as study


def test_no_reentry(tmp_path):
    study.reserve(tmp_path, "first")
    with pytest.raises(FileExistsError):
        study.reserve(tmp_path, "second")
    assert study.read(tmp_path / "started.json")["lock_sha256"] == "first"
    study.save(tmp_path / "completed.json", {})
    with pytest.raises(ContractError):
        study.reserve(tmp_path, "third")


@pytest.mark.parametrize(
    "change",
    [
        "label",
        "scoped",
        "fit",
        "threshold",
        "calibration",
        "source",
        "unprepared",
        "quality",
        "order",
        "camera",
    ],
)
def test_immutable_sources(change):
    items = []
    for split, n, fall in (("train", 24, 0), ("validation", 8, 15), ("test", 8, 15)):
        for i in range(n + fall):
            items.append(
                {
                    "sequence_id": str(len(items)),
                    "split": split,
                    "label": int(i >= n),
                    "camera": 0,
                    "modality": "rgb",
                }
            )
    cfg = {"quality": {}, "skeleton": {}, "demo": {}}
    original = {
        "source_kind": "real",
        "recipe_hash": study.RECIPE,
        "preparation_config": cfg,
        "split_manifest": {
            "protocol_id": "urfall-cam0-rgb-sequence-v1",
            "split_hash": study.SPLIT,
            "sequences": items,
        },
        "sequences": {
            str(i): {
                "status": "prepared",
                "source_hash": str(i),
                "pose_path": f"{i}-p",
                "feature_path": f"{i}-f",
            }
            for i in range(70)
        },
    }
    history = deepcopy({**cfg, "test": items[47:]})
    scoped = deepcopy(original)
    scoped["preparation_scope"] = ["train", "validation"]
    for i in range(47, 70):
        scoped["sequences"][str(i)] = {"status": "not_prepared", "source_hash": str(i)}
    fit = {
        "best_epoch": 31,
        "parameters": 396548,
        "train": {str(i): 151 + (i < 14) for i in range(24)},
        "validation_adl": {str(i): 2 for i in range(24, 32)},
    }
    cal = {
        "input": deepcopy(items[24:47]),
        "objective": "balanced_sequence_accuracy",
        "chosen": {"threshold": study.THRESHOLD},
    }
    assert len(study.check_contract(original, scoped, history, fit, cal)) == 23
    if change == "label":
        items[-1]["label"] = 0
    if change == "scoped":
        scoped["sequences"]["53"]["pose_path"] = "test"
    if change == "fit":
        fit["train"]["47"] = fit["train"].pop("2")
    if change == "threshold":
        cal["chosen"]["threshold"] = np.nextafter(study.THRESHOLD, 0)
    if change == "calibration":
        cal["input"][-1] = items[-1]
    if change == "source":
        original["sequences"]["50"]["source_hash"] = "drift"
    if change == "unprepared":
        original["sequences"]["60"]["status"] = "missing"
    if change == "quality":
        cfg["quality"]["x"] = 0.0
    if change == "order":
        history["test"].reverse()
    if change == "camera":
        items[-1]["camera"] = 1
    with pytest.raises(ContractError):
        study.check_contract(original, scoped, history, fit, cal)


def test_full_mse_and_no_fit():
    batch = np.zeros((3, 708), np.float32)
    batch[0, 0] = batch[1, 1] = 1
    batch[2, :] = 1
    scaler = study.FeatureScaler(np.zeros(708), np.ones(708))
    calls = []

    def model(x):
        calls.append(x.shape)
        return torch.zeros_like(x)

    y, scores = study.reconstruct((model, scaler, "cpu"), batch)
    assert calls == [(1, 708)] * 3
    assert not y.any()
    np.testing.assert_allclose(scores, [1 / 708, 1 / 708, 1])


@pytest.mark.parametrize(
    ("raw", "expected", "visible"),
    [
        ([study.THRESHOLD] * 3, 0, 0),
        ([0.7, 0.7], None, 0),
        ([0.7] * 3, 1, 1),
        ([0.7, 0.7, 0.1, 0.7, 0.7], 0, 0),
        ([0.7, 0.7, 0.7, 0.7], 1, 1),
    ],
)
def test_one_pass_strict_k3_and_current_pose(monkeypatch, config, skeleton, raw, expected, visible):
    config["skeleton"].update(
        stride=1,
        window_size=30,
        recipe_id="human_tsstg_coco_cut_v1",
        coordinate_normalization="per_frame_isotropic",
    )
    samples = [sample(i, skeleton[i % 30]) for i in range(29 + len(raw))]
    if len(raw) == 4:
        samples[-1].poses[0].keypoints[:, 2] = 0.05
    records = [
        FeatureRecord(
            "synthetic",
            1,
            i,
            i + 29,
            samples[i].timestamp_ms,
            s.timestamp_ms,
            s.timestamp_ms,
            "test",
            i,
        )
        for i, s in enumerate(samples[29:])
    ]
    cache = FeatureCache(
        np.zeros((len(raw), 512), np.float32),
        records,
        {
            "sequence_id": "synthetic",
            "split": "test",
            "stride": 1,
            "end_ms": samples[-1].timestamp_ms,
        },
    )
    calls = []

    def run(bundle, x):
        calls.append(len(x))
        return x, raw

    monkeypatch.setattr(study, "reconstruct", run)
    result, _ = study.assess(
        config,
        {"sequence_id": "synthetic", "label": 1, "split": "test"},
        (cache, samples, np.zeros((len(raw), 708))),
        None,
    )
    assert calls == [len(raw)] and result["summary"]["prediction"] == expected
    assert result["summary"]["visible_ticks"] == visible
    if expected == 1:
        assert result["summary"]["first_alarm_ms"] == samples[31].timestamp_ms


def test_excluded_values_and_valid_zero():
    batch = np.zeros((2, 708), np.float32)
    batch[:, 0] = 1
    batch[0, [612, 613, 615]] = np.nan
    scaler = study.FeatureScaler(np.zeros(708), np.ones(708))

    def model(x):
        assert torch.isfinite(x).all()
        pred = torch.zeros_like(x)
        pred[0, 615] = 3
        return pred

    _, scores = study.reconstruct((model, scaler, "cpu"), batch)
    np.testing.assert_allclose(scores, [1 / 705, 10 / 708], rtol=1e-6)


def test_refuse_second_run_before_forward(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "OUT", tmp_path)
    monkeypatch.setattr(study, "CACHE", tmp_path / "new-cache")
    monkeypatch.setattr(study, "model_bundle", lambda: pytest.fail("Unexpected forward"))
    study.save(tmp_path / "lock.json", {})
    study.reserve(tmp_path, "first")
    with pytest.raises(ContractError, match="Single use"):
        study.evaluate()


def test_wrong_feature_guard():
    x = np.zeros((1, 708), np.float32)
    x[0, [612, 613, 615]] = 0.5
    with pytest.raises(ContractError):
        study.reconstruct((None, None, None), x)


def test_reject_other_source_before_load(monkeypatch):
    monkeypatch.setattr(study, "load_inputs", lambda *_: pytest.fail("load"))
    item = {"sequence_id": "dummy", "split": "train"}
    with pytest.raises(ContractError):
        study.align({"split_manifest": {"sequences": [item]}}, item)

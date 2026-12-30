"""Synthetic kinematics, scope, cache alignment and score contract tests."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fall_detect.io_utils import ContractError, sha256
from scripts.kinematic_ae import evaluate, experiment, features
from scripts.kinematic_ae.features import DIM, kinematics
from scripts.predictive_ae.protocol import RECIPE, SPLIT, save


def points():
    raw = np.zeros((1, 30, 13, 3), np.float32)
    raw[..., 0] = np.arange(13) * 3 + 100
    raw[..., 1] = np.arange(13) * 5 + 10
    raw[..., 2] = 0.8
    return raw


def test_signed_displacement_and_velocity():
    raw = points()
    for sign in (-1, 1):
        x = raw.copy()
        x[..., 1] += sign * np.arange(30)[:, None] * 2
        a = kinematics(x, [480])[0]
        np.testing.assert_allclose(a[:, 0], sign * 2 * np.arange(5, 30) / 480, atol=1e-7)
        np.testing.assert_allclose(a[:, 1], sign * 60 / 480, atol=1e-7)
        np.testing.assert_allclose(a[:, 2:], 0, atol=1e-7)


def test_static_moving_confidence_and_translation():
    raw = points()
    raw[..., 2] = np.random.default_rng(4).uniform(0.1, 1.1, (30, 13))
    raw[..., 0] += np.arange(30)[:, None]
    np.testing.assert_allclose(kinematics(raw, [480]), 0, atol=1e-6)


def test_posture_change_without_global_descent():
    raw = points()
    raw[:, 12:, :, 1] = 40 + 0.5 * (raw[:, 12:, :, 1] - 40)
    raw[:, 12:, :, 0] = 118 + 2 * (raw[:, 12:, :, 0] - 118)
    a = kinematics(raw, [480])[0]
    np.testing.assert_allclose(a[:, :2], 0, atol=1e-7)
    assert (a[7:, 2] > 0).all() and (a[7:, 3] < 0).all()
    assert (a[7:12, 4] > 0).all()
    np.testing.assert_allclose(a[12:, 4], 0, atol=1e-7)


def test_scale_causal_and_batch_invariance():
    raw = points()
    raw[:, 20:, :, 1] += 12
    a = kinematics(raw, [480])
    np.testing.assert_allclose(a[:, :15], 0, atol=1e-7)
    b = raw.copy()
    b[..., :2] *= 2
    np.testing.assert_allclose(kinematics(np.concatenate([raw, b]), [480, 960]), np.repeat(a, 2, 0))


def test_low_confidence_does_not_create_joint_motion():
    raw = points()
    raw[:, 9, 0, 2] = 0
    raw[:, 9, 0, 1] += 90
    np.testing.assert_allclose(kinematics(raw, [480]), 0, atol=1e-6)


@pytest.mark.parametrize("bad", ["height", "nan", "layout", "unobserved"])
def test_reject_invalid_observation(bad):
    raw = points()
    if bad == "layout":
        raw = raw[:, :29]
    if bad == "nan":
        raw[:, 0, 0, 1] = np.nan
    if bad == "unobserved":
        raw[:, 0, :, 2] = 0
    with pytest.raises(ContractError):
        kinematics(raw, [0 if bad == "height" else 480])


def test_single_score_mse_no_branch():
    x = torch.zeros(1, DIM)
    x[:, 512] = 2
    x[:, 15] = 3
    r = evaluate.score(torch.zeros_like, x)
    assert r.shape == (1, 637)
    assert r.mean().item() == pytest.approx(13 / 637)


def index():
    entries = []
    rows = {}
    for split, n, m in [("train", 24, 0), ("validation", 8, 15), ("test", 8, 15)]:
        for j in range(n + m):
            sid = f"{split}{j}"
            entries.append({"sequence_id": sid, "split": split, "label": int(j >= n)})
            rows[sid] = (
                {"status": "not_prepared"}
                if split == "test"
                else {
                    "status": "prepared",
                    "feature_path": sid + "-features",
                    "pose_path": sid + "-pose",
                }
            )
    return {
        "source_kind": "real",
        "preparation_scope": ["train", "validation"],
        "sequences": rows,
        "recipe_hash": RECIPE,
        "split_manifest": {"sequences": entries, "split_hash": SPLIT},
    }


def test_no_test_loader_or_fall_train(monkeypatch):
    ix = index()
    monkeypatch.setattr(features, "cache_for", lambda *a: pytest.fail("Cache touched"))
    with pytest.raises(ContractError):
        features.combined(ix, "test0", None, None)
    with pytest.raises(ContractError):
        features.original(ix, "test0")
    ix["sequences"]["test0"]["feature_path"] = "foreign"
    with pytest.raises(ContractError):
        features.allowed(ix, "train0")
    ix = index()
    ix["split_manifest"]["sequences"][1]["label"] = 1
    with pytest.raises(ContractError):
        features.allowed(ix, "train1")


def test_normal_matrix_scope(monkeypatch):
    seen = []

    def fake(ix, sid, folder, recipe):
        seen.append(sid)
        return SimpleNamespace(
            metadata={"split": "train" if sid.startswith("train") else "validation"}
        ), np.zeros((2, DIM))

    monkeypatch.setattr(experiment, "combined", fake)
    ix = index()
    assert experiment.normal(ix, "train")[0].shape == (48, 637)
    assert seen == [f"train{i}" for i in range(24)]
    seen.clear()
    assert len(experiment.normal(ix, "validation")[1]) == 8
    assert seen == [f"validation{i}" for i in range(8)]
    with pytest.raises(ContractError):
        experiment.normal(ix, "test")


def test_cache_recipe_time_and_overwrite(tmp_path, monkeypatch):
    ix = index()
    sid = "train0"
    p = tmp_path / "train0.npz"
    source = tmp_path / "train0-pose"
    source.write_bytes(b"source")
    ix["sequences"][sid]["pose_path"] = str(source)
    np.savez(p, motion=np.zeros((1, 25, 5), np.float32))
    r = SimpleNamespace(
        row_index=0, sample_index=29, track_id=1, window_id=0, start_ms=0.0, available_at_ms=970.0
    )
    base = SimpleNamespace(
        records=[r], features=np.zeros((1, 512), np.float32), metadata={"array_sha256": "old"}
    )
    monkeypatch.setattr(features, "cache_for", lambda *_: base)
    info = {
        "recipe": "new",
        "original_recipe": RECIPE,
        "sequence_id": sid,
        "split": "train",
        "split_hash": SPLIT,
        "kind": "motion_25x5",
        "base_sha": "old",
        "sha256": sha256(p),
        "pose_sha": sha256(source),
        "records": [
            {
                "row": 0,
                "sample_index": 29,
                "track_id": 1,
                "window_id": 0,
                "start_ms": 0.0,
                "available_at_ms": 970.0,
            }
        ],
    }
    save(p.with_suffix(".json"), info)
    assert features.combined(ix, sid, tmp_path, "new")[1].shape == (1, DIM)
    with pytest.raises(FileExistsError):
        save(p.with_suffix(".json"), {})
    with pytest.raises(ContractError):
        features.combined(ix, sid, tmp_path, "other")
    r.track_id = 2
    with pytest.raises(ContractError):
        features.combined(ix, sid, tmp_path, "new")
    assert json.loads(p.with_suffix(".json").read_text()) == info


def test_refuse_existing_run(monkeypatch, tmp_path):
    monkeypatch.setattr(experiment, "RUN", tmp_path)
    with pytest.raises(ContractError):
        experiment.prepare()

"""Synthetic safety and geometry tests for the paired directional ablation."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fall_detect.detection.events import EventState
from fall_detect.io_utils import ContractError
from scripts.directional_ae import evaluate
from scripts.directional_ae import experiment as exp
from scripts.directional_ae.features import directional, validate_direction
from scripts.shoulder_input_ae.features import shoulder_features


def fixture(left, right):
    points = np.zeros((1, 30, 13, 3), np.float32)
    points[..., 2] = 0.9
    points[0, :, 1:3, 1] = np.arange(30)[:, None] * [left, right]
    signed = shoulder_features(points, np.ones((1, 30)) * 100, np.arange(30)[None])
    return np.column_stack((np.full((1, 612), -0.5, np.float32), signed.reshape(1, 96)))


@pytest.mark.parametrize(
    "left,right,expected",
    [
        (2, 3, [0.12, 0.18, 0.75, 0.12]),
        (-2, -3, [0, 0, 0, 0]),
        (2, -3, [0.12, 0, 0, 0]),
        (-2, 3, [0, 0.18, 0.15, 0]),
        (0, 0, [0, 0, 0, 0]),
    ],
)
def test_direction_and_midpoint(left, right, expected):
    x = fixture(left, right)
    before = x.copy()
    y = directional(x)
    assert y.dtype == x.dtype and y.shape == x.shape == (1, 708)
    assert np.array_equal(x, before) and np.all(y[:, :612] == -0.5)
    assert np.array_equal(y[:, 615::4], x[:, 615::4])
    np.testing.assert_allclose(y[:, 612:].reshape(24, 4), np.tile(expected, (24, 1)))


def test_mask_zero_is_observed_and_positive_before_scaling():
    x = np.concatenate([fixture(-1, -2), fixture(2, 3), fixture(-2, -3)])
    x[2, 614] = np.nan
    x[2, [616, 617, 619]] = np.nan
    y = directional(x)
    assert np.array_equal(np.isnan(x), np.isnan(y))
    scaler = exp.scaler_for_train(y)
    z, m = exp.normalize(y, scaler)
    assert m[0, 614] and z[0, 614] == -1 and not m[2, 614] and z[2, 614] == 0
    assert scaler.mean[614] == 0.375 and scaler.scale[614] == 0.375


def test_no_gate_or_fractional_denominator():
    y = directional(fixture(500, 500))
    t = torch.tensor(y)
    mask = torch.isfinite(t)
    assert exp.mse(t, t, mask).item() == 0.0
    pred = t.clone()
    pred[0, 614] += 1
    assert exp.mse(t, pred, mask).item() == pytest.approx(1 / 708)
    pred[0, 614] = t[0, 614]
    pred[0, 1] += 1
    assert exp.mse(t, pred, mask).item() == pytest.approx(1 / 708)


def test_incomplete_or_mixed_cache():
    with pytest.raises(ContractError):
        validate_direction(fixture(-2, -1))
    for k, v in ((612, np.nan), (615, 0.05), (613, -np.inf)):
        x = fixture(3, 2)
        x[0, k] = v
        with pytest.raises(ContractError):
            directional(x)
    assert exp.RECIPE != exp.ref.RECIPE and exp.METHOD != exp.ref.METHOD
    assert not {exp.RUN, exp.CACHE, exp.OUT} & {exp.ref.RUN, exp.ref.CACHE, exp.ref.OUT}
    assert exp.CONFIG == {**exp.ref.CONFIG, "feature_recipe": exp.RECIPE}


def test_test_split_refused_before_loading(monkeypatch):
    def deny(*args):
        raise ContractError("No Test source")

    monkeypatch.setattr(exp, "allowed", deny)
    monkeypatch.setattr(exp.ref, "load", lambda *args: pytest.fail("Out of scope"))
    with pytest.raises(ContractError, match="No Test source"):
        exp.load({}, "denied")
    with pytest.raises(ContractError):
        exp.normal({}, "test")


@pytest.mark.parametrize("split,label", [("validation", 0), ("train", 1)])
def test_train_split_check_before_load(monkeypatch, split, label):
    monkeypatch.setattr(
        exp, "sources", lambda *args: [{"split": split, "label": label, "sequence_id": "a"}]
    )
    monkeypatch.setattr(exp, "load", lambda *args: pytest.fail("Out of scope"))
    with pytest.raises(ContractError):
        exp.normal({}, "train")


def test_sampler_population_and_validation_separate(monkeypatch):
    def items(_, split):
        return [
            {"split": split, "label": 0, "sequence_id": f"{split}_{i}"}
            for i in range(24 if split == "train" else 8)
        ]

    def load(_, sid):
        split = sid.split("_")[0]
        arr = np.full((1, 708), 1 if split == "train" else 70, np.float32)
        return SimpleNamespace(metadata={"split": split}), arr

    monkeypatch.setattr(exp, "sources", items)
    monkeypatch.setattr(exp, "load", load)
    x, t = exp.normal({}, "train")
    y, v = exp.normal({}, "validation")
    assert not t.keys() & v.keys()
    assert np.all(y == 70) and np.all(exp.scaler_for_train(x).mean == 1)


def test_existing_directories_block_even_empty(tmp_path, monkeypatch):
    for attr in ("RUN", "CACHE", "OUT", "FIT"):
        monkeypatch.setattr(exp, attr, tmp_path)
    for func in (exp.lock, exp.fit, evaluate.main):
        with pytest.raises(ContractError):
            func()
    assert not list(tmp_path.iterdir())


def test_k3_strict_adjacency_and_track():
    state = EventState(0.5, 3, 1)

    def push(i, s, tid=1):
        return state.update("x", tid, i, i * 1000 / 30, s)["state"]

    assert [push(i, s) for i, s in enumerate([0.7, 0.7, 0.5])][-1] == "normal"
    assert push(3, 0.9, 2) == "warming_up"
    assert push(4, 0.8) == "warming_up"
    assert push(5, None) == "unknown"
    assert [push(i, 0.6) for i in (6, 7, 8)] == ["warming_up", "warming_up", "suspected_fall"]

"""Synthetic tests for the one-variable squared-descent control."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fall_detect.detection.events import EventState
from fall_detect.io_utils import ContractError
from scripts.directional_ae.features import directional
from scripts.predictive_ae.protocol import save
from scripts.squared_descent_ae import evaluate
from scripts.squared_descent_ae import experiment as exp
from scripts.squared_descent_ae.features import COMMON, KEEP, squared, validate_squared


def input_rows():
    x = np.arange(3 * 708, dtype=np.float32).reshape(3, 708) / 1500
    shoulders = x[:, 612:].reshape(3, 24, 4)
    shoulders[:, :, 0] = np.linspace(-1, 1, 24)
    shoulders[:, :, 1] = 0.375
    shoulders[:, :, 2] = -0.25
    shoulders[:, :, 3] = np.maximum(0, np.minimum(shoulders[:, :, 0], shoulders[:, :, 1]))
    shoulders[2, 1, [0, 1, 3]] = np.nan
    shoulders[0, 2, 2] = np.nan
    shoulders[2, 23, [0, 1, 3]] = 1.25
    return directional(x)


def test_exactly_the_24_columns():
    raw = input_rows()
    orig = raw.copy()
    after = squared(raw)
    np.testing.assert_array_equal(orig, raw)
    assert not np.shares_memory(raw, after)
    assert len(KEEP) == 684 and list(np.arange(708)[COMMON]) == list(range(615, 708, 4))
    np.testing.assert_array_equal(raw[:, KEEP], after[:, KEEP])
    np.testing.assert_array_equal(np.isfinite(raw), np.isfinite(after))
    for col in range(615, 708, 4):
        np.testing.assert_array_equal(after[:, col], orig[:, col] * orig[:, col])
    assert after[0, 615] == 0 and after[2, 707] == 1.5625


def test_no_double_squaring_or_old_recipe():
    x = input_rows()
    with pytest.raises(ContractError):
        validate_squared(x)
    with pytest.raises(ContractError):
        squared(squared(x))
    for field in ("RUN", "OUT", "CACHE", "RECIPE", "METHOD"):
        assert len({getattr(p, field) for p in (exp, exp.ref, exp.ref.ref)}) == 3
    assert exp.CONFIG == {**exp.ref.CONFIG, "feature_recipe": exp.RECIPE}


@pytest.mark.parametrize(("k", "v"), [(2, np.inf), (616, np.nan), (620, -0.25), (707, 1.7)])
def test_reject_malformed(k, v):
    x = input_rows()
    x[1, k] = v
    with pytest.raises(ContractError):
        squared(x)


def test_train_scale_after_squaring_and_masked_score():
    y = squared(input_rows())
    sc = exp.scaler_for_train(y)
    assert sc.mean[707] == pytest.approx((0.375**2 * 2 + 1.25**2) / 3)
    assert sc.scale[707] == pytest.approx(np.std([0.375**2, 0.375**2, 1.25**2]))
    z, m = exp.normalize(y, sc)
    assert not m[2, 619] and z[2, 619] == 0 and m[2, 615]
    target = torch.tensor(z)
    pred = target.clone()
    pred[2, 619] = 1e3
    pred[2, 707] += 1
    mask = torch.tensor(m)
    assert exp.mse(target, pred, mask).tolist() == pytest.approx([0.0, 0.0, 1 / 705])
    assert exp.mse(target, target, mask).sum().item() == 0


def test_no_test_lookup(monkeypatch):
    def denied(*args):
        raise ContractError("Outside scope")

    monkeypatch.setattr(exp, "allowed", denied)
    monkeypatch.setattr(exp.ref, "load", lambda *_: pytest.fail("out-of-scope load"))
    with pytest.raises(ContractError, match="Outside scope"):
        exp.load({}, "denied")
    with pytest.raises(ContractError):
        exp.normal({}, "test")


@pytest.mark.parametrize(("split", "label"), [("validation", 0), ("test", 0), ("train", 1)])
def test_refuse_train_contamination(split, label, monkeypatch):
    monkeypatch.setattr(
        exp, "sources", lambda *_: [{"sequence_id": "dummy", "label": label, "split": split}]
    )
    monkeypatch.setattr(exp, "load", lambda *_: pytest.fail("out of scope"))
    with pytest.raises(ContractError):
        exp.normal({}, "train")


def test_disjoint_populations(monkeypatch):
    def ids(_, split):
        return [
            {"sequence_id": f"{split}_{i}", "label": 0, "split": split}
            for i in range(24 if split == "train" else 8)
        ]

    def obs(_, sid):
        name = sid.split("_")[0]
        x = input_rows()
        x[:, :612] = 3 if name == "train" else 1e6
        return SimpleNamespace(metadata={"split": name}), squared(x)

    monkeypatch.setattr(exp, "sources", ids)
    monkeypatch.setattr(exp, "load", obs)
    x, a = exp.normal({}, "train")
    val, b = exp.normal({}, "validation")
    assert len(a) == 24 and len(b) == 8 and not a.keys() & b.keys()
    assert exp.scaler_for_train(x).mean[0] == 3 and val[0, 0] == 1e6


def test_consecutive_strict_same_track_only():
    state = EventState(0.5, 3, 1)

    def push(i, v, tr=1):
        return state.update("clip", tr, i, i * 1000 / 30, v)["state"]

    assert [push(j, x) for j, x in enumerate([0.7, 0.7, 0.5])][-1] == "normal"
    assert push(3, 0.8, 2) == "warming_up"
    assert push(4, 0.8) == "warming_up"
    assert push(5, None) == "unknown"
    assert [push(i, 0.7) for i in range(6, 9)] == ["warming_up", "warming_up", "suspected_fall"]


def test_do_not_replace_outputs(monkeypatch, tmp_path):
    for name in ("RUN", "OUT", "CACHE", "FIT"):
        monkeypatch.setattr(exp, name, tmp_path)
    for f in (exp.lock, exp.fit, evaluate.main):
        with pytest.raises(ContractError):
            f()
    path = tmp_path / "old.json"
    save(path, {"status": "frozen"})
    prior = path.read_bytes()
    with pytest.raises(FileExistsError):
        save(path, {})
    assert prior == path.read_bytes()

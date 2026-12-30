"""Synthetic tests only. Fixture uses no real files."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_kinematic_ablation import dataset

from fall_detect.io_utils import ContractError
from scripts.dual_branch_ae import experiment as ex
from scripts.dual_branch_ae.evaluate import paired
from scripts.predictive_ae.protocol import save


def test_equal_branch_energy():
    model = ex.DualAE()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    x = torch.zeros((3, 612))
    x[0, :512] = 1
    x[1, 512:] = 1
    x[2, 512:] = 2
    np.testing.assert_array_equal(ex.predict(model, x, 1), [[1, 0, 0.5], [0, 1, 0.5], [0, 4, 2]])
    np.testing.assert_array_equal(ex.predict(model, x, 256), ex.predict(model, x, 1))


def test_independent_parameters_and_gradients():
    torch.manual_seed(42)
    model = ex.DualAE()
    assert sum(p.numel() for p in model.parameters()) == 311092
    a = torch.randn(4, 512)
    b = torch.randn(4, 100)
    v, w = model(a, b)
    assert torch.equal(model(a, b - 1)[0], v)
    assert torch.equal(model(a + 1, b)[1], w)
    v.square().sum().backward()
    assert all(p.grad is None for p in model.motion.parameters())
    model.zero_grad(set_to_none=True)
    ex.components(model, a, b)[:, 2].mean().backward()
    for m in (model.pose, model.motion):
        assert sum(p.grad.abs().sum().item() for p in m.parameters()) > 0
    with pytest.raises(ContractError):
        model(a, b[:3])


def test_time_order_no_alias():
    x = np.arange(612 * 2, dtype=np.float32).reshape(2, 612)
    a, b = ex.partition(x)
    assert np.array_equal(a, x[:, :512]) and b.shape == (2, 25, 4)
    for j in range(25):
        assert np.array_equal(b[:, j, :], x[:, 512 + 4 * j : 516 + 4 * j])
    x.fill(0)
    assert b[0, -1, -1] == 611
    assert ex.CACHE != ex.single.CACHE and ex.RECIPE != ex.single.RECIPE4
    assert ex.METHOD != ex.single.METHOD


@pytest.mark.parametrize(
    "x",
    [
        np.zeros((1, 637), np.float32),
        np.full((1, 612), np.nan, np.float32),
        np.zeros((0, 612), np.float32),
        np.ones((1, 612), np.float64),
    ],
)
def test_bad_feature_rejected(x):
    with pytest.raises(ContractError):
        ex.partition(x)


def test_scoped_train_and_checkpoint(monkeypatch):
    index = dataset()
    seen = []

    def fake(idx, sid):
        seen.append(sid)
        return SimpleNamespace(
            metadata={"split": "train" if "train" in sid else "validation"}
        ), np.ones((2, 612), np.float32)

    monkeypatch.setattr(ex, "load", fake)
    train, ids = ex.normal(index, "train")
    assert train.shape == (48, 612) and list(ids) == seen == ["train" + str(i) for i in range(24)]
    seen.clear()
    valid, ids = ex.normal(index, "validation")
    assert valid.shape == (16, 612) and list(ids) == seen == [
        "validation" + str(i) for i in range(8)
    ]
    seen.clear()
    index["split_manifest"]["sequences"][0]["label"] = 1
    with pytest.raises(ContractError):
        ex.normal(index, "train")
    assert not seen


def test_no_test_cache(monkeypatch):
    index = dataset()
    monkeypatch.setattr(ex.single, "cache_for", lambda *_: pytest.fail("cache access"))
    with pytest.raises(ContractError):
        ex.load(index, "test7")
    with pytest.raises(ContractError):
        ex.normal(index, "test")
    index["sequences"]["test0"]["pose_path"] = "test"
    with pytest.raises(ContractError):
        ex.normal(index, "validation")


def test_cache_replacement(monkeypatch, tmp_path):
    monkeypatch.setattr(ex, "CACHE", tmp_path)
    monkeypatch.setattr(ex, "RUN", tmp_path / "run")
    monkeypatch.setattr(ex, "OUT", tmp_path / "out")
    with pytest.raises(ContractError):
        ex.prepare()
    save(tmp_path / "first.json", {"a": 1})
    with pytest.raises(FileExistsError):
        save(tmp_path / "first.json", {"a": 2})


def test_timestamp_denominators():
    rows = [
        {"dual": a, "wide": b, "delta_wide_s": t, "visible_delta_wide_s": v}
        for a, b, t, v in [
            ("TP", "TP", -0.5, None),
            ("TP", "TP", 0.2, 0.2),
            ("TP", "TP", 0, 0),
            ("FN", "TP", 1, 1),
            ("FP", "FP", -0.1, 0),
            ("TP", "FN", -0.1, 0),
        ]
    ]
    assert paired(rows, "wide") == {"n": 3, "earlier": 1, "same": 1, "later": 1, "median_s": 0.0}
    assert paired(rows, "wide", True) == {
        "n": 2,
        "earlier": 0,
        "same": 1,
        "later": 1,
        "median_s": 0.1,
    }
    assert paired([], "wide")["median_s"] is None

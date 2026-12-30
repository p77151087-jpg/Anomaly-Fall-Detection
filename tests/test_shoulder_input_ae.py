"""Small deterministic controls. No access to real clips or model runs."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fall_detect.io_utils import ContractError
from scripts.shoulder_input_ae import experiment as exp
from scripts.shoulder_input_ae import features as f
from scripts.shoulder_input_ae.evaluate import paired


def motion():
    a = np.zeros((1, 30, 13, 3), dtype=np.float32)
    a[..., 2] = 0.9
    a[0, :, 1, 1] = np.arange(30) * 2
    a[0, :, 2, 1] = np.arange(30) * 3
    return a, np.full((1, 30), 100.0), np.arange(1, 31)[None, :]


def test_geometry():
    a, h, t = motion()
    y = f.shoulder_features(a, h, t)
    assert y.shape == (1, 24, 4)
    np.testing.assert_allclose(y[0, 0], [0.12, 0.18, 0.75, 0.12])
    h[:, 0] = 200
    np.testing.assert_allclose(f.shoulder_features(a, h, t)[0, 0], [0.06, 0.09, 0.75, 0.06])
    a[:, :, 2, 1] *= -1
    np.testing.assert_allclose(f.shoulder_features(a, h, t)[0, 0], [0.06, -0.09, -0.15, 0])


def test_causal_scaling():
    a, h, t = motion()
    x = f.shoulder_features(a, h, t)
    a[..., :2] = a[..., :2] * 2 + 17
    assert np.array_equal(x, f.shoulder_features(a, h * 2, t))
    a[:, 29, 1, 1] += 5000
    assert np.array_equal(x[:, :-1], f.shoulder_features(a, h * 2, t)[:, :-1])


def test_independent_lags():
    a, h, t = motion()
    a[0, 3, 2, 2] = 0
    result = f.shoulder_features(a, h, t)
    assert np.isnan(result[0, 0]).tolist() == [False, False, True, False]
    assert np.isnan(result[0, 3]).tolist() == [True, True, False, True]
    a[0, 6, :6, 2] = 0
    assert np.isnan(f.shoulder_features(a, h, t)[0, 0]).all()


def test_no_repeat_or_future_or_bad_height():
    a, h, t = motion()
    t[0, :7] = 7
    assert np.isnan(f.shoulder_features(a, h, t)[0, 0]).all()
    t[0, 10] = 1
    with pytest.raises(ContractError):
        f.shoulder_features(a, h, t)
    a, h, t = motion()
    h[:, 0] = 0
    assert np.isnan(f.shoulder_features(a, h, t)[0, 0]).tolist() == [True, True, False, True]
    a[:, :7, :, 2] = 0
    with pytest.raises(ContractError):
        f.shoulder_features(a, h, t)


def test_mask_scaler():
    z = np.zeros((3, 708), np.float32)
    z[:, 614] = [1, np.nan, 3]
    sc = f.scaler_for_train(z)
    x, mask = f.normalize(z, sc)
    assert (sc.mean[614], sc.scale[614]) == (2, 1)
    assert x[:, 614].tolist() == [-1, 0, 1] and not mask[1, 614]
    z[:, 614] = np.nan
    with pytest.raises(ContractError):
        f.scaler_for_train(z)


def test_masked_gradient_and_one_score():
    x = torch.zeros((2, 708))
    y = torch.ones_like(x, requires_grad=True)
    m = torch.ones_like(x, dtype=torch.bool)
    m[0, 612:] = False
    loss = f.mse(x, y, m)
    assert loss.tolist() == [1.0, 1.0]
    loss.sum().backward()
    assert not torch.any(y.grad[0, 612:]) and torch.all(y.grad[1, 612:] > 0)
    assert torch.allclose(y.grad[0, :612], torch.full((612,), 2 / 612))


def test_inputs_cannot_force_alert():
    x = torch.randn(4, 708)
    x[:, 612:] = 1000
    assert f.mse(x, x, torch.ones_like(x, dtype=torch.bool)).tolist() == [0.0] * 4


def test_reject_bad_values():
    x = np.zeros((1, 708), np.float32)
    for col, v in ((612, np.nan), (625, np.inf), (512, np.nan)):
        x[0, col] = v
        with pytest.raises(ContractError):
            f.validate_array(x)
        x.fill(0)


def test_no_test_reader(monkeypatch):
    monkeypatch.setattr(exp, "allowed", lambda *a: (_ for _ in ()).throw(ContractError("denied")))
    monkeypatch.setattr(exp.parent, "load", lambda *a: pytest.fail("Unexpected access"))
    with pytest.raises(ContractError):
        exp.load({}, "x")


def test_fit_boundaries(monkeypatch):
    with pytest.raises(ContractError):
        exp.normal({}, "test")
    monkeypatch.setattr(
        exp, "sources", lambda *args: [{"sequence_id": "unexpected", "label": 1, "split": "train"}]
    )
    monkeypatch.setattr(exp, "load", lambda *a: pytest.fail("Leak"))
    with pytest.raises(ContractError):
        exp.normal({}, "train")


def test_separate_normal_sets(monkeypatch):
    monkeypatch.setattr(
        exp,
        "sources",
        lambda _, split: [
            {"sequence_id": split + str(i), "label": 0, "split": split}
            for i in range({"train": 24, "validation": 8}[split])
        ],
    )

    def load(_, sid):
        train = sid.startswith("train")
        return SimpleNamespace(metadata={"split": "train" if train else "validation"}), np.full(
            (1, 708), 1.0 if train else 99.0, np.float32
        )

    monkeypatch.setattr(exp, "load", load)
    train, a = exp.normal({}, "train")
    val, b = exp.normal({}, "validation")
    assert not set(a) & set(b) and np.all(val == 99)
    assert np.all(f.scaler_for_train(train).mean == 1.0)


def test_no_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(exp, "RUN", tmp_path)
    monkeypatch.setattr(exp, "FIT", tmp_path)
    for func in (exp.lock, exp.fit):
        with pytest.raises(ContractError):
            func()
    assert not list(tmp_path.iterdir())


def test_paired_no_imputation():
    rows = [{"d": v} for v in [None, -1, 0, 2]]
    assert paired(rows, "d") == {"n": 3, "earlier": 1, "same": 1, "later": 1, "median_s": 0}

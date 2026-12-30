"""Synthetic checks for the single-feature ablation and evaluation scope."""

from types import SimpleNamespace

import numpy as np
import pytest

from fall_detect.io_utils import ContractError
from scripts.kinematic_ablation import experiment as ex
from scripts.kinematic_ablation.evaluate import paired


def dataset():
    seq = []
    rows = {}
    for split, n, m in [("train", 24, 0), ("validation", 8, 15), ("test", 8, 15)]:
        for j in range(n + m):
            sid = f"{split}{j}"
            seq.append({"sequence_id": sid, "split": split, "label": int(j >= n)})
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
        "recipe_hash": ex.RECIPE,
        "split_manifest": {"sequences": seq, "split_hash": ex.SPLIT},
    }


def test_semantic_deletion():
    z = np.arange(637 * 3, dtype=np.float32).reshape(3, 637)
    retained = ex.strip_channel(z[:, 512:].reshape(3, 25, 5))
    idx = [i for i in range(637) if i < 512 or (i - 512) % 5 != 4]
    expected = z[:, idx]
    assert retained.shape == (3, 25, 4) and expected.shape == (3, 612)
    assert np.array_equal(ex.keep_from_full(z), expected)
    assert np.array_equal(np.column_stack((z[:, :512], retained.reshape(3, 100))), expected)
    assert np.array_equal(ex.keep_from_full(z[1]), expected[1])
    assert ex.RECIPE4 != ex.full.MOTION and ex.METHOD != ex.full.METHOD
    assert ex.KEPT == (
        "vertical_displacement",
        "signed_vertical_speed",
        "spread_x_change",
        "spread_y_change",
    )


def test_relative_speed_cannot_reach_model():
    raw = np.random.default_rng(42).normal(size=(7, 25, 5)).astype(np.float32)
    saved = ex.strip_channel(raw)
    raw[:, :, 4] = 1.0e7
    assert np.array_equal(ex.strip_channel(raw), saved)
    raw[:, 17, 3] += 1.0
    assert not np.array_equal(ex.strip_channel(raw), saved)


@pytest.mark.parametrize("shape", [(3, 5, 25), (3, 25, 4), (2, 24, 5), (3, 125)])
def test_reject_malformed_cache(shape):
    with pytest.raises(ContractError):
        ex.strip_channel(np.zeros(shape, dtype=np.float32))


def test_reject_nonfinite_retained():
    x = np.ones((1, 25, 5), dtype=np.float32)
    x[0, 5, 3] = np.nan
    with pytest.raises(ContractError):
        ex.strip_channel(x)


def test_test_split_rejected_before_loader(monkeypatch):
    ix = dataset()
    monkeypatch.setattr(ex, "cache_for", lambda *_: pytest.fail("Feature file access"))
    with pytest.raises(ContractError):
        ex.load(ix, "test0")
    with pytest.raises(ContractError):
        ex.normal(ix, "test")
    ix["sequences"]["test1"]["feature_path"] = "bad"
    with pytest.raises(ContractError):
        ex.normal(ix, "train")


def test_training_and_checkpoint_boundaries(monkeypatch):
    ix = dataset()
    visited = []

    def fake(index, sid):
        visited.append(sid)
        return SimpleNamespace(
            metadata={"split": "train" if sid.startswith("train") else "validation"}
        ), np.zeros((2, 612))

    monkeypatch.setattr(ex, "load", fake)
    assert ex.normal(ix, "train")[0].shape == (48, 612)
    assert visited == [f"train{i}" for i in range(24)]
    visited.clear()
    assert ex.normal(ix, "validation")[0].shape == (16, 612)
    assert visited == [f"validation{i}" for i in range(8)]
    ix["split_manifest"]["sequences"][0]["label"] = 1
    with pytest.raises(ContractError):
        ex.normal(ix, "train")


def test_paired_time_excludes_fp_fn_and_hidden():
    rows = [
        {"wide": a, "four": b, "delta_wide_s": d, "visible_delta_wide_s": v}
        for a, b, d, v in [
            ("TP", "TP", -0.2, None),
            ("TP", "TP", 0.0, 0.1),
            ("TP", "FN", None, None),
            ("FP", "FP", -0.5, -0.5),
        ]
    ]
    assert paired(rows, "wide") == {"n": 2, "earlier": 1, "same": 1, "later": 0, "median_s": -0.1}
    assert paired(rows, "wide", True)["n"] == 1 and paired(rows, "wide", True)["later"] == 1


def test_refuse_existing_run(monkeypatch, tmp_path):
    monkeypatch.setattr(ex, "RUN", tmp_path)
    with pytest.raises(ContractError):
        ex.prepare()

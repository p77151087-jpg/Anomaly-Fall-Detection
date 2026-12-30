"""Purely synthetic risks. No video, external model, or real split IO."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from fall_detect.contracts import FeatureCache, FeatureRecord
from fall_detect.detection.events import score_sequence
from fall_detect.io_utils import ContractError
from fall_detect.training.scaler import FeatureScaler
from scripts.predictive_ae import fit
from scripts.predictive_ae.protocol import RECIPE, SPLIT, gate, save, sources

SC = FeatureScaler(np.zeros(512), np.ones(512))


def make(n=12, omit=None, sid="x", split="train"):
    records = []
    i = 0
    for j in range(n):
        good = j != omit
        records.append(
            FeatureRecord(
                sid,
                1,
                j,
                j + 29,
                j * 10.0,
                j * 10.0 + 290.0,
                j * 10.0 + 290.0,
                split,
                i if good else None,
                quality="valid" if good else "track_gap",
            )
        )
        i += int(good)
    return FeatureCache(
        np.repeat(np.arange(i, dtype=np.float32)[:, None], 512, axis=1),
        records,
        {"sequence_id": sid, "split": split, "stride": 1, "end_ms": 9999.0},
    )


def fixture_index():
    seq = []
    index = {
        "sequences": {},
        "split_manifest": {"sequences": seq, "split_hash": SPLIT},
        "preparation_scope": ["train", "validation"],
        "source_kind": "real",
        "recipe_hash": RECIPE,
    }
    for split, normal, fall in (("train", 24, 0), ("validation", 8, 15), ("test", 8, 15)):
        for i in range(normal + fall):
            sid = f"{split}{i}"
            seq.append({"sequence_id": sid, "label": int(i >= normal), "split": split})
            index["sequences"][sid] = (
                {"status": "not_prepared"}
                if split == "test"
                else {
                    "status": "prepared",
                    "pose_path": sid + "-pose",
                    "feature_path": sid + "-feature",
                }
            )
    return index


def test_unseen_target_and_future():
    c = make()
    x, y, _, links = fit.paired(c, SC)
    c.features[8:] += 123
    alt, target, _, _ = fit.paired(c, SC)
    assert x.shape == (4, 8, 512) and np.array_equal(x[0], alt[0])
    assert not np.array_equal(y[0], target[0]) and links[0]["history_end"] + 1 == links[0]["target"]
    net = fit.PredictiveAE().eval()
    with torch.no_grad():
        assert torch.equal(net(torch.from_numpy(x[:1])), net(torch.from_numpy(alt[:1])))
        with pytest.raises(ContractError):
            net(torch.zeros(1, 9, 512))


def test_earliest_target_k3_strict_and_no_backdating():
    _, _, t, _ = fit.paired(make(), SC)
    r, ww, ev = score_sequence(t, [2] * 4, 1.0)
    assert r["n_scheduled_endpoints"] == 12 and r["n_valid_endpoints"] == 4
    assert [w["state"] for w in ww[:8]] == ["unknown"] * 8
    assert ev[0]["confirmed_start_ms"] == ww[10]["available_at_ms"] == 390.0
    assert score_sequence(t, [2] * 4, 2.0)[0]["prediction"] == 0


@pytest.mark.parametrize("omit", [None, 8])
def test_short_or_broken_chain_unknown(omit):
    n = 10 if omit is None else 18
    x, _, t, _ = fit.paired(make(n, omit), SC)
    assert len(t.records) == n and len(x) == (2 if omit is None else 1)
    assert score_sequence(t, [9] * len(x), 1)[0]["prediction"] is None


def test_track_and_gap():
    c = make(18)
    c.records[8] = replace(c.records[8], track_id=2)
    assert [r["target"] for r in fit.paired(c, SC)[3]] == [46]
    c.records.pop(8)
    assert [r["target"] for r in fit.paired(c, SC)[3]] == [46]


@pytest.mark.parametrize(
    "change", [{"sequence_id": "other"}, {"available_at_ms": -1.0}, {"sample_index": 29}]
)
def test_bad_identity_time_or_duplicate(change):
    c = make()
    c.records[5] = replace(c.records[5], **change)
    with pytest.raises(ContractError):
        fit.paired(c, SC)


def test_scope_and_train_adl(monkeypatch):
    i = fixture_index()
    seen = []

    def get(index, sid):
        seen.append(sid)
        return make(sid=sid)

    monkeypatch.setattr(fit, "cache_for", get)
    fit.normal_pairs(i, "train", SC)
    assert seen == [f"train{j}" for j in range(24)]
    assert len(sources(i, "validation")) == 8 and len(sources(i, "validation", False)) == 23
    with pytest.raises(ContractError):
        fit.normal_pairs(i, "test", SC)
    with pytest.raises(ContractError):
        fit.paired(make(split="test"), SC)
    i["split_manifest"]["sequences"][0]["label"] = 1
    with pytest.raises(ContractError):
        gate(i)


def test_path_recipe_and_mode():
    for field, value in [
        ("recipe_hash", "bad"),
        ("source_kind", "synthetic"),
        ("preparation_scope", ["train", "validation", "test"]),
    ]:
        i = fixture_index()
        i[field] = value
        with pytest.raises(ContractError):
            gate(i)
    i = fixture_index()
    i["sequences"]["test0"]["pose_path"] = "foreign"
    with pytest.raises(ContractError):
        gate(i)


def test_write_once(tmp_path):
    p = tmp_path / "locked.json"
    save(p, {"ok": 1})
    b = p.read_bytes()
    with pytest.raises(FileExistsError):
        save(p, {"ok": 2})
    assert b == p.read_bytes()

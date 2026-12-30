"""Synthetic contracts only. Never touches the real assessment directory."""

from types import SimpleNamespace

import numpy as np
import pytest
from conftest import sample

from fall_detect.contracts import FeatureCache, FeatureRecord
from fall_detect.detection.shoulder_demo import ShoulderDemo
from fall_detect.io_utils import ContractError
from fall_detect.skeleton.windows import WindowBuilder
from scripts import assess_frozen_shoulder as assess


def test_single_use_and_no_replace(tmp_path):
    assess.reserve(tmp_path, "abc")
    marker = (tmp_path / "started.json").read_bytes()
    with pytest.raises(ContractError):
        assess.reserve(tmp_path, "def")
    with pytest.raises(FileExistsError):
        assess.save(tmp_path / "started.json", {})
    assert marker == (tmp_path / "started.json").read_bytes()


@pytest.mark.parametrize(
    "change", ["split", "scope", "status", "label", "recipe", "duplicate", "camera"]
)
def test_original_cohort_only(change):
    seq = []
    for split, n, falls in [("train", 24, 0), ("validation", 8, 15), ("test", 8, 15)]:
        offset = len(seq)
        seq.extend(
            {
                "sequence_id": str(offset + i),
                "split": split,
                "camera": 0,
                "modality": "rgb",
                "label": int(i >= n),
            }
            for i in range(n + falls)
        )
    entries = {row["sequence_id"]: {"status": "prepared"} for row in seq}
    m = {"split_hash": assess.SPLIT, "protocol_id": "urfall-cam0-rgb-sequence-v1", "sequences": seq}
    index = {
        "source_kind": "real",
        "recipe_hash": assess.RECIPE,
        "split_manifest": m,
        "sequences": entries,
    }
    assert len(assess.checked_cohort(index)) == 23
    if change == "split":
        m["split_hash"] = "other"
    if change == "scope":
        index["preparation_scope"] = ["train", "validation"]
    if change == "status":
        entries[seq[-1]["sequence_id"]]["status"] = "not_prepared"
    if change == "label":
        seq[-1]["label"] = 0
    if change == "recipe":
        index["recipe_hash"] = "other"
    if change == "duplicate":
        seq[-1]["sequence_id"] = seq[0]["sequence_id"]
    if change == "camera":
        seq[-1]["camera"] = 1
    with pytest.raises(ContractError):
        assess.checked_cohort(index)


@pytest.mark.parametrize(
    ("raw", "cue", "expected"),
    [
        ([0, 0, 0], [0.6, 0.6, 0.6], 1),
        ([0.7, 0.7, 0.7], [None, None, None], 1),
        ([0.7, 0, 0.7], [0, 0.6, 0], 0),
        ([assess.AE] * 3, [assess.SHOULDER] * 3, 0),
        ([0.7, 0.7], [0.6, 0.6], None),
    ],
)
def test_one_score_per_video_with_separate_histories(
    monkeypatch, config, skeleton, raw, cue, expected
):
    config["skeleton"].update(
        stride=1, window_size=30, coordinate_normalization="per_frame_isotropic"
    )
    config["skeleton"]["recipe_id"] = "human_tsstg_coco_cut_v1"
    branch = ShoulderDemo(config, assess.AE, assess.SHOULDER)
    monkeypatch.setattr(ShoulderDemo, "from_candidate", lambda *args: branch)
    values = iter(cue)

    def get_cue(*args):
        x = next(values)
        return x, "anchor_confidence" if x is None else None

    monkeypatch.setattr("fall_detect.detection.shoulder_demo.coherent_shoulder_descent", get_cue)
    samples = [sample(i, skeleton[i % 30]) for i in range(29 + len(raw))]
    builder = WindowBuilder(config)
    pairs = {}
    records = []
    for s in samples:
        for win in builder.push(s):
            i = len(records)
            rec = FeatureRecord(
                s.sequence_id, 1, i, s.sample_index, win.start_ms, win.end_ms, win.end_ms, "test", i
            )
            records.append(rec)
            pairs[s.sample_index, 1] = win, rec
    data = FeatureCache(
        np.ones((len(raw), 512), np.float32),
        records,
        {"sequence_id": "synthetic", "stride": 1, "end_ms": samples[-1].timestamp_ms},
    )
    calls = []

    def score(x):
        calls.append(x.shape)
        return raw

    result = assess.score_once(
        SimpleNamespace(config=config, score=score),
        "synthetic",
        assess.grouped((data, samples, pairs)),
    )
    assert calls == [(len(raw), 512)]
    assert result["summary"]["prediction"] == expected
    assert result["summary"]["current_alert_frames"] == int(expected == 1)
    assert len(result["events"]) == int(expected == 1)
    assert len(result["windows"]) == len(raw)
    assert result["summary"]["n_valid_endpoints"] == len(raw)

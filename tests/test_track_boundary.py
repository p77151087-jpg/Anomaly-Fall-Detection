"""Synthetic tests for the boundary intervention without pose or AE inference."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fall_detect.io_utils import ContractError
from fall_detect.models.weights import import_upstream
from fall_detect.pose.human import add_track_proposals
from scripts.sample_pose.protocol import scoped
from scripts.track_boundary.capture import Replay, collect, compensated, lock, margins, proposals


def track(box, age=1):
    return SimpleNamespace(
        track_id=1, time_since_update=age, to_tlbr=lambda: box, is_confirmed=lambda: True
    )


def test_visible_eligibility_matches_control():
    tracks = [
        track(box)
        for box in (
            [32, 12, 120, 80],
            [20, 30, 110, 120],
            [0, -50, 30, 0],
            [30, 20, 28, 49],
            [10, 20, np.nan, 90],
            [130, 10, 140, 91],
            [0, 0, 1, 100],
        )
    ]
    tracks.append(track([0, 0, 40, 100], 31))
    records = proposals(tracks, 120, 100, 30)
    orig = add_track_proposals(None, tracks, (120, 100), 30)
    assert len(records) == 2 and all(r["age"] == 1 for r in records)
    assert [r["clip"] for r in records] == orig[:, :4].tolist()
    assert records[1]["raw"][-1] == 120 and records[1]["clip"][-1] == 99


@pytest.mark.parametrize(
    ("box", "sides"),
    [
        ([1, 5, 119, 99], []),
        ([-2, 2, 50, 95], [0]),
        ([10, -3, 50, 99], [1]),
        ([20, 6, 130, 80], [2]),
        ([3, 4, 70, 125], [3]),
        ([-4, -7, 126, 109], [0, 1, 2, 3]),
        ([20, 10, 119, 99.25], [3]),
    ],
)
def test_padding_only_on_crossed_sides(box, sides):
    assert [i for i, v in enumerate(margins(box, 120, 100)) if v] == sides


@pytest.fixture(scope="module")
def crop():
    import_upstream(scoped()["preparation_config"])
    from SPPE.src.utils.img import crop_dets

    return crop_dets


@pytest.mark.parametrize(
    "box", [[20, 15, 80, 120], [-5, -10, 85, 75], [-10, 3, 130, 150], [3, 10, 105, 108]]
)
def test_crop_inverts_translation_and_keeps_original_margin(crop, box):
    rgb = np.full((100, 120, 3), 200, np.uint8)
    info = proposals([track(box)], 120, 100, 30)[0]
    patch, ul, br = compensated(crop, rgb, info, 256, 192)
    a, b, c, d = box
    margin = 0.1 if c - a > 100 else 0.15
    expected = [
        max(0, a - margin * (c - a)) if a >= 0 else a - margin * (c - a),
        max(0, b - margin * (d - b)) if b >= 0 else b - margin * (d - b),
        min(119, c + margin * (c - a)) if c <= 119 else c + margin * (c - a),
        min(99, d + margin * (d - b)) if d <= 99 else d + margin * (d - b),
    ]
    np.testing.assert_allclose([*ul.tolist(), *br.tolist()], expected, atol=0.00003)
    assert patch.shape == (3, 256, 192) and torch.isfinite(patch).all()
    assert (rgb == 200).all() and patch.min() < -0.3 and patch.max() > 0.2


def test_detectors_and_other_track_remain_identical(crop):
    rgb = np.random.default_rng(80).integers(0, 256, (100, 120, 3), np.uint8)
    tracks = [track([10, 20, 90, 72]), track([5, 30, 90, 112])]
    info = proposals(tracks, 120, 100, 30)
    seen = deepcopy(info)
    fake = SimpleNamespace(
        model=SimpleNamespace(tracker=SimpleNamespace(proposals=info)),
        yolo=[[5, 23, 70, 102]],
        net=SimpleNamespace(crop=crop),
        padding=True,
    )
    boxes = torch.tensor([[4, 23, 70, 99], *[i["clip"] for i in info]])
    original = boxes.clone()
    plain = crop(rgb, boxes, 256, 192)
    actual = Replay.crop(fake, rgb, boxes, 256, 192)
    assert torch.equal(boxes, original)
    for x, y in zip(plain, actual, strict=True):
        assert torch.equal(x[:2], y[:2])
    assert not torch.equal(plain[0][-1], actual[0][-1])
    assert info[-1]["clip"] == seen[-1]["clip"] and info[-1]["actual"][-1] > 112


def test_reject_invalid_selection_before_io():
    with pytest.raises(ContractError, match="Outside fixed"):
        collect(None, None, "../fall-19", None)


def test_existing_path_cannot_relock(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.track_boundary.capture.RUN", tmp_path)
    with pytest.raises(ContractError, match="Existing study"):
        lock()

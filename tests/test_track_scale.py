"""Synthetic risk checks for scale protection only."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fall_detect.io_utils import ContractError
from fall_detect.models.weights import import_upstream
from scripts.sample_pose.protocol import scoped
from scripts.track_scale.capture import (
    ScaleReplay,
    active,
    collect,
    lock,
    refresh,
    run,
    search_area,
)


def proposal(box=(30, 40, 50, 80), confirmed=True):
    return {
        "id": 1,
        "clip": np.clip(box, 0, [639, 479, 639, 479]).tolist(),
        "raw": list(box),
        "confirmed": confirmed,
    }


@pytest.mark.parametrize(("at", "expected"), [(1, False), (2, True), (30, True), (31, False)])
def test_guard_age(at, expected):
    p = proposal()
    assert search_area(p, (1, 40, 60), 1 + at, True) == (
        [20, 30, 60, 90] if expected else p["clip"]
    )


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((1, 40, 80), [20, 20, 60, 100]),
        ((1, 40, 30), [20, 40, 60, 80]),
        ((1, 10, 60), [30, 30, 50, 90]),
        ((1, 10, 10), [30, 40, 50, 80]),
    ],
)
def test_floor_independent_axes_and_center(shape, expected):
    p = proposal()
    assert search_area(p, shape, 3, True) == expected
    assert p == proposal()


def test_floor_then_clip_and_no_padding():
    assert search_area(proposal((-5, 440, 55, 510)), (33, 150, 150), 36, True) == [0, 400, 100, 479]
    assert search_area(proposal((601, 0, 650, 40)), (33, 120, 80), 36, True) == [565.5, 0, 639, 60]


def test_no_op_disabled_tentative_or_no_reference():
    p = proposal()
    for prop, ref, on in [
        (p, None, True),
        (p, (3, 60, 80), False),
        (proposal(confirmed=False), (3, 60, 80), True),
    ]:
        assert search_area(prop, ref, 5, on) == p["clip"]


@pytest.mark.parametrize("ref", [(5, 50, 60), (6, 60, 70), (3, 0, 50), (3, np.nan, 50)])
def test_invalid_and_future_reference(ref):
    with pytest.raises(ContractError):
        search_area(proposal(), ref, 5, True)


def observation(n=9, quality="valid"):
    return {
        "tracks": [[1, True, 0]],
        "poses": [
            {
                "id": 1,
                "points": [[0, 0, 0.2]] * n + [[640, 479, 0.95]] * (13 - n),
                "box": [0, 30, 80, 100],
                "quality": quality,
            }
        ],
    }


def test_only_fresh_in_frame_reliable_observation_can_refresh():
    ref = refresh({}, observation(), 3)
    assert ref == {1: (3, 80, 70)}
    assert refresh(ref, observation(8), 4) == ref
    assert refresh(ref, observation(10, "low_confidence"), 4) == ref
    assert refresh(ref, {"tracks": [[1, True, 1]], "poses": []}, 4) == ref
    assert refresh(ref, {"tracks": [[2, True, 0]], "poses": []}, 4) == {}
    assert refresh(ref, {"tracks": [[1, True, 1]], "poses": []}, 33) == {}
    assert refresh(ref, observation(), 4) == {1: (4, 80, 70)}


def test_stale_pose_is_rejected():
    arm = observation()
    arm["tracks"][0][-1] = 1
    with pytest.raises(ContractError):
        refresh({}, arm, 1)


def test_unchanged_detector_and_nms_boxes():
    import_upstream(scoped()["preparation_config"])
    from SPPE.src.utils.img import crop_dets

    rgb = np.random.default_rng(5).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    props = [proposal(), {**proposal((200, 50, 300, 370)), "id": 2}]
    fake = SimpleNamespace(
        enabled=True,
        fid=5,
        refs={1: (3, 45, 80)},
        net=SimpleNamespace(crop=crop_dets),
        model=SimpleNamespace(tracker=SimpleNamespace(proposals=props)),
        yolo=[[1, 2, 3, 4]],
    )
    boxes = torch.tensor([[50, 100, 180, 250], *[p["clip"] for p in props]], dtype=torch.float32)
    before = boxes.clone()
    ref = crop_dets(rgb, boxes, 256, 192)
    out = ScaleReplay.crop(fake, rgb, boxes, 256, 192)
    assert active({"proposals": props}) and props[1]["search"] == props[1]["clip"]
    assert torch.equal(before, boxes) and fake.crops == boxes.tolist()
    for a, b in zip(ref, out, strict=True):
        assert torch.equal(a[[0, 2]], b[[0, 2]]) and not torch.equal(a[1], b[1])
    assert fake.base_digest != fake.actual_digest
    other = deepcopy(fake)
    other.refs = {}
    assert torch.equal(ScaleReplay.crop(other, rgb, boxes, 256, 192)[0], ref[0])


@pytest.mark.parametrize("sid", ["fall-01", "../fall-19", "adl-01", "FALL-19"])
def test_selection_before_io(sid):
    with pytest.raises(ContractError, match="Outside fixed"):
        collect(None, None, sid, None)


def test_no_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.track_scale.capture.RUN", tmp_path)
    with pytest.raises(ContractError, match="Existing study"):
        lock()
    (tmp_path / "pilot").mkdir()
    with pytest.raises(ContractError, match="Existing capture"):
        run("pilot")

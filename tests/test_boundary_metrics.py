"""Synthetic controls for the diagnostics only."""

import pytest

from fall_detect.io_utils import ContractError
from scripts.track_boundary.capture import ARMS
from scripts.track_boundary.measure import CONT, FOCUS, augment, changes, data, gate, prev


def test_per_track_inside_requirement():
    def pose(track, n):
        return {
            "id": track,
            "points": [[1, 2, 0.2]] * n + [[0, 480, 0.9]] * (13 - n),
            "box": [10, 10, 30, 30],
        }

    raw = {}
    row = {
        "arms": {"boundary": {"poses": [pose(1, 5), pose(2, 8)]}},
        "meta": {"boundary": {"proposals": [], "actual_digest": "b", "base_digest": "a"}},
    }
    augment(raw, row, "boundary")
    assert raw["inside_good"] == 0 and raw["visible_by_track"] == "1:5|2:8"
    assert raw["fresh_box_iou"] == 1.0 and raw["changed_crop"]
    row["arms"]["boundary"]["poses"] = [pose(1, 9)]
    augment(raw, row, "boundary")
    assert raw["inside_good"] == 1 and raw["fresh_box_iou"] is None


def test_changes_keep_losses_even_if_tied():
    a = [{"tick": 1, "valid": 0}, {"tick": 2, "valid": 1}]
    b = [{"tick": 1, "valid": 1}, {"tick": 2, "valid": 0}]
    assert changes(a, b, "valid", "tick") == ([1], [2])
    with pytest.raises(ContractError):
        changes(a, list(reversed(b)), "valid", "tick")


def test_fixed_scope():
    with pytest.raises(ContractError):
        data("../fall-19")


@pytest.mark.parametrize(
    "reject",
    [
        "net_valid_positive",
        "per_clip_valid",
        "per_clip_valid_now",
        "no_extra_multi",
        "focus_visible",
        "manual",
        "lost_annotation",
    ],
)
def test_no_single_guard_can_be_ignored(reject):
    clips = [
        {
            "sid": sid,
            "arm": k,
            "valid": 4 + int(k == "boundary"),
            "valid_with_good_now": 3,
            "multi": 0,
        }
        for sid in prev.IDS
        for k in CONT
    ]
    parts = [
        {"part": "focus", "sid": sid, "arm": k, "inside_good": 2 + int(k == "boundary")}
        for sid in FOCUS
        for k in ARMS
    ]
    human = [
        {"group": group, "arm": k, "distance_px": 2.0}
        for k in ARMS
        for group, n in (("whole_visible", 6), ("elbow_visible", 7))
        for _ in range(n)
    ]
    assert gate(clips, parts, human)["expand"]
    if reject == "net_valid_positive":
        for v in clips:
            v["valid"] = 4
    elif reject == "per_clip_valid":
        clips[1]["valid"] = 3
    elif reject == "per_clip_valid_now":
        clips[1]["valid_with_good_now"] = 2
    elif reject == "no_extra_multi":
        clips[1]["multi"] = 1
    elif reject == "focus_visible":
        parts[1]["inside_good"] = 1
    else:
        next(v for v in human if v["arm"] == "boundary")["distance_px"] = (
            None if reject == "lost_annotation" else 2.01
        )
        reject = "manual"
    res = gate(clips, parts, human)
    assert not res["expand"] and not res["conditions"][reject]

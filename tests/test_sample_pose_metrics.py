"""Diagnostic quality is distinct from display, confidence and causal coverage."""

from copy import deepcopy

import numpy as np
import pytest

from fall_detect.io_utils import ContractError
from scripts.sample_pose.measure import masks, measure, paired
from scripts.sample_pose.protocol import scoped


@pytest.fixture
def settings():
    return scoped()["preparation_config"]


def sequence(n=30):
    rows = []
    for i in range(n):
        points = [[i + j, 20 + 2 * j, 0.3] for j in range(13)]
        pose = {
            "id": 1,
            "points": points,
            "box": [0, 0, 100, 100],
            "score": 0.5,
            "quality": "valid",
        }
        arm = {"crops": [[0] * 4], "after_pose_nms": 1, "poses": [pose], "tracks": [[1, True, 0]]}
        rows.append(
            {
                "fid": i + 1,
                "ms": 1000 * i / 30,
                "estimated": False,
                "yolo": [],
                "arms": {"current": arm, "sample": deepcopy(arm)},
            }
        )
    return rows


def test_display_guard_and_unseen_points():
    pts = np.ones((13, 3), float)
    pts[8:, 2] = 0.10
    pts[10, 2] = 0.05
    clear, demo, loose = masks(pts)
    assert clear.sum() == 8 and not demo.any() and loose.sum() == 12
    pts[8, 2] = 0.2
    pts[1, 1] = 480
    clear, demo, loose = masks(pts)
    assert clear.sum() == 9 and demo.sum() == 8 and loose.sum() == 11


@pytest.mark.parametrize(("bad", "expected"), [(6, 1), (7, 0)])
def test_window_vs_current_and_no_yolo(bad, expected, settings):
    rows = sequence()
    for f in rows[-bad:]:
        p = f["arms"]["current"]["poses"][0]
        p["quality"] = "low_confidence"
        for pt in p["points"][8:]:
            pt[2] = 0.1
    summary, raw, _, ends = measure("fixture", rows, "current", settings)
    assert summary["valid"] == expected and ends[0]["valid_good"] == 0
    assert raw[-1]["demo_dots"] == 0 and raw[-1]["loose_dots"] == 13
    assert summary["yolo_absent_good"] == 30 - bad


def test_no_cross_track_and_no_overcount(settings):
    rows = sequence()
    for r in rows:
        a = r["arms"]["current"]
        a["poses"].append({**a["poses"][0], "id": 2})
        a["tracks"].append([2, True, 0])
    summary, _, _, ends = measure("fixture", rows, "current", settings)
    assert summary["multi"] == 30 and summary["valid"] == 1 and ends[0]["valid_count"] == 2
    for i, f in enumerate(rows):
        f["arms"]["current"]["poses"].pop(int(i < 15))
    assert measure("fixture", rows, "current", settings)[0]["valid"] == 0


def test_unconfirmed_or_old_never_counts(settings):
    rows = sequence()
    rows[-1]["arms"]["current"]["tracks"][0][2] = 1
    with pytest.raises(ContractError, match="Stale"):
        measure("fixture", rows, "current", settings)


def test_paired_jitter_breaks_on_gap_and_track_change():
    rows = sequence(8)
    rows[3]["arms"]["sample"]["poses"] = []
    rows[6]["arms"]["sample"]["poses"][0]["id"] = 2
    j = paired("fixture", rows)[0]
    assert j["paired_obs"] == 7 and j["triples"] == 1 and j["sample_second_diff_px"] == 0.0


def test_causal_repeat_does_not_import_future_frame(settings):
    rows = sequence(4)
    rows[1]["ms"] = 34
    _, _, ticks, _ = measure("fixture", rows, "current", settings)
    assert ticks[1]["source"] == 1 and ticks[1]["repeated"] == 1
    assert ticks[2]["source"] == 3


def test_empty_observations_and_short_clip_are_undefined(settings):
    rows = sequence(4)
    for row in rows:
        row["arms"]["current"]["poses"] = []
    summary, _, _, _ = measure("fixture", rows, "current", settings)
    assert summary["coverage"] is None and summary["mean_conf"] is None
    assert paired("fixture", rows)[0]["sample_conf"] is None

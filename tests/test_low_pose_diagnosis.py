"""Synthetic boundaries for the read-only two-AE diagnostic."""

import numpy as np
import pytest
import torch

from fall_detect.io_utils import ContractError
from fall_detect.skeleton.preprocessing import human_preprocess
from scripts.low_pose_diagnosis.analyze import k3_at, peak_summary
from scripts.low_pose_diagnosis.centering import centers, motion_only
from scripts.low_pose_diagnosis.continuity import spans
from scripts.low_pose_diagnosis.descent import get_max
from scripts.low_pose_diagnosis.influence import LIMBS, leave_out
from scripts.low_pose_diagnosis.observations import reversals, velocity
from scripts.low_pose_diagnosis.sources import GROUPS, permit
from scripts.predictive_ae.protocol import save


@pytest.mark.parametrize(("split", "label"), [("test", 0), ("test", 1), ("train", 1), ("other", 0)])
def test_deny_before_read(split, label):
    with pytest.raises(ContractError):
        permit({"a": {"split": split, "label": label}}, "a")


def test_explicit_ids():
    allowed = {"a": {"split": "train", "label": 0}, "b": {"split": "validation", "label": 1}}
    for k in allowed:
        permit(allowed, k)
    with pytest.raises(ContractError):
        permit(allowed, "c")


def test_no_cross_gap_or_track():
    scores = {(1, 1): 1.0, (1, 2): 0.1, (2, 3): 0.5, (1, 4): 0.4}
    assert k3_at(scores, 1, 3) is None
    assert k3_at(scores, 1, 4) is None
    scores[1, 3] = 0.8
    assert k3_at(scores, 1, 3) == 0.1


def test_bottleneck_and_tie():
    values = [0.25, 0.8, 0.4, 0.9, 0.4]
    scores = {(2, i): s for i, s in enumerate(values)}
    rows = [
        dict(
            track=2,
            tick=i,
            sequence_id="dummy",
            a_raw=s,
            a_k3=k3_at(scores, 2, i),
            a_tau=0.4,
            **{"a_" + k: s / 4 for k in GROUPS},
        )
        for i, s in enumerate(values)
    ]
    assert peak_summary(rows[:2], "a") is None
    peak = peak_summary(rows, "a")
    assert (peak["first"], peak["last"], peak["limiting_tick"]) == (1, 3, 2)
    assert peak["peak_k3"] == 0.4 and peak["margin"] == 0
    assert peak["triple_mean"] == pytest.approx(0.7)
    assert peak["limiting_motion"] == 0.1


def frame(fid, y, width=10):
    p = np.zeros((13, 3), np.float32)
    p[:, 2] = 0.8
    p[1:3, 1] = y
    p[1, 0] = width
    return {"source": fid, "p": p, "n": 13, "bbox": [0, 10, 50, 110]}


def test_signed_earlier_reference_and_common():
    a, b = frame(1, (30, 30)), frame(5, (50, 40))
    b["bbox"][3] = 410
    assert velocity(a, b, 3) == pytest.approx((1.5, 0.1, 150))
    b["p"][1, 1] = 10
    assert velocity(a, b, 3) == pytest.approx((-0.5, 0, -50))
    assert velocity(a, a, 3) is None
    assert velocity(None, a, 3) is None
    a["p"][2, 2] = 0.19
    assert velocity(a, b, 3) is None


def test_quality_and_order():
    a, b = frame(1, (10, 10)), frame(3, (30, 30), -5)
    assert reversals([a, b]) == (1, 1)
    b["n"] = 8
    assert reversals([a, b]) == (1, 0)
    assert velocity(a, b, 3) is None
    b["n"] = 9
    a["bbox"][3] = 10
    assert velocity(a, b, 3) is None


@pytest.mark.parametrize("part", list(LIMBS))
def test_intervention_is_local(part):
    x = torch.ones(1, 2, 29, 14)
    steps = leave_out(x, part)
    assert x.min() == 1 and steps.shape == (29, 2, 29, 14)
    for i, row in enumerate(steps):
        assert (row == 0).sum() == 2 * len(LIMBS[part])
        assert (row[:, i, LIMBS[part]] == 0).all()


def test_alternative_center_only():
    pts = np.zeros((30, 13, 3), dtype=np.float32)
    pts[:, :, 0] = np.arange(13)
    pts[:, :, 1] = np.arange(13) + np.arange(30)[:, None]
    pts[:, :9, 2] = 1
    pts[1, 8, 2] = 0
    orig, ref, span = centers(pts)
    assert orig[0, 0] == 6 and ref[0, 0] == 4
    np.testing.assert_array_equal(orig[1], ref[1])
    assert (span == 12).all()
    motion, probe = motion_only(pts)
    _, truth = human_preprocess(pts, (640, 480), normalization="per_frame_isotropic")
    np.testing.assert_allclose(motion, truth, atol=1e-6)
    assert np.any(probe != motion)
    with pytest.raises(ContractError):
        centers(np.zeros_like(pts))


def test_missing_is_not_zero():
    assert get_max(np.array([np.nan, np.nan])) is None
    assert get_max(np.array([np.nan, 0.0, 0.0])) == 1


def test_current_observations_only():
    a = {(1, 1): 0.6, (1, 2): 0.7, (1, 3): np.nan, (1, 4): 0.5, (1, 5): 0.4, (2, 3): 0.5}
    assert spans(a) == {}
    a[1, 3] = 0.0
    assert spans(a) == {(1, 3): 0.0, (1, 4): 0.0, (1, 5): 0.0}
    a[1, 3] = 0.9
    assert spans(a) == {(1, 3): 0.6, (1, 4): 0.5, (1, 5): 0.4}


def test_exclusive(tmp_path):
    p = tmp_path / "check.json"
    save(p, {"v": 1})
    old = p.read_bytes()
    with pytest.raises(FileExistsError):
        save(p, {"v": 2})
    assert p.read_bytes() == old

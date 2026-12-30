"""Pure synthetic invariants. None of these tests run UR media/model inference."""

import cv2
import numpy as np
import pytest

from fall_detect.io_utils import ContractError
from scripts.adaptive_validation import audit, bench, measure, protocol


def pose(n=13):
    return {
        "points": [[10 + i, 20 + i, 0.2 if i < n else 0.1] for i in range(13)],
        "box": [0, 0, 100, 100],
    }


def test_split_gate(monkeypatch):
    monkeypatch.setattr(protocol.live, "validation_presets", lambda: protocol.IDS)
    for sid in ("../fall-09", "fall-01", "test", "adl-05"):
        with pytest.raises(ContractError):
            protocol.eligible(sid, "adaptive-pair")
    with pytest.raises(ContractError):
        protocol.eligible("fall-09", "parallel-pair")
    assert len(set(protocol.IDS)) == 23
    assert all(set(protocol.order(i)) == set(protocol.MODES) for i in range(23))
    for n in range(4):
        assert len({protocol.order(i)[n] for i in range(4)}) == 4


def test_exclusive(tmp_path, monkeypatch):
    root = tmp_path / "old"
    root.mkdir()
    monkeypatch.setattr(protocol, "RUN", root)
    with pytest.raises(ContractError):
        protocol.lock()
    with pytest.raises(FileExistsError):
        bench.block(None, "old", tmp_path, ())


def test_good_frame():
    assert audit.good(pose(9))
    assert not audit.good(pose(8))
    p = pose()
    p["points"][0][1] = np.inf
    with pytest.raises(ContractError):
        audit.good(p)


@pytest.mark.parametrize("bad,status", [(6, "valid"), (7, "low_confidence")])
def test_threshold(bad, status):
    obs = [{1: pose(8 if i < bad else 9)} for i in range(30)]
    assert next(iter(audit.expected_windows(obs)))[2] == status
    obs[0] = {2: pose()}
    assert [x[2] for x in audit.expected_windows(obs)] == ["track_gap", "track_gap"]
    obs = [{}] * 30
    assert next(iter(audit.expected_windows(obs)))[2] == "no_person"


def test_only_past_and_expiry():
    rows = [
        {"fid": 1, "ms": 0, "arms": {"a": {"poses": []}}},
        {"fid": 2, "ms": 100, "arms": {"a": {"poses": []}}},
    ]
    samples = [{"i": i, "ms": i * 1000 / 30, "source": x} for i, x in enumerate([1, 1, None, 2])]
    assert audit.clock(rows, "a", samples) == [{}] * 4
    samples[1]["source"] = 2
    with pytest.raises(ContractError):
        audit.clock(rows, "a", samples)


def test_shoulder_min_and_identity():
    a, b = pose(), pose()
    b["points"][1][1] += 30
    b["points"][2][1] += 10
    assert audit.descent(a, b, 1, 7) == 0.1
    assert audit.descent(a, b, 7, 7) is None
    assert audit.descent(None, b, 1, 7) is None
    b["points"][2][2] = 0.19
    assert audit.descent(a, b, 1, 7) is None


def test_no_bridge():
    h = {(1, 1): 0.6, (1, 2): 0.7, (1, 3): 0.8, (2, 4): 0.9, (1, 5): 0.9}
    assert audit.k3(h, 1, 3) == 0.6
    assert audit.k3(h, 1, 5) is None
    assert audit.k3(h, 2, 4) is None
    h[1, 2] = None
    assert audit.k3(h, 1, 3) is None
    assert audit.runs({1: [(1, 2), (2, 4), (4, 3)], 2: [(1, 2)]}) == {
        (1, 1): (2, 4),
        (1, 4): (4, 3),
        (2, 1): (1, 2),
    }


def test_only_eligible_current_badge(tmp_path):
    (tmp_path / "frames").mkdir()
    row = {"visible": [], "poses": [], "state": "unknown", "ms": 0, "source": 1}
    im = np.zeros((480, 640, 3), np.uint8)
    (tmp_path / "frames/00000.jpg").write_bytes(bench.render(im, row))
    assert audit.check_images(tmp_path, [row], [{1: pose(8)}], {1: [(0, 2)]}) == 0
    row.update(visible=[1], poses=[{"id": 1, "points": [None] * 13, "alert": True}])
    with pytest.raises(ContractError):
        audit.check_images(tmp_path, [row], [{1: pose()}], {1: [(0, 2)]})
    jpg = bench.render(im, row)
    assert cv2.imdecode(np.frombuffer(jpg, np.uint8), 1)[8, 590, 2] > 180


def test_unknown_not_correct():
    c = measure.confusion([(1, 1), (0, 0), (0, None), (1, None), (1, 0)])
    assert (c["known"], c["total"], c["correct"]) == (3, 5, 2)
    assert (c["accuracy"], c["accuracy_binary"]) == (0.4, 2 / 3)
    assert c["recall"] == 1 / 3 and c["recall_binary"] == 0.5
    assert c["f1"] == 0.5 and c["f1_binary"] == 2 / 3
    assert measure.label_for([], []) is None
    assert measure.label_for([], [0]) == 0
    assert measure.label_for([1], [2]) == 1


def test_interval_not_point():
    ann = {"type": "interval", "start": 1, "onset_end": 3, "impact_start": 5, "end": 9}
    assert [measure.phase(i, ann) for i in (None, 0, 1, 3, 7, 10)] == [
        None,
        "before",
        "onset_range",
        "core",
        "impact_range",
        "after",
    ]
    ann.update(type="phase")
    assert measure.phase(2, ann) == "transition" and measure.phase(7, ann) == "ground"
    assert measure.changes(None, 2) is None
    assert measure.changes(3, 2) == -1

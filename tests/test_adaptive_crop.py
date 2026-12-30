"""Synthetic controls. No media, model weights or scores required."""

from copy import deepcopy

import pytest

from fall_detect.io_utils import ContractError
from scripts.adaptive_crop import capture as cap


def step(n=8):
    box = [10, 20, 140, 200]
    p = {"id": 3, "age": 1, "confirmed": True, "clip": box, "search": [8, 16, 145, 206]}
    points = [[20 + i * 4, 30 + i * 6, 0.2 if i < n else 0.12] for i in range(13)]
    pose = {
        "points": points,
        "id": 3,
        "box": box,
        "quality": "valid" if n >= 9 else "low_confidence",
        "score": 0.5,
    }
    return {
        "event": {
            "tracks": [{"id": 3, "age": 1, "confirmed": True}],
            "dets": [{"box": box, "points": points}],
            "final": [[0, 0]],
            "fallback": False,
        },
        "obs": {"poses": [pose], "tracks": [[3, True, 0]], "crops": [box]},
        "meta": {"proposals": [p], "base_digest": "same"},
    }


def shadow():
    return {
        "count": 1,
        "proposals": [{"clip": [9, 24, 142, 199], "age": 1, "confirmed": True, "id": 72}],
    }


def test_eligibility_uses_only_predicted_regions():
    s = step()
    assert cap.target(s, None, "local") == ([10, 20, 140, 200], "try")
    assert cap.target(s, shadow(), "parallel") == ([9, 24, 142, 199], "try")
    with pytest.raises(ContractError):
        cap.target(s, shadow(), "other")


@pytest.mark.parametrize(
    "case",
    [
        "confirmed",
        "multiple",
        "unmatched",
        "no_expansion",
        "good",
        "missing",
        "detector",
        "fallback",
        "stale",
        "two_poses",
        "id",
    ],
)
def test_ambiguous_or_unneeded(case):
    x = step(9 if case == "good" else 8)
    ev = x["event"]
    if case == "confirmed":
        ev["tracks"][0]["confirmed"] = False
    if case == "multiple":
        ev["tracks"].append({"id": 4})
    if case == "unmatched":
        ev["final"] = []
    if case == "no_expansion":
        x["meta"]["proposals"][0]["search"] = [10, 20, 140, 200]
    if case == "missing":
        x["obs"]["poses"] = []
    if case == "detector":
        x["obs"]["crops"].append([10, 20, 130, 150])
    if case == "fallback":
        ev["fallback"] = True
    if case == "stale":
        ev["tracks"][0]["age"] = 2
    if case == "two_poses":
        ev["dets"].append(ev["dets"][0])
    if case == "id":
        x["obs"]["poses"][0]["id"] = 5
    for k in ("local", "parallel"):
        assert cap.target(x, shadow(), k)[0] is None


@pytest.mark.parametrize("case", ["count", "ambiguous", "stale", "tentative", "different_area"])
def test_unsafe_second_prediction(case):
    s = shadow()
    if case == "count":
        s["count"] = 2
    if case == "ambiguous":
        s["proposals"] = []
    if case == "stale":
        s["proposals"][0]["age"] = 2
    if case == "tentative":
        s["proposals"][0]["confirmed"] = False
    if case == "different_area":
        s["proposals"][0]["clip"] = [125, 0, 300, 300]
    assert cap.target(step(), s, "parallel")[0] is None


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("nine", "accepted"),
        ("eight", "low_visibility"),
        ("out", "low_visibility"),
        ("collision", "coincident"),
        ("no_pair", "unmatched"),
        ("wrong", "identity"),
        ("torso", "identity"),
    ],
)
def test_only_reliable_matching_whole_pose(case, reason):
    s, b = step(), step(8 if case == "eight" else 9)
    p = b["obs"]["poses"][0]["points"]
    if case == "out":
        p[8][1] = 480
    if case == "collision":
        p[7][:2] = p[4][:2]
    if case == "no_pair":
        b["event"]["final"] = []
    if case == "wrong":
        for pt in p:
            pt[0] += 250
    if case == "torso":
        for i in [1, 2, 7, 8]:
            p[i][0] += 70
    assert cap.judge(s, b) == reason


def test_readout_does_not_update_tracking():
    m, b = step(), step(10)
    b["obs"]["poses"][0]["box"] = [11, 21, 150, 210]
    b["meta"]["proposals"][0]["search"] = [11, 22, 135, 190]
    item = {"main": m, "retry": b, "reason": "accepted"}
    orig = deepcopy(item)
    result = cap.output(item, False)
    assert result["obs"]["poses"][0]["box"] == m["obs"]["poses"][0]["box"]
    assert result["obs"]["poses"][0]["points"] == b["obs"]["poses"][0]["points"]
    assert result["event"] == m["event"] and result["meta"] == b["meta"]
    assert cap.output(item, True) == b
    assert item == orig
    item["reason"] = "identity"
    assert cap.output(item, True) == cap.output(item, False) == m


def test_prestate_mismatch():
    s = step(10)
    s["meta"]["base_digest"] = "different pixels"
    with pytest.raises(ContractError):
        cap.judge(step(), s)


@pytest.mark.parametrize("sid", ["unknown", "../fall-09", "adl-01", "fall-01"])
def test_outside_fixed_scope(sid):
    with pytest.raises(ContractError):
        cap.collect(None, None, sid, None)


def test_no_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(cap, "RUN", tmp_path)
    (tmp_path / "pilot").mkdir()
    with pytest.raises(ContractError):
        cap.lock()
    with pytest.raises(ContractError):
        cap.run("pilot")
    with pytest.raises(ContractError):
        cap.run("other")

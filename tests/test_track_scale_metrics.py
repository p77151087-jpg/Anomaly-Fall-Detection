"""Synthetic isolation of the scale-analysis series, twin track and endpoint tests."""

import pytest

from fall_detect.io_utils import ContractError
from scripts.track_scale.capture import ARMS
from scripts.track_scale.measure import adapted, data, rename, tracking_summary


def test_local_legacy_alias_is_one_way():
    raw = [{"fid": 1, "arms": {k: k + "-pose" for k in ARMS}}]
    out = adapted(raw, "boundary")
    assert out[0]["arms"]["boundary"] == "scale-pose"
    assert "boundary" not in raw[0]["arms"]
    assert rename([{"arm": "boundary", "stats": {"boundary": 2}}]) == [
        {"arm": "scale", "stats": {"scale": 2}}
    ]


def test_tracking_summary_separates_fresh_from_tentative_and_stale():
    rows = []
    for i, (ok, age, good) in enumerate(
        [(False, 0, False), (True, 0, True), (True, 0, False), (True, 1, False)], 1
    ):
        tracks = [[1, True, 0], [2, ok, age]]
        poses = [{"quality": "valid"}]
        if ok and age == 0:
            poses.append({"quality": "valid" if good else "low_confidence"})
        rows.append({"fid": i, "arms": {"scale": {"tracks": tracks, "poses": poses}}})
    m = tracking_summary("synthetic", "scale", rows)
    assert m["live_multiple"] == 4
    assert m["fresh_including_tentative"] == 3
    assert m["fresh_confirmed"] == 2 and m["fresh_confirmed_fids"] == "2|3"
    assert m["simultaneous_good"] == 1


def test_measure_rejects_other_ids_before_io(monkeypatch):
    def fail(*args):
        raise AssertionError("unexpected IO")

    monkeypatch.setattr("scripts.track_scale.measure.read", fail)
    with pytest.raises(ContractError, match="Outside fixed"):
        data("fall-01")

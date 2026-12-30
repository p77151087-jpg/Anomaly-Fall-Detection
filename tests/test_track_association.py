"""Synthetic negative controls for duplicate suppression and causal association."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from fall_detect.io_utils import ContractError
from fall_detect.models.weights import import_upstream
from scripts.sample_pose.protocol import scoped
from scripts.track_association.capture import (
    ControlledTracker,
    collect,
    lock,
    resolve,
    run,
    same_match,
)


def det(x=0, n=10):
    return {
        "box": [60 + x, 40, 160 + x, 200],
        "points": [[80 + x + j * 4, 60 + j * 8, 0.8 if j < n else 0.1] for j in range(13)],
        "score": 0.6,
    }


def event():
    return {
        "tracks": [{"id": 41, "box": [60, 40, 160, 200], "confirmed": True, "age": 1}],
        "dets": [det(n=7), det(3, n=12)],
        "matched": [[0, 0]],
        "lost": [],
        "unmatched": [1],
    }


def test_swap_vs_drop_and_no_input_mutation():
    e = event()
    copy = deepcopy(e)
    a, b = (resolve(e, k)[0] for k in ("suppress", "associate"))
    assert [a["keep"], b["keep"]] == [0, 1] and e == copy
    assert not a["swapped"] and b["swapped"]


@pytest.mark.parametrize(
    "case",
    [
        "other person",
        "weak",
        "unconfirmed",
        "stale",
        "different joints",
        "no torso",
        "not enough",
        "offscreen",
        "two tracks",
        "two rivals",
        "low pair IoU",
        "no match",
    ],
)
def test_reject_uncertain_merges(case):
    e = event()
    b = e["dets"][1]
    if case == "other person":
        e["dets"][1] = det(300)
    elif case == "weak":
        b["score"] = 0.399
    elif case == "unconfirmed":
        e["tracks"][0]["confirmed"] = False
    elif case == "stale":
        e["tracks"][0]["age"] = 2
    elif case == "different joints":
        for p in b["points"][3:]:
            p[0] += 40
    elif case == "no torso":
        for j in (1, 2, 7, 8):
            b["points"][j][2] = 0.1
    elif case == "not enough":
        e["dets"][1] = det(n=2)
    elif case == "offscreen":
        for pt in b["points"]:
            pt[1] = 480
    elif case == "two tracks":
        e["tracks"].append(dict(e["tracks"][0], id=42))
    elif case == "two rivals":
        e["dets"].append(det(5))
        e["unmatched"].append(2)
    elif case == "low pair IoU":
        b["box"] = [100, 40, 200, 200]
    else:
        e["matched"] = []
    assert resolve(e, "suppress") == resolve(e, "associate") == []


def test_tie_stays_original():
    e = event()
    e["dets"][1] = deepcopy(e["dets"][0])
    assert resolve(e, "associate")[0]["keep"] == 0


def test_cascade_guard_preserves_other_assignments():
    e = event()
    e["tracks"].append(dict(e["tracks"][0], box=[405, 40, 505, 200], id=42))
    e["dets"].append(det(345))
    e["matched"].append([1, 2])
    d = resolve(e, "associate")
    assert same_match(e, d, ([(0, 0), (1, 1)], [], []), [1, 2])
    assert not same_match(e, d, ([(1, 0), (0, 1)], [], []), [1, 2])


@pytest.mark.parametrize("mode", ["suppress", "associate"])
def test_real_tracker_two_people_can_survive(mode):
    import_upstream(scoped()["preparation_config"])
    from Track.Tracker import Detection, Tracker

    def obj(d):
        return Detection(
            np.array(d["box"], dtype=np.float32),
            np.array(d["points"], dtype=np.float32),
            d["score"],
        )

    tracker = ControlledTracker(Tracker(n_init=3), mode)
    for _ in range(3):
        tracker.predict()
        tracker.update([obj(det()), obj(det(300))])
    tracker.predict()
    new = [obj(det(n=7)), obj(det(3, 12)), obj(det(300))]
    tracker.update(new)
    assert len(tracker.tracks) == 2 and all(
        t.is_confirmed() and t.time_since_update == 0 for t in tracker.tracks
    )
    assert tracker.tracks[0].keypoints_list[-1] is new[int(mode == "associate")].keypoints
    assert tracker.tracks[1].keypoints_list[-1] is new[2].keypoints


def test_guard_fallback_avoids_side_effects():
    e = event()

    class Fake:
        max_iou_dist = 0.7
        n_init = 3
        tracks = (
            SimpleNamespace(
                track_id=41,
                time_since_update=1,
                is_confirmed=lambda: True,
                to_tlbr=lambda: np.array(e["tracks"][0]["box"]),
            ),
        )

        def _match(self, dets):
            if len(dets) == 2:
                return [(0, 0)], [], [1]
            return [], [0], [0]

        def update(self, dets):
            self.sent = dets

    state = Fake()
    proxy = ControlledTracker(state, "associate")
    dets = [
        SimpleNamespace(
            tlbr=np.array(d["box"]), keypoints=np.array(d["points"]), confidence=d["score"]
        )
        for d in e["dets"]
    ]
    proxy.update(dets)
    assert proxy.event["fallback"] and state.sent == dets


@pytest.mark.parametrize("sid", ["fall-01", "../fall-09", "adl-01", "FALL-09"])
def test_outside_scope(sid):
    with pytest.raises(ContractError, match="Outside fixed"):
        collect(None, None, sid, None)


def test_exclusive_writes(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.track_association.capture.RUN", tmp_path)
    (tmp_path / "lock.json").write_text("sealed")
    (tmp_path / "pilot").mkdir()
    with pytest.raises(ContractError, match="Existing"):
        lock()
    with pytest.raises(ContractError, match="Existing"):
        run("pilot")
    assert (tmp_path / "lock.json").read_text() == "sealed"

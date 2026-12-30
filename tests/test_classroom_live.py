"""Display and loopback controls. Only split metadata, no real models or RGB inputs."""

import http.client
import re
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from conftest import sample

from fall_detect.io_utils import ContractError
from scripts.classroom_live import engine, server


def result(track, active=False, score=0.12):
    return {
        "track_id": track,
        "wide_raw": score,
        "wide_k3": score,
        "shoulder_raw": 0.45 if active else 0.01,
        "shoulder_k3": 0.22 if active else 0.01,
        "combined_k3_ratio": 1.2 if active else 0.1,
        "combined_state": "suspected_fall" if active else "normal",
        "quality": "valid",
        "wide_state": "normal",
        "shoulder_state": "suspected_fall" if active else "normal",
    }


def test_low_confidence_and_no_person_hide_current_not_history(config, skeleton):
    points = skeleton[0].copy()
    points[:5, 2] = 0
    rows = [result(1, True)]
    for p in (points, None):
        shown = engine.display(sample(42, p), rows, config["quality"])
        assert shown["state"] == "unknown"
        assert not shown["visible"] and not shown["poses"]
        assert shown["wide_k3"] is None and shown["shoulder_k3"] is None
    active, record = engine.event_starts(rows, set(), 42)
    assert record == [{"i": 42, "track": 1, "cause": ["shoulder"]}]
    assert engine.event_starts(rows, active, 43) == ({1}, [])
    assert engine.event_starts([result(1)], active, 44) == (set(), [])


def test_track_selection_never_combines_scores(config, skeleton):
    a = sample(45, skeleton[0], track=1)
    a.poses.extend(sample(45, skeleton[1], track=4).poses)
    snapshot = engine.display(a, [result(1, False, 0.4), result(4, True, 0.05)], config["quality"])
    assert snapshot["track"] == 4 and snapshot["visible"] == [4]
    assert snapshot["wide_k3"] == 0.05 and snapshot["shoulder_k3"] == 0.22
    assert [p["alert"] for p in snapshot["poses"]] == [False, True]
    fresh = engine.display(a, [], config["quality"])
    assert fresh["state"] == "warming_up" and fresh["wide_raw"] is None


def test_unmeasured_or_offscreen_points_are_hidden(config, skeleton):
    a = sample(45, skeleton[0])
    a.poses[0].keypoints[0, 0] = -1
    a.poses[0].keypoints[1, 2] = 0
    good = engine.display(a, [result(1)], config["quality"])
    assert good["poses"][0]["points"][:2] == [None, None]
    assert len(good["poses"][0]["points"]) == 13


def test_only_exact_presets_with_matching_validation_identity():
    index = {
        "split_manifest": {"sequences": [{"sequence_id": "fall-19", "split": "validation"}]},
        "sequences": {"fall-19": {"source_hash": "correct"}},
    }
    engine.check_source(index, "fall-19", {"source_hash": "correct"})
    with pytest.raises(ContractError):
        engine.check_source(index, "fall-19", {"source_hash": "wrong"})
    index["split_manifest"]["sequences"][0]["split"] = "test"
    with pytest.raises(ContractError):
        engine.check_source(index, "fall-19", {"source_hash": "correct"})
    with pytest.raises(ContractError):
        engine.preset("../fall-19")
    assert engine.validation_presets() == tuple(
        [f"fall-{n:02}" for n in (2, 6, 7, 8, 9, 11, 13, 14, 16, 18, 19, 22, 25, 29, 30)]
        + [f"adl-{n:02}" for n in (1, 4, 16, 18, 20, 23, 35, 37)]
    )


def test_grouped_menu_has_one_option_per_validation_clip():
    presets = engine.validation_presets()
    page = server.classroom_page(presets).decode()
    assert re.findall(r'<option value="([^"]+)"(?: selected)?>UR-FALL', page) == list(presets)
    assert page.count("<optgroup ") == 2
    assert re.findall(r'<option value="([^"]+)" selected>UR-FALL', page) == ["fall-19"]
    for sid in presets:
        folder, sync = engine.preset(sid)
        assert folder.name == sid and sync == folder / (sid + "-data.csv")


def test_split_must_be_complete_unique_and_safe():
    inputs = [
        {
            "sequence_id": sid,
            "label": int(sid.startswith("fall")),
            "split": "validation",
            "camera": 0,
            "modality": "rgb",
        }
        for sid in engine.validation_presets()
    ]
    assert engine.validation_ids(list(reversed(inputs))) == engine.validation_presets()
    with pytest.raises(ContractError):
        engine.validation_ids(inputs + [dict(inputs[0], split="train")])
    for change in (
        {"label": 0},
        {"camera": 1},
        {"modality": "depth"},
        {"split": "train"},
        {"split": "test"},
        {"sequence_id": "fall-02/../fall-19"},
    ):
        with pytest.raises(ContractError):
            engine.validation_ids([inputs[0] | change, *inputs[1:]])


def test_split_digest_mismatch_fails_before_reading_metadata(monkeypatch):
    monkeypatch.setattr(engine, "sha256", lambda path: engine.MANIFESTS.get(path, "changed"))
    with pytest.raises(ContractError, match="split changed"):
        engine.validation_presets.__wrapped__()


@pytest.mark.parametrize(
    "name",
    [
        "fall-19.mp4",
        "adl-14-output.mp4",
        "FALL_23.mov",
        "file.csv",
        "sample.npz",
        "a.txt",
        "demo.avi.exe",
    ],
)
def test_no_ur_file_aliases_or_cached_inputs(name):
    with pytest.raises(ContractError):
        server.check_name(name)


def test_local_video_support():
    assert server.check_name("課堂練習.MP4") == "mp4"
    pixels = np.full((120, 160, 3), 44, np.uint8)
    jpeg = engine.thumbnail(pixels)
    assert np.array_equal(cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1), pixels)


def test_output_collision_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "OUT", tmp_path)
    monkeypatch.setattr(engine.uuid, "uuid4", lambda: SimpleNamespace(hex="0" * 32))
    monkeypatch.setattr(
        engine,
        "datetime",
        SimpleNamespace(
            now=lambda tz: SimpleNamespace(
                astimezone=lambda: SimpleNamespace(strftime=lambda fmt: "same-")
            )
        ),
    )
    run = engine.allocate()
    (run / "untouched").write_bytes(b"original")
    with pytest.raises(FileExistsError):
        engine.allocate()
    assert (run / "untouched").read_bytes() == b"original"


def test_no_cross_origin_arbitrary_video_or_concurrent_model_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "OUT", tmp_path)
    with server.LiveServer(0, "cpu") as app:
        t = threading.Thread(target=app.serve_forever, daemon=True)
        t.start()

        def request(path, origin=None):
            conn = http.client.HTTPConnection(app.host, timeout=4)
            conn.request("POST", path, b"", {"Origin": origin or app.url, "X-Classroom": "1"})
            res = conn.getresponse()
            res.read()
            conn.close()
            return res.status

        try:
            assert request("/run/fall-19", "https://example.org") == 403
            assert request("/run/other") == 404
            assert request("/run/local") == 400
            with app.gate:
                for sid in engine.validation_presets():
                    assert request("/run/" + sid) == 409
                rows = engine.read_json(engine.RUN / "split-manifest.json")["sequences"]
                for row in rows:
                    if row["split"] == "validation":
                        continue
                    sid = row["sequence_id"]
                    assert request("/run/" + sid) == 404
                    conn = http.client.HTTPConnection(app.host, timeout=3)
                    conn.request("GET", "/preview/" + sid)
                    res = conn.getresponse()
                    assert res.status == 404
                    res.read()
                    conn.close()
            assert app.model is None and not list(tmp_path.iterdir())
        finally:
            app.shutdown()
            t.join()

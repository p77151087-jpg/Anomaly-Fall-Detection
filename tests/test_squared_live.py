"""No real inference or RGB required. Check the pure AE classroom boundaries."""

import http.client
import threading

import pytest
from conftest import sample

from fall_detect.detection.events import EventState
from fall_detect.io_utils import ContractError
from scripts.squared_live import engine, server


def active(track):
    return {"track_id": track, "raw_score": 0.8, "event_score": 0.71, "state": "suspected_fall"}


@pytest.mark.parametrize("n", [6, 8, 9, 13])
def test_low_quality_hides_current_only(config, skeleton, n):
    points = skeleton[0].copy()
    points[:, 2] = 0
    points[:n, 2] = 0.2
    state = EventState(engine.TAU, 3, 1)
    for i in range(3):
        row = state.update("abc", 1, i, i * 1000 / 30, 0.8)
    display = engine.panel(sample(2, points), [{"track_id": 1, **row}], config["quality"])
    assert display["joints"] == n and bool(display["poses"]) == (n >= 9)
    assert bool(display["visible"]) == (n >= 9) and (display["k3"] is None) == (n < 9)
    assert len(state.finish(100)) == 1


def test_never_transfer_alert_to_good_bystander(skeleton, config):
    s = sample(40, skeleton[0].copy(), track=1)
    s.poses[0].keypoints[:6, 2] = 0
    s.poses.extend(sample(40, skeleton[1], track=2).poses)
    view = engine.panel(s, [active(1)], config["quality"])
    assert view["track"] == 2 and not view["visible"] and view["raw"] is None
    assert engine.panel(s, [active(1), active(2)], config["quality"])["visible"] == [2]
    assert engine.panel(sample(41, None), [active(2)], config["quality"])["joints"] is None


def test_viewer_page():
    html = server.page(engine.validation_presets()).decode()
    assert html.count('<option value="fall-') == 15 and html.count('<option value="adl-') == 8
    assert 'id="quality"' in html and 'id="ae"' in html and 'id="shoulder"' not in html
    assert "fileInput" not in html


def test_reject_different_manifest(monkeypatch):
    monkeypatch.setattr(engine, "PIN", "bad")
    with pytest.raises(ContractError, match="Changed 708-D"):
        engine.contract()


def test_no_overwrite(tmp_path, monkeypatch):
    class FakeTime:
        @staticmethod
        def now(zone):
            return FakeTime()

        def astimezone(self):
            return self

        def strftime(self, fmt):
            return "same-"

    monkeypatch.setattr(engine, "datetime", FakeTime)
    monkeypatch.setattr(engine.uuid, "uuid4", lambda: engine.uuid.UUID(int=0))
    p = engine.allocate(tmp_path)
    (p / "sentinel").write_bytes(b"x")
    with pytest.raises(FileExistsError):
        engine.allocate(tmp_path)
    assert (p / "sentinel").read_bytes() == b"x"


def test_reject_non_validation_and_uploads(tmp_path):
    with server.LiveServer(output=tmp_path) as app:
        worker = threading.Thread(target=app.serve_forever, daemon=True)
        worker.start()
        try:

            def post(sid, body=None, origin=None):
                conn = http.client.HTTPConnection(app.host, timeout=4)
                conn.request(
                    "POST",
                    "/run/" + sid,
                    body=body,
                    headers={"Origin": origin or app.url, "X-Classroom": "1"},
                )
                response = conn.getresponse()
                response.read()
                conn.close()
                return response.status

            for sid in ("local", "adl-05", "fall-20", "../fall-19"):
                assert post(sid) == 404
            assert post("fall-19", body=b"x") == 400
            assert post("fall-19", origin="http://other.invalid") == 403
            with app.gate:
                assert post("fall-19") == 409
            assert app.model is None and not list(tmp_path.iterdir())
        finally:
            app.shutdown()
            worker.join()

"""Offline contracts for the optional 708-D event record."""

import http.client
import re
import threading

from scripts.ae708_visibility import server
from scripts.squared_live import server as base


def test_uses_unchanged_inference():
    assert server.LiveServer.get_model is base.LiveServer.get_model
    assert server.Viewer.do_POST is base.Viewer.do_POST
    assert server.Viewer.start_clip is base.Viewer.start_clip
    assert server.OUT != base.OUT


def test_new_view_has_separate_record_outside_video():
    body = server.page(base.validation_presets()).decode()
    assert body.count('id="notice"') == body.count('id="alert"') == 1
    assert body.index("/app.js") < body.index("/notice.js")
    assert (
        body.index('id="trackNo"')
        < body.index('id="eventRecord"')
        < body.index('class="transport"')
    )
    assert 'aria-live="polite"' in body and 'id="slowReview"' in body
    assert 'id="eventRecord"' not in base.page(base.validation_presets()).decode()
    assert body.count('<option value="fall-') == 15 and body.count('<option value="adl-') == 8
    ids = re.findall(r'\bid="([^"]+)"', body)
    assert len(ids) == len(set(ids))
    assert '<select id="speed"' in body and '<button id="close"' in body


def test_local_assets_and_whitelist(tmp_path):
    with server.LiveServer(output=tmp_path) as app:
        worker = threading.Thread(target=app.serve_forever, daemon=True)
        worker.start()
        try:

            def request(path, method="GET", host=None):
                with_headers = {"Host": host or app.host, "Origin": app.url, "X-Classroom": "1"}
                conn = http.client.HTTPConnection(app.host, timeout=4)
                conn.request(method, path, headers=with_headers)
                resp = conn.getresponse()
                status, body = resp.status, resp.read()
                conn.close()
                return status, body

            for path in ("/", "/notice.js", "/notice.css", "/app.js"):
                assert request(path)[0] == 200
                assert request(path, host="unrelated.invalid")[0] == 403
            assert request("/app.js")[1] == (base.HERE / "app.js").read_bytes()
            assert request("/run/local", "POST")[0] == 404
            assert request("/run/not-allowed", "POST")[0] == 404
            assert request("/notice.html")[0] == 404
            assert not list(tmp_path.iterdir()) and app.model is None
        finally:
            app.shutdown()
            worker.join()

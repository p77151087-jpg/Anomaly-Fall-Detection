"""Serve only the local, read-only AI review, on loopback."""

from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

from fall_detect.visualization.media_server import RangeRequestHandler

HERE = Path(__file__).resolve().parent
FOLDER = HERE.parents[2] / "outputs" / HERE.name


class ReviewHandler(RangeRequestHandler):
    def send_head(self):
        if self.path.split("?")[0] not in {
            "/",
            "/index.html",
            "/shoulder-review.mp4",
            "/shoulder-four-clips-ai-review.json",
            "/frame-audit.csv",
            "/playback-map.csv",
        }:
            self.send_error(404)
            return None
        return super().send_head()


if __name__ == "__main__":
    handler = partial(ReviewHandler, directory=str(FOLDER))
    with ThreadingHTTPServer(("127.0.0.1", 8852), handler) as server:
        print("http://127.0.0.1:8852/index.html", flush=True)
        server.serve_forever()

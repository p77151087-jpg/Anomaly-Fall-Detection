"""Local, Validation-only classroom server for the 708-D pure autoencoder."""

import argparse
import threading
import traceback
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path

from scripts.classroom_live.engine import validation_presets
from scripts.classroom_live.server import HERE as SHARED
from scripts.classroom_live.server import Viewer as BaseViewer

from .engine import OUT, Detector, allocate

HERE = Path(__file__).parent


def page(presets):
    groups = []
    for key, label in (("fall", "跌倒"), ("adl", "日常活動")):
        ids = [v for v in presets if v.startswith(key + "-")]
        options = "".join(
            f'<option value="{v}"{" selected" if v == "fall-19" else ""}>UR-FALL　/　{v}</option>'
            for v in ids
        )
        groups.append(
            f'<optgroup data-kind="{key}" label="{label} ({len(ids)})">{options}</optgroup>'
        )
    html = (HERE / "index.html").read_text(encoding="utf8")
    return html.replace("<!-- validation-clips -->", "".join(groups)).encode("utf8")


class LiveServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port=0, device="auto", output=OUT):
        self.device = device
        self.presets = validation_presets()
        self.gate = threading.Lock()
        self.model = None
        self.output = output
        super().__init__(("127.0.0.1", port), Viewer)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = "http://" + self.host

    def get_model(self):
        if self.model is None:
            self.model = Detector(self.device)
        return self.model


class Viewer(BaseViewer):
    """Reuse only the established localhost controls, preview and stream protocol."""

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            self.send_error(403)
            return
        path = self.path.partition("?")[0]
        if path == "/":
            self.reply("text/html; charset=utf-8", page(self.server.presets))
        elif path == "/app.js":
            self.reply("text/javascript; charset=utf-8", (HERE / "app.js").read_bytes())
        elif path == "/style.css":
            self.reply(
                "text/css; charset=utf-8",
                (SHARED / "style.css").read_bytes() + b"\n" + (HERE / "style.css").read_bytes(),
            )
        else:
            super().do_GET()

    def do_POST(self):
        if self.path not in {"/run/" + sid for sid in self.server.presets}:
            self.send_error(404)
            return
        super().do_POST()

    def start_clip(self):
        sid = self.path.split("/")[-1]
        if self.headers.get("Content-Length", "0") != "0" or self.headers.get("Transfer-Encoding"):
            self.send_error(400)
            return
        folder = allocate(self.server.output)
        print("Raw RGB", sid, folder, flush=True)
        self.connection.settimeout(60)
        self.headers_for("application/x-ndjson; charset=utf-8")
        self.emit({"kind": "loading", "run": folder.name})
        try:
            self.server.get_model().run(folder, sid, self.emit)
            print("Completed", sid, folder, flush=True)
        except (ConnectionError, TimeoutError):
            raise
        except Exception as exc:  # noqa: BLE001 - preserve traceback and end the HTTP stream
            with (folder / "error.txt").open("x", encoding="utf8") as f:
                traceback.print_exc(file=f)
            self.emit({"kind": "error", "message": str(exc)[:280], "run": folder.name})
            traceback.print_exc()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8878)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    try:
        server = LiveServer(args.port)
    except OSError:
        if not args.port:
            raise
        server = LiveServer()
    with server:
        print("FallScope | 708-D pure AE | " + server.url + "   (Ctrl+C to stop)", flush=True)
        if not args.no_browser:
            webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

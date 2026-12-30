"""Loopback-only classroom server. Each start sends fresh synchronized frames as newline JSON."""

import argparse
import json
import re
import socket
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .engine import Detector, allocate, preset, read_source, require, thumbnail, validation_presets

HERE = Path(__file__).parent
LIMIT = 256 * 1024 * 1024
EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm", "m4v"}
STATIC = {
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}


def check_name(name):
    stem = Path(name).stem.lower()
    require(
        not re.search(r"(?:^|[^a-z])(?:fall|adl)[-_ ]?\d{1,3}(?:[^0-9]|$)", stem),
        "Use a classroom preset for UR videos",
    )
    ext = Path(name).suffix.lower().lstrip(".")
    require(ext in EXTENSIONS, "Unsupported extension")
    return ext


def classroom_page(presets):
    """Render the exact allowlist used for preview and detection, before the browser starts."""
    groups = []
    for prefix, title in (("fall", "跌倒"), ("adl", "日常活動")):
        ids = [s for s in presets if s.startswith(prefix + "-")]
        options = []
        for sid in ids:
            default = " selected" if sid == "fall-19" else ""
            options.append(f'<option value="{sid}"{default}>UR-FALL　/　{sid}</option>')
        groups.append(
            f'<optgroup data-kind="{prefix}" label="{title} ({len(ids)})">'
            + "".join(options)
            + "</optgroup>"
        )
    html = (HERE / "index.html").read_text(encoding="utf8")
    return html.replace("<!-- validation-clips -->", "".join(groups)).encode("utf8")


class LiveServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port, device):
        self.device = device
        self.presets = validation_presets()
        self.gate = threading.Lock()
        self.model = None
        super().__init__(("127.0.0.1", port), Viewer)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = "http://" + self.host

    def get_model(self):
        if self.model is None:
            self.model = Detector(self.device)
        return self.model


class Viewer(BaseHTTPRequestHandler):
    def headers_for(self, kind, code=200, size=None):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
            "style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'",
        )
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.end_headers()

    def reply(self, kind, data):
        self.headers_for(kind, size=len(data))
        self.wfile.write(data)

    def emit(self, item):
        self.wfile.write(
            (
                json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
            ).encode("utf-8")
        )
        self.wfile.flush()

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            self.send_error(403)
            return
        path = self.path.partition("?")[0]
        if path == "/":
            self.reply("text/html; charset=utf-8", classroom_page(self.server.presets))
        elif path in STATIC:
            name, mime = STATIC[path]
            self.reply(mime + "; charset=utf-8", (HERE / name).read_bytes())
        elif path in ["/preview/" + sid for sid in self.server.presets]:
            source, sync = preset(path.split("/")[-1])
            try:
                first = next(read_source(source, sync_path=sync))
                self.reply("image/jpeg", thumbnail(first.image_bgr))
            except (OSError, ValueError, StopIteration):
                self.send_error(404)
        else:
            self.send_error(404)

    def do_POST(self):
        if (
            self.headers.get("Host") != self.server.host
            or self.headers.get("Origin") != self.server.url
            or self.headers.get("X-Classroom") != "1"
        ):
            self.send_error(403)
            return
        if self.path not in ["/run/" + sid for sid in (*self.server.presets, "local")]:
            self.send_error(404)
            return
        if not self.server.gate.acquire(blocking=False):
            self.send_error(409)
            return
        try:
            self.start_clip()
        except (ConnectionError, TimeoutError):
            print("Browser disconnected. Partial output kept.", flush=True)
        finally:
            self.server.gate.release()

    def start_clip(self):
        from urllib.parse import unquote

        sid = self.path.split("/")[-1]
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if sid == "local":
                ext = check_name(unquote(self.headers.get("X-File", "")))
                require(0 < size <= LIMIT, "Video size")
            else:
                require(size == 0, "Unexpected body")
        except ValueError:
            self.send_error(400)
            return
        folder = allocate()
        print(f"Start {sid} in {folder}", flush=True)
        self.connection.settimeout(60)
        source = None
        if sid == "local":
            source = folder / ("input." + ext)
            with source.open("xb") as fp:
                remaining = size
                while remaining:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ConnectionAbortedError
                    fp.write(chunk)
                    remaining -= len(chunk)
        self.headers_for("application/x-ndjson; charset=utf-8")
        self.emit({"kind": "loading", "run": folder.name})
        try:
            self.server.get_model().run(folder, sid, source, self.emit)
            print(f"Complete {sid} in {folder}", flush=True)
        except (ConnectionError, TimeoutError):
            raise
        except Exception as exc:  # noqa: BLE001 - close a failed stream with a UI error and traceback
            with (folder / "error.txt").open("x", encoding="utf8") as fp:
                traceback.print_exc(file=fp)
            self.emit({"kind": "error", "message": str(exc)[:320], "run": folder.name})
            traceback.print_exc()

    def setup(self):
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8877)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = p.parse_args()
    try:
        app = LiveServer(args.port, args.device)
    except OSError:
        if not args.port:
            raise
        app = LiveServer(0, args.device)
    print("FallScope | " + app.url + "   (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(app.url)
    try:
        app.serve_forever()
    except KeyboardInterrupt:
        print("Classroom server stopped", file=sys.stderr)
    finally:
        app.server_close()


if __name__ == "__main__":
    main()

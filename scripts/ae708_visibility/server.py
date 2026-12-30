"""Serve the sealed 708-D detector and add a separate event record to its viewer."""

import argparse
import webbrowser
from pathlib import Path

from scripts.squared_live import server as original

HERE = Path(__file__).parent
OUT = Path("outputs/ae708-alerts-live")
ASSETS = {"/notice.css": "text/css", "/notice.js": "text/javascript"}


def page(presets):
    base = original.page(presets).decode("utf8")
    # Preserve the control IDs used by the sealed viewer. The inline SVG
    # symbols otherwise shadow the speed selector and dialog close button.
    for name in ("speed", "close"):
        base = base.replace(f'<symbol id="{name}"', f'<symbol id="icon-{name}"').replace(
            f'<use href="#{name}"', f'<use href="#icon-{name}"'
        )
    notice = (HERE / "notice.html").read_text(encoding="utf8")
    toolbar = '<div class="transport">'
    if base.count(toolbar) != 1 or base.count("</head>") != 1:
        raise ValueError("Unsupported classroom page")
    return (
        base.replace(toolbar, notice + toolbar)
        .replace(
            "</head>",
            '<link rel="stylesheet" href="/notice.css">\n'
            '<script src="/notice.js" defer></script>\n</head>',
        )
        .encode("utf8")
    )


class Viewer(original.Viewer):
    """Inherit the original validation, local-only POST gate and raw detection stream."""

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            self.send_error(403)
            return
        path = self.path.partition("?")[0]
        if path == "/":
            self.reply("text/html; charset=utf-8", page(self.server.presets))
        elif path in ASSETS:
            self.reply(ASSETS[path] + "; charset=utf-8", (HERE / path[1:]).read_bytes())
        else:
            super().do_GET()


class LiveServer(original.LiveServer):
    def __init__(self, port=0, device="auto", output=OUT):
        super().__init__(port, device, output)
        self.RequestHandlerClass = Viewer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8879)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    try:
        app = LiveServer(args.port)
    except OSError:
        if not args.port:
            raise
        app = LiveServer()
    with app:
        print(f"FallScope | 708-D AE · Event review | {app.url}  (Ctrl+C to stop)", flush=True)
        if not args.no_browser:
            webbrowser.open(app.url)
        try:
            app.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

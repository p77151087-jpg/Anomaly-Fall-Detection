"""End-to-end UI regression for the 23 Validation clips. New recordings only."""

import argparse
import json
import re
import threading
import time
from pathlib import Path

import numpy as np

from fall_detect.io_utils import read_json, sha256
from scripts.classroom_live.engine import require, validation_presets
from scripts.predictive_ae.protocol import hashes, read, table, verify_files

from .engine import DELIVERY, PIN, TAU, exp
from .server import LiveServer

# Observe the rendered controls once per painted time step, without touching application state.
OBSERVER = """
() => {
    const node = s => document.querySelector(s);
    const text = s => node(s).textContent;
    window.displaySamples = [];
    new MutationObserver(() => {
        if (!document.body.classList.contains('busy') || !node('#wait').hidden) return;
        const visible = getComputedStyle(node('#alert')).display !== 'none';
        window.displaySamples.push([text('#position'),text('#time'),node('#right').dataset.state,
            visible,text('#ae strong'),text('#ae .meta b'),text('#frameNo'),text('#trackNo'),
            text('#quality strong'),text('#rate'),text('#ae .meter b'),text('#total'),
            node('#ae').classList.contains('hot'),
            getComputedStyle(node('#right'),'::after').borderTopWidth,
            node('#jointBar').querySelectorAll('.ok').length]);
    }).observe(node('#position'), {childList:true});
}
"""
CANVAS = """
() => {
    const px = id => {
        const c = document.getElementById(id);
        return c.getContext('2d').getImageData(0,0,c.width,c.height).data;
    };
    const left=px('raw'),right=px('pose');
    let color=0, overlay=0;
    for(let i=0;i<left.length;i+=4){
        if(left[i]+left[i+1]+left[i+2]>60) color++;
        if(left[i]!==right[i]||left[i+1]!==right[i+1]||left[i+2]!==right[i+2]) overlay++;
    }
    return [color,overlay];
}
"""


def write(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)


def exercise(page, sid, folder, lang):
    from playwright.sync_api import expect

    page.click("#" + lang)
    # The browser can reuse an already decoded preview when reselecting the default.
    preview = page.request.get(page.url + "preview/" + sid)
    require(preview.ok and preview.headers["content-type"] == "image/jpeg", "preview response")
    page.select_option("#source", value=sid)
    for _ in range(100):
        if page.evaluate(CANVAS)[0] > 500:
            break
        page.wait_for_timeout(50)
    else:
        raise ValueError("Missing preview")
    require(
        page.input_value("#source") == sid
        and page.is_hidden("#alert")
        and page.inner_text("#total") == "0"
        and page.inner_text("#rate") == "—"
        and not page.inner_text("#receipt")
        and page.is_visible("#wait"),
        "stale display",
    )
    page.evaluate("() => { window.displaySamples = [] }")
    began = time.perf_counter()
    page.click("#start")
    page.locator("body.done, #error:not([hidden])").first.wait_for(state="attached", timeout=180000)
    browser_seconds = time.perf_counter() - began
    require(page.is_hidden("#error"), sid + " " + page.inner_text("#error"))
    expect(page.locator("#start")).to_be_enabled()
    expect(page.locator("#wait")).to_be_hidden()
    page.evaluate("() => new Promise(ok => requestAnimationFrame(() => requestAnimationFrame(ok)))")
    receipt = page.text_content("#receipt")
    match = re.match(
        re.escape((folder.parent / "sessions").as_posix()) + r"/(\d{8}-\d{6}-[0-9a-f]{10})\n",
        receipt,
    )
    require(match is not None, "missing receipt")
    name = match[1]
    saved = folder.parent / "sessions" / name
    meta = read_json(saved / "summary.json")
    ticks = read_json(saved / "timeline.json")
    require(
        meta["sid"] == sid
        and meta["run"] == name
        and meta["input_kind"] == "raw_rgb_sequence"
        and not meta["previous_features_used"],
        "source",
    )
    rendered = page.evaluate("() => window.displaySamples")
    write(folder / (sid + "-display.json"), rendered)
    require(
        len(rendered) == len(ticks) == meta["samples"], ("stream size", len(rendered), len(ticks))
    )
    n = 0
    for tick, ui in zip(ticks, rendered, strict=True):
        i = tick["i"]
        require(
            ui[0] == f"{i + 1} / {len(ticks)}"
            and ui[1] == f"{tick['ms'] / 1000:.3f} s"
            and ui[2] == tick["state"]
            and ui[3] == bool(tick["visible"]),
            ("UI", i, ui),
        )
        n += len(tick["events"])
        require(
            ui[8] == ("—" if tick["joints"] is None else f"{tick['joints']} / 13")
            and ui[14] == (tick["joints"] or 0),
            ("pose quality", ui),
        )
        require(
            ui[9] == "—" if tick["decoded"] < 3 else abs(float(ui[9]) - tick["fps"]) <= 0.00501,
            ("fps", ui),
        )
        require(
            ui[10] == f"{TAU:.7f}"
            and ui[11] == str(n)
            and ui[12] == bool(tick["visible"])
            and (ui[13] == "4px") == ui[3],
            ("alert presentation", ui),
        )
        for key, shown in zip(("k3", "raw"), ui[4:6], strict=True):
            v = tick[key]
            require(
                (shown == "—" if v is None else abs(float(shown) - v) < 5.01e-8), ("K3", key, i)
            )
        if tick["source"] is not None:
            require(ui[6].endswith("#" + str(tick["source"])), ("source", ui))
        require(
            ui[7] == "" if tick["track"] is None else ui[7].endswith("#" + str(tick["track"])),
            ("track", ui),
        )
    require(
        int(page.inner_text("#total"))
        == len(meta["events"])
        == page.locator("#entries button").count(),
        "event history",
    )
    require(abs(float(page.inner_text("#rate")) - meta["fps"]) < 0.00501, "FPS")
    reviewed = int(page.input_value("#seek"))
    if meta["visible"]:
        require(reviewed == meta["visible"][0] and page.is_visible("#alert"), "first visible")
    else:
        require(page.is_hidden("#alert"), "hidden")
    image = page.evaluate(CANVAS)
    require(
        image[0] > 500 and (image[1] > 0) == bool(ticks[reviewed]["poses"]), ("side by side", image)
    )
    require(
        page.locator("#ae").is_visible()
        and page.locator("#quality").is_visible()
        and not page.locator("#shoulder").count(),
        "wrong method",
    )
    require(
        page.evaluate(
            "document.body.scrollWidth<=innerWidth && document.querySelector('#history').getBoundingClientRect().bottom<=innerHeight"
        ),
        "desktop overflow",
    )
    if meta["events"] and not meta["visible"]:
        require(
            reviewed == round(meta["events"][0]["confirmed_start_ms"] * 30 / 1000)
            and page.is_visible("#entries button.masked"),
            "Hidden alert review",
        )
    shot = folder / (sid + ".png")
    with shot.open("xb") as f:
        f.write(page.screenshot(full_page=True))
    # Moving the timeline must not perform another inference or retain a red badge.
    page.locator("#seek").evaluate("(e) => {e.value=0;e.dispatchEvent(new Event('input'))}")
    expect(page.locator("#position")).to_have_text("1 / " + str(len(ticks)))
    require(page.is_hidden("#alert"), "scrub to first")
    for j, e in enumerate(
        sorted(meta["events"], key=lambda r: (r["confirmed_start_ms"], r["track_id"]))
    ):
        entry = page.locator("#entries button").nth(j)
        require(
            entry.locator("b").inner_text() == f"{e['confirmed_start_ms'] / 1000:.3f} s"
            and entry.locator("span").inner_text().endswith("#" + str(e["track_id"])),
            "Event text",
        )
        entry.click()
        event = round(e["confirmed_start_ms"] * 30 / 1000)
        expect(page.locator("#position")).to_have_text(f"{event + 1} / {len(ticks)}")
        require(page.is_visible("#alert") == bool(ticks[event]["visible"]), "event visibility")
    require(page.text_content("#receipt") == receipt, "review changed receipt")
    report = {
        "sid": sid,
        "browser_seconds": browser_seconds,
        "run": name,
        "language": lang,
        "receipt": receipt,
        "streamed": len(rendered),
        "review_index": reviewed,
        "preview_ok": True,
        "review_pixels": image,
        "display_sha256": sha256(folder / (sid + "-display.json")),
        "screenshot_sha256": sha256(shot),
        "summary_sha256": sha256(saved / "summary.json"),
    }
    report["parity"] = parity(saved, sid)
    write(folder / (sid + ".json"), report)
    print(
        "PASS",
        sid,
        name,
        len(ticks),
        round(meta["fps"], 2),
        "fps",
        len(meta["events"]),
        "events",
        flush=True,
    )


def parity(saved, sid):
    """Post-inference gate, isolated from the serving model."""
    frozen = exp.RUN / "raw-validation" / sid
    with np.load(saved / "vectors.npz", allow_pickle=False) as f:
        x = f["x"]
    old = np.load(frozen / "features.npy", allow_pickle=False)
    require(x.shape[1] == 708 and np.array_equal(x, old, equal_nan=True), ("feature mismatch", sid))
    diff = 0.0
    for row, b in zip(table(saved / "windows.csv"), table(frozen / "windows.csv"), strict=True):
        for key in b:
            if key in ("raw_score", "event_score") and b[key]:
                delta = abs(float(row[key]) - float(b[key]))
                require(
                    delta <= 1e-5 and (float(row[key]) > TAU) == (float(b[key]) > TAU),
                    (key, sid, delta),
                )
                diff = max(diff, delta)
            else:
                require(row[key] == b[key], (sid, key, row, b))
    for t, b in zip(read_json(saved / "timeline.json"), table(frozen / "display.csv"), strict=True):
        require(
            sorted(t["visible"]) == sorted(map(int, b["visible_tracks"].split()))
            and str(t["source"] or "") == b["source"]
            and t["ms"] == float(b["ms"]),
            ("display", sid, t["i"]),
        )
    for row, b in zip(
        read_json(saved / "summary.json")["events"], read_json(frozen / "events.json"), strict=True
    ):
        require(
            all(abs(row[k] - b[k]) <= 1e-5 if k == "peak_score" else row[k] == b[k] for k in b),
            ("event", sid),
        )
    return {"features": len(x), "max_abs": diff}


def lock(folder, order):
    require(sha256(DELIVERY) == PIN, "Manifest changed")
    old = read(DELIVERY)
    prev = exp.RUN / "lock.json"
    require(sha256(prev) == old[prev.as_posix()], "Frozen lock")
    protected = old | read(prev)["protected"] | {DELIVERY.as_posix(): PIN}
    verify_files(protected)
    scripts = list(Path("scripts/squared_live").glob("*.py")) + [
        Path("scripts/squared_live") / k for k in ("index.html", "app.js", "style.css")
    ]
    scripts.extend(
        Path(k)
        for k in (
            "Classroom-AE708.cmd",
            "docs/classroom-squared-20261222-plan.md",
            "tests/test_squared_live.py",
        )
    )
    write(
        folder / "start.json",
        {
            "protected": protected,
            "code": hashes(scripts),
            "order": order,
            "pilot": order[:2],
            "device": "cuda",
            "threshold": TAU,
            "split": "validation",
        },
    )


def main():
    from playwright.sync_api import sync_playwright

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--channel", default="chrome")
    args = ap.parse_args()
    base = args.folder
    require(
        not base.is_absolute()
        and ".." not in base.parts
        and base.parts[0] == "outputs"
        and len(base.parts) >= 2,
        "New output only",
    )
    folder = base / "browser"
    valid = validation_presets()
    order = ["fall-19", "adl-35"] + [sid for sid in valid if sid not in ("fall-19", "adl-35")]
    base.mkdir(exist_ok=False, parents=True)
    lock(base, order)
    folder.mkdir()
    with LiveServer(0, "cuda", base / "sessions") as app, sync_playwright() as pw:
        thread = threading.Thread(target=app.serve_forever, daemon=True)
        thread.start()
        try:
            browser = pw.chromium.launch(
                channel=args.channel, headless=True, args=["--disable-gpu", "--no-first-run"]
            )
            page = browser.new_page(viewport={"width": 1366, "height": 768})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(app.url, wait_until="networkidle")
            page.evaluate(OBSERVER)
            menu = page.locator("#source option").evaluate_all("opts => opts.map(o=>o.value)")
            require(len(menu) == len(set(menu)) == 23 and set(menu) == set(valid), "menu")
            require(page.input_value("#source") == "fall-19", "default")
            languages = {}
            for lang in ("zh", "en"):
                page.click("#" + lang)
                languages[lang] = page.locator("#source optgroup").evaluate_all(
                    "g=>g.map(x=>[x.label,x.children.length])"
                )
                require([v[1] for v in languages[lang]] == [15, 8], "menu groups")
            write(
                folder / "menu.json",
                {"ids": menu, "groups": languages, "version": browser.version, "order": order},
            )
            print("Validated menu", languages, flush=True)
            for i, sid in enumerate(order):
                exercise(page, sid, folder, "en" if i % 2 == 0 else "zh")
                require(not errors, errors)
                if i == 1:
                    first, normal = (read(folder / (s + ".json")) for s in order[:2])
                    pos, neg = (
                        read(base / "sessions" / a["run"] / "summary.json") for a in (first, normal)
                    )
                    require(
                        pos["visible"] == [49, 50, 51]
                        and len(pos["events"]) == 1
                        and not neg["events"]
                        and not neg["visible"],
                        "Pilot gate",
                    )
                    write(base / "pilot.json", {"gate": "pass", "results": [first, normal]})
                    print("Pilot passed. Proceed to remaining 21.", flush=True)
            browser.close()
            pins = read(base / "start.json")
            verify_files(pins["protected"])
            verify_files(pins["code"])
            write(base / "complete.json", hashes(p for p in base.rglob("*") if p.is_file()))
            print("Completed browser runs", len(order), flush=True)
        finally:
            app.shutdown()
            thread.join()


if __name__ == "__main__":
    main()

"""End-to-end UI regression for the 23 Validation clips. New recordings only."""

import argparse
import json
import re
import threading
from pathlib import Path

from fall_detect.io_utils import read_json, sha256

from .engine import OUT, RUN, require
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
            visible,text('#wide strong'),text('#shoulder strong'),text('#frameNo'),text('#trackNo')]);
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
    page.click("#start")
    page.locator("body.done, #error:not([hidden])").first.wait_for(state="attached", timeout=180000)
    require(page.is_hidden("#error"), sid + " " + page.inner_text("#error"))
    expect(page.locator("#start")).to_be_enabled()
    expect(page.locator("#wait")).to_be_hidden()
    page.evaluate("() => new Promise(ok => requestAnimationFrame(() => requestAnimationFrame(ok)))")
    receipt = page.text_content("#receipt")
    match = re.match(r"outputs/classroom-live/(\d{8}-\d{6}-[0-9a-f]{10})\n", receipt)
    require(match is not None, "missing receipt")
    name = match[1]
    saved = OUT / name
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
    for tick, ui in zip(ticks, rendered, strict=True):
        i = tick["i"]
        require(
            ui[0] == f"{i + 1} / {len(ticks)}"
            and ui[1] == f"{tick['ms'] / 1000:.3f} s"
            and ui[2] == tick["state"]
            and ui[3] == bool(tick["visible"]),
            ("UI", i, ui),
        )
        for key, read in zip(("wide_k3", "shoulder_k3"), ui[4:6], strict=True):
            v = tick[key]
            require((read == "—" if v is None else abs(float(read) - v) < 5.01e-8), ("K3", key, i))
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
    require(image[0] > 500 and image[1] > 0, ("side by side", image))
    shot = folder / (sid + ".png")
    with shot.open("xb") as f:
        f.write(page.screenshot(full_page=True))
    # Moving the timeline must not perform another inference or retain a red badge.
    page.locator("#seek").evaluate("(e) => {e.value=0;e.dispatchEvent(new Event('input'))}")
    expect(page.locator("#position")).to_have_text("1 / " + str(len(ticks)))
    require(page.is_hidden("#alert"), "scrub to first")
    if meta["events"]:
        page.locator("#entries button").first.click()
        event = round(meta["events"][0]["confirmed_start_ms"] * 30 / 1000)
        expect(page.locator("#position")).to_have_text(f"{event + 1} / {len(ticks)}")
        require(page.is_visible("#alert") == bool(ticks[event]["visible"]), "event visibility")
    require(page.text_content("#receipt") == receipt, "review changed receipt")
    report = {
        "sid": sid,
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


def main():
    from playwright.sync_api import sync_playwright

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--channel", default="chrome")
    ap.add_argument("--only", nargs="+")
    args = ap.parse_args()
    folder = args.folder
    manifest = read_json(RUN / "split-manifest.json")
    valid = [r["sequence_id"] for r in manifest["sequences"] if r["split"] == "validation"]
    require(len(valid) == len(set(valid)) == 23, "split")
    order = args.only or ["fall-19", "adl-35"] + sorted(set(valid) - {"fall-19", "adl-35"})
    require(set(order) <= set(valid) and len(set(order)) == len(order), "validation only")
    folder.mkdir(exist_ok=False, parents=True)
    with LiveServer(0, "cuda") as app, sync_playwright() as pw:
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
            browser.close()
            print("Completed browser runs", len(order), flush=True)
        finally:
            app.shutdown()
            thread.join()


if __name__ == "__main__":
    main()

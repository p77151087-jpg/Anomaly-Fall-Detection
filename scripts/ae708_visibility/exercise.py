"""Browser checks. Offline interaction checks and fresh RGB validation are disjoint."""

import argparse
import base64
import json
import threading
from pathlib import Path

from fall_detect.io_utils import sha256
from scripts.predictive_ae.protocol import check, hashes, read, verify_files
from scripts.squared_live.exercise import OBSERVER, exercise, write

from .server import LiveServer

PREV = "classroom-squared-20261222-001"
OLD = Path("outputs") / PREV / "batch-01"
PIN = Path("docs/validation") / PREV / "delivery.json"
DIGEST = "96346b539c7a3ce2662cfdc0de626210a2c737d01df1817d53f65dd70398331f"
FOCUS = ("fall-30", "fall-18", "fall-19")
PILOT = (*FOCUS, "adl-35")
PROBE = """
() => {
  const el=id=>document.getElementById(id);
  const bar=el('notice');
  const snapshot=()=>{
    const stamp=el('eventTime');
    return {position:el('position').textContent,
      state:bar.dataset.status, onset:bar.dataset.onset ?? null,
      track:bar.dataset.track ?? null, visible:bar.dataset.overlayAtOnset ?? null,
      stamp:stamp.textContent, title:el('noticeTitle').innerText,
      detail:el('eventDetail').innerText,
      displayed:stamp.getBoundingClientRect().width>0 && bar.getBoundingClientRect().bottom<=innerHeight,
      red:getComputedStyle(el('alert')).display!=='none',
      slow:el('slowReview').getBoundingClientRect().width>0,
      clock:performance.now()};
  };
  window.readNotice=snapshot;
  window.states=[];
  window.slowSteps=[];
  new MutationObserver(()=>{
    if (document.body.classList.contains('busy') && el('wait').hidden) window.states.push(snapshot());
    if (window.observeReview) window.slowSteps.push(snapshot());
  }).observe(el('position'),{childList:true});
}
"""


def shot(page, path):
    with path.open("xb") as f:
        f.write(page.screenshot(full_page=True))


def move(page, i):
    page.locator("#seek").evaluate("(e,i)=>{e.value=i;e.dispatchEvent(new Event('input'))}", i)
    page.wait_for_function(
        "i=>Number(document.querySelector('#position').textContent.split('/')[0])===i+1", arg=i
    )


def screenshot_layout(page, folder, sid):
    for lang in ("zh", "en"):
        page.click("#" + lang)
        for width, height in ((1366, 768), (1280, 720), (1024, 768), (390, 844)):
            page.set_viewport_size({"width": width, "height": height})
            result = page.evaluate("""() => {
                const b=id=>document.getElementById(id).getBoundingClientRect();
                return [document.body.scrollWidth<=innerWidth, b('notice').top>=b('right').bottom-0.1,
                        b('notice').bottom<=b('seek').top, b('eventRecord').right<=b('notice').right+0.1,
                        innerWidth<861 || b('history').bottom<=innerHeight,
                        b('notice').bottom<=innerHeight];
            }""")
            check(all(result), (sid, lang, width, result))
            if sid == "fall-30" or (width == 1366 and lang == "zh"):
                shot(page, folder / f"{sid}-{lang}-{width}.png")
    page.set_viewport_size({"width": 1366, "height": 768})


def slow(page, folder, sid, event_id, at, total, overlay):
    speed = page.input_value("#speed")
    page.evaluate("() => { window.slowSteps=[]; window.observeReview=true; }")
    page.click("#slowReview")
    page.wait_for_selector('#notice[data-status="lead"]', timeout=3000)
    check(page.input_value("#speed") == "0.25", "speed during event review")
    page.wait_for_selector('#notice[data-status="recorded"]', timeout=7500)
    check(page.input_value("#speed") == speed, "restore speed")
    page.evaluate("window.observeReview=false")
    page.wait_for_timeout(2200 if sid in FOCUS else 450)
    paused = page.evaluate("window.readNotice()")
    log = page.evaluate("window.slowSteps")
    check(
        paused["position"] == f"{at + 1} / {total}"
        and paused["onset"] == str(at)
        and paused["red"] == overlay
        and paused["displayed"]
        and paused["slow"],
        (sid, paused),
    )
    indices = [int(a["position"].split("/")[0]) - 1 for a in log]
    check(indices == list(range(max(0, at - 24), at + 1)), (sid, "slow review", indices))
    elapsed = log[-1]["clock"] - log[0]["clock"]
    check(2800 <= elapsed <= 5900 and all(not s["displayed"] for s in log[:-1]), (sid, elapsed))
    write(
        folder / f"{sid}-review-{event_id}.json",
        {"samples": log, "paused": paused, "duration_ms": elapsed, "restored_speed": speed},
    )


def check_history(page, sid, ticks, folder, offline):
    events = [e for t in ticks for e in t["events"]]
    total = len(ticks)
    move(page, 0)
    seen = page.evaluate("window.readNotice()")
    check(
        seen["state"] == "idle" and not seen["stamp"] and not seen["red"] and not seen["slow"],
        (sid, seen),
    )
    if not events:
        check(not page.locator("#entries button").count(), sid)
        return
    for n, e in enumerate(events):
        at = e["i"]
        entry = page.locator("#entries button").nth(n)
        entry.click()
        page.wait_for_function(
            "i=>document.getElementById('notice').dataset.onset===String(i)", arg=at
        )
        start = page.evaluate("window.readNotice()")
        check(
            start["track"] == str(e["track"])
            and start["red"] == bool(ticks[at]["visible"])
            and start["slow"]
            and start["displayed"],
            (sid, start),
        )
        if sid in FOCUS or sid == "fall-09":
            slow(page, folder, sid, n, at, total, bool(ticks[at]["visible"]))
        if sid in FOCUS:
            move(page, total - 1)
            last = page.evaluate("window.readNotice()")
            check(last["onset"] == str(at) and not last["red"] and last["displayed"], (sid, last))
            shot(page, folder / f"{sid}-tail.png")
            if offline:
                page.select_option("#speed", "0.5")
                page.click("#slowReview")
                page.wait_for_selector('#notice[data-status="lead"]')
                page.click("#slowReview")
                page.wait_for_timeout(220)
                check(page.input_value("#speed") == "0.5", "speed after cancel")
                check(page.locator("#notice").get_attribute("data-status") != "lead", "cancel")
            move(page, at - 1)
            check(not page.evaluate("window.readNotice().displayed"), "notice before onset")
            entry.click()
            page.wait_for_function(
                "i=>document.getElementById('notice').dataset.onset===String(i)", arg=at
            )
            if offline:
                screenshot_layout(page, folder, sid)


def check_states(sid, ticks, states):
    check(len(ticks) == len(states), (sid, len(ticks), len(states)))
    latest = None
    for t, s in zip(ticks, states, strict=True):
        if t["events"]:
            latest = t["events"][-1]
        check(
            s["position"] == f"{t['i'] + 1} / {len(ticks)}" and s["red"] == bool(t["visible"]),
            (sid, t["i"], s),
        )
        if latest is None:
            check(not s["displayed"] and s["state"] == "idle" and not s["stamp"], (sid, t["i"], s))
        else:
            at, track = latest["i"], latest["track"]
            ref = ticks[at]
            n = next(p["count"] for p in ref["counts"] if p["id"] == track)
            check(
                s["displayed"]
                and s["state"] == "recorded"
                and s["track"] == str(track)
                and s["stamp"] == f"{ref['ms'] / 1000:.3f} s"
                and s["onset"] == str(at)
                and s["visible"] == str(track in ref["visible"]).lower()
                and f"{n}/13" in s["detail"],
                (sid, t["i"], s),
            )


def old_session(sid):
    return OLD / "sessions" / read(OLD / "browser" / f"{sid}.json")["run"]


def offline_case(page, sid, folder):
    # A browser fixture for presentation checks only. Never installed in the live server.
    p = old_session(sid)
    ticks = read(p / "timeline.json")
    meta = read(p / "summary.json")

    def send(route):
        stream = [{"kind": "ready", **meta}]
        for t in ticks:
            jpg = (p / "frames" / f"{t['i']:05d}.jpg").read_bytes()
            stream.append({"kind": "frame", **t, "jpg": base64.b64encode(jpg).decode("ascii")})
        stream.append({"kind": "done", **meta, "events": len(meta["events"])})
        route.fulfill(
            content_type="application/x-ndjson", body="".join(json.dumps(s) + "\n" for s in stream)
        )

    page.route("**/run/" + sid, send, times=1)
    page.select_option("#source", sid)
    check(
        page.evaluate("window.readNotice().state==='idle' && !window.readNotice().stamp"), "reset"
    )
    page.click("#start")
    page.wait_for_selector("body.done, #error:not([hidden])", timeout=30000)
    check(page.is_hidden("#error"), page.inner_text("#error"))
    return ticks


def run(base, offline):
    from playwright.sync_api import sync_playwright

    check(
        not base.is_absolute()
        and base.parts[0] == "outputs"
        and ".." not in base.parts
        and len(base.parts) >= 2,
        "output path",
    )
    base.mkdir(parents=True, exist_ok=False)
    check(sha256(PIN) == DIGEST, "old delivery")
    sealed = read(PIN)
    verify_files(sealed)
    original = read(OLD / "start.json")
    verify_files(original["protected"])
    pins = hashes(
        [k for k in Path("scripts/ae708_visibility").glob("*") if k.is_file()]
        + [
            Path("Classroom-AE708-Alerts.cmd"),
            Path("docs/ae708-visibility-20261222-plan.md"),
            Path("tests/test_ae708_visibility.py"),
        ]
    )
    folder = base / "browser"
    folder.mkdir()
    order = list(PILOT) + ["fall-09"]
    if not offline:
        order.extend(s for s in original["order"] if s not in order)
    write(
        base / "start.json",
        {
            "mode": "fixture" if offline else "raw_rgb",
            "order": order,
            "code": pins,
            "old_delivery": DIGEST,
            "old_complete": sha256(OLD / "complete.json"),
        },
    )
    with LiveServer(0, "cuda", base / "sessions") as app, sync_playwright() as pw:
        check(
            set(order) <= set(app.presets) and (offline or len(set(order)) == len(order) == 23),
            "Validation only",
        )
        thread = threading.Thread(target=app.serve_forever, daemon=True)
        thread.start()
        try:
            browser = pw.chromium.launch(
                channel="chrome", headless=True, args=["--disable-gpu", "--no-first-run"]
            )
            page = browser.new_page(viewport={"width": 1366, "height": 768})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(app.url, wait_until="networkidle")
            page.evaluate(OBSERVER)
            page.evaluate(PROBE)
            page.click("#help")
            check(page.is_visible("#modal"), "help dialog")
            page.click("#close")
            check(page.is_hidden("#modal"), "close help dialog")
            ids = page.locator("#source option").evaluate_all("opts=>opts.map(o=>o.value)")
            check(list(app.presets) == ids and len(ids) == 23, "menu")
            write(folder / "menu.json", {"ids": ids, "order": order, "version": browser.version})
            for i, sid in enumerate(order):
                lang = "zh" if i % 2 == 0 else "en"
                page.click("#" + lang)
                page.evaluate("window.states=[]")
                if offline:
                    ticks = offline_case(page, sid, folder)
                    check(app.model is None, "fixture must not execute detector")
                else:
                    exercise(page, sid, folder, lang)
                    current = base / "sessions" / read(folder / (sid + ".json"))["run"]
                    ticks = read(current / "timeline.json")
                    for key in ["windows.csv", "events.csv", "poses.json"]:
                        check(
                            sha256(current / key) == sha256(old_session(sid) / key),
                            ("exact parity", key, sid),
                        )
                states = page.evaluate("window.states")
                write(folder / f"{sid}-notice.json", states)
                check_states(sid, ticks, states)
                check_history(page, sid, ticks, folder, offline)
                check(not errors, errors)
                print("Event record PASS", sid, len(ticks), flush=True)
                if i == 3:
                    write(base / "pilot.json", {"gate": "pass", "ids": list(PILOT)})
            if not offline:
                check(
                    len(list((base / "sessions").iterdir())) == 23,
                    "unexpected additional inference",
                )
            browser.close()
            verify_files(pins)
            verify_files(sealed)
            write(base / "complete.json", hashes(f for f in base.rglob("*") if f.is_file()))
            print("Verified", len(order), "clips", flush=True)
        finally:
            app.shutdown()
            thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fixture", action="store_true")
    options = parser.parse_args()
    run(options.folder, options.fixture)

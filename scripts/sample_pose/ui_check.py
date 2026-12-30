"""Optional offline QA of the generated page with a disposable Chromium context."""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

from scripts.predictive_ae.protocol import check, save

from .protocol import DOC, IDS, OUT


def exercise(target):
    check(target.parent == DOC and target.name.startswith("viewer-"), "Use a new viewer-* name")
    target.mkdir(exist_ok=False)
    errors = []
    checks = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path="C:/Program Files/Google/Chrome/Application/chrome.exe",
            headless=True,
            args=["--disable-background-networking"],
        )
        page = browser.new_page(viewport={"width": 1536, "height": 1050}, offline=True)
        page.set_default_timeout(4000)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("requestfailed", lambda r: errors.append(str(r.url)))
        page.goto((OUT / "comparison/index.html").resolve().as_uri())
        page.wait_for_selector('body[data-position="fall-19-47-strict"]')
        for sid in IDS:
            page.get_by_role("button", name=sid, exact=True).click()
            page.wait_for_selector(f'body[data-position^="{sid}-"]')
            for mode in ["strict", "inspect", "upstream"]:
                page.select_option("#mode", mode)
                page.wait_for_selector(f'body[data-position$="-{mode}"]')
                if sid == "fall-19" and mode == "strict":
                    page.screenshot(path=str(target / "desktop.png"), full_page=True)
                checks.append(
                    [
                        sid,
                        mode,
                        page.locator("#lm").inner_text(),
                        page.locator("#cs").inner_text(),
                        page.locator("#ss").inner_text(),
                    ]
                )
            page.select_option("#mode", "strict")
            page.click("#next")
            page.click("#prev")
        page.get_by_role("button", name="fall-19", exact=True).click()
        page.get_by_role("button", name="第 52 幀", exact=True).click()
        page.wait_for_selector('body[data-position="fall-19-52-strict"]')
        check("7/13" in page.inner_text("#cs") and "13/13" in page.inner_text("#ss"), "Frame 52")
        page.click("#next")
        page.wait_for_selector('body[data-position="fall-19-53-strict"]')
        check("4/13" in page.inner_text("#cs") and "0/13" in page.inner_text("#ss"), "Frame 53")
        page.click("#boxes")
        page.click("#human")
        page.evaluate("""() => {
            window.seen = [];
            new MutationObserver(() => {
                window.seen.push(document.body.dataset.position);
                if (window.seen.includes('fall-19-56-strict')) document.body.dataset.reached='56';
            })
               .observe(document.body, {attributes:true, attributeFilter:['data-position']});
        }""")
        page.click("#play")
        page.wait_for_selector('body[data-reached="56"]')
        page.click("#play")
        played = page.evaluate("window.seen")
        check(all(f"fall-19-{i}-strict" in played for i in (54, 55, 56)), "Playback skipped")
        print("Playback", played)
        page.set_viewport_size({"width": 390, "height": 840})
        page.get_by_role("button", name="第 64 幀", exact=True).click()
        page.wait_for_selector('body[data-position="fall-19-64-strict"]')
        page.select_option("#mode", "upstream")
        page.wait_for_selector('body[data-position="fall-19-64-upstream"]')
        page.screenshot(path=str(target / "mobile.png"), full_page=True)
        check(page.evaluate("document.documentElement.scrollWidth<=innerWidth"), "Mobile overflow")
        browser.close()
    check(not errors, str(errors))
    save(
        target / "checks.json",
        {"views": checks, "playback": True, "mobile": True, "errors": errors},
    )
    print(len(checks), "modes, playback, manual frame stepping, mobile OK")


if __name__ == "__main__":
    exercise(DOC / Path(sys.argv[1]))

"""Plot raw-frame quality and causal endpoints on a shared source-time axis within each clip."""

from pathlib import Path

from PIL import Image, ImageDraw

from scripts.predictive_ae.protocol import read, table, verify_files

from .gallery import INK, LIGHT, MUTED, text
from .protocol import IDS, OUT

TEAL = (72, 216, 185)
YELLOW = (246, 182, 96)
RED = (234, 108, 116)
BLUE = (107, 156, 240)
GAP = (60, 77, 98)
CARD = (18, 35, 51)
DETAIL = (130, 167, 196)
WIDTH = 1660
LEFT = 300
RIGHT = 1390


def fill(d, x, y, w, h, color):
    d.rectangle((x, y, x + w - 1, y + h - 1), fill=color)


def plot():
    verify_files(read(OUT / "measure.json")["files"])
    source = table(OUT / "frames.csv")
    ticks = table(OUT / "endpoints.csv")
    totals = table(OUT / "clips.csv")
    page = Image.new("RGB", (WIDTH, 1490), INK)
    d = ImageDraw.Draw(page)
    text(d, 38, 26, "六支 Validation 的骨架品質與窗口覆蓋", 36)
    text(d, 1620, 31, "現行   510 / 620       Sample 還原   549 / 620", 25, TEAL, anchor="rt")
    text(
        d,
        40,
        87,
        "每支影片從 0 秒至最後原幀，兩版共用相同時間軸。上條看原幀，下條看 30 Hz 窗口。",
        22,
        MUTED,
        False,
    )
    for x, label, color in [
        (42, "原幀良好", TEAL),
        (246, "信心不足", YELLOW),
        (459, "無確認骨架", RED),
        (798, "合法窗口", BLUE),
        (1028, "無效窗口", GAP),
        (1267, "暖機（無排程）", INK),
    ]:
        d.rectangle((x, 138, x + 26, 155), fill=color, outline=DETAIL if color == INK else None)
        text(d, x + 40, 137, label, 19, LIGHT, False)
    for j, sid in enumerate(IDS):
        y = 181 + 201 * j
        fill(d, 24, y, 1612, 188, CARD)
        rows = [v for v in totals if v["sid"] == sid and v["arm"] in ("current", "sample")]
        gain = int(rows[1]["valid"]) - int(rows[0]["valid"])
        text(d, 45, y + 14, sid, 26)
        text(d, 45, y + 67, "合法窗口", 17, MUTED)
        text(
            d,
            45,
            y + 102,
            f"{gain:+d}" if gain else "持平",
            27,
            TEAL if gain > 0 else RED if gain < 0 else LIGHT,
        )
        text(d, 1612, y + 15, "良好幀　/　合法窗", 18, MUTED, anchor="rt")
        for h, stat in enumerate(rows):

            def matching(arr, arm=stat["arm"], key=sid):
                return [v for v in arr if v["sid"] == key and v["arm"] == arm]

            f = matching(source)
            w = matching(ticks)
            ms = float(f[-1]["ms"])
            base = y + 49 + 67 * h
            gap = (RIGHT - LEFT) / ms
            text(d, LEFT - 15, base + 9, ["現行", "還原"][h], 21, LIGHT, anchor="rt")
            for values, pos, raw in [(f, base, True), (w, base + 24, False)]:
                fill(d, LEFT, pos, RIGHT - LEFT, 19, INK)
                step = float(values[1]["ms"]) - float(values[0]["ms"])
                for idx, r in enumerate(values):
                    timestamp = float(r["ms"])
                    # Cells are centered at their own acquisition time, half a slot at boundaries.
                    prev = float(values[idx - 1]["ms"]) if idx else timestamp - step
                    nxt = (
                        float(values[idx + 1]["ms"]) if idx + 1 < len(values) else timestamp + step
                    )
                    start = LEFT + round(max(0, (prev + timestamp) * 0.5) * gap)
                    end = LEFT + round(min(ms, (nxt + timestamp) * 0.5) * gap)
                    col = (
                        (TEAL if r["good"] == "1" else YELLOW if r["tracks"] != "0" else RED)
                        if raw
                        else (BLUE if r["valid"] == "1" else GAP)
                    )
                    if end > start:
                        fill(d, start, pos, end - start, 19, col)
                text(
                    d,
                    1610,
                    pos + 1,
                    f"{stat['good']} / {len(f)}" if raw else f"{stat['valid']} / {len(w)}",
                    18,
                    TEAL if raw else BLUE,
                    anchor="rt",
                )
            if h == 0:
                for part in range(5):
                    x = LEFT + round((RIGHT - LEFT) * part / 4)
                    text(d, x, y + 15, f"{ms / 1000 * part / 4:.2f} s", 17, DETAIL, False, "mt")
    text(
        d,
        40,
        1402,
        "良好幀要求至少 9 個關節信心達 0.2。合法窗口要求同軌連續 30 個樣本中至少 24 個良好。",
        21,
        MUTED,
        False,
    )
    text(
        d,
        40,
        1444,
        "窗口可用時，當前骨架仍可能被隱藏。此圖沒有異常分數或警示時間。",
        21,
        LIGHT,
        False,
    )
    with Path(OUT / "comparison-timeline.png").open("xb") as f:
        page.save(f, "PNG")


if __name__ == "__main__":
    plot()

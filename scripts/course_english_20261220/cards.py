"""Native English labels, tables and overlays for the saved UR-FALL evidence reel."""

from functools import lru_cache

from PIL import Image
from soundtrack import NEW, OUT, WORK, s

# The soundtrack module adds the frozen edition's source directory to the path.
# isort: split

import itertools

import film as f
from film import (
    AMBER,
    BLUE,
    GREEN,
    INK,
    LIGHT,
    MINT,
    MUTE,
    NOTE,
    ORANGE,
    PAPER,
    WHITE,
    dot,
    ln,
    rect,
)

CH = s.js(NEW)["chapters"]
TIMELINE = {int(r["video_frame"]): r for r in s.rows(s.OUT / "frame-map.csv")}
MODES = {
    "片頭定格": "Opening frame",
    "片尾定格": "Final frame",
    "原速  1×": "Original speed",
    "1/5 倍慢放": "Slow motion   1/5×",
    "1/3 倍慢放": "Slow motion   1/3×",
    "1/10 倍慢放": "Slow motion   1/10×",
    "門檻定格": "Threshold freeze",
    "首警示定格": "First alert freeze",
}
CASES = {6, 8, 10, 11, 12}
VIDEO = OUT / "UR_Fall_AE_Shoulder_5min_EN.mp4"
SILENT = WORK / "picture.en.mp4"
LEDGER = OUT / "frame-map.en.csv"
DRAWN = set()


def text(im, x, y, label, pt=28, color=INK, bold=False, align="lm", w=1450, mono=False):
    line = str(label)
    s.check(all(ord(c) < 0x3000 for c in line), line)
    face = "num" if mono else "en"
    while pt > 18 and f.font(pt, bold, face).getlength(line) > w:
        pt -= 1
    length = f.font(pt, bold, face).getlength(line)
    s.check(length <= w, (line, pt, length, w))
    DRAWN.add((line, pt))
    f.txt(im, (x, y), line, pt, color, bold, align, face)


def rule(im, x1, x2, y, color=NOTE):
    ln(im, [(x1, y), (x2, y)], color, 2)


def opening(im, a):
    text(im, 74, 202, "Learning to detect falls from everyday activity", 32, MINT, True)
    text(im, 1525, 202, "Wide autoencoder + shoulder motion", 26, LIGHT, True, "rm")
    for i, (sid, desc) in enumerate([("fall-27", "Forward fall"), ("adl-14", "Normal squat")]):
        x = 74 + 743 * i
        start = f.first(sid)
        k = [start - 12, start, start + 10, min(start + 36, len(f.data(sid)) - 1)][a]
        shot = f.frame(sid, k, a in [1, 2])
        im.paste(shot.crop((0, 52, 640, 459)).resize((705, 445)), (x, 242))
        text(im, x, 727, f"{desc}   /   {sid}", 27, WHITE, True)
        text(im, x + 704, 727, f"Test still   {k / 30:.3f} s", 23, LIGHT, True, "rm")


def split(im, a):
    text(im, 73, 202, "UR-FALL     /     Camera 0, RGB", 28, MUTE, True)
    text(im, 1519, 202, "70 original videos", 31, INK, True, "rm")
    for i, (name, role, n, p) in enumerate(
        [
            ("Training", "Fit the model", 24, 0),
            ("Validation", "Select and calibrate", 8, 15),
            ("Test", "Evaluate fixed rules", 8, 15),
        ]
    ):
        y = 318 + i * 134
        if a == i + 1:
            rect(im, (55, y - 56, 1540, y + 64), "#E2EEE8")
        text(im, 76, y - 14, name, 36, INK, True)
        text(im, 76, y + 32, role, 24, MUTE)
        for j in range(n + p):
            x = 336 + j * 35
            rect(im, (x, y - 25, x + 26, y + 30), GREEN if j < n else ORANGE)
        text(im, 1211, y + 2, f"{n} normal", 29, GREEN, True)
        text(im, 1520, y + 2, f"{p} falls", 29, ORANGE, True, "rm")
    rule(im, 72, 1526, 679)
    text(
        im,
        73,
        725,
        "Each block represents one video. Overlapping windows from the same video stay together.",
        28,
        MUTE,
    )


def method(im, a):
    text(
        im,
        73,
        185,
        "We fit the scaler and the autoencoder (AE) on normal training clips only.",
        26,
        MUTE,
    )
    stages = [
        ("Pose tracking", "13 joints", "Preserve proportions"),
        ("ST-GCN", "30 frames, stride 1", "512 fixed features"),
        ("Autoencoder", "512 → 256 → 64", "Decode to 512 features"),
        ("Anomaly score", "Squared error", "Mean over 512 features"),
    ]
    for i, (name, sub, detail) in enumerate(stages):
        x = 72 + i * 374
        bg, c, accent = (INK, WHITE, MINT) if i == a else (WHITE, INK, GREEN)
        rect(im, (x, 225, x + 329, 614), bg)
        text(im, x + 22, 268, f"0{i + 1}", 27, accent, True, mono=True)
        text(im, x + 22, 340, name, 36, c, True, w=292)
        if i == 0:
            crop = f.frame("fall-19", 39).crop((222, 120, 486, 450))
            im.paste(crop.resize((150, 188)), (x + 90, 394))
        elif i == 1:
            prev = []
            for k in range(3):
                u = x + 59 + k * 101
                v = 450 + 9 * k * k
                pts = [
                    (u, v - 27),
                    (u - 21, v),
                    (u + 21, v),
                    (u, v + 42),
                    (u - 24, 554),
                    (u + 24, 554),
                ]
                for m, n in zip(prev, pts):
                    ln(im, [m, n], MUTE if i == a else NOTE, 2)
                for m, n in f.LINKS[:3] + ((1, 3), (2, 3), (3, 4), (3, 5)):
                    ln(im, [pts[m], pts[n]], accent, 4)
                for xx, yy in pts:
                    dot(im, xx, yy, 5, c)
                prev = pts
        elif i == 2:
            layers = [
                [(x + 44 + j * 60, 487 + (2 * k - count + 1) * 14) for k in range(count)]
                for j, count in enumerate([6, 4, 2, 4, 6])
            ]
            for left, right in itertools.pairwise(layers):
                for m in left:
                    for n in right:
                        ln(im, [m, n], MUTE if i == a else NOTE, 2)
            for j, points in enumerate(layers):
                for u, v in points:
                    dot(im, u, v, 7, AMBER if j == 2 else c)
        else:
            text(im, x + 165, 464, "Σ (xᵢ − yᵢ)²", 41, accent, True, "mm")
            rule(im, x + 56, x + 274, 506, c)
            text(im, x + 165, 544, 512, 36, c, True, "mm", mono=True)
        text(im, x + 165, 660, sub, 28, INK, True, "mm", 334)
        text(im, x + 165, 710, detail, 25, MUTE, False, "mm", 334)
        if i < 3:
            text(im, x + 352, 421, "→", 32, GREEN, True, "mm")


def training(im, a):
    best = min(f.HIST, key=lambda v: float(v["val_normal_loss"]))
    b = int(best["epoch"])
    epochs = len(f.HIST)

    def x(k):
        return 135 + round(805 * (k - 1) / (epochs - 1))

    def y(v):
        return 657 - round(1215 * v)

    rect(im, (70, 194, 1002, 734), WHITE)
    text(im, 102, 235, "Mean squared error", 27, INK, True)
    for v in [0, 0.1, 0.2, 0.3]:
        rule(im, 135, 950, y(v))
        text(im, 124, y(v), f"{v:.1f}", 21, MUTE, False, "rm")
    for e in [1, 6, 12, 18, 24, 30, 34]:
        text(im, x(e), 686, e, 22, GREEN if e == b else MUTE, True, "mm")
    text(im, 538, 710, "Epoch", 20, MUTE, True, "mm")
    for i, (key, color, name) in enumerate(
        [("train_loss", GREEN, "Training"), ("val_normal_loss", ORANGE, "Normal validation")]
    ):
        xx = 460 + 186 * i
        ln(im, [(xx, 235), (xx + 39, 235)], color, 6)
        text(im, xx + 53, 235, name, 24, color, True)
        ln(im, [(x(int(p["epoch"])), y(float(p[key]))) for p in f.HIST], color, 5)
    val = float(best["val_normal_loss"])
    ln(im, [(x(b), y(val)), (x(b), 657)], ORANGE, 2)
    dot(im, x(b), y(val), 10, ORANGE)
    text(im, x(b), y(val) - 43, f"Epoch {b}", 25, ORANGE, True, "mm")
    for i, (metric, desc) in enumerate(
        [
            ("3,638", "Training windows from 24 clips"),
            (f"{b} / {epochs}", "Selected epoch / epochs run"),
            (f"{val:.5f}", "Lowest normal validation error"),
        ]
    ):
        yy = 255 + 175 * i
        text(im, 1050, yy, metric, 75, ORANGE if i == 2 else GREEN, True)
        text(im, 1051, yy + 77, desc, 27, INK, True, w=480)
    text(im, 1052, 733, "Seed 42   ·   Batch size 32   ·   Patience 10", 22, MUTE)


def alternatives(im, a):
    alts = s.rows(f.METHOD)
    short = s.js(f.SHORT)

    def best(kind):
        return max(int(k["TP"]) + int(k["TN"]) for k in alts if k["kind"] == kind)

    names = [
        "20-frame isotropic AE",
        "One-class SVM (best of 6)",
        "Denoising AE",
        "Temporal GRU autoencoder",
        "30-frame wide AE",
    ]
    counts = [
        short["TP"] + short["TN"],
        best("svm"),
        best("denoise"),
        best("temporal"),
        f.S["wide_metrics"]["TP"] + f.S["wide_metrics"]["TN"],
    ]
    text(im, 74, 210, "Validation    /    Same 23 videos", 30, GREEN, True)
    text(im, 1518, 210, "Correct decisions", 25, MUTE, True, "rm")
    for j, (name, c) in enumerate(zip(names, counts, strict=True)):
        y = 300 + 77 * j
        text(im, 73, y, name, 29, INK, True, w=475)
        for i in range(23):
            x = 558 + i * 35
            rect(
                im,
                (x, y - 17, x + 27, y + 17),
                (GREEN if j == 4 else "#56839A") if i < c else "#D4DCDE",
            )
        text(im, 1518, y, f"{c} / 23", 34, INK, True, "rm")
    rect(im, (72, 662, 1528, 744), "#F4E0D3")
    text(im, 94, 703, "None of these models raised an alert in fall-19.", 32, ORANGE, True)


def shoulder(im, a):
    sid = "fall-19"
    last = f.first(sid)
    for i, j in enumerate([last - 6, last]):
        x = 74 + i * 393
        raw = f.frame(sid, j).crop((211, 114, 471, 423))
        im.paste(raw.resize((374, 444)), (x, 211))
        text(
            im,
            x + 186,
            692,
            f"Frame {f.data(sid)[j][0]}    /    {j / 30:.3f} s",
            25,
            INK,
            True,
            "mm",
        )
    text(
        im,
        75,
        742,
        "The frames are 0.2 seconds apart. Yellow marks both shoulders.",
        23,
        MUTE,
        True,
        w=768,
    )
    text(im, 892, 222, "Use the smaller downward shift", 36, INK, True, w=635)
    text(im, 892, 275, "Divide by the earlier box height.", 26, MUTE)
    text(im, 892, 312, "Set negative values to zero.", 26, MUTE)
    rule(im, 893, 1525, 351)
    text(im, 892, 390, "Shoulder scores in three successive windows", 26, INK, True, w=635)
    vals = [float(f.data(sid)[j][4]["shoulder_raw"]) for j in range(last - 2, last + 1)]
    for i, k in enumerate(vals):
        text(im, 891 + i * 220, 454, f"{k:.4f}", 43, GREEN, True, mono=True)
    text(
        im,
        892,
        535,
        f"Minimum  {min(vals):.4f}    >    Threshold  {f.TAU[1]:.4f}",
        32,
        GREEN,
        True,
        w=634,
    )
    rule(im, 893, 1525, 583)
    text(im, 892, 625, "K3 is the lowest of three consecutive scores", 25, INK, True, w=638)
    text(im, 892, 667, "for one track. Either branch can trigger an alert.", 25, INK, True, w=638)
    text(im, 892, 730, "Neither score gives the probability of a fall.", 24, MUTE, w=642)


def matrix(im, a):
    for i, (name, m) in enumerate([("Wide AE", f.OLD), ("Wide AE + shoulders", f.M)]):
        x = 70 + 747 * i
        c = GREEN if i else INK
        rect(im, (x, 201, x + 708, 663), WHITE)
        text(im, x + 28, 254, name, 35, c, True)
        text(im, x + 678, 254, f"{m['TP'] + m['TN']} / 23", 36, c, True, "rm")
        for j, head in enumerate(["No alert", "Alert"]):
            text(im, x + 280 + j * 260, 326, head, 26, MUTE, True, "mm")
        for r, part in enumerate(m["outcomes_with_unknown"]):
            y = 409 + 105 * r
            text(im, x + 22, y, ["Normal (8)", "Fall (15)"][r], 23, INK, True)
            for j, q in enumerate(part[:2]):
                cx = x + 280 + 260 * j
                fill, fg = (
                    ("#D7EFE6", GREEN)
                    if j == r
                    else (("#FBE2D3", ORANGE) if q else ("#EDF0EE", MUTE))
                )
                rect(im, (cx - 124, y - 47, cx + 124, y + 47), fill)
                text(im, cx - 64, y, q, 45, fg, True, "mm")
                text(
                    im,
                    cx + 37,
                    y,
                    [["Correct", "False alarm"], ["Missed", "Detected"]][r][j],
                    23,
                    fg,
                    True,
                    "mm",
                    148,
                )
        text(
            im,
            x + 354,
            613,
            f"Accuracy  {m['operational_accuracy']:.2%}      Fall F1  {m['sequence_fall_f1']:.4f}",
            30,
            c,
            True,
            "mm",
        )
    text(im, 73, 722, "Both versions classified all 23 test videos. No unknowns.", 26, MUTE, True)
    text(im, 1525, 722, "Validation     22 / 23   →   23 / 23", 27, GREEN, True, "rm")


def borderline(im, a):
    sid = "adl-14"
    first = f.first(sid)
    for i, t in enumerate([151, 167, 182, 203]):
        j = next(k for k, r in enumerate(f.data(sid)) if r[0] == t)
        x = 72 + 370 * i
        f.place(im, sid, j, x, 186, 344, i in (1, 2))
        text(
            im,
            x + 172,
            471,
            ["Standing", "Lowering", "Squatting", "Standing up"][i] + f"   /   #{t}",
            24,
            INK,
            True,
            "mm",
            337,
        )
    text(im, 73, 548, "Peak shoulder K3", 27, MUTE, True)
    text(im, 73, 615, f"{f.peaks(sid)[1]:.9f}", 55, ORANGE, True, mono=True)
    text(im, 73, 692, f"Threshold    {f.TAU[1]:.9f}", 31, INK, True)
    for x, title in [(665, "Grid time"), (925, "Frame pair"), (1234, "Shoulder score")]:
        text(im, x, 548, title, 24, MUTE, True)
    for i, k in enumerate(range(first - 2, first + 1)):
        z = f.data(sid)[k][4]
        y = 600 + 50 * i
        if i:
            rect(im, (650, y - 22, 1499, y + 22), "#F6E1D4")
        for x, v in [
            (665, f"{k / 30:.3f} s"),
            (925, f"{z['reference_source_frame_id']} → {z['source_frame_id']}"),
            (1234, f"{float(z['shoulder_raw']):.9f}"),
        ]:
            text(im, x, y, v, 26, INK, True)
    text(
        im, 663, 749, "The last two samples reuse the same pair of frames.", 23, ORANGE, True, w=853
    )


def timing(im, a):
    matched = sorted([r for r in f.PAIRS if r["earlier_ms"]], key=lambda r: -float(r["earlier_ms"]))
    rect(im, (70, 193, 865, 737), WHITE)
    text(im, 100, 231, "Time gained on the first alert, in seconds", 28, INK, True)
    for j, r in enumerate(matched):
        y = 295 + 44 * j
        v = float(r["earlier_ms"]) / 1000
        text(im, 106, y, r["sequence_id"], 23, MUTE, True)
        if v > 0:
            rect(im, (229, y - 10, 229 + round(v * 642), y + 10), GREEN)
        text(im, 813, y, f"{v:.3f}", 24, INK, True, "rm", mono=True)
    text(im, 930, 228, "Median time gained", 31, INK, True)
    text(im, 930, 306, f"{f.DIA['median_earlier_ms'] / 1000:.3f} s", 61, GREEN, True)
    text(im, 930, 383, "Earlier in 9 videos, unchanged in 1.", 27, MUTE)
    rule(im, 930, 1522, 436)
    text(im, 930, 490, "Alert events across the test set", 31, INK, True)
    text(
        im, 930, 571, f"{f.DIA['wide']['events']} → {f.DIA['combined']['events']}", 61, ORANGE, True
    )
    text(im, 930, 649, "9 videos had more than one alert.", 27, MUTE)
    text(im, 930, 706, "Each video counts once for accuracy.", 27, MUTE)


def limits(im, a):
    lines = [
        (
            "15 / 15",
            "Fall videos with an alert",
            "We lack verified onset and impact times for the full set.",
        ),
        (
            "168 / 190",
            "Alert samples visible on screen",
            "Low pose confidence can hide an alert while its event stays on record.",
        ),
        ("23", "Previously seen test videos", "The same person may appear in different clips."),
    ]
    for i, (value, title, note) in enumerate(lines):
        y = 276 + i * 161
        text(im, 76, y, value, 59, ORANGE if i == 2 else GREEN, True)
        text(im, 472, y - 27, title, 33, INK, True)
        text(im, 472, y + 35, note, 27, MUTE, w=1055)
        if i < 2:
            rule(im, 72, 1525, y + 78)
    text(
        im,
        75,
        725,
        "These replays use saved scores and display records. We checked full video inference on validation clips.",
        25,
        MUTE,
        w=1451,
    )


def ending(im, a):
    text(im, 75, 214, "TEST SET     /     23 VIDEOS", 28, MINT, True)
    for i, (v, label) in enumerate(
        [
            (f"{f.M['operational_accuracy']:.2%}", "Accuracy    22 / 23"),
            (f"{f.M['sequence_fall_f1']:.4f}", "Fall F1    30 / 31"),
            ("15 / 16", "Precision    93.75%"),
            ("15 / 15", "Recall    100%"),
        ]
    ):
        x = 72 + 372 * i
        text(im, x, 318, v, 74, WHITE, True)
        text(im, x + 5, 404, label, 27, LIGHT, True)
    rule(im, 73, 1525, 485, BLUE)
    text(im, 75, 552, "How can we tell a squat from a loss of balance?", 47, AMBER, True)
    text(
        im,
        75,
        626,
        "The next step is to test fast squats on independent data, with the thresholds held fixed.",
        28,
        WHITE,
    )
    text(
        im,
        75,
        718,
        "UR Fall Detection Dataset     /     AlphaPose + ST-GCN     /     Synthetic voice by Kokoro 1.0",
        23,
        LIGHT,
    )


@lru_cache(32)
def background(n, active):
    dark = n in (1, 16)
    im = Image.new("RGB", (1600, 900), INK if dark else PAPER)
    group = (
        "Final project"
        if n == 1
        else "Data and method"
        if n <= 4
        else "Validation"
        if n <= 8
        else "Test"
        if n <= 14
        else "Interpretation"
    )
    text(im, 72, 44, "UR-FALL     /     " + group.upper(), 24, MINT if dark else GREEN, True)
    text(
        im,
        1526,
        44,
        f"Anomaly detection      {n:02}  /  16",
        23,
        MINT if dark else MUTE,
        True,
        "rm",
    )
    text(im, 69, 112, CH[n - 1]["title"], 57, WHITE if dark else INK, True, w=1453)
    rect(im, (0, 779, 1599, 899), INK)
    if n not in CASES:
        {
            1: opening,
            2: split,
            3: method,
            4: training,
            5: alternatives,
            7: shoulder,
            9: matrix,
            13: borderline,
            14: timing,
            15: limits,
            16: ending,
        }[n](im, active)
    return im


@lru_cache(8)
def panel(sid):
    im = Image.new("RGB", (637, 570), PAPER)
    name = "Validation" if sid in f.V else "Test"
    text(im, 0, 23, f"{name}   /   {sid}", 31, GREEN, True, w=331)
    kind = {
        "adl-35": "Normal, no alert",
        "fall-19": "Fall, shoulder alert",
        "adl-14": "Squat, false alarm",
    }.get(sid, "Fall, shoulder alert")
    text(im, 625, 23, kind, 25, ORANGE if sid == "adl-14" else INK, True, "rm", 290)
    text(im, 2, 161, "3-window minimum", 22, MUTE, True, w=226)
    text(im, 398, 161, "Current K3", 22, MUTE, True, "rm")
    text(im, 623, 161, "Threshold", 22, MUTE, True, "rm")
    for i, label in enumerate(["Wide AE", "Shoulder drop"]):
        y = 212 + 51 * i
        text(im, 1, y, label, 27, INK, True, w=212)
        text(im, 623, y, f"{f.TAU[i]:.7f}", 28, MUTE, True, "rm", mono=True)
    rule(im, 0, 627, 303)
    for y, label in [
        (345, "Time on the 30 Hz grid"),
        (392, "Source frame and time"),
        (452, "First alert in full clip"),
    ]:
        text(im, 0, y, label, 24, MUTE, True)
    z = f.V.get(sid, f.T.get(sid))
    t = f.num(z["first_alarm_ms"])
    text(im, 621, 452, "None" if t is None else f"{t / 1000:.3f} s", 27, INK, True, "rm")
    note = {
        "fall-19": "The AE missed this fall. The shoulder rule caught it.",
        "adl-14": "Two alert samples. The person stands up again.",
        "adl-35": "At 3.300 s, equality does not trigger an alert.",
        "fall-27": "The person moves partly out of view.",
        "fall-23": "Both hands reach toward the floor.",
        "fall-21": "The upper body drops forward.",
        "fall-20": "A hand may already be touching the floor.",
        "fall-03": "The person falls sideways, facing away.",
    }
    text(im, 0, 526, note[sid], 23, ORANGE if sid in ("adl-14", "fall-19") else MUTE, True, w=624)
    return im


def play(im, row):
    sid = row["sequence_id"]
    k = int(row["sample_index"])
    fid, ms, state, visible, w, _, _ = f.data(sid)[k]
    s.check(
        int(row["source_frame_id"]) == fid
        and float(row["source_ms"]) == ms
        and state == row["state"]
        and visible == bool(int(row["visible"]))
        and all(row[key] == w.get(key, "") for key in ("wide_k3", "shoulder_k3")),
        row,
    )
    f.place(im, sid, k, 72, 174, 736)
    rect(im, (72, 726, 807, 769), INK)
    text(im, 89, 747, MODES[row["mode"]], 22, WHITE, True)
    text(im, 790, 747, "30 Hz grid   /   Original footage + saved pose", 20, LIGHT, True, "rm", 445)
    x, y = 883, 187
    im.paste(panel(sid), (x, y))
    label, fill = {
        "normal": ("No alert", GREEN),
        "unknown": ("Unknown", MUTE),
        "warming_up": ("Buffering", MUTE),
        "suspected_fall": ("Fall alert", ORANGE),
    }[state]
    rect(im, (x, 246, x + 623, 309), fill)
    text(im, x + 19, 276, "Status", 24, WHITE, True)
    text(im, x + 600, 275, label, 35, WHITE, True, "rm")
    for i, v in enumerate(f.rates(sid, k)):
        text(
            im,
            x + 398,
            y + 212 + i * 51,
            "—" if v is None else f"{v:.7f}",
            28,
            ORANGE if v is not None and v > f.TAU[i] else INK,
            True,
            "rm",
            mono=True,
        )
    text(im, x + 621, y + 345, f"{k / 30:.3f} s", 28, INK, True, "rm")
    text(im, x + 621, y + 392, f"#{fid}    /    {ms / 1000:.3f} s", 25, INK, True, "rm")


def key_at(n, frame):
    sec = frame / 30
    page = CH[n - 1]
    active = sum(line["start"] <= sec for line in page["lines"][1:])
    line = page["lines"][active]
    caption = line["text"] if line["start"] <= sec < line["end"] else ""
    row = TIMELINE.get(frame)
    s.check((row is not None) == (n in CASES), frame)
    mode = (row["sequence_id"], row["sample_index"], row["mode"]) if row else ()
    return active, caption, mode, int(sec), round(1599 * (frame + 1) / 9000)


def draw(n, frame):
    a, caption, _, sec, pix = key_at(n, frame)
    stage = (0, 0, 1, 3)[a] if n == 3 else a if n in (1, 2) else 0
    if n == 3 and 46.7 <= frame / 30 < 49.35:
        stage = 2
    im = background(n, stage).copy()
    if n in CASES:
        play(im, TIMELINE[frame])
    if caption:
        text(im, 800, 828, caption, 39, WHITE, True, "mm", 1396)
    text(im, 74, 870, s.timestamp(sec), 18, LIGHT, True, mono=True)
    text(im, 1525, 870, "05:00", 18, LIGHT, True, "rm", mono=True)
    rect(im, (0, 894, 1599, 899), BLUE)
    rect(im, (0, 894, pix, 899), MINT)
    return im

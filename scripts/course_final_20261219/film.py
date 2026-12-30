"""30 Hz annotated evidence reel. Only stored frames, skeletons, scores and display flags."""

import io
import json
import math
import subprocess
import sys
from functools import lru_cache

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from source import (
    AE,
    BASE,
    METHOD,
    OUT,
    QA,
    ROOT,
    SHORT,
    VAL,
    VIDEO,
    WIDE,
    WORK,
    check,
    cohort,
    csv_save,
    js,
    only,
    rows,
    sha,
    timestamp,
)

W, H, FPS = 1600, 900, 30
INK = "#0C1D2E"
PAPER = "#F5F4ED"
WHITE = "#FFFFFF"
BLUE = "#21445B"
LIGHT = "#C9DCE2"
MUTE = "#4D6370"
GREEN = "#007264"
MINT = "#51E6BD"
AMBER = "#FFC756"
ORANGE = "#AD401B"
NOTE = "#CFDBDB"
SLATE = "#102B3D"
FONTS = [
    "C:/Windows/Fonts/" + f
    for f in ["msjh.ttc", "msjhbd.ttc", "segoeui.ttf", "segoeuib.ttf", "consolab.ttf"]
]
CH = js(OUT / "chapters.json")["chapters"]
V, T = cohort()
M = js(BASE / "metrics.json")
OLD = js(WIDE / "metrics.json")
S = js(VAL / "summary.json")
TAU = [M["branch"]["wide_threshold"], M["branch"]["shoulder_threshold"]]
HIST = rows(AE / "training-history.csv")
PAIRS = rows(BASE / "paired-comparison.csv")
PAIR = {s["sequence_id"]: s for s in PAIRS}
INDEX = js(AE / "dataset-index.json")
LOCK = js(QA / "source-lock.json")
DIA = js(BASE / "paired-diagnostics.json")
LOG = []
SHOTS = []


@lru_cache(None)
def font(size, bold=False, kind="zh"):
    return ImageFont.truetype(
        FONTS[4 if kind == "num" else 2 * int(kind == "en") + int(bold)], size
    )


def txt(im, xy, s, size=30, color=INK, bold=False, align="lm", kind="zh", maxw=None):
    s = str(s)
    f = font(size, bold, kind)
    if maxw:
        while f.getlength(s) > maxw and size >= 17:
            size -= 1
            f = font(size, bold, kind)
    draw = ImageDraw.Draw(im)
    box = draw.textbbox(xy, s, font=f, anchor=align)
    check(
        box[0] >= -2 and box[1] >= -3 and box[2] <= im.width + 2 and box[3] <= im.height + 4,
        (s, box),
    )
    draw.text(xy, s, font=f, fill=color, anchor=align)


def rect(im, box, color):
    ImageDraw.Draw(im).rectangle(box, fill=color)


def ln(im, pts, color, width=2):
    ImageDraw.Draw(im).line(pts, fill=color, width=width, joint="curve")


def dot(im, x, y, r, color):
    ImageDraw.Draw(im).ellipse((x - r, y - r, x + r, y + r), fill=color)


def rgb_png(im):
    b = io.BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


@lru_cache(None)
def data(sid):
    val = sid in V
    grid = only(rows((VAL if val else BASE) / "display-grid.csv"), sid)
    windows = only(
        rows(VAL / "validation-windows.csv" if val else BASE / "window-results.csv"), sid
    )
    check(len(windows) == len(grid) - 29, len(windows))
    pos = ROOT / INDEX["sequences"][sid]["pose_path"]
    meta = js(pos.with_suffix(".json"))
    with np.load(pos, allow_pickle=False) as a:
        kp = a["keypoints"]
    results = []
    name = "combined_current_alert_tracks" if val else "visible_tracks"
    for j, g in enumerate(grid):
        w = windows[j - 29] if j >= 29 else {}
        check(int(g["sample_index"]) == j and (not w or int(w["sample_index"]) == j), sid)
        frame_id = int(g["source_frame_id"])
        frame = meta["frames"][frame_id - 1]
        check(
            frame["source_frame_id"] == frame_id
            and frame["timestamp_ms"] <= float(g["timestamp_ms"]) + 1e-5,
            g,
        )
        conf = bool(json.loads(g[name]))
        state = w.get("combined_state", "warming_up")
        check(conf == (state == "suspected_fall"), (sid, j, "display differs from event"))
        raw = meta["source_identity"]["files"][frame_id - 1]
        path = ROOT / "data/raw/urfall" / sid / raw["path"]
        check(LOCK["additional_files"][path.relative_to(ROOT).as_posix()] == raw["sha256"], path)
        key = [kp[i] for i in frame["pose_indices"] if meta["poses"][i]["track_id"] == 1]
        good = bool(key and int((key[0][:, 2] >= 0.2).sum()) >= 9)
        check(not conf or good, "alarm without a good person")
        results.append(
            (frame_id, frame["timestamp_ms"], state, conf, w, path, key[0] if good else None)
        )
    times = [i for i, r in enumerate(results) if r[3]]
    check(
        len(times)
        == int(V[sid]["combined_current_alert_frames"] if val else T[sid]["current_alert_frames"]),
        sid,
    )
    return results


LINKS = (
    (0, 1),
    (0, 2),
    (1, 2),
    (1, 3),
    (3, 5),
    (2, 4),
    (4, 6),
    (1, 7),
    (2, 8),
    (7, 8),
    (7, 9),
    (9, 11),
    (8, 10),
    (10, 12),
)


@lru_cache(120)
def frame(sid, j, bones=True):
    _, _, _, _, _, p, kp = data(sid)[j]
    im = Image.open(p).convert("RGB")
    if bones and kp is not None:
        for color, width in [(INK, 6), (MINT, 3)]:
            for a, b in LINKS:
                if min(kp[a, 2], kp[b, 2]) >= 0.2:
                    ln(im, [(int(kp[i, 0]), int(kp[i, 1])) for i in (a, b)], color, width)
        for k, (x, y, c) in enumerate(kp):
            if c < 0.2:
                continue
            size = 7 if k in (1, 2) else 4
            dot(im, int(x), int(y), size + 2, INK)
            dot(im, int(x), int(y), size, AMBER if k in (1, 2) else WHITE)
    return im


def place(im, sid, j, x, y, w, bones=True):
    src = frame(sid, j, bones)
    pix = cv2.resize(np.asarray(src), (w, round(w * 0.75)), interpolation=cv2.INTER_LINEAR)
    im.paste(Image.fromarray(pix), (x, y))


def first(sid):
    return next(j for j, v in enumerate(data(sid)) if v[3])


def num(k):
    return None if k in ("", None) else float(k)


def rates(sid, j):
    w = data(sid)[j][4]
    return [num(w.get(key)) for key in ["wide_k3", "shoulder_k3"]]


def peaks(sid):
    return [
        max(x for x in col if x is not None)
        for col in zip(*(rates(sid, i) for i in range(len(data(sid)))), strict=True)
    ]


def scene_base(n, dark=False):
    im = Image.new("RGB", (W, H), INK if dark else PAPER)
    c = WHITE if dark else INK
    accent = MINT if dark else GREEN
    tag = "方法與資料" if n < 5 else ("驗證集" if n < 9 else "測試集" if n < 15 else "結果解讀")
    if n == 1:
        tag = "期末專案"
    txt(im, (72, 44), "UR-FALL    /    " + tag, 24, accent, True)
    txt(
        im,
        (1526, 44),
        f"正常資料異常偵測      {n:02}  /  16",
        23,
        MINT if dark else MUTE,
        True,
        "rm",
    )
    heading = "原 AE 漏報，雙肩如何補回？" if n == 6 else CH[n - 1]["title"]
    txt(im, (69, 115), heading, 58, c, True, maxw=1440)
    rect(im, (0, 779, W, 899), INK)
    return im


def aside(im, title, desc, x, y, width=700):
    txt(im, (x, y), title, 36, INK, True, maxw=width)
    txt(im, (x, y + 55), desc, 27, MUTE, maxw=width)


def body(im, x, y, strings, width=650, size=30, gap=55):
    for i, s in enumerate(strings):
        txt(im, (x, y + i * gap), s, size, INK, i == 0, maxw=width)


def number(im, x, y, s, label, highlight=False):
    txt(im, (x, y), s, 77, ORANGE if highlight else GREEN, True, kind="en")
    txt(im, (x, y + 78), label, 27, INK, True)


def divider(im, y):
    ln(im, [(72, y), (1526, y)], NOTE)


def split(im, active):
    txt(im, (73, 203), "UR-FALL  /  Camera 0　RGB 影像", 29, MUTE, True)
    txt(im, (1518, 204), "共 70 支原始影片", 31, INK, True, "rm")
    seg = [
        ("Train", "正常活動學習", 24, 0),
        ("Validation", "選權重、校準與比較", 8, 15),
        ("Test", "固定設定後評估", 8, 15),
    ]
    for ix, (name, desc, adl, fall) in enumerate(seg):
        y = 315 + ix * 135
        if active == ix + 1:
            rect(im, (55, y - 52, 1542, y + 62), "#E2EEE8")
        txt(im, (76, y - 13), name, 35, INK, True, kind="en")
        txt(im, (76, y + 34), desc, 23, MUTE)
        for i in range(adl + fall):
            x = 356 + i * 36
            rect(im, (x, y - 24, x + 27, y + 30), GREEN if i < adl else ORANGE)
        txt(im, (1270, y + 3), f"{adl} 正常    {fall} 跌倒", 30, INK, True)
    divider(im, 680)
    txt(im, (73, 727), "每一小格代表一支影片。先固定原始影片的切分，再建立重疊窗口。", 28, MUTE)


def method(im, active):
    for ix, (title, sub, detail) in enumerate(
        [
            ("追蹤人體骨架", "13 個關節", "保留身體比例"),
            ("ST-GCN", "30 幀，步長 1", "固定 512 維特徵"),
            ("自編碼器", "512 → 256 → 64", "再重建為 512 維"),
            ("重建誤差", "逐維計算平方差", "512 維取平均"),
        ]
    ):
        x = 72 + ix * 374
        rect(im, (x, 220, x + 329, 615), INK if ix == active else WHITE)
        c = WHITE if ix == active else INK
        txt(im, (x + 24, 264), f"0{ix + 1}", 28, MINT if ix == active else GREEN, True, kind="num")
        txt(im, (x + 24, 340), title, 35, c, True)
        if ix == 0:
            small = frame("fall-19", 39).crop((222, 120, 486, 450))
            im.paste(small.resize((142, 177)), (x + 90, 406))
        elif ix == 1:
            previous = []
            for tick in range(3):
                xx = x + 60 + tick * 100
                yy = 453 + tick * tick * 9
                points = [
                    (xx, yy - 25),
                    (xx - 22, yy),
                    (xx + 22, yy),
                    (xx, yy + 39),
                    (xx - 24, 546),
                    (xx + 24, 546),
                ]
                if tick:
                    for a, b in zip(previous, points, strict=True):
                        ln(im, [a, b], MUTE if ix == active else NOTE, 2)
                for a, b in [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (3, 4), (3, 5)]:
                    ln(im, [points[a], points[b]], MINT if ix == active else GREEN, 4)
                for u, v in points:
                    dot(im, u, v, 5, c)
                previous = points
        elif ix == 2:
            for layer, count in enumerate([6, 4, 2, 4, 6]):
                points = [
                    (x + 44 + layer * 60, 487 + 27 * b - (count - 1) * 13.5) for b in range(count)
                ]
                if layer:
                    for a in previous:
                        for b in points:
                            ln(im, [a, b], MUTE if ix == active else NOTE, 2)
                previous = points
            for layer, count in enumerate([6, 4, 2, 4, 6]):
                for b in range(count):
                    dot(
                        im,
                        x + 44 + layer * 60,
                        487 + 27 * b - (count - 1) * 13.5,
                        7,
                        c if layer != 2 else AMBER,
                    )
        else:
            txt(
                im,
                (x + 165, 477),
                "Σ (xᵢ − yᵢ)²",
                37,
                MINT if ix == active else GREEN,
                True,
                "mm",
                "en",
            )
            ln(im, [(x + 68, 511), (x + 262, 511)], c, 2)
            txt(im, (x + 165, 551), "512", 33, c, True, "mm", "num")
        txt(im, (x + 164, 660), sub, 28, INK, True, "mm")
        txt(im, (x + 164, 709), detail, 25, MUTE, False, "mm")
        if ix < 3:
            txt(im, (x + 352, 428), "→", 34, GREEN, True, "mm")
    txt(im, (73, 182), "特徵先用 Train 正常窗口擬合的 Scaler 標準化，再送入 AE。", 25, MUTE)


def draw_loss(im, active):
    dates = [int(a["epoch"]) for a in HIST]
    last = max(dates)
    best = min(HIST, key=lambda a: float(a["val_normal_loss"]))
    b = int(best["epoch"])
    x = lambda e: 135 + round(805 * (e - 1) / (last - 1))
    y = lambda v: 657 - round(1330 * v)
    rect(im, (70, 194, 1001, 734), WHITE)
    txt(im, (102, 235), "平均重建誤差  MSE", 26, INK, True)
    for i, (title, c) in enumerate([("Train", GREEN), ("正常 Validation", ORANGE)]):
        left = 482 + 177 * i
        ln(im, [(left, 236), (left + 40, 236)], c, 6)
        txt(im, (left + 54, 235), title, 23, c, True)
    for v in [0, 0.1, 0.2, 0.3]:
        ln(im, [(135, y(v)), (949, y(v))], NOTE)
        txt(im, (124, y(v)), f"{v:.1f}", 20, MUTE, False, "rm")
    for e in [1, 6, 12, 18, 24, 30, 34]:
        txt(im, (x(e), 683), e, 23, GREEN if e == b else MUTE, True, "mm", kind="en")
    for key, color in [("train_loss", GREEN), ("val_normal_loss", ORANGE)]:
        pts = [(x(i), y(float(p[key]))) for i, p in enumerate(HIST, 1)]
        ln(im, pts, color, 5)
    yb = y(float(best["val_normal_loss"]))
    ln(im, [(x(b), yb), (x(b), 657)], ORANGE, 2)
    dot(im, x(b), yb, 10, ORANGE)
    txt(im, (x(b), yb - 40), "第 24 輪", 24, ORANGE, True, "mm")
    txt(im, (955, 709), "訓練輪次", 19, MUTE, True, "rm")
    for i, (val, desc) in enumerate(
        [
            ("3,638", "重疊訓練窗口，來自 24 支影片"),
            (f"{b} / {last}", "最佳輪次 / 實際完成輪次"),
            (f"{float(best['val_normal_loss']):.5f}", "最低正常驗證誤差"),
        ]
    ):
        number(im, 1050, 257 + 178 * i, val, desc, i == 2)
    txt(im, (1050, 735), "seed 42   ·   batch 32   ·   patience 10", 22, MUTE, False, kind="en")


def alternatives(im, active):
    names = [
        "20 幀等比例 AE",
        "One-Class SVM（6 組中最高）",
        "去噪 AE",
        "時序重建 GRU",
        "30 幀 wide AE",
    ]
    alts = rows(METHOD)
    short = js(SHORT)

    def best(kind):
        return max(int(a["TP"]) + int(a["TN"]) for a in alts if a["kind"] == kind)

    counts = [
        short["TP"] + short["TN"],
        best("svm"),
        best("denoise"),
        best("temporal"),
        S["wide_metrics"]["TP"] + S["wide_metrics"]["TN"],
    ]
    txt(im, (74, 206), "Validation  /  同一批 23 支影片", 29, GREEN, True)
    txt(im, (1516, 206), "判對支數", 24, MUTE, True, "rm")
    for j, (n, c) in enumerate(zip(names, counts, strict=True)):
        y = 300 + 77 * j
        txt(im, (73, y), n, 29, INK, True, maxw=475)
        for i in range(23):
            x = 558 + 35 * i
            rect(
                im,
                (x, y - 17, x + 27, y + 17),
                (GREEN if j == 4 else "#56839A") if i < c else "#D4DCDE",
            )
        txt(im, (1518, y), f"{c} / 23", 34, INK, True, "rm", "en")
    rect(im, (72, 663, 1528, 743), "#F4E0D3")
    txt(
        im,
        (94, 703),
        "共同漏報　fall-19　｜　縮短窗口、換異常模型，仍未觸發警示。",
        30,
        ORANGE,
        True,
    )


def matrix(im, active):
    for i, (name, m) in enumerate([("wide AE", OLD), ("wide AE ＋ 雙肩", M)]):
        x = 70 + i * 747
        c = GREEN if i else INK
        rect(im, (x, 201, x + 708, 663), WHITE)
        txt(im, (x + 28, 254), name, 35, c, True)
        txt(im, (x + 678, 254), f"{m['TP'] + m['TN']} / 23", 36, c, True, "rm", "en")
        for j, head in enumerate(["判正常", "發出警示"]):
            txt(im, (x + 277 + 260 * j, 324), head, 25, MUTE, True, "mm")
        for r, part in enumerate(m["outcomes_with_unknown"]):
            y = 409 + 105 * r
            txt(im, (x + 24, y), ["正常  8", "跌倒  15"][r], 25, INK, True)
            for j, q in enumerate(part[:2]):
                cx = x + 277 + 260 * j
                fill, fg = (
                    ("#D7EFE6", GREEN)
                    if r == j
                    else (("#FBE2D3", ORANGE) if q else ("#EDF0EE", MUTE))
                )
                rect(im, (cx - 124, y - 47, cx + 124, y + 47), fill)
                txt(im, (cx - 31, y), q, 48, fg, True, "mm", "en")
                txt(
                    im,
                    (cx + 53, y + 3),
                    [["正常", "誤報"], ["漏報", "檢出"]][r][j],
                    23,
                    fg,
                    True,
                    "mm",
                )
        txt(
            im,
            (x + 355, 614),
            f"Accuracy  {m['operational_accuracy']:.2%}      Fall F1  {m['sequence_fall_f1']:.4f}",
            30,
            c,
            True,
            "mm",
            "en",
        )
    txt(im, (73, 723), "Test 兩版皆有 23 支可判定，無法判定 0 支。", 26, MUTE, True)
    txt(im, (1526, 723), "Validation　22 / 23  →  23 / 23", 27, GREEN, True, "rm")


def shoulder(im, active):
    sid = "fall-19"
    last = first(sid)
    for i, j in enumerate([last - 6, last]):
        x = 74 + i * 393
        raw = frame(sid, j).crop((211, 114, 471, 423))
        im.paste(raw.resize((374, 444)), (x, 213))
        txt(im, (x + 185, 694), f"第 {data(sid)[j][0]} 幀　{j / 30:.3f} 秒", 24, INK, True, "mm")
    txt(im, (74, 746), "fall-19   /   兩個時間格相隔 0.2 秒，黃色為兩肩", 23, MUTE, True)
    txt(im, (895, 226), "取兩肩較小的下降量", 37, INK, True)
    txt(im, (895, 292), "除以前一個參照框高度，負值歸零", 26, MUTE)
    divider2 = lambda y: ln(im, [(895, y), (1525, y)], NOTE)
    divider2(333)
    txt(im, (895, 380), "連續三個雙肩分數", 26, INK, True)
    a = [float(data(sid)[j][4]["shoulder_raw"]) for j in range(last - 2, last + 1)]
    for i, k in enumerate(a):
        txt(im, (895 + i * 215, 448), f"{k:.4f}", 41, GREEN, True, kind="num")
    txt(im, (895, 531), f"最低分 {min(a):.4f}  >  門檻 {TAU[1]:.4f}", 33, GREEN, True)
    divider2(585)
    txt(im, (895, 634), "AE 與雙肩各算連續三窗的最低分。", 25, INK, True)
    txt(im, (895, 686), "同一追蹤對象，任一路過線就警示。", 25, INK, True)
    txt(im, (895, 737), "這個比例是位移量，不能當跌倒機率。", 23, MUTE)


def borderline(im, active):
    sid = "adl-14"
    start = first(sid)
    for i, t in enumerate([151, 167, 182, 203]):
        j = next(j for j in range(len(data(sid))) if data(sid)[j][0] == t)
        x = 72 + i * 370
        place(im, sid, j, x, 186, 344, i in (1, 2))
        txt(
            im,
            (x + 172, 470),
            ["站立", "下降中", "蹲低", "再起身"][i] + f"   /   #{t}",
            24,
            INK,
            True,
            "mm",
        )
    txt(im, (73, 549), "雙肩 K3", 26, MUTE, True)
    txt(im, (73, 613), f"{peaks(sid)[1]:.9f}", 50, ORANGE, True, kind="num")
    txt(im, (73, 695), f"門檻   {TAU[1]:.9f}", 32, INK, True)
    txt(im, (665, 548), "30 Hz 時間格", 24, MUTE, True)
    txt(im, (926, 548), "來源影格對", 24, MUTE, True)
    txt(im, (1233, 548), "雙肩單窗分數", 24, MUTE, True)
    for ix, k in enumerate(range(start - 2, start + 1)):
        a = data(sid)[k][4]
        y = 600 + 50 * ix
        if ix in (1, 2):
            rect(im, (650, y - 22, 1499, y + 22), "#F6E1D4")
        for x, val in [
            (665, f"{k / 30:.3f} s"),
            (926, f"{a['reference_source_frame_id']} → {a['source_frame_id']}"),
            (1234, f"{float(a['shoulder_raw']):.9f}"),
        ]:
            txt(im, (x, y), val, 25, INK, True)
    txt(im, (665, 750), "第 167 幀在相鄰兩格被重用，仍照原規則計為誤報。", 22, ORANGE, True)


def timing(im, active):
    matched = sorted([r for r in PAIRS if r["earlier_ms"]], key=lambda r: -float(r["earlier_ms"]))
    rect(im, (70, 193, 865, 737), WHITE)
    txt(im, (102, 232), "兩版共同檢出  /  首警示提早秒數", 28, INK, True)
    for j, r in enumerate(matched):
        y = 296 + 44 * j
        v = float(r["earlier_ms"]) / 1000
        txt(im, (106, y), r["sequence_id"], 23, MUTE, True, kind="en")
        if v > 0:
            rect(im, (229, y - 10, 229 + round(v * 642), y + 10), GREEN)
        txt(im, (813, y), f"{v:.3f}", 24, INK, True, "rm", "num")
    txt(im, (930, 229), "首次警示的中位差", 31, INK, True)
    txt(im, (930, 305), f"{DIA['median_earlier_ms'] / 1000:.3f} 秒", 60, GREEN, True)
    txt(im, (930, 383), "9 支提早，1 支持平。", 27, MUTE)
    ln(im, [(930, 437), (1522, 437)], NOTE)
    txt(im, (930, 489), "全體 Test 警示事件", 31, INK, True)
    txt(
        im,
        (930, 570),
        f"{DIA['wide']['events']} → {DIA['combined']['events']} 次",
        60,
        ORANGE,
        True,
    )
    txt(im, (930, 650), "9 支影片出現多段警示。", 27, MUTE)
    txt(im, (930, 704), "同一支影片仍然只計一次判定。", 27, MUTE)


def limits(im, active):
    for i, (a, b, c) in enumerate(
        [
            ("15 / 15", "跌倒片曾有警示", "未逐支確認跌倒起點與落地時刻，不能保證提前預警。"),
            ("168 / 190", "警示格符合顯示條件", "骨架信心不足時保留事件紀錄，當前警示會隱藏。"),
            ("23", "原測試影片", "過去已看過這批測試。不同影片也可能有相同人物。"),
        ]
    ):
        y = 276 + i * 161
        txt(im, (76, y), a, 59, ORANGE if i == 2 else GREEN, True, kind="en")
        txt(im, (498, y - 27), b, 33, INK, True)
        txt(im, (498, y + 35), c, 27, MUTE)
        if i < 2:
            divider(im, y + 78)
    txt(
        im,
        (75, 725),
        "逐格核對使用既有分數與顯示紀錄。完整原片推論及像素驗收來自先前的 Validation。",
        25,
        MUTE,
    )


def ending(im, active):
    txt(im, (75, 212), "TEST     /     23 支影片", 30, MINT, True)
    for i, (a, b) in enumerate(
        [
            (f"{M['operational_accuracy']:.2%}", "Accuracy    22 / 23"),
            (f"{M['sequence_fall_f1']:.4f}", "Fall F1    30 / 31"),
            ("15 / 16", "Precision    93.75%"),
            ("15 / 15", "Recall    100%"),
        ]
    ):
        x = 72 + 372 * i
        txt(im, (x, 318), a, 74, WHITE, True, kind="en")
        txt(im, (x + 5, 403), b, 26, LIGHT, True, kind="en")
    ln(im, [(74, 485), (1525, 485)], BLUE)
    txt(im, (75, 551), "如何區分主動蹲下與失去平衡？", 47, AMBER, True)
    txt(im, (75, 623), "接下來要用獨立資料檢驗正常快速下蹲。這次保留原門檻和誤報。", 28, WHITE)
    txt(
        im,
        (75, 721),
        "資料　UR Fall Detection Dataset　　　特徵　AlphaPose ＋ ST-GCN　　　語音　Microsoft Hanhan",
        23,
        LIGHT,
    )


def opening(im, active):
    txt(im, (76, 201), "從正常活動學習，偵測跌倒異常", 33, MINT, True)
    txt(im, (1523, 202), "wide AE  ＋  雙肩下移", 28, LIGHT, True, "rm")
    for j, (sid, msg) in enumerate([("fall-27", "向前跌倒"), ("adl-14", "正常下蹲")]):
        x = 74 + 743 * j
        start = first(sid)
        k = [start - 12, start, start + 10, min(start + 36, len(data(sid)) - 1)][active]
        p = frame(sid, k, active in [1, 2])
        im.paste(p.crop((0, 52, 640, 459)).resize((705, 445)), (x, 242))
        txt(im, (x, 726), f"{msg}　/　{sid}", 26, WHITE, True)
        txt(im, (x + 704, 726), f"Test  定格　{k / 30:.3f} 秒", 22, LIGHT, True, "rm")


def clip_pos(n, j, active):
    if n == 11:
        sid = ["fall-23", "fall-21", "fall-20", "fall-03"][active]
        first_tick = max(0, first(sid) - 29)
        origin = (
            0 if not active else round((CH[10]["lines"][active]["start"] - CH[10]["start"]) * FPS)
        )
        k = first_tick + max(0, j - origin) // 3
        if k >= len(data(sid)):
            return sid, len(data(sid)) - 1, "片尾定格"
        return sid, k, "1/3 倍慢放"
    sid = {6: "fall-19", 8: "adl-35", 10: "fall-27", 12: "adl-14"}[n]
    count = len(data(sid))
    shift = 15
    if j < shift:
        return sid, 0, "片頭定格"
    if j < shift + count:
        return sid, j - shift, "原速  1×"
    target = first(sid) if n != 8 else 99
    if n == 8:
        if j < shift + count + 90:
            return sid, 99, "門檻定格"
        return sid, min(106, 90 + (j - shift - count - 90) // 10), "1/10 倍慢放"
    if n == 6:
        start, stop, pause, scale = 14, 89, 30, 5
    elif n == 10:
        start, stop, pause, scale = 33, 91, 28, 5
    else:
        start, stop, pause, scale = 147, 188, 15, 5
    q = j - (shift + count) - pause
    if q < 0:
        return sid, count - 1, "片尾定格"
    tick = start + q // scale
    if tick > stop:
        return sid, target, "首警示定格"
    return sid, tick, "1/5 倍慢放"


@lru_cache(maxsize=50)
def back(n, active):
    im = scene_base(n, n in (1, 16))
    fn = {
        1: opening,
        2: split,
        3: method,
        4: draw_loss,
        5: alternatives,
        7: shoulder,
        9: matrix,
        13: borderline,
        14: timing,
        15: limits,
        16: ending,
    }
    if n in fn:
        fn[n](im, active)
    return im


@lru_cache(20)
def panel(sid):
    im = Image.new("RGB", (635, 570), PAPER)
    title = "Validation" if sid in V else "Test"
    txt(im, (0, 23), f"{title}     /     {sid}", 32, GREEN, True, kind="en")
    tr = {
        "adl-35": "正常活動  ·  零事件",
        "fall-19": "雙肩補回  ·  骨架有錯位",
        "adl-14": "正常活動  ·  誤報",
    }
    txt(
        im,
        (627, 23),
        tr.get(sid, "跌倒  ·  雙肩補回"),
        24,
        ORANGE if sid == "adl-14" else INK,
        True,
        "rm",
        maxw=309,
    )
    txt(im, (2, 162), "連續三窗最低分", 23, MUTE, True)
    txt(im, (398, 162), "當前 K3", 23, MUTE, True, "rm")
    txt(im, (623, 162), "固定門檻", 23, MUTE, True, "rm")
    for i, name in enumerate(["wide AE", "雙肩下移"]):
        y = 212 + i * 51
        txt(im, (1, y), name, 29, INK, True)
        txt(im, (623, y), f"{TAU[i]:.7f}", 28, MUTE, True, "rm", kind="num")
    ln(im, [(0, 303), (627, 303)], NOTE)
    txt(im, (0, 345), "原影片時間", 24, MUTE, True)
    txt(im, (0, 392), "取樣來源幀", 24, MUTE, True)
    a = V.get(sid, T.get(sid))
    first_t = num(a["first_alarm_ms"])
    txt(im, (0, 452), "全片首警示", 24, MUTE, True)
    txt(
        im, (621, 452), "無" if first_t is None else f"{first_t / 1000:.3f} 秒", 27, INK, True, "rm"
    )
    notes = {
        "fall-19": "首警示來源為第 45 幀，原有錯點標記保留。",
        "adl-14": "這次誤報只有 2 格。下蹲結束後人物再度站起。",
        "adl-35": "AE 在 3.300 秒等於門檻，嚴格大於才警示。",
        "fall-27": "後段部分出框，影片有 2 段警示。",
        "fall-23": "人物前傾，雙手伸向地面。",
        "fall-21": "身體向前、向下移動。",
        "fall-20": "首警示附近，手可能已碰地。",
        "fall-03": "人物背對鏡頭，向側後方跌倒。",
    }
    txt(
        im,
        (0, 526),
        notes[sid],
        23,
        ORANGE if sid in ["adl-14", "fall-19"] else MUTE,
        True,
        maxw=626,
    )
    return im


def play(im, n, j, active):
    sid, k, mode = clip_pos(n, j, active)
    rec = data(sid)[k]
    fid, source_ms, state, visible, w, _path, _pose = rec
    place(im, sid, k, 72, 174, 736)
    rect(im, (72, 726, 807, 769), INK)
    txt(im, (89, 747), mode, 22, WHITE, True)
    txt(im, (790, 747), "30 Hz 時間格  /  原始影像與快取骨架", 20, LIGHT, True, "rm")
    x, y = 883, 187
    im.paste(panel(sid), (x, y))
    msg, fill = {
        "normal": ("未警示", GREEN),
        "unknown": ("無法判定", MUTE),
        "warming_up": ("累積窗口中", MUTE),
        "suspected_fall": ("跌倒警示", ORANGE),
    }[state]
    rect(im, (x, 246, x + 623, 309), fill)
    txt(im, (x + 20, 276), "當前狀態", 23, WHITE, True)
    txt(im, (x + 600, 275), msg, 35, WHITE, True, "rm")
    for i, v in enumerate(rates(sid, k)):
        txt(
            im,
            (x + 398, y + 212 + i * 51),
            "—" if v is None else f"{v:.7f}",
            28,
            ORANGE if v and v > TAU[i] else INK,
            True,
            "rm",
            kind="num",
        )
    txt(im, (x + 621, y + 345), f"{k / 30:.3f} 秒", 28, INK, True, "rm")
    txt(im, (x + 621, y + 392), f"#{fid}    /    {source_ms / 1000:.3f} 秒", 25, INK, True, "rm")
    return {
        "sequence_id": sid,
        "split": "validation" if sid in V else "test",
        "sample_index": k,
        "source_frame_id": fid,
        "mode": mode,
        "source_ms": source_ms,
        "grid_ms": k / 30 * 1000,
        "state": state,
        "visible": int(visible),
        "wide_k3": w.get("wide_k3", ""),
        "shoulder_k3": w.get("shoulder_k3", ""),
    }


def index_at(ch, j):
    t = ch["start"] + j / FPS
    active = sum(s["start"] <= t for s in ch["lines"][1:])
    line = ch["lines"][active]
    return active, (line["text"] if line["start"] <= t < line["end"] else "")


def sample(n, j):
    ch = CH[n - 1]
    active, sub = index_at(ch, j)
    im = back(n, active).copy()
    entry = {}
    if n in (6, 8, 10, 11, 12):
        entry = play(im, n, j, active)
    if sub:
        txt(im, (800, 831), sub, 38, WHITE, True, "mm", maxw=1384)
    elapsed = ch["start"] + j / FPS
    txt(im, (74, 870), timestamp(elapsed), 18, LIGHT, True, kind="num")
    txt(im, (1525, 870), "05:00", 18, LIGHT, True, "rm", kind="num")
    rect(im, (0, 894, 1599, 899), BLUE)
    rect(im, (0, 894, round(1599 * (elapsed + 1 / 30) / 300), 899), MINT)
    return im, entry


def preview():
    p = WORK / "proof"
    p.mkdir(exist_ok=True)
    for n, ch in enumerate(CH, 1):
        for a in range(4):
            j = round((ch["lines"][a]["start"] + 0.6 - ch["start"]) * FPS)
            im, _ = sample(n, j)
            im.resize((640, 360)).save(p / f"{n:02}-{a}.png")
    print("Reviewed raster size of 64 scenes")
    for n, j in [(6, 60), (8, 114), (10, 87), (12, 182), (13, 25)]:
        im, _ = sample(n, j)
        im.save(p / f"{n:02}-full.png")


def video():
    for name, h in LOCK["additional_files"].items():
        check(sha(ROOT / name) == h, name)
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    silent = OUT / (VIDEO + "_silent.mp4")
    target = OUT / (VIDEO + ".mp4")
    check(
        not target.exists() and not silent.exists() and not (OUT / "frame-map.csv").exists(),
        "Existing film",
    )
    q = [
        exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-s",
        "1600x900",
        "-pix_fmt",
        "rgb24",
        "-r",
        "30",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "6",
        "-crf",
        "16",
        "-vf",
        "scale=out_color_matrix=bt709,format=yuv420p",
        "-color_primaries",
        "bt709",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        str(silent),
    ]
    p = subprocess.Popen(q, stdin=subprocess.PIPE)
    try:
        for n, ch in enumerate(CH, 1):
            print(n, ch["title"], flush=True)
            oldkey = None
            for j in range(ch["duration"] * FPS):
                a, sub = index_at(ch, j)
                pos = clip_pos(n, j, a) if n in (6, 8, 10, 11, 12) else ()
                key = (
                    a,
                    sub,
                    pos,
                    math.floor(j / 30),
                    round(1599 * (ch["start"] + (j + 1) / 30) / 300),
                )
                if key != oldkey:
                    frame_out, event = sample(n, j)
                    raw = frame_out.tobytes()
                oldkey = key
                p.stdin.write(raw)
                if event:
                    LOG.append(dict(video_frame=ch["start"] * 30 + j, chapter=n, **event))
        p.stdin.close()
        check(p.wait() == 0, "Video encoder")
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
    csv_save(OUT / "frame-map.csv", LOG)
    subprocess.run(
        [
            exe,
            "-v",
            "error",
            "-n",
            "-i",
            str(silent),
            "-i",
            str(WORK / "narration.wav"),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "48000",
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=10",
            "-metadata",
            "title=從正常活動學習跌倒偵測｜UR-FALL",
            "-movflags",
            "+faststart",
            str(target),
        ],
        check=True,
    )
    print("Film complete", len(LOG), "grid mappings", target.stat().st_size, "bytes")


if __name__ == "__main__":
    {"preview": preview, "film": video}[sys.argv[1]]()

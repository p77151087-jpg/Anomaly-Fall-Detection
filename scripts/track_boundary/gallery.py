"""Render the saved poses on the corresponding, hash-matched source without inference."""

import hashlib
from collections import defaultdict

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from scripts.predictive_ae.protocol import check, hashes, read, save, table, verify_files
from scripts.sample_pose.gallery import (
    BLUE,
    EDGES,
    GREEN,
    INK,
    LIGHT,
    MUTED,
    PINK,
    STAGES,
    YELLOW,
    text,
)

from .capture import OUT, locked, prev
from .measure import data

VIEW = OUT / "review"
VIDEO = VIEW / "tracking.mp4"
ORDER = ("current", "single_step", "boundary")
DIM = (1600, 900)
POS = (26, 544, 1062)
WIDTH = 512
FPS = 15
KEYS = {
    "fall-19": (47, 49, 53, 62),
    "fall-18": (44, 46, 51),
    "fall-30": (55,),
    "fall-09": (152, 153, 164, 175),
    "fall-08": (75,),
    "adl-35": (141,),
}
LABELS = ("原流程", "單幀補邊", "連續補邊")
SUBS = ("裁到原圖邊界", "沿用左欄前一刻的狀態", "沿用本欄自己的追蹤狀態")
CARD = (18, 37, 55)
RED = (255, 151, 129)
STROKE = (62, 85, 104)


def box(rgb, xy, col, bold):
    a, b, c, d = np.rint(xy).astype(int)
    for thick, color in [(bold + 2, INK), (bold, col)]:
        cv2.rectangle(rgb, (a, b), (c, d), color, thick, cv2.LINE_AA)


def panel(bgr, f, k):
    rgb = np.zeros((590, 640, 3), np.uint8)
    rgb[:480] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # The black region is a fixed plotting space; the white box shows the actual crop.
    rgb[480, :] = STROKE
    arm = f["arms"][k]
    for det in arm["crops"][: len(f["yolo"])]:
        box(rgb, det, YELLOW, 2)
    for p in f["meta"][k]["proposals"]:
        box(rgb, p["actual"], LIGHT, 1)
        box(rgb, p["raw"] if k != "current" else p["clip"], BLUE if p["id"] == 1 else PINK, 3)
    for p in arm["poses"]:
        color = GREEN if p["id"] == 1 else PINK
        points = p["points"]
        clear = [s >= 0.2 and 0 <= x < 640 and 0 <= y < 480 for x, y, s in points]
        xy = np.rint([pt[:2] for pt in points]).astype(int)
        for j, h in EDGES:
            if clear[j] and clear[h]:
                for thick, c in [(6, INK), (3, color)]:
                    cv2.line(rgb[:480], xy[j], xy[h], c, thick, cv2.LINE_AA)
        for j, ok in enumerate(clear):
            if ok:
                cv2.circle(rgb[:480], xy[j], 6, INK, -1, cv2.LINE_AA)
                cv2.circle(rgb[:480], xy[j], 4, color, -1, cv2.LINE_AA)
    return Image.fromarray(rgb).resize((WIDTH, 472), Image.Resampling.LANCZOS)


def lookup():
    raw = {(x["sid"], x["arm"], int(x["fid"])): x for x in table(OUT / "frames.csv")}
    hits = defaultdict(list)
    for x in table(OUT / "endpoints.csv"):
        hits[x["sid"], x["arm"], int(x["source"])].append(x)
    return raw, hits


def template(sid, n, raw, hits):
    page = Image.new("RGB", DIM, INK)
    d = ImageDraw.Draw(page)
    text(d, 28, 22, "追蹤框與邊界補償", 34)
    text(d, 355, 34, "VALIDATION    /    " + sid.upper(), 20, BLUE)
    for i, k in enumerate(ORDER):
        x = POS[i]
        d.rounded_rectangle((x, 85, x + WIDTH - 1, 823), radius=12, fill=CARD)
        text(d, x + 14, 99, LABELS[i], 24)
        text(d, x + WIDTH - 14, 107, SUBS[i], 17, MUTED, anchor="rt")
        for j in range(1, n + 1):
            key = (sid, k, j)
            col = GREEN if int(raw[key]["good"]) else RED if int(raw[key]["tracks"]) else STROKE
            l = x + 14 + int((j - 1) * 484 / n)
            u = x + 14 + int(j * 484 / n) - 1
            d.rectangle((l, 779, u, 790), fill=col)
        text(d, x + 14, 752, "原幀品質", 16, MUTED)
        for a, c, note in zip(
            (277, 344, 433),
            (GREEN, RED, (112, 137, 156)),
            ("達標", "低信心", "缺更新"),
            strict=True,
        ):
            d.rectangle((x + a, 756, x + a + 8, 764), fill=c)
            text(d, x + a + 15, 752, note, 16, MUTED)
    text(
        d,
        26,
        846,
        "黃框  偵測      藍框  追蹤提案      白框  裁切範圍      粉色  其他軌跡",
        18,
        LIGHT,
    )
    text(
        d,
        1574,
        846,
        "畫內信心達 0.2 即標點。整幀需同軌至少 9 點，含畫外點。黑區為圖外。",
        18,
        MUTED,
        anchor="rt",
    )
    return page


def render(base, sid, n, bgr, f, raw, hits):
    page = base.copy()
    d = ImageDraw.Draw(page)
    fid = f["fid"]
    text(
        d,
        1574,
        27,
        f"原幀  {fid:03d} / {n}      {f['ms'] / 1000:.3f} 秒      15 fps 慢放",
        24,
        anchor="rt",
    )
    for i, k in enumerate(ORDER):
        x = POS[i]
        key = sid, k, fid
        rec = raw[key]
        geom = f["meta"][k]["proposals"]
        page.paste(panel(bgr, f, k), (x, 140))
        label = STAGES[rec["stage"]]
        col = GREEN if int(rec["good"]) else RED
        text(d, x + 14, 625, label, 23, col)
        shown = "    ".join(
            "軌 " + v.replace(":", "  ·  ") for v in rec["visible_by_track"].split("|") if v
        )
        text(d, x + 498, 628, "畫內達標點    " + (shown or "—"), 18, LIGHT, anchor="rt")
        if geom:
            g = geom[0]
            h = g["raw"][3] - g["raw"][1]
            hc = g["clip"][3] - g["clip"][1]
            pad = g["pad"][3] if k != "current" else 0
            line = f"軌 {g['id']} 高    預測 {h:.1f}    畫內 {hc:.1f}    下補 {pad} px"
        else:
            line = "無可用追蹤提案"
        text(d, x + 14, 668, line, 19, MUTED)
        if k == "single_step":
            status = "單幀診斷   ·   不串接窗口"
        elif key in hits:
            ends = hits[key]
            status = "30 幀窗口    " + "   /   ".join(
                "合法"
                if int(t["valid"])
                else ("斷軌" if "1:track_gap" in t["status"] else "不合法")
                for t in ends
            )
            if any(int(t["valid"]) and not int(t["valid_good"]) for t in ends):
                status += "   ·   當下同軌未達標"
        else:
            status = "此原幀未對應窗口端點"
        text(d, x + 14, 708, status, 19, BLUE if k != "single_step" else MUTED)
        pos = x + 14 + int((fid - 0.5) * 484 / n)
        d.line((pos, 773, pos, 798), LIGHT, 3)
        d.polygon([(pos - 5, 803), (pos + 5, 803), (pos, 796)], fill=LIGHT)
    return page


def main():
    idx = locked()
    verify_files(read(OUT / "measure.json")["files"])
    VIEW.mkdir(exist_ok=False)
    raw, hits = lookup()
    writer = imageio_ffmpeg.write_frames(
        str(VIDEO),
        DIM,
        fps=FPS,
        codec="libx264",
        quality=7,
        macro_block_size=1,
        output_params=["-preset", "veryfast", "-movflags", "+faststart", "-g", "15"],
    )
    writer.send(None)
    number = 0
    offsets = {}
    try:
        for sid in prev.IDS:
            rows = data(sid)
            base = template(sid, len(rows), raw, hits)
            offsets[sid] = number
            for f, frame in zip(rows, prev.frames(idx, sid), strict=True):
                bgr = frame.image_bgr
                check(
                    hashlib.sha256(bgr.tobytes()).hexdigest() == f["bgr_sha256"]
                    and frame.source_frame_id == f["fid"],
                    "RGB drift",
                )
                page = render(base, sid, len(rows), bgr, f, raw, hits)
                if f["fid"] in KEYS[sid]:
                    page.save(VIEW / f"{sid}-{f['fid']:03d}.png")
                writer.send(page.tobytes())
                number += 1
            print(sid, number, flush=True)
    finally:
        writer.close()
    save(
        OUT / "gallery.json",
        {
            "frames": number,
            "offsets": offsets,
            "fps": FPS,
            "size": DIM,
            "files": hashes(VIEW.iterdir()),
        },
    )


if __name__ == "__main__":
    main()

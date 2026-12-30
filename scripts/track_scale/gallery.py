"""Replay previously measured poses over the exact Validation images. No inference."""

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
VIDEO = VIEW / "scale.mp4"
FPS = 15
DIMS = (1600, 800)
POS = (20, 544, 1068)
ORDER = ("current", "single_step", "scale")
MARKS = {
    "fall-19": [53, 54, 55, 59, 68],
    "fall-18": [44, 46, 47, 49, 51, 52, 58],
    "fall-30": [55, 58],
    "fall-09": [151, 152, 153, 154, 157, 159, 160, 162, 163, 166, 175],
    "fall-08": [75],
    "adl-35": [141],
}
DUP = (153, 157, 159, 160, 162, 163, 166)
CARD = (20, 39, 57)
SALMON = (255, 155, 130)
SLATE = (100, 126, 151)


def rect(rgb, xy, color, bold=2):
    a, b, c, d = np.rint(xy).astype(int)
    for width, col in [(bold + 2, INK), (bold, color)]:
        cv2.rectangle(rgb, (a, b), (c, d), col, width, cv2.LINE_AA)


def panel(bgr, f, k):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    arm = f["arms"][k]
    for det in arm["crops"][: len(f["yolo"])]:
        rect(rgb, det, YELLOW, 2)
    for p in f["meta"][k]["proposals"]:
        if p["confirmed"]:
            color = BLUE if p["id"] == 1 else PINK
            rect(rgb, p["search"], color, 3)
            if p["search"] != p["clip"]:
                rect(rgb, p["clip"], LIGHT, 1)
    for p in arm["poses"]:
        points = p["points"]
        visible = [c >= 0.2 and 0 <= x < 640 and 0 <= y < 480 for x, y, c in points]
        xy = np.rint([z[:2] for z in points]).astype(int)
        color = GREEN if p["id"] == 1 else PINK
        for j, h in EDGES:
            if visible[j] and visible[h]:
                for width, col in [(6, INK), (3, color)]:
                    cv2.line(rgb, xy[j], xy[h], col, width, cv2.LINE_AA)
        for j, ok in enumerate(visible):
            if ok:
                cv2.circle(rgb, xy[j], 6, INK, -1, cv2.LINE_AA)
                cv2.circle(rgb, xy[j], 4, color, -1, cv2.LINE_AA)
    return Image.fromarray(rgb).resize((512, 384), Image.Resampling.LANCZOS)


def lookup():
    raw = {(v["sid"], v["arm"], int(v["fid"])): v for v in table(OUT / "frames.csv")}
    ends = defaultdict(list)
    for v in table(OUT / "endpoints.csv"):
        ends[v["sid"], v["arm"], int(v["source"])].append(v)
    return raw, ends


def template(sid, n, raw):
    page = Image.new("RGB", DIMS, INK)
    d = ImageDraw.Draw(page)
    text(d, 22, 22, "追蹤框尺度保護", 32)
    text(d, 300, 30, "VALIDATION    /    " + sid.upper(), 20, BLUE)
    for i, k in enumerate(ORDER):
        x = POS[i]
        d.rounded_rectangle((x, 82, x + 511, 727), radius=12, fill=CARD)
        text(d, x + 14, 97, ("原流程", "單幀保護", "連續保護")[i], 23)
        text(
            d,
            x + 498,
            103,
            ("依原預測框搜尋", "沿用原流程前一刻的追蹤狀態", "沿用本欄前一刻的追蹤狀態")[i],
            17,
            MUTED,
            anchor="rt",
        )
        text(d, x + 14, 659, "原幀品質", 16, MUTED)
        for a, c, t in zip(
            (195, 261, 348, 430),
            (GREEN, SALMON, SLATE, PINK),
            ("達標", "低信心", "未更新", "雙軌"),
            strict=True,
        ):
            d.rectangle((x + a, 663, x + a + 8, 671), fill=c)
            text(d, x + a + 13, 659, t, 16, MUTED)
        for j in range(n):
            r = raw[sid, k, j + 1]
            color = (
                PINK
                if int(r["tracks"]) > 1
                else GREEN
                if int(r["good"])
                else SALMON
                if int(r["tracks"])
                else SLATE
            )
            d.rectangle(
                (x + 14 + int(j * 484 / n), 686, x + 13 + int((j + 1) * 484 / n), 697), fill=color
            )
    text(d, 22, 750, "黃框  偵測      藍框  主軌搜尋      白框  擴大前      粉色  第二軌", 18)
    text(
        d,
        1578,
        750,
        "標出畫內信心達 0.2 的點。整幀需同軌至少 9 點，含畫外點。僅供診斷。",
        18,
        MUTED,
        anchor="rt",
    )
    return page


def render(base, sid, n, bgr, f, raw, ends):
    page = base.copy()
    d = ImageDraw.Draw(page)
    fid = f["fid"]
    text(
        d,
        1578,
        25,
        f"原幀  {fid:03d} / {n}       {f['ms'] / 1000:.3f} 秒      15 fps 慢放",
        23,
        anchor="rt",
    )
    for i, k in enumerate(ORDER):
        x = POS[i]
        key = sid, k, fid
        rec = raw[key]
        page.paste(panel(bgr, f, k), (x, 138))
        status = STAGES[rec["stage"]]
        if int(rec["tracks"]) > 1:
            status = "雙軌更新"
        col = PINK if int(rec["tracks"]) > 1 else GREEN if int(rec["good"]) else SALMON
        text(d, x + 14, 535, status, 22, col)
        points = "    ".join(
            "軌 " + w.replace(":", " · ") for w in rec["visible_by_track"].split("|") if w
        )
        text(d, x + 498, 538, "畫內達標點    " + (points or "—"), 18, LIGHT, anchor="rt")
        prop = next((p for p in f["meta"][k]["proposals"] if p["id"] == 1), None)
        msg = "主軌無可用提案"
        if prop:
            a, b, c, h = prop["search"]
            msg = f"主軌搜尋框    {c - a:.0f} × {h - b:.0f} px"
            if prop["search"] != prop["clip"]:
                msg += f"    參照第 {prop['ref'][0]} 幀"
        if int(rec["protected"]) and prop and prop["search"] == prop["clip"]:
            msg += "    第二軌擴大"
        text(d, x + 14, 578, msg, 18, MUTED)
        if k == "single_step":
            label = "單幀診斷   ·   不串接窗口"
        elif key in ends:

            def note(e):
                if int(e["valid"]):
                    return "合法" if int(e["valid_good"]) else "合法，當下同軌未達標"
                return "良好樣本不足" if "low_confidence" in e["status"] else "同軌中斷"

            label = "30 幀窗口    " + " / ".join(note(end) for end in ends[key])
        else:
            label = "此原幀沒有對應窗口端點"
        text(d, x + 14, 618, label, 18, BLUE if k != "single_step" else MUTED)
        pos = x + 14 + int((fid - 0.5) * 484 / n)
        d.line((pos, 680, pos, 703), LIGHT, 3)
        d.polygon([(pos - 5, 711), (pos + 5, 711), (pos, 704)], fill=LIGHT)
    return page


def montage(frames):
    out = Image.new("RGB", (1280, 1350), INK)
    d = ImageDraw.Draw(out)
    text(d, 28, 18, "fall-09    /    七幀雙軌更新", 30)
    text(d, 1250, 25, "原始影像、軌跡 1、軌跡 2    ·    同一畫面區域", 19, MUTED, anchor="rt")
    for j, head in enumerate(("原圖局部", "軌跡 1", "軌跡 2")):
        text(d, 210 + 355 * j, 76, head, 19, (LIGHT, GREEN, PINK)[j])
    for i, (fid, f, bgr, iou) in enumerate(frames):
        top = 110 + i * 174
        text(d, 30, top + 40, f"第 {fid} 幀", 23)
        text(d, 30, top + 79, f"IoU  {iou:.3f}", 18, MUTED)
        for j in (0, 1, 2):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if j:
                p = next(p for p in f["arms"]["scale"]["poses"] if p["id"] == j)
                col = GREEN if j == 1 else PINK
                rect(rgb, p["box"], col, 3)
                for x, y, s in p["points"]:
                    if s >= 0.2 and 0 <= x < 640 and 0 <= y < 480:
                        cv2.circle(rgb, (round(x), round(y)), 6, INK, -1, cv2.LINE_AA)
                        cv2.circle(rgb, (round(x), round(y)), 4, col, -1, cv2.LINE_AA)
            tile = Image.fromarray(rgb[260:480, 0:460]).resize((340, 163), Image.Resampling.LANCZOS)
            out.paste(tile, (210 + 355 * j, top))
    return out


def main():
    idx = locked()
    verify_files(read(OUT / "measure.json")["files"])
    VIEW.mkdir(exist_ok=False)
    raw, ends = lookup()
    writer = imageio_ffmpeg.write_frames(
        str(VIDEO),
        DIMS,
        fps=FPS,
        codec="libx264",
        quality=7,
        macro_block_size=1,
        output_params=["-preset", "veryfast", "-movflags", "+faststart", "-g", "15"],
    )
    writer.send(None)
    number = 0
    offsets = {}
    dups = []
    try:
        for sid in prev.IDS:
            rows = data(sid)
            offsets[sid] = number
            base = template(sid, len(rows), raw)
            for f, frame in zip(rows, prev.frames(idx, sid), strict=True):
                bgr = frame.image_bgr
                fid = f["fid"]
                check(
                    hashlib.sha256(bgr.tobytes()).hexdigest() == f["bgr_sha256"]
                    and fid == frame.source_frame_id,
                    "Changed source",
                )
                page = render(base, sid, len(rows), bgr, f, raw, ends)
                if fid in MARKS[sid]:
                    page.save(VIEW / f"{sid}-{fid:03d}.png")
                if sid == "fall-09" and len(f["arms"]["scale"]["poses"]) > 1:
                    dups.append((fid, f, bgr.copy(), float(raw[sid, "scale", fid]["max_pair_iou"])))
                writer.send(page.tobytes())
                number += 1
            print(sid, number, flush=True)
    finally:
        writer.close()
    check(tuple(v[0] for v in dups) == DUP, "Double track list")
    montage(dups).save(VIEW / "fall-09-duplicates.png")
    save(
        OUT / "gallery.json",
        {
            "frames": number,
            "offsets": offsets,
            "fps": FPS,
            "size": DIMS,
            "files": hashes(VIEW.iterdir()),
        },
    )


if __name__ == "__main__":
    main()

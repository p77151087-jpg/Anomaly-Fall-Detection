"""Render the three scale-protected pipelines from the measured RGB and tracks."""

import hashlib
from collections import defaultdict

import cv2
import imageio_ffmpeg
from PIL import Image, ImageDraw

from scripts.predictive_ae.protocol import check, hashes, read, save, table, verify_files
from scripts.sample_pose.gallery import BLUE, GREEN, INK, LIGHT, MUTED, PINK, STAGES, YELLOW, text
from scripts.track_scale.gallery import CARD, DIMS, FPS, POS, SALMON, SLATE, panel

from .capture import locked
from .measure import data
from .observe import OUT, prev

VIEW = OUT / "review"
VIDEO = VIEW / "association.mp4"
ORDER = ("scale", "suppress", "associate")
MARKS = {
    "fall-19": [47, 53, 55, 59, 68],
    "fall-18": [46, 47, 48, 49, 52],
    "fall-30": [55, 57, 58, 69],
    "fall-09": [
        146,
        150,
        151,
        152,
        153,
        154,
        157,
        158,
        159,
        160,
        161,
        162,
        163,
        166,
        175,
        176,
        177,
        184,
    ],
    "fall-08": [75],
    "adl-35": [141],
}
DUP = (153, 157, 159, 160, 162, 163, 166)
LABELS = ("尺度保護", "只抑制建軌", "抑制＋重新關聯")


def lookup():
    raw = {(v["sid"], v["arm"], int(v["fid"])): v for v in table(OUT / "frames.csv")}
    ends = defaultdict(list)
    for v in table(OUT / "endpoints.csv"):
        ends[v["sid"], v["arm"], int(v["source"])].append(v)
    return raw, ends


def template(sid, n, raw):
    page = Image.new("RGB", DIMS, INK)
    d = ImageDraw.Draw(page)
    text(d, 22, 22, "重複追蹤與關聯", 32)
    text(d, 300, 30, "VALIDATION    /    " + sid.upper(), 20, BLUE)
    for i, k in enumerate(ORDER):
        x = POS[i]
        d.rounded_rectangle((x, 82, x + 511, 727), radius=12, fill=CARD)
        text(d, x + 14, 97, LABELS[i], 23)
        text(
            d,
            x + 498,
            103,
            ("原配對與建軌", "保留原配對姿態", "優先保留畫內達標點較多者")[i],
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
    text(d, 22, 750, "黃框  偵測      藍框  主軌搜尋      白框  擴大前      粉色  其他軌跡", 18)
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

        v = f["events"][k]
        dec = v.get("decisions", [])
        births = v.get("births", [j for j in v["unmatched"] if v["dets"][j]["score"] >= 0.4])
        detail = f"姿態候選 {len(v['dets'])}    "
        if dec:
            first = dec[0]
            a, b = (first[z + "_rank"][0] for z in ("original", "competitor"))
            detail += f"原配對 {a} 點  /  競爭 {b} 點    " + (
                "改配原軌" if first["swapped"] else "抑制建軌"
            )
        elif births:
            detail += f"新增 {len(births)} 條暫定軌"
        else:
            detail += f"暫定 {rec['tentative_now']}    已確認未更新 {rec['confirmed_stale']}"
        text(d, x + 14, 578, detail, 18, YELLOW if dec or births else MUTED)
        if key in ends:

            def note(e):
                if int(e["valid"]):
                    return "合法" if int(e["valid_good"]) else "合法，當下未達標"
                return "良好樣本不足" if "low_confidence" in e["status"] else "同軌中斷"

            label = "   /   ".join(f"窗口 {e['tick']}    " + note(e) for e in ends[key])
        else:
            label = "此原幀沒有對應窗口端點"
        text(d, x + 14, 618, label, 18, BLUE)
        pos = x + 14 + int((fid - 0.5) * 484 / n)
        d.line((pos, 680, pos, 703), LIGHT, 3)
        d.polygon([(pos - 5, 711), (pos + 5, 711), (pos, 704)], fill=LIGHT)
    return page


def montage(frames):
    out = Image.new("RGB", (1600, 1370), INK)
    d = ImageDraw.Draw(out)
    text(d, 24, 18, "fall-09   /   原有雙軌的 7 幀", 28)
    text(
        d,
        1572,
        24,
        "綠色為主軌，粉色為另一條已確認軌跡。第 166 幀右欄另有一條暫定軌。",
        18,
        MUTED,
        anchor="rt",
    )
    for j, head in enumerate(("原始畫面", *LABELS)):
        text(d, 134 + 365 * j, 76, head, 20, (LIGHT, PINK, BLUE, GREEN)[j])
    for i, (fid, f, bgr, _) in enumerate(frames):
        top = 110 + i * 178
        text(d, 22, top + 60, f"第 {fid} 幀", 20)
        text(d, 22, top + 96, f"{f['ms'] / 1000:.3f} 秒", 16, MUTED)
        rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize(
            (512, 384), Image.Resampling.LANCZOS
        )
        for j, img in enumerate((rgb, *(panel(bgr, f, k) for k in ORDER))):
            out.paste(
                img.crop((0, 207, 374, 384)).resize((350, 166), Image.Resampling.LANCZOS),
                (134 + 365 * j, top),
            )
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

"""Render the control and the two causal readout policies from the measured RGB and tracks."""

import hashlib
from collections import defaultdict

import cv2
import imageio_ffmpeg
from PIL import Image, ImageDraw

from scripts.predictive_ae.protocol import check, hashes, read, save, table, verify_files
from scripts.sample_pose import protocol as prev
from scripts.sample_pose.gallery import BLUE, GREEN, INK, LIGHT, MUTED, PINK, STAGES, YELLOW, text
from scripts.track_scale.gallery import CARD, DIMS, FPS, POS, SALMON, SLATE, panel

from .capture import OUT
from .execute import locked
from .measure import data

VIEW = OUT / "review"
VIDEO = VIEW / "adaptive.mp4"
ORDER = ("associate", "local_readout", "parallel_readout")
MARKS = {
    "fall-19": [47, 53, 55, 59, 68],
    "fall-18": [46, 47, 48, 49, 52],
    "fall-30": [55, 57, 58, 69],
    "fall-09": [
        145,
        146,
        148,
        149,
        150,
        151,
        152,
        153,
        154,
        155,
        157,
        159,
        160,
        162,
        163,
        166,
        167,
        174,
        175,
        184,
    ],
    "fall-08": [75],
    "adl-35": [141],
}
LABELS = ("前輪關聯", "同軌原框", "平行原框")


def lookup():
    raw = {(v["sid"], v["arm"], int(v["fid"])): v for v in table(OUT / "frames.csv")}
    ends = defaultdict(list)
    for v in table(OUT / "endpoints.csv"):
        ends[v["sid"], v["arm"], int(v["source"])].append(v)
    history = {
        (v["sid"], v["arm"], v["tick"]): v["good"]
        for v in table(OUT / "history.csv")
        if v["track"] == "1"
    }
    for entries in ends.values():
        for v in entries:
            v["count"] = history.get((v["sid"], v["arm"], v["tick"]), "—")
    return raw, ends


def template(sid, n, raw):
    page = Image.new("RGB", DIMS, INK)
    d = ImageDraw.Draw(page)
    text(d, 22, 22, "自適應裁切", 32)
    text(d, 300, 30, "VALIDATION    /    " + sid.upper(), 20, BLUE)
    for i, k in enumerate(ORDER):
        x = POS[i]
        d.rounded_rectangle((x, 82, x + 511, 727), radius=12, fill=CARD)
        text(d, x + 14, 97, LABELS[i], 23)
        text(
            d,
            x + 498,
            103,
            ("尺度保護＋重複追蹤抑制", "優先比較同一軌跡的未擴張框", "另取原流程預測框重做姿態")[i],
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
    text(d, 22, 750, "黃框  偵測      藍框  主軌搜尋      白框  主軌原框      粉色  其他軌跡", 18)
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

        info = f["policies"].get(k)
        accepted = info and info["reason"] == "accepted"
        if accepted:
            detail = "採用重裁切骨架    ·    保留主軌狀態"
        elif info and info["retry"]:
            detail = "重裁切未通過    ·    保留前輪姿態"
        elif rec["swaps"] == "1":
            detail = "改配原軌    ·    阻止重複建軌"
        elif int(rec["actions"]):
            detail = "抑制重複建軌"
        elif int(rec["tentative_now"]):
            detail = "另有暫定軌" if int(rec["tracks"]) else "等待確認"
        else:
            detail = "當幀追蹤更新" if int(rec["tracks"]) else "沒有已確認的姿態"
        text(d, x + 14, 578, detail, 18, YELLOW if accepted else MUTED)
        if key in ends:

            def note(e):
                if int(e["valid"]):
                    return "合法" if int(e["valid_good"]) else "合法，當幀未達標"
                return "品質不足" if "low_confidence" in e["status"] else "同軌中斷"

            label = "  /  ".join(
                f"窗口 {e['tick']}    良好 {e['count']}/30    {note(e)}" for e in ends[key]
            )
        else:
            label = "此原幀沒有對應窗口端點"
        text(d, x + 14, 618, label, 18, BLUE)
        pos = x + 14 + int((fid - 0.5) * 484 / n)
        d.line((pos, 680, pos, 703), LIGHT, 3)
        d.polygon([(pos - 5, 711), (pos + 5, 711), (pos, 704)], fill=LIGHT)
    return page


def summary(frames, *, portable=False):
    out = Image.new("RGB", (1600, 1180), INK)
    d = ImageDraw.Draw(out)
    text(d, 28, 22, "fall-09    /    裁切改變的兩幀", 30)
    text(
        d,
        1572,
        28,
        "原圖局部與同軌輸出    ·    點數為畫內信心達 0.2 的關節"
        if portable
        else "原圖局部與同軌輸出    ·    點數為畫內信心 ≥ 0.2 的關節",
        19,
        MUTED,
        anchor="rt",
    )
    for j, head in enumerate(("原始畫面", *LABELS)):
        text(d, 150 + 360 * j, 90, head, 22, (LIGHT, MUTED, GREEN, BLUE)[j])
    for i, (f, bgr) in enumerate(frames):
        fid = f["fid"]
        top = 130 + i * 270
        text(d, 21, top + 40, f"第 {fid} 幀", 20)
        text(d, 21, top + 76, f"{f['ms'] / 1000:.3f} 秒", 16, MUTED)
        rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize(
            (512, 384), Image.Resampling.LANCZOS
        )
        for j, img in enumerate((rgb, *(panel(bgr, f, k) for k in ORDER))):
            x = 150 + 360 * j
            out.paste(
                img.crop((80, 205, 385, 384)).resize((346, 203), Image.Resampling.LANCZOS), (x, top)
            )
            if j:
                k = ORDER[j - 1]
                points = f["arms"][k]["poses"][0]["points"]
                n = sum(c >= 0.2 and 0 <= a < 640 and 0 <= b < 480 for a, b, c in points)
                text(
                    d,
                    x + 6,
                    top + 218,
                    f"{n} 點    左腕 {points[5][2]:.3f}    左踝 {points[11][2]:.3f}",
                    18,
                    GREEN if n >= 9 else SALMON,
                )
    text(d, 28, 685, "21 個窗口的良好樣本數", 26)
    text(d, 1572, 693, "每窗至少 24 / 30 個良好樣本，且同軌連續。", 18, MUTED, anchor="rt")
    focus = table(OUT / "focus.csv")
    for j in range(21):
        text(d, 268 + 61 * j, 753, str(154 + j), 16, MUTED, anchor="mt")
    for i, k in enumerate(ORDER):
        y = 793 + 77 * i
        text(d, 28, y + 16, LABELS[i], 21)
        entries = [e for e in focus if e["arm"] == k and 154 <= int(e["tick"]) <= 174]
        check(len(entries) == 21, "Focus width")
        for j, v in enumerate(entries):
            x = 240 + 61 * j
            d.rounded_rectangle(
                (x, y, x + 54, y + 55),
                radius=6,
                fill=(20, 78, 74) if int(v["valid"]) else (90, 46, 46),
            )
            text(
                d, x + 27, y + 17, v["good"], 20, GREEN if int(v["valid"]) else SALMON, anchor="mt"
            )
    text(
        d,
        28,
        1046,
        "同軌原框讓第 149、150 幀達標，全部 21 個重疊窗口都從 23 個良好樣本增加到 25 個。",
        23,
    )
    text(
        d,
        28,
        1101,
        "窗口 154 仍有當幀信心不足。這裡檢查骨架輸入，未執行 AE 或警示判定。",
        20,
        MUTED,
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
    focus = []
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
                if sid == "fall-09" and fid in (149, 150):
                    focus.append((f, bgr.copy()))
                writer.send(page.tobytes())
                number += 1
            print(sid, number, flush=True)
    finally:
        writer.close()
    check(len(focus) == 2, "Missing focus")
    summary(focus).save(VIEW / "fall-09-comparison.png")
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

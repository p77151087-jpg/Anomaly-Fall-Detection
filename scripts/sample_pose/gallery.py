"""Local-only replay of recorded observations. Construct figures and video without inference."""

import hashlib
import json
from functools import cache
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fall_detect.io_utils import sha256
from fall_detect.models.weights import import_upstream
from fall_detect.visualization.video import EDGES
from scripts.predictive_ae.protocol import check, hashes, read, save, table, verify_files

from .inference import raw_xy
from .measure import PAIR, data, inside, masks
from .protocol import IDS, OUT, SRC, frames, verify

VIEW = OUT / "comparison"
MARKS = {
    "fall-19": [47, 49, 52, 53, 57, 64],
    "fall-18": [46, 47, 51, 55, 64],
    "fall-30": [51, 50, 57, 58, 61],
    "fall-09": [149, 145, 154, 165, 174],
    "fall-08": [75, 49, 73, 78, 88],
    "adl-35": [141, 32, 90, 190, 265],
}
MESSAGES = {
    "fall-19": "第 33–61 幀是人工標示的轉換階段，第 62–100 幀為倒地階段。兩版在倒地階段都沒有良好幀。",
    "fall-18": "人工落地界限為第 40–47 幀。還原版增加的 18 個合法端點皆晚於此範圍。",
    "fall-30": "落地界限為第 50–57 幀。還原版多 1 個合法端點，該端點當前骨架仍未達標。",
    "fall-09": "現行版第 145–149、153、154 幀品質未達標。還原版在該段保有連續骨架，增加 21 個合法端點。",
    "fall-08": "兩版都有 60 / 62 個合法端點。這段用來比對品質相近時的關節位置。",
    "adl-35": "正常活動對照。兩版都有 252 / 254 個合法端點。原影格與 30 Hz 取樣數不同。",
}
NOTES = {
    "fall-19": {
        47: "左側偵測框位於背包，兩版靠追蹤框續接。人工對照顯示還原版左踝更近，右腕更遠。",
        49: "左肩距人工點由 9.1 增至 12.0 像素。多畫出關節不保證定位較準。",
        52: "現行達標 7 點，還原達標 13 點。人物已部分出框，注意還原版手、膝、踝的位置接近重疊。",
        53: "還原版第 53–56 幀沒有當幀確認骨架。現行此處只剩 4 點達標，30 幀窗口仍合法。",
        57: "追蹤更新恢復，兩版都未達整幀門檻。切換到低信心點可查看被隱藏的估計。",
        64: "兩版都有軌跡，但都不符合課堂品質。切換 Sample 畫法就會出現線條，不能當成正確定位。",
    },
    "fall-18": {
        47: "現行版由這一幀起失去已確認更新。還原版仍有更新，但這一幀的點數未達標。",
        51: "現行追蹤提案已縮成約 16 × 12 像素，下一幀沒有可用提案。還原版保留較大範圍。",
    },
    "fall-30": {
        50: "現行達標 10 點，還原版只有 8 點。這是六片中唯一由良好變為不合格的原幀。",
        57: "兩版當幀均未達標，還原版剛好保留合法的歷史窗口。",
    },
}
STAGES = {
    "good": "良好",
    "tentative": "追蹤待確認",
    "low_confidence": "信心不足",
    "no_confirmed_update": "缺少追蹤更新",
    "no_crop": "無提案",
    "no_pose_after_nms": "無保留骨架",
}
YELLOW = (255, 202, 86)
BLUE = (100, 193, 255)
PINK = (255, 100, 193)
GREEN = (110, 239, 206)
INK = (9, 20, 33)
LIGHT = (233, 243, 251)
MUTED = (163, 190, 212)


def to_view(row, arm, stats):
    a = row["arms"][arm]
    poses = a["poses"]
    check(len(poses) <= 1, "Only unique tracks in the viewer")
    pts = poses[0]["points"] if poses else []
    proposals = a["crops"][len(row["yolo"]) :]
    if arm == "sample":
        proposals = [raw_xy(np.reshape(b, (2, 2)), 640, 480).flatten().tolist() for b in proposals]
    clear = sum(x[2] >= 0.2 for x in pts)
    return {
        "pts": pts,
        "clear": clear,
        "visible": int(inside(np.array(pts))[np.array(pts)[:, 2] >= 0.2].sum()) if pts else 0,
        "proposals": proposals,
        "status": STAGES[stats["stage"]],
    }


def encode(row, sid, stats, ticks, annotations):
    f = row["fid"]
    return dict(
        fid=f,
        ms=row["ms"],
        tick=ticks.get((sid, f), []),
        det=[[(v - (48 if i % 2 else 0)) / 0.6 for i, v in enumerate(b[:4])] for b in row["yolo"]],
        human=annotations.get(f, []) if sid == "fall-19" else [],
        **{k: to_view(row, k, stats[sid, k, f]) for k in PAIR},
    )


@cache
def font(size, bold):
    return ImageFont.truetype("C:/Windows/Fonts/msjh" + ("bd" if bold else "") + ".ttc", size)


def text(d, x, y, s, size=20, c=LIGHT, b=True, anchor="lt"):
    d.text((x, y), s, font=font(size, b), fill=c, anchor=anchor)


def draw_panel(image, r, k, strict=True):
    rgb = image.copy()
    if k != "raw" and r[k]["pts"]:
        pts = np.array(r[k]["pts"], np.float32)
        clear, demo, loose = masks(pts)
        show = demo if strict else loose
        xy = np.rint(pts[:, :2]).astype(int)
        for a, b in EDGES:
            if show[a] and show[b]:
                col = GREEN if clear[a] and clear[b] else YELLOW
                cv2.line(rgb, xy[a], xy[b], INK, 6, cv2.LINE_AA)
                cv2.line(rgb, xy[a], xy[b], col, 3, cv2.LINE_AA)
        for j in np.where(show)[0]:
            color = (LIGHT if j not in (1, 2) else YELLOW) if clear[j] else YELLOW
            cv2.circle(rgb, xy[j], 5, INK, -1, cv2.LINE_AA)
            cv2.circle(rgb, xy[j], 3, color, -1, cv2.LINE_AA)
    boxes = r["det"] if k == "raw" else r[k]["proposals"]
    for box in boxes:
        xy = np.rint(box).astype(int)
        for w, color in [(4, INK), (2, YELLOW if k == "raw" else BLUE)]:
            cv2.rectangle(rgb, xy[:2], xy[2:], color, w, cv2.LINE_AA)
    for pt in r["human"]:
        xy = np.rint(pt).astype(int)
        cv2.circle(rgb, xy, 8, INK, 4, cv2.LINE_AA)
        cv2.circle(rgb, xy, 8, PINK, 2, cv2.LINE_AA)
    return Image.fromarray(rgb)


def video_frame(image, r, sid):
    page = Image.new("RGB", (1952, 680), INK)
    d = ImageDraw.Draw(page)
    text(d, 12, 14, "UR-FALL   /   骨架流程對照", 27)
    text(
        d,
        540,
        16,
        f"{sid}    ·    第 {r['fid']:03d} 幀    ·    原始時間 {r['ms'] / 1000:.3f} 秒",
        24,
        GREEN,
    )
    text(
        d,
        1938,
        18,
        "VALIDATION     /     每秒 15 幀慢放     /     僅比較骨架",
        19,
        MUTED,
        anchor="rt",
    )
    for i, (k, t) in enumerate(
        zip(
            ("raw", "current", "sample"),
            ("原始影格", "現行 AlphaPose　原圖 256 × 192", "Sample 還原　補邊圖 224 × 160"),
            strict=True,
        )
    ):
        x = 8 + 648 * i
        text(d, x + 5, 67, t, 21)
        note = f"偵測框 {len(r['det'])}" if k == "raw" else f"{r[k]['status']}   {r[k]['clear']}/13"
        color = YELLOW if k == "raw" or r[k]["clear"] < 9 else GREEN
        text(d, x + 635, 68, note, 20, color, anchor="rt")
        page.paste(draw_panel(image, r, k), (x, 103))
    text(d, 12, 600, "黃框  人物偵測候選", 20, YELLOW)
    text(d, 265, 600, "藍框  追蹤提案", 20, BLUE)
    text(d, 474, 600, "粉紅圈  人工標記的修正位置", 20, PINK)
    text(
        d,
        1938,
        600,
        "兩版同一畫法    /    至少 9 點達標才顯示骨架    /    超界或信心低於 0.2 的點隱藏",
        20,
        MUTED,
        anchor="rt",
    )
    text(d, 12, 639, MESSAGES[sid], 21, LIGHT, False)
    return page


def contact(snapshots):
    sheet = Image.new("RGB", (1612, 1200), INK)
    d = ImageDraw.Draw(sheet)
    text(d, 20, 15, "fall-19   /   同一影格，分開看偵測、追蹤與骨架品質", 30)
    text(d, 20, 64, "黃框  YOLO 偵測", 20, YELLOW)
    text(d, 230, 64, "藍框  追蹤提案", 20, BLUE)
    text(d, 430, 64, "粉紅圈  人工修正位置", 20, PINK)
    text(d, 1592, 64, "同一原圖局部對照　·　未改動模型門檻", 19, MUTED, anchor="rt")
    for x, t in zip([20, 547, 1074], ["原始影格", "現行 AlphaPose", "Sample 還原"], strict=True):
        text(d, x, 110, t, 22, GREEN)
    for j, fid in enumerate((47, 52, 53, 64)):
        image, r = snapshots[fid]
        y = 145 + j * 251
        for x, k in zip([20, 547, 1074], ["raw", "current", "sample"], strict=True):
            panel = draw_panel(image, r, k).crop((70, 255, 590, 480))
            sheet.paste(panel, (x, y))
            note = f"第 {fid} 幀" if k == "raw" else f"{r[k]['status']}   {r[k]['clear']}/13"
            d.rectangle((x, y, x + 180, y + 34), fill=INK)
            text(d, x + 6, y + 6, note, 17, LIGHT)
    text(
        d,
        20,
        1151,
        "第 52 幀還原版較完整，第 53 幀起卻先中斷。兩邊在第 64 幀都有觀測，均未達整幀顯示條件。",
        21,
        LIGHT,
        False,
    )
    with (VIEW / "fall-19.png").open("xb") as fh:
        sheet.save(fh, "PNG")


def style_control(image, r):
    from fn import draw_single

    sheet = Image.new("RGB", (1320, 880), INK)
    d = ImageDraw.Draw(sheet)
    text(d, 16, 18, "fall-19   /   第 64 幀　同一組點，換畫法會怎樣？", 30)
    text(
        d,
        16,
        68,
        "上排使用課堂品質限制，下排用上游 draw_single 畫在補邊圖後映回。兩排的關節估計完全相同。",
        20,
        MUTED,
        False,
    )
    for i, k in enumerate(PAIR):
        x = 16 + 648 * i
        pts = np.asarray(r[k]["pts"], np.float32)
        text(
            d,
            x,
            117,
            ("現行 AlphaPose" if i == 0 else "Sample 還原") + f"　達標 {r[k]['clear']} / 13 點",
            21,
        )
        block = draw_panel(image, r, k).crop((0, 170, 640, 480))
        sheet.paste(block, (x, 153))
        pts[:, :2] = (pts[:, :2] + 0.5) * 0.6 - 0.5 + [0, 48]
        padded = cv2.copyMakeBorder(
            cv2.resize(image, (384, 288)), 48, 48, 0, 0, cv2.BORDER_CONSTANT
        )
        loose = draw_single(padded, pts)
        show = cv2.resize(loose[48:336], (640, 480))[170:]
        sheet.paste(Image.fromarray(show), (x, 516))
        text(d, x, 480, "上游畫法　信心 > 0.05，另畫肩中點", 19, YELLOW)
    text(
        d,
        16,
        842,
        "彩色線條不代表關節位置正確。此幀人體已部分出框，兩版都沒有合法窗口。",
        19,
        LIGHT,
        False,
    )
    with (VIEW / "draw-rule.png").open("xb") as fh:
        sheet.save(fh, "PNG")


def make():
    index = verify()
    import_upstream(index["preparation_config"])
    from fn import COCO_PAIR, LINE_COLORS, POINT_COLORS

    verify_files(read(OUT / "measure.json")["files"])
    stats = {(r["sid"], r["arm"], int(r["fid"])): r for r in table(OUT / "frames.csv")}
    totals = {(r["sid"], r["arm"]): r for r in table(OUT / "clips.csv")}
    valid = {(r["sid"], r["arm"], r["tick"]): r["valid"] for r in table(OUT / "endpoints.csv")}
    tick = {}
    for r in table(OUT / "samples.csv"):
        if r["arm"] == "current" and r["source"]:
            state = [
                {"1": "合法", "0": "無效", None: "暖機"}[valid.get((r["sid"], k, r["tick"]))]
                for k in PAIR
            ]
            tick.setdefault((r["sid"], int(r["source"])), []).append([r["tick"], *state])
    annotations = {}
    for r in table(OUT / "human.csv"):
        if r["arm"] == "current" and r["group"] == "whole_visible":
            annotations.setdefault(int(r["fid"]), []).append(
                [float(r["reviewed_x"]), float(r["reviewed_y"])]
            )
    VIEW.mkdir(exist_ok=False)
    folder = VIEW / "frames"
    folder.mkdir()
    clips = {}
    snaps = {}
    video = VIEW / "comparison.mp4"
    check(not video.exists(), "Existing MP4")
    writer = imageio_ffmpeg.write_frames(
        str(video),
        (1952, 680),
        fps=15,
        codec="libx264",
        quality=6,
        macro_block_size=1,
        output_params=["-preset", "veryfast", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for sid in IDS:
            rows = []
            for frame, row in zip(frames(index, sid), data(sid), strict=True):
                check(
                    row["fid"] == frame.source_frame_id == len(rows) + 1
                    and row["ms"] == frame.timestamp_ms
                    and hashlib.sha256(frame.image_bgr.tobytes()).hexdigest() == row["bgr_sha256"],
                    "Frame digest mismatch",
                )
                r = encode(row, sid, stats, tick, annotations)
                rows.append(r)
                ok, buf = cv2.imencode(".jpg", frame.image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
                check(ok, "Image encoding error")
                with (folder / f"{sid}-{r['fid']}.jpg").open("xb") as f:
                    f.write(buf.tobytes())
                img = cv2.cvtColor(frame.image_bgr, cv2.COLOR_BGR2RGB)
                writer.send(video_frame(img, r, sid).tobytes())
                if sid == "fall-19" and r["fid"] in (47, 52, 53, 64):
                    snaps[r["fid"]] = img, r
            clips[sid] = {
                "rows": rows,
                "marks": MARKS[sid],
                "message": MESSAGES[sid],
                "notes": NOTES.get(sid, {}),
                "total": int(totals[sid, "current"]["scheduled"]),
                "good": [int(totals[sid, k]["good"]) for k in PAIR],
                "valid": [int(totals[sid, k]["valid"]) for k in PAIR],
            }
            print(sid, len(rows), flush=True)
    finally:
        writer.close()
    contact(snaps)
    style_control(*snaps[64])
    study = {
        "clips": clips,
        "edges": EDGES,
        "sampleEdges": COCO_PAIR,
        "colors": POINT_COLORS,
        "lines": LINE_COLORS,
    }
    with (VIEW / "data.js").open("x", encoding="utf-8") as f:
        f.write(
            "const study="
            + json.dumps(study, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
            + ";"
        )
    with (VIEW / "index.html").open("xb") as f:
        f.write((SRC / "viewer.html").read_bytes())
    save(
        OUT / "comparison.json",
        {
            "program": sha256(Path(__file__)),
            "files": hashes([p for p in VIEW.rglob("*") if p.is_file()]),
        },
    )


if __name__ == "__main__":
    make()

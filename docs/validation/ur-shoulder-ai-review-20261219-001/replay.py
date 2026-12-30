"""Create or check a local, silent, annotated replay; never change demo frames or decisions."""

import csv
import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from review import OLD, OUT, RESULT, audit, check, digest, load

MOVIE = OUT / "shoulder-review.mp4"
INDEX = OUT / "playback-map.csv"
# Inclusive intervals, 30 Hz. The later fall-09 and fall-30 events must be included.
SPANS = {"fall-19": (30, 66), "fall-09": (122, 184), "fall-18": (24, 57), "fall-30": (32, 66)}
INK, DARK, MUTED = "#11293A", "#0B1E2D", "#435D6A"
TEAL, MINT, SALMON, GOLD = "#006A66", "#6BE2CB", "#AF2C32", "#88500C"
PAPER, RULE = "#F3F7F7", "#CBDBDC"
W = 1280
H = 720


@lru_cache(maxsize=48)
def font(size, kind="b"):
    name = {"b": "msjhbd.ttc", "r": "msjh.ttc", "m": "consolab.ttf", "e": "segoeuib.ttf"}[kind]
    return ImageFont.truetype(str(Path("C:/Windows/Fonts") / name), size)


def layout(photo, clip, row, chapter, freeze):
    img = Image.new("RGB", (W, H), DARK)
    draw = ImageDraw.Draw(img)

    def put(x, y, s, size, color=INK, kind="b", right=False):
        face = font(size, kind)
        box = draw.textbbox((x, y), s, font=face, anchor="rm" if right else "lm")
        check(box[2] <= W - 25 and box[0] >= 24 and box[3] <= H - 15, (s, box))
        draw.text((x, y), s, fill=color, font=face, anchor="rm" if right else "lm")
        return box

    sid = clip["sequence_id"]
    now = row["sample_index"]
    pos = row["sample_ms"] / 1000
    count = row["history_events"]
    state = row["current"]
    good = row["pose_good"]
    first = now == clip["first_alarm_sample_index"]
    alert = state == "suspected_fall"
    # The body of the original video and both original headers remain intact.
    img.paste(Image.fromarray(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)), (48, 84))
    draw.rectangle((736, 0, W - 1, H - 1), fill=PAPER)
    draw.rounded_rectangle((48, 29, 55, 55), radius=3, fill=MINT)
    put(70, 41, "雙肩警示覆核", 25, "#F5FCFF")
    put(248, 42, "VALIDATION", 16, MINT, "e")
    speed = "首警示定格" if freeze and first else "狀態定格" if freeze else "0.25×  慢放"
    put(687, 42, speed, 20, MINT, right=True)
    put(778, 57, sid, 43, INK, "e")
    put(1235, 57, f"{chapter:02d} / 04", 24, TEAL, "m", True)
    for idx in range(4):
        x = 778 + idx * 116
        draw.rectangle((x, 101, x + 106, 105), fill=TEAL if idx == chapter - 1 else RULE)
    put(778, 154, "原片時間", 21, MUTED)
    put(1235, 153, f"{pos:.3f} s", 34, INK, "m", True)
    if alert:
        title = "正在警示"
        why = {"shoulder": "雙肩下降達到警示條件", "wide": "AE 重建誤差達到警示條件"}[
            row["active_branch"]
        ]
        fg, bg = SALMON, "#FDE6E2"
    elif state == "unknown":
        title = "無法判定"
        why = {
            "low_confidence": "骨架信心不足",
            "no_person": "人物追蹤中斷",
            "track_gap": "追蹤資料不連續",
        }.get(row["reason"], "骨架或追蹤資料不足")
        if row["active_branch"] and not good:
            why += "，隱藏當前警示"
        fg, bg = GOLD, "#FDEDCF"
    elif state == "warming_up":
        title, why, fg, bg = "收集資料中", "等待連續有效時間窗", MUTED, "#DFEAED"
    else:
        title, why, fg, bg = "未警示", "目前訊號未達警示條件", TEAL, "#D8EFEB"
    draw.rounded_rectangle((776, 196, 1238, 379), radius=17, fill=bg)
    draw.ellipse((801, 225, 812, 236), fill=fg)
    put(825, 230, "當前狀態", 19, fg)
    put(800, 280, title, 41, fg)
    put(800, 340, why, 21, fg)
    put(778, 430, "事件紀錄", 21, MUTED)
    if count:
        put(
            1235,
            430,
            f"第 {count} 筆   /   {row['last_event_ms'] / 1000:.3f} s",
            24,
            INK,
            right=True,
        )
    else:
        put(1235, 430, "尚無事件", 23, MUTED, right=True)
    draw.line((778, 476, 1235, 476), fill=RULE, width=2)
    put(778, 520, "AI 覆核", 20, TEAL)
    put(1235, 520, f"首次警示   {clip['first_alarm_ms'] / 1000:.3f} s", 19, MUTED, right=True)
    short = clip["ai_judgments"]["brief"]
    box = put(778, 571, short, 24)
    check(box[2] < 1243, box)
    extra = {
        "fall-19": "骨架錯位的原人工標註仍保留",
        "fall-09": "第二筆事件仍屬同一次跌倒過程",
        "fall-18": "距最早可能落地僅 1 毫秒",
        "fall-30": "第二筆事件僅更新歷史紀錄",
    }[sid]
    put(778, 615, extra, 21, MUTED, "r")
    put(778, 678, "左側 ACTION 為獨立動作分類", 18, MUTED, "r")
    return np.asarray(img)


def segments(report, records):
    for n, clip in enumerate(report["clips"], 1):
        sid = clip["sequence_id"]
        start, end = SPANS[sid]
        rows = [r for r in records if r["sequence_id"] == sid]
        cap = cv2.VideoCapture(str(OLD / f"media/{sid}.mp4"))
        try:
            for i in range(end + 1):
                ok, photo = cap.read()
                check(ok, sid)
                if i < start:
                    continue
                r = rows[i]
                hold = (
                    42
                    if i == clip["first_alarm_sample_index"]
                    else 30
                    if i in clip["withheld_active_indices"]
                    else 0
                )
                for repeat, freeze in [(4, False), (hold, True)]:
                    if repeat:
                        yield layout(photo, clip, r, n, freeze), repeat, freeze, r
        finally:
            cap.release()


def create(report, records):
    check(not MOVIE.exists() and not INDEX.exists(), "refuse to overwrite playback")
    args = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-r",
        "30",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-n",
        str(MOVIE),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        with proc.stdin:
            for image, count, _, _ in segments(report, records):
                proc.stdin.write(image.tobytes() * count)
        check(proc.wait() == 0, "encode")
    with INDEX.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "output_first_index",
                "output_last_index",
                "sequence_id",
                "sample_index",
                "frozen",
                "current",
                "history_events",
            ]
        )
        writer.writerows(mapping(report, records))


def mapping(report, records):
    first = 0
    for _, count, freeze, r in segments(report, records):
        yield [
            first,
            first + count - 1,
            r["sequence_id"],
            r["sample_index"],
            freeze,
            r["current"],
            r["history_events"],
        ]
        first += count


def verify(report, records):
    with INDEX.open(encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        next(reader)
        for actual, wanted in zip(reader, mapping(report, records), strict=True):
            check(actual == list(map(str, wanted)), wanted)
    cap = cv2.VideoCapture(str(MOVIE))
    check(cap.isOpened() and cap.get(cv2.CAP_PROP_FPS) == 30, "output FPS")
    seen = 0
    worst = 0
    for expected, repeat, _, r in segments(report, records):
        expected = cv2.cvtColor(expected, cv2.COLOR_RGB2BGR)
        for _ in range(repeat):
            ok, actual = cap.read()
            check(ok and actual.shape == expected.shape, seen)
            err = cv2.absdiff(expected, actual)
            for roi in (
                err[84:680, 48:688],
                err[198:380, 778:1238],
                err[395:465, 778:1238],
                err[84:200, 368:688],
            ):
                worst = max(
                    worst, float(cv2.mean(roi)[0]), float(cv2.mean(roi)[1]), float(cv2.mean(roi)[2])
                )
            check(worst < 8, (r["sequence_id"], seen, worst))
            seen += 1
    check(not cap.read()[0], "extra frames")
    cap.release()
    print(
        json.dumps(
            {
                "frames": seen,
                "duration_s": seen / 30,
                "worst_region_channel_mae": worst,
                "sha256": digest(MOVIE),
            }
        )
    )


if __name__ == "__main__":
    check(sys.argv[1:] in (["preview"], ["save"], ["verify"]), "use preview, save or verify")
    report, records = audit()
    check(load(OUT / RESULT) == report, "unexpected AI results")
    if sys.argv[1] == "preview":
        print("layout check", sum(n for _, n, _, _ in segments(report, records)))
    else:
        if sys.argv[1] == "save":
            create(report, records)
        verify(report, records)

"""Independent timing, saved CSV, audio and decoded-pixel checks, no inference."""

import json
import subprocess
import wave
from collections import Counter, defaultdict

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image
from source import BASE, CASES, OUT, QA, VAL, VIDEO, WORK, check, js, rows, save, sha


def decoded():
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    movie = OUT / (VIDEO + ".mp4")
    silent = OUT / (VIDEO + "_silent.mp4")
    tracks = []
    raw_audio = None
    for f in (silent, movie):
        h = subprocess.run(
            [exe, "-hide_banner", "-i", str(f)], check=False, capture_output=True
        ).stderr.decode("utf-8", "replace")
        check(
            "00:05:00.00" in h
            and "1600x900" in h
            and "30 fps" in h
            and "Video: h264" in h
            and ("Audio: aac" in h) == (f == movie),
            h,
        )
        stream_hash = (
            subprocess.check_output(
                [
                    exe,
                    "-v",
                    "error",
                    "-i",
                    str(f),
                    "-map",
                    "0:v",
                    "-c",
                    "copy",
                    "-f",
                    "hash",
                    "-hash",
                    "sha256",
                    "pipe:1",
                ]
            )
            .decode()
            .strip()
        )
        tracks.append(stream_hash)
    check(tracks[0] == tracks[1], "different video streams")
    subprocess.run(
        [exe, "-v", "error", "-xerror", "-i", str(silent), "-f", "null", "-"], check=True
    )
    raw_audio = subprocess.check_output(
        [
            exe,
            "-v",
            "error",
            "-xerror",
            "-i",
            str(movie),
            "-map",
            "0:a",
            "-ar",
            "22050",
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ]
    )
    a = np.frombuffer(raw_audio, dtype="<i2").astype(np.float32)
    check(abs(len(a) / 22050 - 300) < 0.035 and max(abs(a)) < 32767, "audio duration/peak")
    with wave.open(str(WORK / "narration.wav")) as w:
        ref = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32)
    chs = js(OUT / "chapters.json")["chapters"]
    caps = [s for ch in chs for s in ch["lines"]]
    lines = (OUT / "subtitles.zh-TW.srt").read_text(encoding="utf8").strip().split("\n\n")
    check(len(caps) == len(lines) == 64 and len(chs) == 16, "chapters")

    def sec(t):
        h, m, s = t.replace(",", ".").split(":")
        return 3600 * int(h) + 60 * int(m) + float(s)

    corr = []
    end = 0
    for z, line in zip(caps, lines, strict=True):
        number, timing, words = line.splitlines()
        lo, hi = map(sec, timing.split(" --> "))
        check(
            z["text"] == words
            and end <= lo <= z["speech_start"] < z["speech_end"] <= hi <= 300
            and max(abs(z["start"] - lo), abs(z["end"] - hi)) < 0.001,
            number,
        )
        end = hi
        sel = slice(round(lo * 22050), round(hi * 22050))
        cc = float(np.corrcoef(a[sel], ref[sel])[0, 1])
        check(cc > 0.92, (number, cc))
        corr.append(cc)
    print("Speech and subtitles verified", len(corr), min(corr), flush=True)
    frames = {int(r["video_frame"]): r for r in rows(OUT / "frame-map.csv")}
    expected = {
        i
        for c in chs
        if c["index"] in (6, 8, 10, 11, 12)
        for i in range(c["start"] * 30, (c["start"] + c["duration"]) * 30)
    }
    check(set(frames) == expected, "all demo frames")
    grids = {}
    windows = {}
    for validation, folder in [(True, VAL), (False, BASE)]:
        for r in rows(folder / "display-grid.csv"):
            if r["sequence_id"] in CASES:
                grids[(r["sequence_id"], int(r["sample_index"]))] = r
        for r in rows(folder / ("validation-windows.csv" if validation else "window-results.csv")):
            if r["sequence_id"] in CASES:
                key = r["sequence_id"], int(r["sample_index"])
                check(key not in windows, "unexpected multi-track")
                windows[key] = r
    visible = Counter()
    seen = defaultdict(list)
    for z in frames.values():
        sid = z["sequence_id"]
        j = int(z["sample_index"])
        key = sid, j
        src = grids[key]
        w = windows.get(key, {})
        gate = "combined_current_alert_tracks" if sid in CASES[:2] else "visible_tracks"
        check(
            src["source_frame_id"] == z["source_frame_id"]
            and abs(float(src["timestamp_ms"]) - float(z["grid_ms"])) < 1e-5
            and float(z["source_ms"]) <= float(z["grid_ms"]) + 1e-5
            and w.get("combined_state", "warming_up") == z["state"]
            and all(w.get(k, "") == z[k] for k in ("shoulder_k3", "wide_k3"))
            and bool(json.loads(src[gate]))
            == bool(int(z["visible"]))
            == (z["state"] == "suspected_fall"),
            z,
        )
        if z["mode"].startswith("原速"):
            seen[sid].append(j)
            if int(z["visible"]):
                visible[sid] += 1
    for sid, t in seen.items():
        check(t == list(range(len([x for x in grids if x[0] == sid]))), sid)
    check(visible == {"fall-19": 7, "fall-27": 3, "adl-14": 2} and len(seen) == 4, visible)
    cap = cv2.VideoCapture(str(movie))
    check(cap.isOpened() and cap.get(cv2.CAP_PROP_FPS) == 30.0, "OpenCV")
    colors = {
        "normal": [100, 114, 0],
        "suspected_fall": [27, 64, 173],
        "warming_up": [112, 99, 77],
        "unknown": [112, 99, 77],
    }
    # The interior of the on-screen state strip is free of text.
    targets = {int((c["lines"][1]["start"] + 0.3) * 30): c["index"] for c in chs}
    for i in [6, 8, 10, 11, 12]:
        targets = {t: k for t, k in targets.items() if k != i}
        targets[
            next(
                n
                for n, z in frames.items()
                if int(z["chapter"]) == i
                and (z["visible"] == "1" if i != 8 else z["sample_index"] == "99")
            )
        ] = i
    contact = Image.new("RGB", (1600, 900), "#eee")
    maxerr = 0
    count = 0
    subtitle_frames = 0
    current = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        check(f.shape == (900, 1600, 3), "resolution")
        if count in frames:
            z = frames[count]
            rgb = np.median(f[265:291:3, 1050:1280:6], axis=(0, 1))
            diff = max(abs(rgb - np.array(colors[z["state"]])))
            maxerr = max(maxerr, float(diff))
            check(diff < 19, (count, diff, z["state"]))
        if count in targets:
            n = targets[count] - 1
            contact.paste(
                Image.fromarray(
                    cv2.resize(f, (400, 225), interpolation=cv2.INTER_AREA)[:, :, ::-1]
                ),
                ((n % 4) * 400, (n // 4) * 225),
            )
        while current < len(caps) and count / 30 >= caps[current]["end"]:
            current += 1
        t = count / 30
        want = current < len(caps) and caps[current]["start"] <= t < caps[current]["end"]
        show = np.count_nonzero(f[804:857:2, 144:1456:3, 1] > 190) > 120
        if abs(t - round(t)) > 1e-6 and not any(
            abs(t - u) < 1e-5
            for x in caps[max(0, current - 1) : current + 1]
            for u in (x["start"], x["end"])
        ):
            check(want == show, (count, "subtitle"))
        subtitle_frames += int(show)
        count += 1
    cap.release()
    check(count == 9000, "frames")
    print("Decoded", count, "verified panels", len(frames), "max error", maxerr, flush=True)
    with (OUT / "film-contact-sheet.png").open("xb") as stream:
        contact.save(stream, format="PNG")
    save(
        QA / "film-verification.json",
        {
            "film_sha256": sha(movie),
            "silent_sha256": sha(silent),
            "identical_h264": tracks[0],
            "duration_seconds": count / 30,
            "size": [1600, 900],
            "fps": 30,
            "frames": count,
            "audio_seconds_decoded": len(a) / 22050,
            "silent_full_decode": True,
            "subtitle_cues": len(caps),
            "speech_min_segment_correlation": min(corr),
            "caption_visible_frames": subtitle_frames,
            "case_frame_grid_and_pixels_checked": len(frames),
            "maximum_state_band_error": maxerr,
            "original_speed_grid_lengths": {k: len(v) for k, v in seen.items()},
            "original_speed_alert_ticks": {k: visible[k] for k in seen},
            "selected_case_ids": sorted({z["sequence_id"] for z in frames.values()}),
            "no_train_or_test_inference": True,
        },
    )


if __name__ == "__main__":
    decoded()

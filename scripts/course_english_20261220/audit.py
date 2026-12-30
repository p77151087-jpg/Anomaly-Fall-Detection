"""Independently check the English media stream against the original delivery and score tables."""

import json
import re
import subprocess
import sys
import wave
from collections import defaultdict

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image
from soundtrack import NEW, SCRIPT, SUBS, s
from voice import OUT, RATE, TAG, WORK, read_story

QA = s.ROOT / "docs/validation" / TAG
FILM = OUT / "UR_Fall_AE_Shoulder_5min_EN.mp4"
CONTACT = OUT / "contact-sheet.en.png"
EXE = imageio_ffmpeg.get_ffmpeg_exe()


def audio_cues(chapters):
    meta = subprocess.run(
        [EXE, "-hide_banner", "-i", str(FILM)], capture_output=True, check=False
    ).stderr.decode("utf-8", "replace")
    for token in (
        "00:05:00.00",
        "1600x900",
        "30 fps",
        "Video: h264",
        "Audio: aac",
        "48000 Hz",
        "(eng)",
    ):
        s.check(token in meta, meta)
    data = subprocess.check_output(
        [
            EXE,
            "-v",
            "error",
            "-xerror",
            "-i",
            str(FILM),
            "-map",
            "0:a",
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ]
    )
    arr = np.frombuffer(data, "<i2").astype("f")
    s.check(
        abs(len(arr) / RATE - 300) < 0.03 and np.max(np.abs(arr)) < 32767, "audio peak or length"
    )
    with wave.open(str(WORK / "narration.en.wav")) as f:
        raw = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("f")
    s.check(len(raw) == 300 * RATE, "source audio length")
    script = SCRIPT.read_text(encoding="utf8")
    subs = SUBS.read_text(encoding="utf8").strip().split("\n\n")
    caps = [cue for ch in chapters for cue in ch["lines"]]
    words = [words for page in read_story() for words in page[1:]]
    s.check(len(subs) == len(caps) == len(words) == 64, "line count")
    labels = s.js(WORK / "text.en.json")
    seen = {v[0]: v[1] for v in labels}
    s.check(
        all(ord(c) < 0x3000 for c in script + "".join(subs) + "".join(seen)), "non-English glyphs"
    )

    def parse_stamp(x):
        h, m, sec, ms = map(int, re.split("[:,]", x))
        return h * 3600 + m * 60 + sec + ms / 1000

    expected = np.zeros(9000, dtype="bool")
    previous = 0
    corr = []
    for i, (cue, sub, line) in enumerate(zip(caps, subs, words, strict=True), 1):
        n, ts, txt = sub.splitlines()
        left, right = map(parse_stamp, ts.split(" --> "))
        s.check(
            int(n) == i and txt == line == cue["text"] and txt in script and seen[txt] >= 31, sub
        )
        s.check(previous <= left <= cue["speech_start"] < cue["speech_end"] <= right <= 300, sub)
        s.check(max(abs(cue["start"] - left), abs(cue["end"] - right)) < 0.00001, ts)
        previous = right
        span = slice(round(left * RATE), round(right * RATE))
        cc = float(np.corrcoef(arr[span], raw[span])[0, 1])
        s.check(cc > 0.92 and np.std(arr[span]) > 750, (i, cc))
        corr.append(cc)
        expected |= (np.arange(9000) / 30 >= left) & (np.arange(9000) / 30 < right)
    return expected, {
        "decoded_seconds": len(arr) / RATE,
        "min_speech_correlation": min(corr),
        "subtitle_cues": len(subs),
        "minimum_caption_size_px": min(seen[x] for x in words),
        "english_rendered_strings_checked": len(seen),
        "peak_dbfs": float(20 * np.log10(max(abs(arr)) / 32768)),
    }


def compare_rows(chapters):
    old_ch = s.js(s.OUT / "chapters.json")["chapters"]
    s.check(
        len(chapters) == len(old_ch) == 16
        and all(
            (a["index"], a["start"], a["duration"]) == (b["index"], b["start"], b["duration"])
            for a, b in zip(chapters, old_ch, strict=True)
        ),
        "chapter boundaries",
    )
    old = s.rows(s.OUT / "frame-map.csv")
    new = s.rows(OUT / "frame-map.en.csv")
    s.check(len(old) == len(new) == 2790, "reel lengths")
    grids = {}
    windows = {}
    for folder, win, field in [
        (s.VAL, "validation-windows.csv", "combined_current_alert_tracks"),
        (s.BASE, "window-results.csv", "visible_tracks"),
    ]:
        for row in s.rows(folder / "display-grid.csv"):
            if row["sequence_id"] in s.CASES:
                grids[row["sequence_id"], int(row["sample_index"])] = (row, field)
        for row in s.rows(folder / win):
            if row["sequence_id"] in s.CASES:
                key = (row["sequence_id"], int(row["sample_index"]))
                s.check(key not in windows, key)
                windows[key] = row
    subjects = {}
    alerts = defaultdict(list)
    first_pass = defaultdict(list)
    mode_pairs = set()
    for orig, entry in zip(old, new, strict=True):
        s.check(orig == {**entry, "mode": orig["mode"]}, entry)
        mode_pairs.add((orig["mode"], entry["mode"]))
        fid = int(entry["video_frame"])
        sid = entry["sequence_id"]
        j = int(entry["sample_index"])
        subjects[fid] = entry
        key = (sid, j)
        raw, field = grids[key]
        win = windows.get(key, {})
        s.check(
            win.get("combined_state", "warming_up") == entry["state"]
            and bool(json.loads(raw[field]))
            == bool(int(entry["visible"]))
            == (entry["state"] == "suspected_fall")
            and raw["source_frame_id"] == entry["source_frame_id"]
            and abs(float(raw["timestamp_ms"]) - float(entry["grid_ms"])) < 1e-5
            and float(entry["source_ms"]) <= float(entry["grid_ms"]) + 1e-5
            and all(win.get(k, "") == entry[k] for k in ("shoulder_k3", "wide_k3")),
            key,
        )
        if entry["mode"] == "Original speed":
            first_pass[sid].append(j)
            if entry["visible"] == "1":
                alerts[sid].append(j)
    s.check(len(mode_pairs) == len({z[1] for z in mode_pairs}) == 8, "mode names")
    s.check(len(subjects) == 2790 and len(first_pass) == 4, "replays")
    for sid, x in first_pass.items():
        s.check(x == sorted(k[1] for k in grids if k[0] == sid), sid)
    counts = {k: len(alerts[k]) for k in first_pass}
    s.check(
        counts == {"fall-19": 7, "adl-35": 0, "fall-27": 3, "adl-14": 2}
        and alerts["adl-14"] == [167, 168],
        alerts,
    )
    scores = s.js(s.BASE / "metrics.json")
    s.check(
        [scores[q] for q in ["TP", "TN", "FP", "FN"]] == [15, 7, 1, 0]
        and abs(scores["operational_accuracy"] - 22 / 23) < 1e-10
        and abs(scores["sequence_fall_f1"] - 30 / 31) < 1e-10,
        scores.keys(),
    )
    return subjects, dict(alerts)


def picture(rows, chapters, expected, write):
    cap = cv2.VideoCapture(str(FILM))
    s.check(cap.isOpened() and cap.get(cv2.CAP_PROP_FPS) == 30, "frame rate")
    sheet = Image.new("RGB", (1920, 1080), "white")
    shots = {ch["index"]: round((ch["lines"][1]["start"] + 0.42) * 30) for ch in chapters}
    for n in [6, 8, 10, 11, 12]:
        shots[n] = next(
            i
            for i, r in rows.items()
            if int(r["chapter"]) == n
            and (r["visible"] == "1" if n != 8 else r["sample_index"] == "99")
        )
    targets = {v: k - 1 for k, v in shots.items()}
    colors = {
        "normal": [100, 114, 0],
        "suspected_fall": [27, 64, 173],
        "unknown": [112, 99, 77],
        "warming_up": [112, 99, 77],
    }
    err = 0.0
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        s.check(img.shape == (900, 1600, 3) and i < 9000, "frame size/count")
        shown = np.count_nonzero(img[803:857:2, 145:1455:3, 1] > 190) > 105
        s.check(shown == expected[i], ("burned caption", i, shown))
        if i in rows:
            r = rows[i]
            strip = np.median(img[258:297:4, 1050:1260:5], axis=(0, 1))
            delta = float(max(abs(strip - np.array(colors[r["state"]]))))
            s.check(delta < 19, (i, strip, r["state"]))
            err = max(err, delta)
        if i in targets:
            idx = targets[i]
            sheet.paste(
                Image.fromarray(
                    cv2.resize(img, (480, 270), interpolation=cv2.INTER_AREA)[:, :, ::-1]
                ),
                (480 * (idx % 4), 270 * (idx // 4)),
            )
        i += 1
    cap.release()
    s.check(i == 9000, ("decoded frames", i))
    if write:
        with CONTACT.open("xb") as dest:
            sheet.save(dest, format="PNG")
    return {
        "frame_count": i,
        "fps": 30,
        "duration_seconds": i / 30,
        "resolution": [1600, 900],
        "burned_caption_frames": int(expected.sum()),
        "case_frames_against_grid_and_band": len(rows),
        "largest_status_channel_error": err,
        "chapters": len(chapters),
    }


def main(write):
    chapters = s.js(NEW)["chapters"]
    expected, voice = audio_cues(chapters)
    print("Audio and captions", voice, flush=True)
    rows, alerts = compare_rows(chapters)
    print("First-pass alerts", alerts, flush=True)
    picture_stats = picture(rows, chapters, expected, write)
    print("Video", picture_stats, flush=True)
    checks = {
        **picture_stats,
        **voice,
        "alert_indices_at_original_speed": alerts,
        "english_sha256": s.sha(FILM),
        "previous_movie_sha256": s.sha(s.OUT / (s.VIDEO + ".mp4")),
        "same_case_ids_source_times_states_scores_and_visibility": True,
        "new_training": False,
        "new_inference": False,
        "new_test_run": False,
        "published": False,
    }
    file = QA / "verification.json"
    if write:
        QA.mkdir(parents=True, exist_ok=True)
        s.save(file, checks)
    elif file.exists():
        s.check(s.js(file) == checks, "media report")
    return checks


if __name__ == "__main__":
    main(sys.argv[1:] == ["write"])

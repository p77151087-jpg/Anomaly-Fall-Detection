"""Read-only verification of final encodes and unchanged input files. No ML imports."""

import argparse
import csv
import json
import math
import subprocess
from collections import Counter

import cv2
import numpy as np
from common import LABEL, MAPS, OUT, QA, START, digest, pathsums, subject, write_json
from film import EXE, caption, overlays
from lock import verify
from loss import SHA
from PIL import Image
from scipy.io import wavfile
from sound import stamp

COLORS = {
    "warming_up": [112, 99, 77],
    "unknown": [112, 99, 77],
    "normal": [100, 114, 0],
    "suspected_fall": [27, 64, 173],
}


def check_audio(path, tag, lines):
    hz, src = wavfile.read(OUT / f"narration.{tag}.wav")
    assert hz == 24000 and len(src) == 300 * hz
    b = subprocess.check_output(
        [
            EXE,
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(hz),
            "-f",
            "s16le",
            "-",
        ]
    )
    a = np.frombuffer(b, "<i2")
    assert abs(len(a) / hz - 300) < 0.03
    db = 20 * math.log10(np.max(np.abs(a.astype(float))) / 32768)
    assert db < -0.15
    corr = []
    for c in lines:
        i, j = [round(c[k] * hz) for k in ("speech_start", "speech_end")]
        corr.append(float(np.corrcoef(a[i:j:3], src[i:j:3])[0, 1]))
    assert np.isfinite(corr).all() and min(corr) > 0.93, min(corr)
    return {"decoded_seconds": len(a) / hz, "peak_dbfs": db, "minimum_voice_correlation": min(corr)}


def check_map(lang):
    with MAPS[lang].open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with MAPS["en"].open(encoding="utf-8-sig", newline="") as f:
        english = list(csv.DictReader(f))
    assert len(rows) == len(english) == 2790
    for r, ref in zip(rows, english):
        assert all(r[k] == ref[k] for k in ref if k != "mode")
        assert (r["state"] == "suspected_fall") == (r["visible"] == "1")
    original = {}
    for r in english:
        if r["mode"] == "Original speed":
            seq = r["sequence_id"]
            original.setdefault(seq, [])
            if r["visible"] == "1":
                original[seq].append(int(r["sample_index"]))
    assert original["adl-14"] == [167, 168] and original["adl-35"] == []
    assert original["fall-19"][0] == 45
    return {int(row["video_frame"]): row for row in rows}, original


def review(lang):
    verify()
    tag = LABEL[lang]
    name = subject(lang)
    movie = OUT / (name + ".mp4")
    with (OUT / "training-history.csv").open(encoding="utf-8-sig") as f:
        data = list(csv.DictReader(f))
    best = min(data, key=lambda r: float(r["val_normal_loss"]))
    assert digest(OUT / "training-history.csv") == SHA and len(data) == 34 and best["epoch"] == "24"
    assert (
        round(float(best["train_loss"]), 5) == 0.05247
        and round(float(best["val_normal_loss"]), 5) == 0.11562
    )
    lines = json.loads((OUT / f"timing.{tag}.json").read_bytes())
    assert len(lines) == 64 and len({l["chapter"] for l in lines}) == 16
    srt = (OUT / (name + ".srt")).read_text(encoding="utf-8-sig").strip().split("\n\n")
    assert len(srt) == len(lines)
    for i, (row, c) in enumerate(zip(srt, lines)):
        t = c["start_frame"] / 30
        u = c["end_frame_exclusive"] / 30
        assert START[i // 4] <= t <= c["speech_start"] < c["speech_end"] <= u <= START[i // 4 + 1]
        assert row == f"{i + 1}\n{stamp(t)} --> {stamp(u)}\n{c['text']}"
    samples, original = check_map(lang)
    assert len(samples) == 2790
    words = overlays(lang)
    reference = {
        s: np.frombuffer(caption(lang, s)[0], np.uint8).reshape(84, 1600, 3)[5:78:2, ::3, 1] > 152
        for s in set(words)
    }
    mask_min = 1
    palette_max = 0
    plotted = 0
    counts = Counter()
    shots = [round(t * 30) for t in [56, 99.5, 114, 135, 170, 206.08, 224, 286]]
    sheet = Image.new("RGB", (1200, 1350))
    cap = cv2.VideoCapture(str(movie))
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS) == 30
    chart = cv2.imdecode(
        np.frombuffer((OUT / f"Wide_AE_Loss_{tag}.png").read_bytes(), np.uint8), cv2.IMREAD_COLOR
    )
    chart = cv2.resize(chart, (1600, 778), interpolation=cv2.INTER_AREA)[::13, ::9, 1]
    i = 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        assert i < 9000 and im.shape == (900, 1600, 3)
        fg = im[785:858:2, ::3, 1] > 152
        ref = reference[words[i]]
        if words[i]:
            iou = np.count_nonzero(fg & ref) / np.count_nonzero(fg | ref)
            assert iou > 0.90, (i, words[i], iou)
            mask_min = min(mask_min, iou)
        else:
            assert np.count_nonzero(fg) < 5, ("caption leak", i)
        cue = im[0:778:13, ::9, 1]
        shown = cv2.absdiff(cue, chart).mean() < 6
        assert shown == (1560 <= i < 2100), ("chart", i, shown)
        plotted += int(shown)
        if i in samples:
            r = samples[i]
            color = np.median(im[258:297:4, 1050:1260:5], axis=(0, 1))
            delta = float(max(abs(color - np.array(COLORS[r["state"]]))))
            assert delta < 19, (i, r["state"], color)
            palette_max = max(delta, palette_max)
            counts[r["state"]] += 1
        if i in shots:
            k = shots.index(i)
            small = cv2.resize(im, (600, 337), interpolation=cv2.INTER_AREA)
            sheet.paste(Image.fromarray(small[:, :, ::-1]), (600 * (k % 2), 337 * (k // 2)))
        i += 1
    cap.release()
    assert i == 9000 and plotted == 540 and sum(counts.values()) == 2790
    audio = check_audio(movie, tag, lines)
    preview = []
    for label in ("Loss", "Shoulders"):
        p = OUT / f"{label}_{tag}_18s.mp4"
        reader = cv2.VideoCapture(str(p))
        assert reader.get(cv2.CAP_PROP_FPS) == 30 and reader.get(cv2.CAP_PROP_FRAME_COUNT) == 540
        reader.release()
        subprocess.run(
            [
                EXE,
                "-xerror",
                "-v",
                "error",
                "-i",
                str(p),
                "-map",
                "0:v",
                "-map",
                "0:a",
                "-f",
                "null",
                "-",
            ],
            check=True,
        )
        preview.append(p)
    stats = {
        "movie": movie.name,
        "sha256": digest(movie),
        "fps": 30,
        "frames": i,
        "seconds": i / 30,
        "input_lock_unchanged": True,
        "loss_log_sha256": SHA,
        "loss_best": best,
        "loss_frames": plotted,
        "clip_hashes": pathsums(preview),
        "replay_frames": sum(counts.values()),
        "status_counts": counts,
        "original_speed_alert_indices": original,
        "maximum_status_channel_error": palette_max,
        "caption_count": len(lines),
        "minimum_caption_iou": mask_min,
        "minimum_size": min(caption(lang, s)[1] for s in words),
        "audio": audio,
        "new_training": False,
        "new_inference": False,
        "new_test_evaluation": False,
    }
    print(stats, flush=True)
    return stats, sheet


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("lang", choices=LABEL)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    details, image = review(args.lang)
    if args.save:
        write_json(QA / ("audit." + LABEL[args.lang] + ".json"), details)
        with (QA / ("contact." + LABEL[args.lang] + ".jpg")).open("xb") as fp:
            image.save(fp, format="JPEG", quality=93)

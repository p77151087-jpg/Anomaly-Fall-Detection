"""Combine reviewed speech takes and write matching frame-aligned caption tracks."""

import argparse
import json
import subprocess

import numpy as np
from common import HERE, LABEL, OUT, PROD, START, digest, subject, write_json
from imageio_ffmpeg import get_ffmpeg_exe
from scipy import signal
from scipy.io import wavfile

H = 24000
# Midpoints of pauses, in seconds within the two-sentence recordings.
EN = [
    4.38,
    2.9,
    3.23,
    3.57,
    4.73,
    3.34,
    5.05,
    4.14,
    2.76,
    3.58,
    3.8,
    4.03,
    3.74,
    2.85,
    3.26,
    3.81,
    4.35,
    5.2,
    3.26,
    3.35,
    2.67,
    3.29,
    3.28,
    4.53,
    5.6,
    4.08,
    3.03,
    4.34,
    3.54,
    4.95,
    6.9,
    2.91,
]
ZH = [
    2.36,
    3.07,
    2.94,
    3.12,
    3.49,
    4.88,
    3.73,
    4.49,
    2.38,
    4.27,
    5.32,
    4.28,
    4.23,
    3.53,
    2.73,
    4.44,
    4.54,
    4.65,
    3.28,
    3.21,
    4.75,
    3.53,
    3.15,
    2.91,
    2.51,
    5.23,
    2.84,
    3.74,
    4.50,
    5.36,
    3.90,
    5.12,
]
CHANGES = {
    ("zh", "02a"): "first",
    ("zh", "03b"): "terms",
    ("zh", "06a"): "first",
    ("zh", "16a"): "terms",
}
DIGITS = [
    ("U R Fall", "UR-FALL"),
    ("ninety-five point six five percent", "95.65%"),
    ("over thirty-six hundred", "over 3,600"),
    ("five hundred and twelve", "512"),
    ("thirty-four", "34"),
    ("twenty-four", "24"),
    ("twenty-two", "22"),
    ("twenty-three", "23"),
    ("thirty-frame", "30-frame"),
    ("two point four", "2.4"),
    ("thirteen", "13"),
    ("fifteen", "15"),
    ("seventy", "70"),
    ("eighteen", "18"),
    ("twenty-seven", "27"),
    ("eleven", "11"),
    ("two millionths", "0.000002"),
]


def subtitle(text, lang):
    if lang == "en":
        for a, b in DIGITS:
            text = text.replace(a, b)
        return text.replace(
            "So, a fall or a squat? With the shoulder rule, our test accuracy reached",
            "A fall or a squat? With the shoulder rule, test accuracy reached",
        )
    return text


def norm(x):
    # Speech-level normalization with room for consonant peaks and breaths.
    filt = signal.butter(2, 70, btype="high", fs=H, output="sos")
    x = signal.sosfilt(filt, x.astype(float) / 32768)
    x = x / max(np.sqrt(np.mean(x * x)) / 0.112, np.abs(x).max() / 0.955, 0.01)
    return x


def edges(x):
    frame = H // 200
    rms = np.sqrt(np.mean(x[: len(x) // frame * frame].reshape(-1, frame) ** 2, axis=1))
    use = np.flatnonzero(rms > 0.009)
    lo = max(0, frame * (use[0] - 13))
    hi = min(len(x), frame * (use[-1] + 19))
    y = x[lo:hi].copy()
    f = np.linspace(0, 1, H // 125)
    y[: len(f)] *= f
    y[-len(f) :] *= f[::-1]
    return y


def shift(x, rate):
    if abs(rate - 1) < 0.014:
        return x
    # Pad the tail for FFmpeg's overlap-add buffer. Keep the actual end of speech.
    x = np.pad(x, (0, H // 8)).astype("<f4")
    cmd = [
        get_ffmpeg_exe(),
        "-v",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(H),
        "-ac",
        "1",
        "-i",
        "-",
        "-af",
        f"atempo={rate:.7f}",
        "-f",
        "f32le",
        "-",
    ]
    y = subprocess.check_output(cmd, input=x.tobytes())
    return edges(np.frombuffer(y, dtype="<f4"))


def pieces(lang, n):
    fragments = []
    for idx in range(2):
        k = f"{n:02d}{'ab'[idx]}"
        take = CHANGES.get((lang, k), "first" if lang == "en" else "clear")
        p = PROD / lang / take / (k + ".wav")
        history = [json.loads(l) for l in (p.parent / "render.jsonl").read_bytes().splitlines()]
        record = next(r for r in history if r["id"] == k)
        assert digest(p) == record["sha256"]
        hz, data = wavfile.read(p)
        assert hz == H and data.ndim == 1
        v = norm(data)
        s = round((EN if lang == "en" else ZH)[2 * (n - 1) + idx] * H)
        power = float(np.mean(v[s - 240 : s + 240] ** 2) ** 0.5)
        if power > 0.025:
            raise ValueError((k, power, "cut crosses speech"))
        for part in [v[:s], v[s:]]:
            fragments.append((take, k, edges(part)))
    return fragments


def stamp(t):
    msec = round(t * 1000)
    return f"00:{msec // 60000:02d}:{msec // 1000 % 60:02d},{msec % 1000:03d}"


def produce(lang, folder):
    script = HERE / (lang + ".txt")
    blocks = [s.split("|") for s in script.read_text(encoding="utf8").splitlines() if s.strip()]
    assert len(blocks) == 16 and all(len(b) == 4 for b in blocks)
    folder.mkdir(exist_ok=True, parents=True)
    track = np.zeros(300 * H)
    utterances = []
    lines = []
    for n, block in enumerate(blocks, 1):
        parts = pieces(lang, n)
        original = sum(len(x) for _, _, x in parts) / H
        start, end = START[n - 1 : n + 1]
        dur = end - start
        speed = max(0.92, original / (dur - 2.36))
        if not 0.9 <= speed < 1.23:
            raise ValueError((n, speed))
        waves = [shift(x, speed) for _, _, x in parts]
        free = dur - sum(map(len, waves)) / H
        # Preserve the actual four cuts in the montage. The audio follows the picture edits.
        if n == 11:
            cuts = [5430 / 30, 5595 / 30, 5721 / 30, 5860 / 30, 6000 / 30]
            starts = []
            for j, w in enumerate(waves):
                gap = cuts[j + 1] - cuts[j]
                if len(w) / H > gap - 0.28:
                    waves[j] = shift(w, len(w) / H / (gap - 0.35))
                starts.append(cuts[j] + min(0.73, (gap - len(waves[j]) / H) * 0.44))
        else:
            waits = np.array([0.19, 0.145, 0.254, 0.155, 0.256]) * free
            starts = [start + waits[0]]
            for j in range(3):
                starts.append(starts[-1] + len(waves[j]) / H + waits[j + 1])
        for j, (x, ts) in enumerate(zip(waves, starts)):
            p = round(ts * H)
            te = (p + len(x)) / H
            assert ts >= start and te < end and not np.any(track[p : p + len(x)])
            track[p : p + len(x)] = x
            next_at = starts[j + 1] if j < 3 else end
            first = round((ts - 0.1) * 30)
            last = round(min(next_at - 0.13, te + 0.60) * 30)
            if n == 11:
                first = max(first, round(30 * cuts[j]))
                last = min(last, round(30 * cuts[j + 1]))
            text = subtitle(block[j], lang)
            assert first >= 30 * start and first < last <= 30 * end and last - first >= 35
            assert not utterances or first >= utterances[-1]["end_frame_exclusive"]
            utterances.append(
                {
                    "chapter": n,
                    "take": parts[j][0],
                    "source": parts[j][1],
                    "text": text,
                    "spoken": block[j],
                    "start_frame": first,
                    "end_frame_exclusive": last,
                    "speech_start": round(ts, 5),
                    "speech_end": round(te, 5),
                    "tempo": round(len(parts[j][2]) / len(x), 4),
                }
            )
            lines.append(
                f"{len(lines) + 1}\n{stamp(first / 30)} --> {stamp(last / 30)}\n{text}\n\n"
            )
        print(n, round(original, 2), round(speed, 3), round(free, 2))
    assert len(utterances) == 64 and np.isfinite(track).all() and np.abs(track).max() < 1.01
    with (folder / (subject(lang) + ".srt")).open("x", encoding="utf-8-sig") as f:
        f.writelines(lines)
    write_json(folder / ("timing." + LABEL[lang] + ".json"), utterances)
    with (folder / ("narration." + LABEL[lang] + ".wav")).open("xb") as f:
        wavfile.write(f, H, (track * 32700).astype("int16"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("lang", choices=LABEL)
    args = p.parse_args()
    produce(args.lang, OUT)

"""Align the English cues to the original chapter cuts and four timed examples."""

import subprocess
import sys
import wave

import imageio_ffmpeg
import numpy as np
from voice import HERE, OUT, RATE, STORY, WORK, read_story, wav

sys.path.insert(0, str(HERE.parent / "course_final_20261219"))
import source as s

ORIGINAL = s.js(s.OUT / "chapters.json")["chapters"]
NEW = OUT / "chapters.en.json"
SUBS = OUT / "subtitles.en.srt"
SCRIPT = OUT / "narration.en.md"


def read_clip(path):
    with wave.open(str(path)) as f:
        s.check(f.getframerate() == RATE and f.getnchannels() == 1, path)
        x = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("f") / 32768
    audible = np.nonzero(np.abs(x) > 0.002)[0]
    return x[max(0, audible[0] - 700) : audible[-1] + 1800]


def stretch(x, factor):
    if abs(factor - 1) > 0.008:
        opts = ["-ar", str(RATE), "-ac", "1", "-f", "f32le"]
        raw = subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-v",
                "error",
                *opts,
                "-i",
                "pipe:0",
                "-af",
                f"atempo={factor:.5f}",
                *opts,
                "pipe:1",
            ],
            input=x.tobytes(),
            capture_output=True,
            check=True,
        ).stdout
        x = np.frombuffer(raw, dtype="<f4").copy()
    x[:100] *= np.linspace(0, 1, 100)
    x[-140:] *= np.linspace(1, 0, 140)
    gain = min(0.89 / np.max(np.abs(x)), 0.116 / np.sqrt(np.mean(x**2)))
    return x * gain


def timecode(sec):
    minutes, ms = divmod(round(sec * 1000), 60000)
    return f"00:{minutes:02d}:{ms // 1000:02d},{ms % 1000:03d}"


def assemble(write):
    s.check(s.sha(STORY) == s.js(WORK / "synthesis.json")["story_sha256"], "script integrity")
    raw = np.zeros(RATE * 300, "f")
    chapters = []
    subtitles = []
    transcript = [
        "# Fall detection from everyday movements",
        "",
        "UR-FALL final project · English narration · 05:00",
        "",
        "The clips replay saved poses and alerts. The video marks original speed, slow motion and freeze frames.",
        "",
    ]
    montage = [z for z in s.rows(s.OUT / "frame-map.csv") if int(z["chapter"]) == 11]
    cuts = [
        int(z["video_frame"]) / 30
        for i, z in enumerate(montage)
        if not i or z["sequence_id"] != montage[i - 1]["sequence_id"]
    ] + [200.0]
    s.check(len(cuts) == 5, "montage")
    for n, (page, ch) in enumerate(zip(read_story(), ORIGINAL, strict=True), 1):
        clips = [read_clip(WORK / f"{n:02}-{a}.wav") for a in range(1, 5)]
        secs = ch["duration"]
        start = ch["start"]
        total = sum(map(len, clips)) / RATE
        speed = np.clip(total / (secs - 3.65), 0.945, 1.115)
        if n == 11:
            clips = [
                stretch(x, max(0.945, (len(x) / RATE) / (b - a - 0.64)))
                for x, a, b in zip(clips, cuts[:-1], cuts[1:], strict=True)
            ]
            starts = [a + 0.34 for a in cuts[:-1]]
        else:
            clips = [stretch(x, speed) for x in clips]
            slack = secs - sum(map(len, clips)) / RATE
            s.check(slack > 1.8, (n, slack))
            starts = [start + min(0.8, slack * 0.17)]
            for x in clips[:-1]:
                starts.append(
                    starts[-1]
                    + len(x) / RATE
                    + (slack - min(0.8, slack * 0.17) - min(1.22, slack * 0.24)) / 3
                )
        print(f"{n:02} | voice {total:4.1f}s / {secs} | " + ", ".join(f"{v:.2f}" for v in starts))
        cues = []
        for i, (x, at, words) in enumerate(zip(clips, starts, page[1:], strict=True)):
            a = round(at * RATE)
            b = a + len(x)
            edge = cuts[i + 1] if n == 11 else starts[i + 1] - 0.15 if i < 3 else start + secs
            s.check(b / RATE <= edge - 0.1 and not np.any(raw[a:b]), (n, i, a, b, edge))
            raw[a:b] = x
            lo = round(at - 0.13, 3)
            hi = round(min(b / RATE + 0.64, edge - 0.08), 3)
            cues.append(
                {
                    "text": words,
                    "start": lo,
                    "end": hi,
                    "speech_start": round(a / RATE, 5),
                    "speech_end": round(b / RATE, 5),
                }
            )
            subtitles.append(f"{len(subtitles) + 1}\n{timecode(lo)} --> {timecode(hi)}\n{words}\n")
        chapters.append(
            {"index": n, "title": page[0], "start": start, "duration": secs, "lines": cues}
        )
        transcript.extend([f"## {s.timestamp(start)}  {page[0]}", "", " ".join(page[1:]), ""])
    transcript.extend(
        [
            "---",
            "",
            "Synthetic narration by Kokoro 1.0 (am_michael). Video data from the UR Fall Detection Dataset.",
            "",
        ]
    )
    if write:
        wav(WORK / "narration.en.wav", raw)
        s.save(NEW, {"duration": 300, "language": "en-US", "chapters": chapters})
        s.create(SUBS, "\n".join(subtitles))
        s.create(SCRIPT, "\n".join(transcript))
    return chapters


if __name__ == "__main__":
    assemble(sys.argv[1:] == ["write"])

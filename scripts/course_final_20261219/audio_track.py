"""Assemble 64 local zh-TW sentences, captions and a timed transcript."""

import io
import wave

import numpy as np
from source import OUT, STORY, WORK, check, create, js, save, timestamp

RATE = 22050


def srt_time(t):
    ms = round(1000 * t)
    return f"{ms // 3600000:02d}:{(ms // 60000) % 60:02d}:{(ms // 1000) % 60:02d},{ms % 1000:03d}"


def track():
    buf = np.zeros(300 * RATE, dtype=np.float32)
    t = 0
    voice = js(WORK / "narration/storyboard.json")
    sentences = voice["scenes"]
    subs = []
    chapters = []
    source = [
        "# 從正常活動學習跌倒偵測",
        "",
        "UR-FALL 期末專案　｜　旁白逐字稿與影片時間",
        "",
        "全片使用台灣中文合成語音。案例沿用已保存的骨架與判定，原速、慢放及定格分別標示。",
        "",
    ]
    for j, (length, title, narr) in enumerate(js(STORY)):
        clips = []
        for k, word in enumerate(narr.split("|")):
            s = sentences[4 * j + k]
            check(word == s["narration"], s)
            with wave.open(str(WORK / "narration" / s["audio"])) as f:
                check(f.getparams()[:3] == (1, 2, RATE), f.getparams())
                y = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32)
            ii = np.nonzero(abs(y) > 85)[0]
            v = y[max(0, ii[0] - round(0.065 * RATE)) : ii[-1] + round(0.095 * RATE)]
            v[:110] *= np.linspace(0, 1, 110)
            v[-190:] *= np.linspace(1, 0, 190)
            v *= min(2.0, 3100 / np.sqrt(np.mean(v * v)), 27600 / np.max(abs(v)))
            clips.append(v)
        free = length - sum(len(x) for x in clips) / RATE
        check(free > 1.7, (j, free))
        gap = (free - 1.4) / 3
        cursor = t + 0.55
        lines = []
        for k, (v, word) in enumerate(zip(clips, narr.split("|"), strict=True)):
            start = round(cursor * RATE)
            buf[start : start + len(v)] = v
            end = (start + len(v)) / RATE
            lo = max(t, cursor - 0.1)
            hi = min(t + length, end + min(0.38, gap * 0.64))
            lines.append(
                {
                    "start": round(lo, 3),
                    "end": round(hi, 3),
                    "speech_start": round(cursor, 4),
                    "speech_end": round(end, 4),
                    "text": word,
                }
            )
            subs.append(f"{len(subs) + 1}\n{srt_time(lo)} --> {srt_time(hi)}\n{word}\n")
            cursor = end + gap
        chapters.append(
            {"index": j + 1, "title": title, "start": t, "duration": length, "lines": lines}
        )
        source.extend([f"## {timestamp(t)}　{title}", "", narr.replace("|", ""), ""])
        t += length
    check(t == 300 and len(subs) == 64, "duration")
    raw = io.BytesIO()
    with wave.open(raw, "wb") as w:
        w.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        w.writeframes(np.rint(buf).astype("<i2").tobytes())
    create(WORK / "narration.wav", raw.getvalue())
    create(OUT / "subtitles.zh-TW.srt", "\n".join(subs))
    create(OUT / "narration.zh-TW.md", "\n".join(source))
    save(
        OUT / "chapters.json",
        {"duration": t, "fps": 30, "voice": voice["voice"], "chapters": chapters},
    )
    print(
        "Audio length",
        len(buf) / RATE,
        "RMS",
        round(float(np.sqrt(np.mean(buf * buf))), 2),
        "peak",
        np.max(abs(buf)),
    )


if __name__ == "__main__":
    track()

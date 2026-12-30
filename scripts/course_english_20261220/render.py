"""Build a separate English edition from the original time map. Never call the ML pipeline."""

import subprocess

import imageio_ffmpeg
from cards import CH, DRAWN, LEDGER, MODES, SILENT, TIMELINE, VIDEO, WORK, draw, key_at, s

ENGLISH_DELIVERY = "ede6354bcaad7228b4ac212d852e4552397b23a38b2341f88bb05d3b19060621"


def source_integrity():
    delivery = s.QA / "delivery.json"
    s.check(s.sha(delivery) == ENGLISH_DELIVERY, delivery)
    for rel, h in s.js(delivery)["files"].items():
        s.check(s.sha(s.ROOT / rel) == h, rel)
    for rel, h in s.js(s.QA / "source-lock.json")["additional_files"].items():
        s.check(s.sha(s.ROOT / rel) == h, rel)


def render():
    s.check(not any(p.exists() for p in (VIDEO, SILENT, LEDGER)), "Existing cut")
    source_integrity()
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    params = [
        exe,
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-s",
        "1600x900",
        "-pix_fmt",
        "rgb24",
        "-r",
        "30",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-threads",
        "6",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-vf",
        "scale=out_color_matrix=bt709,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        str(SILENT),
    ]
    process = subprocess.Popen(params, stdin=subprocess.PIPE)
    entries = []
    count = 0
    try:
        for page in CH:
            n = page["index"]
            old = None
            print(n, page["title"], flush=True)
            for tick in range(page["start"] * 30, (page["start"] + page["duration"]) * 30):
                s.check(tick == count, "chapter gap")
                key = key_at(n, tick)
                if key != old or n == 3 and tick in (1401, 1481):
                    raw = draw(n, tick).tobytes()
                    old = key
                process.stdin.write(raw)
                count += 1
                if tick in TIMELINE:
                    row = TIMELINE[tick]
                    entries.append({**row, "mode": MODES[row["mode"]]})
        process.stdin.close()
        s.check(process.wait() == 0 and count == 9000 and len(entries) == 2790, "render stream")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    s.csv_save(LEDGER, entries)
    s.save(WORK / "text.en.json", sorted(DRAWN))
    subprocess.run(
        [
            exe,
            "-v",
            "error",
            "-n",
            "-i",
            str(SILENT),
            "-i",
            str(WORK / "narration.en.wav"),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "144k",
            "-ar",
            "48000",
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=10",
            "-metadata:s:a:0",
            "language=eng",
            "-metadata:s:v:0",
            "language=eng",
            "-metadata",
            "title=Fall Detection from Everyday Movements | UR-FALL (English)",
            "-movflags",
            "+faststart",
            str(VIDEO),
        ],
        check=True,
    )
    print("English cut complete", VIDEO.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    render()

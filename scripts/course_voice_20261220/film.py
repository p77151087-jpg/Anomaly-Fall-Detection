"""Composite only captions, loss panel and synthetic voice credit on the existing cuts."""

import argparse
import json
import subprocess
from functools import lru_cache

from common import FONTS, LABEL, OUT, PROD, STILLS, subject
from imageio_ffmpeg import get_ffmpeg_exe
from lock import verify
from PIL import Image, ImageDraw, ImageFont

NAVY = "#0C1D2E"
EXE = get_ffmpeg_exe()


def text_centered(draw, x, y, text, font, color, left=False):
    x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
    draw.text((x if left else x - (x0 + x1) / 2, y - (y0 + y1) / 2), text, font=font, fill=color)


@lru_cache(maxsize=74)
def caption(lang, text):
    im = Image.new("RGB", (1600, 84), NAVY)
    size = 40
    if text:
        while size >= 32:
            f = ImageFont.truetype(
                str(FONTS / ("segoeuib.ttf" if lang == "en" else "msjhbd.ttc")), size
            )
            if f.getlength(text) < 1460:
                break
            size -= 1
        else:
            raise ValueError(f"Long subtitle {text}")
        text_centered(ImageDraw.Draw(im), 800, 48, text, f, "#FCFCFB")
    return im.tobytes(), size


def credit(lang):
    im = Image.new("RGB", (1600, 82), NAVY)
    zh = lang == "zh"
    font = ImageFont.truetype(str(FONTS / ("msjh.ttc" if zh else "segoeui.ttf")), 25)
    text = (
        "資料　UR Fall Detection Dataset　　　特徵　AlphaPose ＋ ST-GCN　　　合成旁白　Qwen3-TTS"
        if zh
        else "UR Fall Detection Dataset      /      AlphaPose + ST-GCN      /      Synthetic narration by Qwen3-TTS"
    )
    text_centered(ImageDraw.Draw(im), 74, 42, text, font, "#CDDAE0", left=True)
    return im


def overlays(lang):
    tag = LABEL[lang]
    cues = json.loads((OUT / f"timing.{tag}.json").read_bytes())
    words = [""] * 9000
    for c in cues:
        i, j = c["start_frame"], c["end_frame_exclusive"]
        assert not any(words[i:j])
        words[i:j] = [c["text"]] * (j - i)
    return words


def compose(lang):
    verify()
    tag = LABEL[lang]
    movie = OUT / (subject(lang) + ".mp4")
    if movie.exists():
        raise FileExistsError(movie)
    words = overlays(lang)
    print("Smallest type", min(caption(lang, s)[1] for s in set(words)), flush=True)
    byline = PROD / lang / "byline.png"
    with byline.open("xb") as f:
        credit(lang).save(f, format="PNG")
    chart = OUT / f"Wide_AE_Loss_{tag}.png"
    ff = (
        "[1:v]scale=out_color_matrix=bt709:in_range=full:out_range=tv,format=yuv420p[cap];"
        "[2:v]scale=1600:778:flags=lanczos:out_color_matrix=bt709:in_range=full:out_range=tv,format=yuv420p[plot];"
        "[3:v]scale=out_color_matrix=bt709:in_range=full:out_range=tv,format=yuv420p[by];"
        "[0:v][cap]overlay=0:780[base];"
        "[base][plot]overlay=0:0:enable='gte(t,52)*lt(t,70)'[page];"
        "[page][by]overlay=0:680:enable='gte(t,280)'[video]"
    )
    code = "zho" if lang == "zh" else "eng"
    command = [
        EXE,
        "-n",
        "-v",
        "error",
        "-filter_complex_threads",
        "3",
        "-threads",
        "3",
        "-i",
        str(STILLS[lang]),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1600x84",
        "-framerate",
        "30",
        "-i",
        "pipe:0",
        "-i",
        str(chart),
        "-i",
        str(byline),
        "-i",
        str(OUT / ("narration." + tag + ".wav")),
        "-filter_complex",
        ff,
        "-map",
        "[video]",
        "-map",
        "4:a",
        "-map_metadata",
        "-1",
        "-metadata:s:a:0",
        "language=" + code,
        "-metadata",
        "title=UR-FALL | Wide AE + shoulder descent",
        "-af",
        "loudnorm=I=-16:TP=-2:LRA=9",
        "-ar",
        "48000",
        "-c:a",
        "aac",
        "-b:a",
        "152k",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-threads",
        "6",
        "-pix_fmt",
        "yuv420p",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-movflags",
        "+faststart",
        str(movie),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for i, s in enumerate(words):
            proc.stdin.write(caption(lang, s)[0])
            if (i + 1) % 1800 == 0:
                print(lang, i + 1, flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("encode failed")
    for start, clip in [(52, "Loss"), (107, "Shoulders")]:
        out = OUT / (clip + "_" + tag + "_18s.mp4")
        subprocess.run(
            [
                EXE,
                "-v",
                "error",
                "-n",
                "-ss",
                str(start),
                "-i",
                str(movie),
                "-t",
                "18",
                "-threads",
                "4",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "15",
                "-c:a",
                "aac",
                "-b:a",
                "152k",
                "-movflags",
                "+faststart",
                str(out),
            ],
            check=True,
        )
    print(movie, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lang", choices=LABEL)
    compose(parser.parse_args().lang)

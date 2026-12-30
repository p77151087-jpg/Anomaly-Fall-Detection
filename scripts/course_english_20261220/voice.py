"""Produce the English voice track locally. No slides, screen captures or camera files leave the computer."""

import hashlib
import json
import re
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TAG = "ur-course-english-20261220-001"
OUT = HERE.parents[1] / "outputs" / TAG
WORK = OUT / "production"
STORY = HERE / "story.en.txt"
TTS = Path(tempfile.gettempdir()) / TAG
VOICE = 16
RATE = 24000

SAY = {
    "95.65": "ninety five point six five",
    "0.37": "zero point three seven",
    "2.4": "two point four",
    "3,600": "thirty six hundred",
    "512": "five hundred and twelve",
    "fall-23": "fall twenty three",
    "fall-21": "fall twenty one",
    "30-frame": "thirty frame",
    "8": "eight",
    "11": "eleven",
    "13": "thirteen",
    "15": "fifteen",
    "18": "eighteen",
    "22": "twenty two",
    "23": "twenty three",
    "24": "twenty four",
    "27": "twenty seven",
    "34": "thirty four",
    "70": "seventy",
    "autoencoder": "auto encoder",
}


def read_story():
    pages = [x.splitlines() for x in STORY.read_text("utf8").strip().split("\n\n")]
    if len(pages) != 16 or not all(len(s) == 5 for s in pages):
        raise ValueError("Expected a title and four cues per chapter")
    return pages


def phonetic(cue):
    for a, b in sorted(SAY.items(), key=lambda item: -len(item[0])):
        cue = cue.replace(a, b)
    if re.search("[0-9]", cue):
        raise ValueError(cue)
    return cue


def wav(path, values):
    with path.open("xb") as handle, wave.open(handle, "wb") as w:
        w.setparams((1, 2, RATE, 0, "NONE", ""))
        w.writeframes((np.clip(values, -1, 1) * 32767).round().astype("<i2").tobytes())


def synthesize():
    sources = json.loads((TTS / "source.json").read_text("utf8"))
    for s in sources:
        with (TTS / s["filename"]).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != s["sha256"]:
                raise RuntimeError("Voice source hash mismatch")
    sys.path.insert(0, str(TTS / "packages"))
    import sherpa_onnx as so

    def asset(name):
        return (TTS / "kokoro-multi-lang-v1_0" / name).as_posix()

    k = so.OfflineTtsKokoroModelConfig(
        model=asset("model.onnx"),
        voices=asset("voices.bin"),
        tokens=asset("tokens.txt"),
        data_dir=asset("espeak-ng-data"),
        lexicon=asset("lexicon-us-en.txt"),
        lang="en-us",
    )
    conf = so.OfflineTtsConfig(
        model=so.OfflineTtsModelConfig(kokoro=k, num_threads=4, debug=False, provider="cpu")
    )
    voice = so.OfflineTts(conf)
    chapters = read_story()
    cues = [
        (f"{i:02}-{j}.wav", phonetic(cue))
        for i, page in enumerate(chapters, 1)
        for j, cue in enumerate(page[1:], 1)
    ]
    OUT.mkdir(exist_ok=False)
    WORK.mkdir()
    with (WORK / "synthesis.json").open("x", encoding="utf8") as f:
        json.dump(
            {
                "voice": "Kokoro 1.0 / am_michael",
                "voice_id": VOICE,
                "model_sources": sources,
                "story_sha256": hashlib.sha256(STORY.read_bytes()).hexdigest(),
                "speed": 1.0,
                "script": dict(cues),
            },
            f,
            indent=2,
        )
    for name, line in cues:
        speech = voice.generate(line, sid=VOICE, speed=1.0)
        data = np.asarray(speech.samples)
        if speech.sample_rate != RATE or not np.all(np.isfinite(data)) or max(abs(data)) < 0.03:
            raise ValueError(name)
        wav(WORK / name, data * (0.87 / np.max(abs(data))))
        print(name, round(len(data) / RATE, 2), flush=True)


if __name__ == "__main__":
    synthesize()

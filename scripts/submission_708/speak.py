"""Offline narration only. Read released custom voices, never the detection data."""

import json
import os
import sys
import tempfile
from pathlib import Path

D = Path(tempfile.gettempdir()) / "ur-course-voice-20261220-001"
P = D / "modules"
V = D / "voice"
sys.path.insert(0, str(P))
sys.path.insert(0, str(D / "preview_pkgs"))
os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
    NUMBA_CACHE_DIR=str(D / "numba"),
)

import argparse
import hashlib
from importlib.metadata import version

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs/ae708-submission-20261222-001"
parser = argparse.ArgumentParser()
parser.add_argument("lang", choices=["zh", "en"])
parser.add_argument("--take", default="first")
parser.add_argument("--only", nargs="+")
parser.add_argument("--seed", type=int, default=274)
parser.add_argument("--batch", type=int, default=8)
parser.add_argument("--mandarin", action="store_true")
args = parser.parse_args()
lang = args.lang
zh = lang == "zh"
script = HERE / (lang + ".txt")
blocks = [s.split("|") for s in script.read_text(encoding="utf8").strip().splitlines() if s.strip()]
assert len(blocks) == 16 and all(len(b) == 4 for b in blocks)
samples = {
    f"{n:02d}{k}": ("" if zh else " ").join(cues[i : i + 2])
    for n, cues in enumerate(blocks, 1)
    for i, k in ((0, "a"), (2, "b"))
}
if args.only:
    samples = {k: samples[k] for k in args.only}
voice = "Serena" if zh else "Aiden"
style = (
    "台灣國語，像台灣研究生在課堂上指著影片，和同學分享發現。語氣溫暖自然，咬字清楚，語速適中。"
    if zh
    else "Speak in conversational American English. Warm, thoughtful and engaging, like a student walking a class through an interesting video."
)
kind = "Chinese" if zh else "English"
if args.mandarin:
    assert zh
    style = "用清晰标准的普通话讲解，像在课堂上跟同学分享自己的发现。语气亲切自然，声音温暖放松，语速适中，重点略带强调。"
meta = json.loads((D / "meta.json").read_bytes())
assert meta["sha"] == "0c0e3051f131929182e2c023b9537f8b1c68adfe"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


weights = {
    x["rfilename"]: x["lfs"]["sha256"]
    for x in meta["siblings"]
    if x["rfilename"].endswith("safetensors")
}
assert len(weights) == 2 and all(digest(V / f) == h for f, h in weights.items())
dest = OUT / "production" / lang / args.take
dest.mkdir(parents=True, exist_ok=False)
import time

import numpy as np
import torch

torch.set_num_threads(3)
from qwen_tts import Qwen3TTSModel

start = time.perf_counter()
print("loading", flush=True)
model = Qwen3TTSModel.from_pretrained(
    str(V),
    device_map="cuda:0",
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
    local_files_only=True,
)
print("loaded", time.perf_counter() - start, torch.cuda.memory_allocated() / 1e9, flush=True)

from scipy.io.wavfile import write

keys = sorted(samples, key=lambda k: len(samples[k]))
if zh and "02a" in samples:
    samples["02a"] = samples["02a"].replace("UR-FALL", "U R Fall")
if args.mandarin:
    import ctypes

    for k, v in samples.items():
        buf = ctypes.create_unicode_buffer(len(v) * 3)
        assert ctypes.windll.kernel32.LCMapStringEx(
            "zh-CN", 0x02000000, v, -1, buf, len(buf), None, None, 0
        )
        samples[k] = (
            buf.value.replace("特徵", "特征")
            .replace("於", "于")
            .replace("後", "后")
            .replace("麽", "么")
        )
spec = {
    "revision": meta["sha"],
    "model": meta["id"],
    "weights": weights,
    "torch": torch.__version__,
    "qwen_tts": version("qwen_tts"),
    "transformers": version("transformers"),
    "style": style,
    "speaker": voice,
    "language": kind,
    "script_sha256": digest(script),
    "seed": args.seed,
    "batch": args.batch,
    "temperature": 0.65 if args.mandarin else 0.76,
    "max_new_tokens": 212,
    "order": keys,
}
(dest / "settings.json").write_text(
    json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8"
)
for i in range(0, len(keys), args.batch):
    torch.cuda.empty_cache()
    chosen = keys[i : i + args.batch]
    values = [samples[k] for k in chosen]
    n = len(values)
    torch.manual_seed(args.seed + i)
    print("rendering", chosen, flush=True)
    wavs, hz = model.generate_custom_voice(
        text=values,
        language=[kind] * n,
        speaker=[voice] * n,
        instruct=[style] * n,
        max_new_tokens=spec["max_new_tokens"],
        temperature=spec["temperature"],
    )
    assert hz == 24000 and len(wavs) == n
    for w, key in zip(wavs, chosen):
        assert np.isfinite(w).all() and np.abs(w).max() > 0.005
        path = dest / (key + ".wav")
        write(path, hz, (w / np.abs(w).max() * 29000).astype("int16"))
        with (dest / "render.jsonl").open("a", encoding="utf8") as f:
            print(
                json.dumps(
                    {
                        "id": key,
                        "text": samples[key],
                        "seconds": len(w) / hz,
                        "hz": hz,
                        "sha256": digest(path),
                    },
                    ensure_ascii=False,
                ),
                file=f,
            )
    print(
        "seconds",
        [round(len(w) / hz, 2) for w in wavs],
        round(time.perf_counter() - start, 1),
        "elapsed",
        torch.cuda.max_memory_allocated() / 1e9,
        flush=True,
    )

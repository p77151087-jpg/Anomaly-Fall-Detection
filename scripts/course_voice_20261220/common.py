"""Immutable inputs and paths for the bilingual film revision."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / "runs/ur-isotropic-wide-20261012-001"
OUT = ROOT / "outputs/ur-course-voice-20261220-001"
QA = ROOT / "docs/validation/ur-course-voice-20261220-001"
OLD = {
    "zh": ROOT / "outputs/ur-course-final-20261219-001",
    "en": ROOT / "outputs/ur-course-english-20261220-001",
}
STILLS = {
    "zh": OLD["zh"] / "UR_Fall_AE_Shoulder_5min_silent.mp4",
    "en": OLD["en"] / "production/picture.en.mp4",
}
ORIGINALS = {
    "zh": OLD["zh"] / "UR_Fall_AE_Shoulder_5min.mp4",
    "en": OLD["en"] / "UR_Fall_AE_Shoulder_5min_EN.mp4",
}
MAPS = {"zh": OLD["zh"] / "frame-map.csv", "en": OLD["en"] / "frame-map.en.csv"}
LABEL = {"zh": "zh-TW", "en": "en"}
PROD = OUT / "production"
FONTS = Path("C:/Windows/Fonts")
START = [0, 17, 35, 52, 70, 87, 107, 125, 143, 163, 181, 200, 218, 240, 260, 280, 300]


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pathsums(paths):
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as stream:
        json.dump(content, stream, indent=2, ensure_ascii=False)


def subject(lang):
    return "UR_Fall_AE_Shoulder_5min_" + LABEL[lang]

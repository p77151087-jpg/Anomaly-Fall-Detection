"""Take per-input checksums before compositing. No raw data or inference."""

import json

from common import MAPS, ORIGINALS, QA, RUN, STILLS, digest, pathsums, write_json
from loss import checked_log

LOCK = QA / "input-lock.json"
EXPECTED = {
    "zh": "cfc29514007d5e04fe218e3b7fdae7dd581bde39e2516eb1cb19e035d49cbaf4",
    "en": "b2a14526be107bcd0254a014c4f6a3bb6a87d65025eb7c7bd1f93ab7bbbd2983",
}


def inputs():
    checked_log()
    paths = [*ORIGINALS.values(), *STILLS.values(), *MAPS.values()]
    paths += [
        RUN / n
        for n in (
            "training-history.csv",
            "frozen-artifacts.json",
            "status.json",
            "resolved-config.yaml",
        )
    ]
    for lang, src in ORIGINALS.items():
        if digest(src) != EXPECTED[lang]:
            raise ValueError(f"Unexpected master {src}")
    if digest(STILLS["zh"]) != "e76fe1bc875cb2216d8be260c136e8c98ca029b07c1f3145147fec4f5d60a923":
        raise ValueError("Unexpected Chinese picture master")
    return pathsums(paths)


def verify():
    if inputs() != json.loads(LOCK.read_bytes()):
        raise ValueError("Input changed since initial capture")


if __name__ == "__main__":
    write_json(LOCK, inputs())
    print(LOCK)

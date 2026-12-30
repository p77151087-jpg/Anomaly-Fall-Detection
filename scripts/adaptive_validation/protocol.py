"""Freeze one input intervention and two existing classifiers before any inference."""

from datetime import UTC, datetime
from pathlib import Path

from fall_detect.io_utils import fingerprint, sha256
from scripts.adaptive_crop import capture as fixed
from scripts.adaptive_crop import execute as frozen
from scripts.classroom_live import engine as live
from scripts.predictive_ae.protocol import (
    APP,
    HUMAN,
    RECIPE,
    SPLIT,
    check,
    hashes,
    read,
    save,
    verify_files,
)

TAG = "ur-adaptive-validation-20261222-001"
RUN, OUT, DOC = (Path(p) / TAG for p in ("runs", "outputs", "docs/validation"))
PLAN = Path("docs/ur-adaptive-validation-20261222-plan.md")
SRC = Path("scripts/adaptive_validation")
PIN = "1c403b7e978951456bb3168a51f3152318a8067fc1b38c9a004788ada55c928b"
PAST = fixed.DOC / "delivery.json"
IDS = (
    "fall-02",
    "fall-06",
    "fall-07",
    "fall-08",
    "fall-09",
    "fall-11",
    "fall-13",
    "fall-14",
    "fall-16",
    "fall-18",
    "fall-19",
    "fall-22",
    "fall-25",
    "fall-29",
    "fall-30",
    "adl-01",
    "adl-04",
    "adl-16",
    "adl-18",
    "adl-20",
    "adl-23",
    "adl-35",
    "adl-37",
)
MODES = ("current-wide", "adaptive-pair", "current-pair", "adaptive-wide")
CUTS = (0.5341113805770874, 0.18564587694466197)
QA = {"min_joint_confidence": 0.2, "min_valid_joints": 9, "min_good_frame_ratio": 0.8}
LOCK = RUN / "lock.json"


def order(i):
    n = i % len(MODES)
    return MODES[n:] + MODES[:n]


def eligible(sid, mode):
    check(
        sid in IDS and mode in MODES and sid in live.validation_presets(),
        "Outside frozen Validation comparison",
    )


def before():
    check(
        sha256(frozen.LOCK) == "1225baaded86f42cc1fe56e52f18ff69b7624dd2e41cb2318527f3a9fc247417"
        and sha256(PAST) == "20d4be37501ea4fdde0ee3756a23d03adfdf7be51adaddd7e5c60b603b6fab75"
        and read(frozen.LOCK)["recipe"]["local_readout"] == PIN,
        "Unpinned crop",
    )
    verify_files(read(PAST))
    prior = frozen.locked()
    idx = read(live.RUN / "dataset-index.json")
    check(
        live.validation_presets() == IDS
        and prior["split_manifest"]["split_hash"] == idx["split_manifest"]["split_hash"] == SPLIT
        and idx["recipe_hash"] == RECIPE,
        "Split drift",
    )
    for path, h in live.MANIFESTS.items():
        check(sha256(path) == h, "Manifest changed")
    pin = {}
    for base, group in [
        (live.RUN, read(live.RUN / "frozen-artifacts.json")),
        (live.BRANCH, read(live.BRANCH / "artifact-manifest.json")["files"]),
    ]:
        for name, digest in group.items():
            pin[(base / name).relative_to(live.ROOT).as_posix()] = digest
    verify_files(pin)
    files = [p.relative_to(live.ROOT) for p in live.MANIFESTS] + [
        PAST,
        frozen.LOCK,
        PLAN,
        HUMAN / "human-review-original.json",
        APP.parent / "clips.csv",
        SRC / "__init__.py",
        SRC / "bench.py",
        SRC / "protocol.py",
        Path("scripts/sample_pose/measure.py"),
        Path("scripts/predictive_ae/protocol.py"),
    ]
    for d in ("src/fall_detect", "scripts/classroom_live"):
        files.extend(p for p in Path(d).rglob("*") if p.suffix in (".py", ".css", ".js", ".html"))
    pin.update(hashes(files))
    sources = {}
    for sid in IDS:
        identity = live.source_identity(*live.preset(sid))
        live.check_source(idx, sid, identity)
        live.check_source(prior, sid, identity)
        sources[sid] = identity["source_hash"]
    return {
        "split": SPLIT,
        "validation": sources,
        "protected": pin,
        "quality": QA,
        "thresholds": list(CUTS),
        "k": 3,
        "order": {sid: list(order(i)) for i, sid in enumerate(IDS)},
        "smoke": {"fall-09": 156},
        "original_feature_recipe": RECIPE,
        "adaptive_pose_recipe": PIN,
        "recipes": {
            m: fingerprint(
                {
                    "study": TAG,
                    "mode": m,
                    "pose": PIN if m.startswith("adaptive") else "current",
                    "feature": RECIPE,
                    "pins": pin,
                }
            )
            for m in MODES
        },
    }


def lock():
    check(not any(p.exists() for p in (RUN, OUT, DOC)), "Already allocated")
    data = before()
    for p in RUN, OUT, DOC:
        p.mkdir(exist_ok=False)
    save(LOCK, dict(utc=datetime.now(UTC).isoformat(), **data))
    print("Validation lock", sha256(LOCK), flush=True)


def locked():
    saved = read(LOCK)
    saved.pop("utc")
    check(saved == before(), "Inputs changed")
    return saved

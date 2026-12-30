"""Fixed inputs and exclusive destinations for the pose-only diagnostic."""

import sys
from datetime import UTC, datetime
from pathlib import Path

from fall_detect.data.readers import read_source, source_identity
from fall_detect.io_utils import fingerprint, sha256
from scripts.classroom_live.engine import MANIFESTS, check_source, load_resources, preset
from scripts.predictive_ae.protocol import check, gate, hashes, read, save, verify_files

TAG = "ur-sample-pose-20261222-001"
RUN, OUT, DOC = (Path(d) / TAG for d in ("runs", "outputs", "docs/validation"))
SRC = Path("scripts/sample_pose")
PLAN = Path("docs/ur-sample-pose-20261222-plan.md")
PREVIOUS = "ur-dual-branch-ae-20261222-001"
LOCK = Path("runs") / PREVIOUS / "lock.json"
DELIVERY = Path("docs/validation") / PREVIOUS / "delivery.json"
INDEX = LOCK.parent / "dataset-index.json"
SAMPLE = Path("outputs/course-requirements-review-20261012/sample-source")
CLIPS = Path("docs/validation/classroom-validation-20261220-001/clips.csv")
WHOLE = Path("outputs/ur-fall19-whole-coordinate-20261013-001/human-review-original.json")
ELBOW = Path(
    "outputs/ur-pose-coordinate-diagnostic-20261013-001/human-b01d622686b5/coordinates-used.json"
)
TIMES = Path("outputs/ur-validation-human-timing-20261105-001/human-review-original.json")
PHASE = Path("outputs/ur-fall19-score-overlap-20261107-001/summary.json")
IDS = ("fall-19", "fall-18", "fall-30", "fall-09", "fall-08", "adl-35")
# Input space, pose H, pose W, detector padding in that space.
ARMS = {
    "current": ("raw", 256, 192, 5),
    "sample": ("pad", 224, 160, 10),
    "raw224": ("raw", 224, 160, 5),
    "pad256": ("pad", 256, 192, 10),
    "pad3": ("pad", 224, 160, 3),
}
PINS = {
    LOCK: "89ff5d8d9202a50a55cac4f907670e27d2d35a0a00b7a28b51b610507bd48888",
    DELIVERY: "bd96d0ecb7b2fd3e90014a2306e6bdba6a9c0bd593d7e7ae1366e8db2796e99e",
    INDEX: "cf5144859df09db79a635fd7817cd2a51f5a049375b13b4879a70db8e81ae233",
    SAMPLE / "main.py": "5f6e8c28c206ac90a84e689be89d356cfa25c812137439f1624650684d81f085",
    SAMPLE / "main_avi.py": "1d349828a646f1b7d4dd8367912da7cec7b1c80d2d55d96e916198172e770041",
    WHOLE: "9b4f3216924a04896578187249f85d7dab4d855068e961620816d516a38f7429",
    ELBOW: "f1de7f09ec5f4df9cc9a3d4421316a67a19973a6e2982adcc8fa6ab61a3bfb1b",
    TIMES: "cd36880401f9c7daee8b57124d8b2d65017abdf238f6012df47843fb9d7ea0c2",
}


def scoped():
    check(sha256(INDEX) == PINS[INDEX], "Changed scoped index")
    index = read(INDEX)
    gate(index)
    cfg = index["preparation_config"]
    check(
        cfg["quality"]
        == {"min_joint_confidence": 0.2, "min_valid_joints": 9, "min_good_frame_ratio": 0.8},
        "Quality changed",
    )
    sk = cfg["skeleton"]
    check(
        (
            sk["window_size"],
            sk["stride"],
            sk["coordinate_normalization"],
            sk["resampling_hold_policy"],
            sk["target_fps"],
            sk["timestamp_tolerance_ms"],
        )
        == (30, 1, "per_frame_isotropic", "bounded_jitter", 30, 0),
        "Timing changed",
    )
    return index


def inputs(index, sid):
    check(
        sid in IDS
        and any(
            s["sequence_id"] == sid and s["split"] == "validation"
            for s in index["split_manifest"]["sequences"]
        ),
        "Outside fixed Validation selection",
    )
    return preset(sid)


def frames(index, sid):
    src, sync = inputs(index, sid)
    data = index["preparation_config"]["data"]
    yield from read_source(
        src,
        sync_path=sync,
        sequence_id=sid,
        fallback_fps=data["fallback_fps"],
        allow_missing_timestamp_tail=data["allow_missing_timestamp_tail"],
    )


def lock():
    check(not any(p.exists() for p in (RUN, OUT, DOC)), "Existing study, use audit")
    verify_files({**PINS, **MANIFESTS})
    protected = {**read(LOCK)["protected"], **read(DELIVERY)}
    verify_files(protected)
    index = scoped()
    cfg = index["preparation_config"]
    load_resources(cfg)
    files = [
        *PINS,
        PLAN,
        PHASE,
        CLIPS,
        SRC / "protocol.py",
        SRC / "inference.py",
        Path("tests/test_sample_pose_comparison.py"),
        *Path("third_party/human").rglob("*.py"),
        *(
            Path("src/fall_detect") / x
            for x in (
                "pose/human.py",
                "models/weights.py",
                "data/readers.py",
                "contracts.py",
                "skeleton/windows.py",
                "skeleton/preprocessing.py",
                "visualization/video.py",
                "recipes.py",
                "io_utils.py",
            )
        ),
    ]
    ids = {}
    for sid in IDS:
        src, sync = inputs(index, sid)
        identity = source_identity(src, sync)
        check_source(index, sid, identity)
        cache = Path(index["sequences"][sid]["pose_path"])
        metadata = read(cache.with_suffix(".json"))
        check(
            metadata["split"] == "validation"
            and metadata["sequence_id"] == sid
            and metadata["source_hash"] == identity["source_hash"]
            and metadata["array_sha256"] == sha256(cache)
            and metadata["recipe_hash"] == index["recipe_hash"],
            "Bad pose control",
        )
        files.extend([cache, cache.with_suffix(".json")])
        ids[sid] = identity["source_hash"]
    digests = hashes(files)
    recipes = {
        k: fingerprint(
            {
                "arm": v,
                "base": index["recipe_hash"],
                "code": digests,
                "split": index["split_manifest"]["split_hash"],
            }
        )
        for k, v in ARMS.items()
    }
    check(len(set(recipes.values())) == len(ARMS), "Recipe collision")
    RUN.mkdir(exist_ok=False)
    OUT.mkdir(exist_ok=False)
    DOC.mkdir(exist_ok=False)
    save(
        RUN / "lock.json",
        {
            "id": TAG,
            "utc": datetime.now(UTC).isoformat(),
            "arms": ARMS,
            "recipes": recipes,
            "source": ids,
            "pose": cfg["pose"],
            "quality": cfg["quality"],
            "skeleton": cfg["skeleton"],
            "split_hash": index["split_manifest"]["split_hash"],
            "prior_count": len(protected),
            "program": digests,
            "mode": "validation_pose_only",
        },
    )
    print(TAG, len(protected), sha256(RUN / "lock.json"))


def verify():
    verify_files({**PINS, **MANIFESTS})
    data = read(RUN / "lock.json")
    verify_files(data["program"])
    protected = {**read(LOCK)["protected"], **read(DELIVERY)}
    verify_files(protected)
    check(len(protected) == data["prior_count"], "Protected input count")
    idx = scoped()
    for sid in IDS:
        identity = source_identity(*inputs(idx, sid))
        check_source(idx, sid, identity)
        check(identity["source_hash"] == data["source"][sid], "Source changed")
    return idx


if __name__ == "__main__":
    check(sys.argv[1:] == ["lock"], "Use lock")
    lock()

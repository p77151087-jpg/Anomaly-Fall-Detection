"""Frozen sources and chronology for the 2026-12-19 course report. No ML imports."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TAG = "ur-course-final-20261219-001"
OUT = ROOT / "outputs" / TAG
WORK = OUT / "production"
QA = ROOT / "docs/validation" / TAG
BASE = ROOT / "outputs/ur-wide-shoulder-test-20261219-001"
PRE = ROOT / "docs/validation" / BASE.name
AE = ROOT / "runs/ur-isotropic-wide-20261012-001"
VAL = ROOT / "outputs/ur-fall19-shoulder-descent-20261107-001"
DEMO = ROOT / "outputs/ur-shoulder-demo-20261112-001"
WIDE = ROOT / "outputs/ur-isotropic-wide-test-20261012-001"
METHOD = ROOT / "outputs/ur-normal-methods-20261012-001/candidate-comparison.csv"
SHORT = (
    ROOT / "outputs/ur-short20-isotropic-20261012/ur-short20-isotropic-20261012-001/metrics.json"
)
ID = "UR_Fall_AE_Shoulder_20261219"
VIDEO = "UR_Fall_AE_Shoulder_5min"
PACK = "UR_Fall_evidence_20261219.zip"
STORY = HERE / "story.json"
SEAL = "92099ae9ba18b23ea0b549d69769d8c0654d116ac1b9e1e6c4d36230b6b7d10c"
PRIOR = [ROOT / "notebooks" / ("course-results." + ext) for ext in ["html", "ipynb"]] + [
    ROOT / "outputs/course-film" / ("UR_Fall_Final_Project_5min" + s + ".mp4")
    for s in ["", "_silent"]
]
CASES = ["adl-35", "fall-19", "fall-27", "fall-23", "fall-21", "fall-20", "fall-03", "adl-14"]


def check(ok, what):
    if not ok:
        raise ValueError(str(what))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def js(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def create(path, data):
    with path.open("xb") as f:
        f.write(data if isinstance(data, bytes) else data.encode("utf8"))


def save(path, obj):
    create(path, json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def csv_save(path, data):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def only(data, sid):
    return [a for a in data if a["sequence_id"] == sid]


def timestamp(t):
    return f"{int(t) // 60:02d}:{int(t) % 60:02d}"


def seal():
    p = PRE / "delivery-manifest.json"
    check(sha(p) == SEAL, p)
    original = js(p)
    lock = js(BASE / "lock.json")
    done = js(BASE / "completed.json")
    check(sha(BASE / "lock.json") == original["lock_sha256"] == done["lock_sha256"], "Test seal")
    for parent, entries in [
        (ROOT, original["files"]),
        (ROOT, lock["source_sha256"]),
        (BASE, done["files"]),
    ]:
        for name, expected in entries.items():
            check(sha(parent / name) == expected, name)
    check(
        len(done["ae_inferences_by_sequence"]) == 23
        and set(done["ae_inferences_by_sequence"].values()) == {1},
        "Prior Test",
    )
    return original, lock, done


def cohort():
    m = js(BASE / "metrics.json")
    v = js(VAL / "summary.json")
    by_id = lambda data: {a["sequence_id"]: a for a in data}
    test = by_id(rows(BASE / "sequence-results.csv"))
    val = by_id(rows(VAL / "validation-comparison.csv"))
    for rec, metric in [(test, m), (val, v["combined_metrics"])]:
        pairs = Counter((a["label"], a["prediction"]) for a in rec.values())
        check(
            [[pairs[t, k] for k in ("0", "1", "")] for t in "01"]
            == metric["outcomes_with_unknown"],
            "matrix",
        )
        check(len(rec) == 23 and metric["n_unknown"] == 0, "video support")
    check(set(test).isdisjoint(val), "split")
    check(
        [n for n, a in test.items() if a["prediction"] != a["label"]] == ["adl-14"],
        "misclassification",
    )
    check(
        [n for n, a in val.items() if a["wide_prediction"] != a["label"]] == ["fall-19"],
        "Val baseline",
    )
    check(
        [n for n, a in test.items() if a["label"] == "1" and a["wide_prediction"] == "0"]
        == CASES[2:7],
        "recovered videos",
    )
    check(m["TP"] == 15 and m["TN"] == 7 and js(WIDE / "metrics.json")["FN"] == 5, "story")
    check(len(rows(BASE / "events.csv")) == 27 and len(rows(WIDE / "events.csv")) == 11, "events")
    check(
        m["branch"]["wide_threshold"] == js(AE / "threshold.json")["threshold"]
        and m["branch"]["shoulder_threshold"] == js(VAL / "normal-calibration.json")["threshold"],
        "thresholds",
    )
    return val, test


def protect():
    original, lock, done = seal()
    val, _test = cohort()
    idx = js(AE / "dataset-index.json")
    paths_set = set(
        PRIOR
        + [
            METHOD,
            SHORT,
            STORY,
            PRE / "delivery-manifest.json",
            ROOT / "scripts/course_narration.ps1",
            ROOT / "outputs/course-requirements-review-20261012/teacher-admin-full.pptx",
            ROOT / "docs/ur-shoulder-ai-review-20261219.md",
            ROOT / "docs/ur-fall19-whole-coordinate-20261013.md",
        ]
    )
    for sid in CASES:
        p = ROOT / idx["sequences"][sid]["pose_path"]
        meta = js(p.with_suffix(".json"))
        check(
            meta["sequence_id"] == sid
            and meta["split"] == ("validation" if sid in val else "test"),
            sid,
        )
        for item in meta["source_identity"]["files"]:
            raw = ROOT / "data/raw/urfall" / sid / item["path"]
            check(sha(raw) == item["sha256"], raw)
            paths_set.add(raw)
    for name in ("current-progress.md", "acceptance-results.md"):
        paths_set.add(ROOT / "docs" / name)
    save(
        QA / "source-lock.json",
        {
            "previous_delivery_sha256": SEAL,
            "protected_test_sources": len(lock["source_sha256"]),
            "previous_delivery_files": len(original["files"]),
            "scoring_files": len(done["files"]),
            "role": "reporting only; no fit, threshold changes, inference or re-evaluation",
            "additional_files": {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths_set)},
        },
    )


if __name__ == "__main__":
    protect()

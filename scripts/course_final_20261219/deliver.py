"""Local presentation bundle and read-only verifier. Never launches a detector."""

import io
import json
import sys
from hashlib import sha256
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import cv2
from bs4 import BeautifulSoup
from source import (
    HERE,
    ID,
    OUT,
    PACK,
    PRIOR,
    QA,
    ROOT,
    VIDEO,
    check,
    cohort,
    create,
    js,
    save,
    seal,
    sha,
    timestamp,
)

NOTE = ROOT / "notebooks"
NAME = "UR_Fall_Final_20261219.zip"
REPORT = ROOT / "docs/ur-course-final-20261219.md"
ASSETS = [
    VIDEO + ".mp4",
    "cover.jpg",
    "subtitles.zh-TW.srt",
    "narration.zh-TW.md",
    "film-contact-sheet.png",
    "frame-map.csv",
    "chapters.json",
]
FILES = [
    "pyproject.toml",
    "configs/ur-isotropic-wide-20261012-001.yaml",
    "scripts/analyze_fall19_score_overlap.py",
    "scripts/fall19_shoulder_descent.py",
    "scripts/validate_shoulder_demo.py",
    "scripts/assess_frozen_shoulder.py",
    "scripts/verify_frozen_shoulder.py",
    "scripts/report_frozen_shoulder.py",
    "scripts/course_narration.ps1",
    "tests/conftest.py",
    "tests/test_frozen_shoulder_assessment.py",
    "tests/test_cached_display_replay.py",
    "tests/test_shoulder_demo.py",
    "tests/test_shoulder_descent_control.py",
    "tests/test_events_metrics.py",
]
TITLE = [
    (0, "跌倒，還是蹲下？"),
    (17, "資料切分與方法"),
    (52, "訓練與方法比較"),
    (87, "驗證集的 fall-19"),
    (125, "正常對照 adl-35"),
    (143, "兩版 Test 成績"),
    (163, "補回五支跌倒"),
    (200, "下蹲誤報 adl-14"),
    (218, "誤報觸發過程"),
    (240, "警示時機與限制"),
    (280, "結論"),
]


def player(prefix):
    lines = "".join(
        f'<button type="button" data-start="{t}"><span>{timestamp(t)}</span>{label}</button>\n'
        for t, label in TITLE
    )
    page = (HERE / "player.html").read_text(encoding="utf8").replace("{{BUTTONS}}", lines)
    for tag, key in [("HTML", ID + ".html"), ("NB", ID + ".ipynb"), ("PACK", PACK)]:
        page = page.replace("{{" + tag + "}}", prefix + key)
    return page.encode()


def source_paths():
    core = ROOT / "src/fall_detect"
    paths = list(core.rglob("*.py")) + list(core.rglob("*.html")) + [ROOT / f for f in FILES]
    paths += [
        p for p in HERE.iterdir() if p.is_file() and p.suffix in {".py", ".json", ".cells", ".html"}
    ]
    return sorted(set(paths))


def validate():
    prev, lock, done = seal()
    cohort()
    a = js(QA / "source-lock.json")["additional_files"]
    for name, h in a.items():
        check(sha(ROOT / name) == h, name)
    for f in PRIOR:
        check(sha(f) == a[f.relative_to(ROOT).as_posix()], f)
    proof = js(QA / "film-verification.json")
    check(
        proof["film_sha256"] == sha(OUT / (VIDEO + ".mp4"))
        and proof["silent_sha256"] == sha(OUT / (VIDEO + "_silent.mp4")),
        VIDEO,
    )
    stats = js(QA / "notebook-verification.json")
    for name, h in stats["hashes"].items():
        check(sha(NOTE / name) == h, name)
    text = BeautifulSoup((NOTE / (ID + ".html")).read_bytes(), "html.parser", from_encoding="utf-8")
    check(
        len(text.select("img")) == 7
        and len(text.select("details")) == 15
        and len(text.select("table")) == 11,
        "HTML",
    )
    check(
        all(x["src"].startswith("data:image/") for x in text.select("img"))
        and not text.select("script,iframe"),
        "offline",
    )
    check(
        all(
            q in text.get_text()
            for q in ["95.65%", "0.9677", "adl-14", "fall-19", "1/8", "0.185647989636"]
        ),
        "HTML metrics",
    )
    return {
        "test_lock": lock["id"],
        "protected_old_sources": len(lock["source_sha256"]),
        "protected_old_scoring": len(done["files"]),
        "protected_old_delivery": len(prev["files"]),
        "protected_additional_files": len(a),
        "untouched_previous_edition": [p.relative_to(ROOT).as_posix() for p in PRIOR],
        "training": False,
        "calibration": False,
        "new_test_inference": False,
        "published": False,
        "graph": "Transport closed; direct source, SHA-256, CSV and media checks",
        "original_test_seen": True,
        "film_frame_count": proof["frames"],
        "verified_demo_frames": proof["case_frame_grid_and_pixels_checked"],
        "fresh_notebook_kernels": stats["fresh_kernels"],
        "notebook_outputs": stats["outputs"],
    }


def validate_links(raw, present):
    doc = BeautifulSoup(raw, "html.parser", from_encoding="utf-8")
    refs = {t[k] for k in ["href", "src", "poster"] for t in doc.select(f"[{k}]")}
    check(all(present(n) for n in refs) and len(refs) == 7, refs)
    buttons = [int(x["data-start"]) for x in doc.select("button[data-start]")]
    starts = {s["start"] for s in js(OUT / "chapters.json")["chapters"]}
    check(buttons == [t for t, _ in TITLE] and set(buttons) <= starts, buttons)


def release():
    proof = validate()
    cap = cv2.VideoCapture(str(OUT / (VIDEO + ".mp4")))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 154)
    ok, im = cap.read()
    cap.release()
    check(ok, "poster")
    create(OUT / "cover.jpg", cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tobytes())
    page = player("../../notebooks/")
    validate_links(page, lambda n: (OUT / n).is_file())
    create(OUT / "index.html", page)
    files = {k: (OUT / k).read_bytes() for k in ASSETS}
    for k in [ID + ".ipynb", ID + ".html", PACK]:
        files[k] = (NOTE / k).read_bytes()
    files["index.html"] = player("")
    validate_links(files["index.html"], lambda n: n in files)
    for k in ["film-verification.json", "notebook-verification.json"]:
        files["verification/" + k] = (QA / k).read_bytes()
    for p in source_paths():
        name = p.relative_to(ROOT).as_posix()
        check(
            not any(
                x in name
                for x in [
                    "__pycache__",
                    ".venv",
                    "data/raw/",
                    "data/cache/",
                    "third_party",
                    "weights/",
                ]
            ),
            name,
        )
        files["source/" + name] = p.read_bytes()
    files["README.txt"] = (HERE / "README.txt").read_bytes()
    files["SHA256SUMS.txt"] = "".join(
        f"{sha256(b).hexdigest()}  {name}\n" for name, b in sorted(files.items())
    ).encode()
    with ZipFile(OUT / NAME, "x", compression=ZIP_DEFLATED, compresslevel=7) as z:
        for k, v in sorted(files.items()):
            z.writestr(
                k, v, compress_type=ZIP_STORED if k.endswith((".zip", ".mp4")) else ZIP_DEFLATED
            )
    more = [
        OUT / NAME,
        OUT / "index.html",
        OUT / (VIDEO + "_silent.mp4"),
        REPORT,
        HERE / "README.txt",
        QA / "source-lock.json",
        QA / "film-verification.json",
        QA / "notebook-verification.json",
    ]
    tracked = (
        more
        + [OUT / n for n in ASSETS]
        + [NOTE / k for k in [ID + ".ipynb", ID + ".html", PACK]]
        + source_paths()
    )
    proof.update(
        bundle_members=len(files), files={f.relative_to(ROOT).as_posix(): sha(f) for f in tracked}
    )
    save(QA / "delivery.json", proof)


def final_check():
    record = js(QA / "delivery.json")
    for k, v in validate().items():
        check(record[k] == v, k)
    for k, h in record["files"].items():
        check(sha(ROOT / k) == h, k)
    validate_links((OUT / "index.html").read_bytes(), lambda n: (OUT / n).is_file())
    with ZipFile(OUT / NAME) as z:
        check(
            not z.testzip()
            and len(z.namelist()) == len(set(z.namelist())) == record["bundle_members"],
            "integrity",
        )
        sums = z.read("SHA256SUMS.txt").decode("utf8").splitlines()
        check(len(sums) == len(z.namelist()) - 1, "hash list")
        for row in sums:
            expected, n = row.split("  ", 1)
            check(sha256(z.read(n)).hexdigest() == expected, n)
        validate_links(z.read("index.html"), lambda n: n in z.namelist())
        for f in (ID + ".ipynb", ID + ".html", PACK):
            check(sha256(z.read(f)).hexdigest() == sha(NOTE / f), f)
        for f in ASSETS:
            check(sha256(z.read(f)).hexdigest() == sha(OUT / f), f)
        with ZipFile(io.BytesIO(z.read(PACK))) as ev:
            check(not ev.testzip() and len(ev.namelist()) == 39, "evidence")
    print(json.dumps({k: v for k, v in record.items() if k != "files"}, ensure_ascii=False))
    print(NAME, sha(OUT / NAME))


if __name__ == "__main__":
    if sys.argv[1:] == ["release"]:
        release()
    elif sys.argv[1:] != ["check"]:
        raise SystemExit("Use check to validate an existing local release")
    final_check()

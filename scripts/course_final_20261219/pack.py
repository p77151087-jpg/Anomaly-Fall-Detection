"""Bundle only the evidence required to rerun the read-only Notebook."""

import io
import json
from hashlib import sha256
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
from PIL import Image
from source import (
    AE,
    BASE,
    DEMO,
    METHOD,
    OUT,
    PACK,
    PRE,
    QA,
    ROOT,
    SHORT,
    VAL,
    VIDEO,
    WIDE,
    check,
    cohort,
    create,
    js,
    rows,
    seal,
    sha,
)

NB = ROOT / "notebooks"


def make():
    seal()
    cohort()
    proof = js(QA / "film-verification.json")
    film = OUT / (VIDEO + ".mp4")
    check(sha(film) == proof["film_sha256"], film)
    files = {}
    manifest = {}

    def include(key, b, original):
        check(key not in files, key)
        files[key] = b
        manifest[key] = {"source": original, "sha256": sha256(b).hexdigest()}

    for source, group, name_list in [
        (
            AE,
            "model",
            [
                "training-history.csv",
                "split-manifest.json",
                "sources.json",
                "threshold.json",
                "resolved-config.yaml",
            ],
        ),
        (
            VAL,
            "val",
            [
                "summary.json",
                "normal-calibration.json",
                "validation-windows.csv",
                "validation-comparison.csv",
                "validation-events.csv",
            ],
        ),
        (DEMO, "rgb", ["validation-sequences.csv"]),
        (
            WIDE,
            "wide",
            [
                "metrics.json",
                "sequence-results.csv",
                "outcomes-with-unknown.csv",
                "events.csv",
                "window-results.csv",
            ],
        ),
        (
            BASE,
            "test",
            [
                "metrics.json",
                "sequence-results.csv",
                "window-results.csv",
                "outcomes-with-unknown.csv",
                "events.csv",
                "wide-events.csv",
                "display-grid.csv",
                "completed.json",
                "lock.json",
                "paired-diagnostics.json",
                "paired-comparison.csv",
                "case-samples.csv",
            ],
        ),
        (PRE, "audit", ["independent-verification.json"]),
        (QA, "audit", ["film-verification.json"]),
        (OUT, "film", ["chapters.json", "frame-map.csv"]),
    ]:
        for n in name_list:
            p = source / n
            include(group + "/" + n, p.read_bytes(), p.relative_to(ROOT).as_posix())
    for p, n in [(METHOD, "methods.csv"), (SHORT, "short20.json")]:
        include("val/" + n, p.read_bytes(), p.relative_to(ROOT).as_posix())
    shots = {}
    for a in rows(OUT / "frame-map.csv"):
        sid = a["sequence_id"]
        if (
            sid in ("adl-14", "fall-19", "fall-27", "adl-35")
            and (a["visible"] == "1" or sid == "adl-35" and a["sample_index"] == "99")
            and a["mode"].startswith("原速")
        ):
            shots.setdefault(sid, int(a["video_frame"]))
    cap = cv2.VideoCapture(str(film))
    for sid, idx in shots.items():
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, arr = cap.read()
        check(ok and abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - idx - 1) < 0.1, sid)
        crop = Image.fromarray(cv2.cvtColor(arr[174:770, 72:1523], cv2.COLOR_BGR2RGB)).resize(
            (1160, 476)
        )
        b = io.BytesIO()
        crop.save(b, format="JPEG", quality=94, subsampling=0)
        include(
            "clips/" + sid + ".jpg",
            b.getvalue(),
            f"{film.name} / 0-based frame {idx} / cropped evidence panel",
        )
    cap.release()
    check(len(shots) == 4, "evidence stills")
    files["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    mem = io.BytesIO()
    with ZipFile(mem, "w", ZIP_DEFLATED, compresslevel=8) as z:
        for path, b in sorted(files.items()):
            z.writestr(path, b)
    create(NB / PACK, mem.getvalue())
    print(len(manifest), "evidence files", sha(NB / PACK))


if __name__ == "__main__":
    make()

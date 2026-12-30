"""Verify immutable output, historical provenance and the original model locks."""

import sys
from pathlib import Path
from xml.etree import ElementTree

from scripts.adaptive_validation.audit import totals
from scripts.adaptive_validation.protocol import (
    DOC,
    LOCK,
    OUT,
    PAST,
    PLAN,
    RUN,
    SRC,
    frozen,
    locked,
)
from scripts.predictive_ae.protocol import check, hashes, read, save, sha256, verify_files

MANIFEST = DOC / "delivery.json"
REPORT = Path("docs/ur-adaptive-validation-20261222.md")
TEST = Path("tests/test_adaptive_validation.py")


def files():
    return {
        p
        for root in [RUN, OUT, DOC, SRC]
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p != MANIFEST
    } | {PLAN, REPORT, TEST}


def validations():
    spec = locked()
    check(
        sha256(LOCK) == "fed7039e55159c2f1deda4c0c309ae9f4359c25cb6bda5eb9ef2fe1be91cd80e",
        "Invalid pin",
    )
    verify_files(read(RUN / "complete.json"))
    for p in [RUN / "smoke/fall-09/complete.json", *(RUN / "forward").glob("*/complete.json")]:
        verify_files(read(p)["files"])
    audit = read(DOC / "verified.json")
    check(
        totals() == (audit["windows"], audit["events"])
        and audit["clips"] == 92
        and audit["six_previous"] == 6
        and audit["frames"] == 4 * 3377,
        "Audit gap",
    )
    check(
        read(DOC / "viewer-check.json")["panels"] == 92
        and not read(DOC / "viewer-check.json")["errors"],
        "Display checks",
    )
    suites = ElementTree.parse(DOC / "risk.xml").findall("testsuite")
    stats = {
        k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")
    }
    check(stats["tests"] > 0 and not stats["failures"] and not stats["errors"], "Risk tests")
    check(
        all(
            p.is_file()
            for p in [
                TEST,
                PLAN,
                REPORT,
                DOC / "current-progress.md",
                DOC / "acceptance-results.md",
                OUT / "index.html",
            ]
        ),
        "Incomplete delivery",
    )
    earlier = read(frozen.LOCK)["protected"] + len(read(PAST))
    return {
        "historical_references": earlier,
        "direct_pins": len(spec["protected"]),
        "tests": stats,
        "audit": audit,
    }


def main():
    args = sys.argv[1:]
    check(args in ([], ["seal"]), "Use no argument for verification")
    if args:
        check(not MANIFEST.exists(), "Already sealed")
        info = validations()
        save(MANIFEST, hashes(files()))
    else:
        records = read(MANIFEST)
        check(set(records) == {p.as_posix() for p in files()}, "Delivery scope changed")
        verify_files(records)
        info = validations()
    print("sealed" if args else "verified", len(read(MANIFEST)), sha256(MANIFEST), info)


if __name__ == "__main__":
    main()

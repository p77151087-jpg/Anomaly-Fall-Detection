"""Independent re-association checks using recorded candidates, without network inference."""

import math
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from fall_detect.io_utils import sha256
from fall_detect.models.weights import import_upstream
from fall_detect.skeleton.preprocessing import HUMAN13_NAMES
from scripts.predictive_ae.protocol import check, csv_new, hashes, read, save, table, verify_files
from scripts.sample_pose.audit import validate_grid
from scripts.track_boundary.capture import digest
from scripts.track_scale.audit import check_reference, input_digests

from .capture import ARMS, PILOT, PLAN, locked
from .gallery import DIMS, DUP, FPS, MARKS, ORDER, POS, VIDEO, VIEW, panel
from .measure import ALL, PIN, data
from .observe import DOC, IDS, OUT, RUN, SRC, before, paired, scale
from .viewer import content

REPORT = Path("docs/ur-track-association-20261222.md")
MANIFEST = DOC / "delivery.json"
AUDIT = DOC / "audit.json"
INPUTS = OUT / "window-inputs.csv"


def check_crops(img, opts, arm, m, n):
    """Recreate both tensors. Integer sampling can hide subpixel changes to decode bounds."""
    from SPPE.src.utils.img import crop_dets

    rgb = cv2.cvtColor(img.image_bgr, cv2.COLOR_BGR2RGB)
    for key, coord, signature in (
        ("clip", "before", "base_digest"),
        ("search", "actual", "actual_digest"),
    ):
        boxes = arm["crops"][:n] + [p[key] for p in m["proposals"]]
        pixel, lo, hi = crop_dets(
            rgb, torch.tensor(boxes, dtype=torch.float32), opts["input_height"], opts["input_width"]
        )
        check(
            digest(pixel) == m[signature] and digest(pixel[:n]) == m["detector_digest"],
            "Reconstructed crop pixels",
        )
        for p, a, b in zip(m["proposals"], lo[n:], hi[n:], strict=True):
            check(p[coord] == [*a.tolist(), *b.tolist()], "Reconstructed decode coordinates")


def check_frame(sid, f, ref, history, props, img, opts, recrops):
    fid = f["fid"]
    check(
        all(f[k] == ref[k] for k in ("fid", "estimated", "ms", "yolo", "bgr_sha256"))
        and f["arms"]["current"] == ref["arms"]["current"]
        and f["arms"]["scale"] == ref["arms"]["scale"],
        "Baseline",
    )
    for k in ALL:
        m = f["meta"][k]
        arm = f["arms"][k]
        n = len(f["yolo"])
        check(
            arm["crops"][:n] == ref["arms"]["current"]["crops"][:n]
            and m["detector_digest"] == ref["meta"]["current"]["detector_digest"],
            "Detector",
        )
        changed = False
        for p, rect in zip(m["proposals"], arm["crops"][n:], strict=True):
            check(rect == p["clip"] and p["age"] <= 30, "Changed NMS box")
            check_reference(p, fid, history, k)
            v = props.pop((sid, k, fid, p["id"]))
            for key in ("raw", "clip", "search", "before", "actual"):
                x, y, u, b = p[key]
                check(
                    [float(v[f"{key}_{a}"]) for a in ("x1", "y1", "x2", "y2", "w", "h")]
                    == [x, y, u, b, u - x, b - y],
                    "Proposal export",
                )
            check(int(v["protected"]) == (p["search"] != p["clip"]), "Intervention export")
            changed |= p["search"] != p["clip"]
        if changed:
            check_crops(img, opts, arm, m, n)
            recrops.append((sid, k, fid, m["base_digest"] == m["actual_digest"]))
        else:
            check(m["base_digest"] == m["actual_digest"], "Unexpected tensor change")
        confirmed = {i for i, ok, age in arm["tracks"] if ok and age == 0}
        check(
            confirmed == {p["id"] for p in arm["poses"]} and len(confirmed) == len(arm["poses"]),
            "Not a fresh pose",
        )


def overlap(a, b):
    xy = np.asarray([a, b], dtype=np.float64)
    shared = np.maximum(xy[:, 2:].min(axis=0) - xy[:, :2].max(axis=0), 0).prod()
    return float(shared / ((xy[:, 2:] - xy[:, :2]).prod(axis=1).sum() - shared))


def reselect(ev, k):
    pairs = dict(ev["matched"])
    ds = ev["dets"]
    tracks = ev["tracks"]
    options = defaultdict(list)
    for j in ev["unmatched"]:
        indices = [i for i, t in enumerate(tracks) if overlap(ds[j]["box"], t["box"]) >= 0.3]
        if ds[j]["score"] < 0.4 or len(indices) != 1 or indices[0] not in pairs:
            continue
        i = indices[0]
        if not tracks[i]["confirmed"] or tracks[i]["age"] != 1:
            continue
        a = pairs[i]
        boxes = [ds[h]["box"] for h in (a, j)]
        if overlap(*boxes) < 0.5:
            continue
        pts = np.array([ds[h]["points"] for h in (a, j)])
        visible = (
            (pts[:, :, 2] >= 0.2)
            & (pts[:, :, :2] >= 0).all(axis=2)
            & (pts[:, :, :2] < [640, 480]).all(axis=2)
        )
        shared = visible.all(axis=0)
        close = shared & (
            np.linalg.norm(pts[0, :, :2] - pts[1, :, :2], axis=1)
            <= min(math.dist(u[:2], u[2:]) for u in boxes) / 10
        )
        if close.sum() < max(3, shared.sum() // 2 + 1) or not close[[1, 2, 7, 8]].any():
            continue
        ranks = [
            (int(v.sum()), ds[h]["score"], overlap(tracks[i]["box"], ds[h]["box"]))
            for h, v in zip((a, j), visible, strict=True)
        ]
        options[i].append((j, ranks))
    edits = {}
    dropped = set()
    for i, choices in options.items():
        if len(choices) != 1:
            continue
        j, ranks = choices[0]
        swap = k == "associate" and ranks[1] > ranks[0]
        a = pairs[i]
        dropped.add(a if swap else j)
        pairs[i] = j if swap else a
        edits[i] = (a, j, swap, ranks)
    check(len(edits) == len(ev["decisions"]) and not ev["fallback"], "Control count or fallback")
    for rec in ev["decisions"]:
        i = rec["track_index"]
        a, j, swap, ranks = edits[i]
        check(
            rec["original"] == a
            and rec["competitor"] == j
            and rec["keep"] == pairs[i]
            and rec["swapped"] == swap
            and np.allclose(
                ranks, [rec["original_rank"], rec["competitor_rank"]], rtol=0, atol=1e-12
            ),
            "Decision mismatch",
        )
    check(
        pairs == dict(ev["final"])
        and ev["kept"] == [j for j in range(len(ds)) if j not in dropped],
        "Association drift",
    )
    return ev["kept"]


def replay(tracker, k, f, log):
    from Track.Tracker import Detection

    ev = f["events"][k]
    obs = f["arms"][k]
    ds = []
    for d in ev["dets"]:
        q = np.asarray(d["points"], np.float32)
        box = np.r_[q[:, :2].min(0) - 20, q[:, :2].max(0) + 20]
        check(
            q.shape == (13, 3)
            and np.isfinite(q).all()
            and q[:, 2].mean().item() == d["score"]
            and box.tolist() == d["box"],
            "Detection reconstruction",
        )
        ds.append(Detection(box, q, d["score"]))
    tracker.predict()
    check(
        all(ev[z] == v for z, v in before(tracker, ds).items())
        and len(ds) == obs["after_pose_nms"],
        "Original matches",
    )
    keep = list(range(len(ds))) if k == "scale" else reselect(ev, k)
    selected = [ds[h] for h in keep]
    final, missing, free = tracker._match(selected)
    births = [keep[j] for j in free if selected[j].confidence >= 0.4]
    match = [[int(i), keep[int(j)]] for i, j in final]
    join = lambda arr: "|".join(map(str, arr))
    sig = lambda arr: join(f"{ev['tracks'][i]['id']}={j}" for i, j in arr)
    check(
        log["final"] == sig(match)
        and sig(ev["matched"]) == log["original"]
        and log["unmatched"] == join(ev["unmatched"])
        and log["births"] == join(births)
        and log["fallback"] == "0"
        and len(ds) == int(log["post_nms"])
        and int(log["actions"]) == len(ev.get("decisions", []))
        and int(log["swaps"]) == sum(u["swapped"] for u in ev.get("decisions", []))
        and set(missing) == set(ev["lost"])
        and match == ev.get("final", ev["matched"])
        and births == ev.get("births", births),
        "Replayed matches",
    )
    tracker.update(selected)
    states = [[t.track_id, t.is_confirmed(), t.time_since_update] for t in tracker.tracks]
    check(states == obs["tracks"], "Kalman state")
    fresh = [t for t in tracker.tracks if t.is_confirmed() and t.time_since_update == 0]
    for t, p in zip(fresh, obs["poses"], strict=True):
        check(
            t.track_id == p["id"]
            and t.to_tlbr().tolist() == p["box"]
            and t.keypoints_list[-1].tolist() == p["points"],
            "Association output",
        )


def check_video(video, frame, sid, f):
    ok, bgr = video.read()
    check(ok and bgr.shape[:2] == DIMS[::-1], "Video decode")
    diff = []
    for left, k in zip(POS, ORDER, strict=True):
        expected = cv2.cvtColor(np.asarray(panel(frame.image_bgr, f, k)), cv2.COLOR_RGB2BGR)
        diff.append(cv2.absdiff(bgr[138:522, left : left + 512], expected).mean())
    if f["fid"] in MARKS[sid]:
        img = Image.open(VIEW / f"{sid}-{f['fid']:03d}.png")
        check(
            cv2.absdiff(bgr, cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)).mean() < 8,
            "Screenshot",
        )
    check(max(diff) < 8, "Video panel drift")
    return float(max(diff))


def check_sources():
    idx = locked()
    spec = read(RUN / "lock.json")
    check(
        sha256(RUN / "lock.json") == PIN
        and len(set(spec["recipe"].values()) | set(spec["controls"].values())) == 4,
        "Lock changed",
    )
    for mode in ("pilot", "capture"):
        cert = read(RUN / mode / "verified.json")
        check(
            cert["lock"] == PIN
            and cert["passed"]
            and set(cert["counts"]) == set(PILOT if mode == "pilot" else IDS),
            "Invalid stage",
        )
        verify_files(cert["files"])
        reports = read(RUN / mode / "weights.json")["reports"]
        check(
            reports == read(scale.RUN / "capture/weights.json")["reports"]
            and all(v["strict"] for v in reports.values()),
            "Strict weights",
        )
    for name in ("measure", "gallery"):
        verify_files(read(OUT / (name + ".json"))["files"])
    check((VIEW / "index.html").read_text(encoding="utf8") == content(), "Viewer content")
    ui = read(DOC / "ui-check.json")
    check(
        ui["offline"]
        and ui["playback"]
        and not ui["errors"]
        and ui["hits"] == [[s, n] for s in IDS for n in MARKS[s]],
        "UI coverage",
    )
    risk = ET.parse(DOC / "risk.xml").find("testsuite")
    check(
        int(risk.get("tests")) == 123
        and all(int(risk.get(k)) == 0 for k in ("skipped", "errors", "failures")),
        "Risk tests",
    )
    return idx, spec, cert


def annotate(rows):
    refs = [x for x in table(scale.OUT / "human.csv") if x["arm"] == "current"]
    entries = table(OUT / "human.csv")
    check(len(refs) == 13 and len(entries) == 52, "Human controls")
    for x in entries:
        (r,) = [v for v in refs if all(v[g] == x[g] for g in ("group", "fid", "joint"))]
        (p,) = rows[int(x["fid"]) - 1]["arms"][x["arm"]]["poses"]
        xy = p["points"][HUMAN13_NAMES.index(x["joint"])][:2]
        d = math.dist(xy, [float(r["reviewed_x"]), float(r["reviewed_y"])])
        check(
            abs(d - float(x["distance_px"])) < 1e-8 and abs(d - float(r["distance_px"])) < 1e-6,
            "Changed human distance",
        )


def inspect_clip(sid, rows, tables, history, digests):
    def select(n, k):
        return [v for v in tables[n] if v["sid"] == sid and v["arm"] == k]

    valid = {}
    good = {}
    details = {}
    inputs = {}
    for k in ALL:
        ticks = select("samples", k)
        ends = select("endpoints", k)
        raw = select("frames", k)
        legal = validate_grid(sid, k, rows, ticks, ends, raw)
        h = input_digests(sid, k, rows, ticks, history)
        digests.extend(h)
        inputs[k] = {
            (x["tick"], x["track"]): (x["observed"], x["position"], x["motion"]) for x in h
        }
        (clip,) = select("clips", k)
        (tr,) = select("tracking", k)
        valid[k] = {i + 29 for i, v in enumerate(legal) if v}
        good[k] = {int(x["tick"]) for x in ends if int(x["valid_good"])}
        check(
            len(h) == sum(legal) == int(clip["valid"])
            and len(good[k]) == int(clip["valid_with_good_now"])
            and all(
                sum(int(x[z]) for x in raw) == int(clip[z])
                for z in ("good", "inside_good", "actions", "swaps", "offscreen_reliable")
            ),
            "Clip count",
        )
        for f, x in zip(rows, raw, strict=True):
            pts = [p["points"] for p in f["arms"][k]["poses"]]
            vis = [
                [z[:2] for z in p if z[2] >= 0.2 and 0 <= z[0] < 640 and 0 <= z[1] < 480]
                for p in pts
            ]
            clear = [[tuple(z[:2]) for z in p if z[2] >= 0.2] for p in pts]
            check(
                sum(len(p) for p in clear) - sum(len(p) for p in vis)
                == int(x["offscreen_reliable"])
                and int(x["inside_good"]) == any(len(p) >= 9 for p in vis)
                and int(x["collisions"])
                == sum(len(p) >= 9 and len(set(p)) < len(p) for p in clear),
                "Visibility",
            )
            check(
                int(x["tracks"]) == len(pts)
                and [len(p) for p in vis]
                == [int(y.split(":")[1]) for y in x["visible_by_track"].split("|") if y],
                "Track lengths",
            )
        trks = [f["arms"][k]["tracks"] for f in rows]
        multi = [i for i, t in enumerate(trks, 1) if sum(c and age == 0 for _, c, age in t) > 1]
        live = [i for i, t in enumerate(trks, 1) if len(t) > 1]
        concurrent = [i for i, t in enumerate(trks, 1) if sum(age == 0 for _, _, age in t) > 1]
        gaps = [i for i, t in enumerate(trks, 1) if i >= 3 and [1, True, 0] not in t]
        ser = lambda a: "|".join(map(str, sorted(a)))
        check(
            ser(multi) == tr["fresh_confirmed_fids"]
            and ser(live) == tr["live_multiple_fids"]
            and ser(concurrent) == tr["fresh_including_tentative_fids"]
            and len(multi) == int(clip["multi"]),
            "Duplicate counts",
        )
        details[k] = {
            "valid": len(valid[k]),
            "valid_good": len(good[k]),
            "multi": multi,
            "main_gaps": gaps,
            "active_including_tentative": concurrent,
        }
        if k in ARMS:
            (delta,) = select("deltas", k)
            missing = valid["current"] - valid["scale"]
            gain = valid["scale"] - valid["current"]
            sets = {
                "original_loss": missing,
                "recovered": missing & valid[k],
                "still_missing": missing - valid[k],
                "new_loss_vs_scale": valid["scale"] - valid[k],
                "added_vs_scale": valid[k] - valid["scale"],
                "missing_vs_current": valid["current"] - valid[k],
                "missed_now_vs_current": good["current"] - good[k],
                "added_now_vs_current": good[k] - good["current"],
                "scale_gain": gain,
                "retained_gain": gain & valid[k],
                "missed_now_vs_scale": good["scale"] - good[k],
                "main_gap": gaps,
            }
            check(all(ser(v) == delta[z] for z, v in sets.items()), "Changed endpoints")
            for ref in ("current", "scale"):
                common = inputs[k].keys() & inputs[ref].keys()
                identical = sum(inputs[k][i] == inputs[ref][i] for i in common)
                details[k]["vs_" + ref] = {"common": len(common), "identical": identical}
            if sid != "fall-09":
                check(
                    inputs[k] == inputs["scale"]
                    and all(
                        f["arms"][k] == f["arms"]["scale"] and f["meta"][k] == f["meta"]["scale"]
                        for f in rows
                    ),
                    "Unrelated clip changed",
                )
            else:
                check(
                    not gaps
                    and not multi
                    and all(f["arms"][k] == f["arms"]["scale"] for f in rows[:150]),
                    "Before conflict or missed update",
                )
        for x in select("intervals", k):
            key = "ms" if x["axis"] == "clock_ms" else "source"
            inside = [v for v in ends if float(x["start"]) <= float(v[key]) <= float(x["end"])]
            check(
                len(inside) == int(x["scheduled"])
                and all(
                    sum(int(v[a]) for v in inside) == int(x[a]) for a in ("valid", "valid_good")
                ),
                "Interval",
            )
        for x, y in zip(ends, [z for z in tables["comparison"] if z["sid"] == sid], strict=True):
            check(
                all(x[a] == y[a] for a in ("ms", "tick", "source"))
                and all(x[a] == y[k + "_" + a] for a in ("valid", "valid_good", "status")),
                "Comparison",
            )
    if sid == "fall-09":
        check(
            tuple(details["scale"]["multi"]) == DUP
            and details["scale"]["main_gaps"] == [154, 155, 156, 158]
            and details["associate"]["active_including_tentative"] == [166]
            and not details["suppress"]["active_including_tentative"],
            "Double tracking",
        )
        check(
            valid["associate"] == valid["current"]
            and valid["current"] - valid["suppress"] == {152, 153, 175, 176}
            and valid["current"] - valid["scale"] == {152, 153, *range(175, 185)}
            and good["current"] - good["associate"] == {150}
            and good["associate"] - good["current"] == {146},
            "Recovery",
        )
    if sid in ("fall-18", "fall-30"):
        expected = {47, 48, 49} if sid == "fall-18" else set(range(57, 70))
        check(valid["associate"] - valid["current"] == expected, "Retention")
    return details


def audit():
    idx, spec, _cert = check_sources()
    summary = read(OUT / "measure.json")
    tables = {
        n: table(OUT / (n + ".csv"))
        for n in (
            "proposals",
            "frames",
            "samples",
            "endpoints",
            "history",
            "clips",
            "comparison",
            "association",
            "deltas",
            "intervals",
            "actions",
            "tracking",
        )
    }
    props = {(v["sid"], v["arm"], int(v["fid"]), int(v["track"])): v for v in tables["proposals"]}
    history = {(v["sid"], v["arm"], int(v["tick"]), int(v["track"])): v for v in tables["history"]}
    check(
        len(props) == len(tables["proposals"]) and len(history) == len(tables["history"]),
        "Nonunique keys",
    )
    check(
        all(
            x["sid"] in IDS and x["arm"] in ALL
            for t in ("endpoints", "samples", "history", "clips")
            for x in tables[t]
        ),
        "Series scope",
    )
    video = cv2.VideoCapture(str(VIDEO))
    check(video.isOpened() and video.get(cv2.CAP_PROP_FPS) == FPS, "No video")
    errors = []
    digests = []
    results = {}
    gallery = read(OUT / "gallery.json")

    import_upstream(idx["preparation_config"])
    from Track.Tracker import Tracker

    logs = {(v["sid"], v["arm"], int(v["fid"])): v for v in tables["association"]}
    check(len(logs) == len(tables["association"]) == 2373, "Association count")
    actions = []
    recrops = []
    torch.set_num_threads(1)
    for sid in IDS:
        rows = data(sid)
        if sid in PILOT:
            check(
                read(RUN / "capture" / (sid + ".json"))["frames"][: PILOT[sid]]
                == read(RUN / "pilot" / (sid + ".json"))["frames"],
                "Pilot prefix",
            )
        check(len(errors) == gallery["offsets"][sid], "Offset")
        states = {k: Tracker(max_age=30, n_init=3) for k in ORDER}
        for j, (f, (img, ref)) in enumerate(zip(rows, paired(idx, sid), strict=True)):
            check_frame(
                sid, f, ref, rows[:j], props, img, idx["preparation_config"]["pose"], recrops
            )
            for k in ORDER:
                replay(states[k], k, f, logs.pop((sid, k, j + 1)))
                for d in f["events"][k].get("decisions", []):
                    actions.append(
                        (
                            sid,
                            k,
                            j + 1,
                            d["original"],
                            d["competitor"],
                            d["keep"],
                            int(d["swapped"]),
                        )
                    )
            errors.append(check_video(video, img, sid, f))
        if sid == "fall-19":
            annotate(rows)
        results[sid] = inspect_clip(sid, rows, tables, history, digests)
        print(sid, "checked", flush=True)
    check(
        not video.read()[0] and len(errors) == 791 and not props and not history and not logs,
        "Missing or extra records",
    )
    video.release()
    check(
        len(actions) == 13
        and sorted(actions)
        == sorted(
            (
                v["sid"],
                v["arm"],
                *[int(v[q]) for q in ("fid", "original", "competitor", "kept", "swapped")],
            )
            for v in tables["actions"]
        ),
        "Actions",
    )
    prior = table(scale.OUT / "window-inputs.csv")
    check(
        [{q: str(z) for q, z in v.items()} for v in digests if v["arm"] in ("current", "scale")]
        == prior,
        "Source input hashes",
    )
    for k in ALL:
        totals = summary["totals"][k]
        selected = lambda t, key=k: [x for x in tables[t] if x["arm"] == key]
        check(
            len(selected("samples")) == totals["samples"] == 794
            and len(selected("frames")) == totals["rgb"] == 791
            and len(selected("endpoints")) == totals["scheduled"] == 620,
            "Total denominators",
        )
        check(
            all(sum(int(v[a]) for v in selected("clips")) == b for a, b in totals.items()), "Totals"
        )
    failures = {
        k: sorted(a for a, ok in summary["gates"][k]["checks"].items() if not ok) for k in ARMS
    }
    check(
        failures
        == {
            "suppress": ["fall09_recovery", "original_now", "original_valid"],
            "associate": ["original_now"],
        }
        and not any(v["passed"] for v in summary["gates"].values())
        and summary["expand"] is None,
        "Decision",
    )
    return {
        "lock": PIN,
        "protected": spec["protected"],
        "tests": 123,
        "frames": len(errors),
        "pilot": sum(PILOT.values()),
        "frame_records": len(tables["frames"]),
        "replayed": len(tables["association"]),
        "decisions": len(actions),
        "proposals": len(tables["proposals"]),
        "changed_search_frames": len(recrops),
        "same_crop_pixels": [list(row[:3]) for row in recrops if row[3]],
        "histories": len(tables["history"]),
        "endpoints": len(tables["endpoints"]),
        "window_inputs": len(digests),
        "max_panel_mae": round(max(errors), 4),
        "clips": results,
        "expand": False,
    }, digests


def files():
    paths = [
        REPORT,
        PLAN,
        Path("tests/test_track_association.py"),
    ]
    for directory in (RUN, OUT, DOC, SRC):
        paths.extend(
            p
            for p in directory.rglob("*")
            if p.is_file() and p != MANIFEST and "__pycache__" not in p.parts
        )
    return paths


def main():
    args = sys.argv[1:]
    check(
        args in ([], ["record"], ["seal"]),
        "Expected record, seal, or no arguments for verification",
    )
    if args == ["seal"]:
        check(
            not MANIFEST.exists()
            and all(
                p.is_file()
                for p in (
                    REPORT,
                    AUDIT,
                    INPUTS,
                    DOC / "current-progress.md",
                    DOC / "acceptance-results.md",
                )
            ),
            "Incomplete or already sealed",
        )
        save(MANIFEST, hashes(files()))
        print("Sealed", len(read(MANIFEST)), sha256(MANIFEST))
        return
    if not args:
        manifest = read(MANIFEST)
        check(set(manifest) == {p.as_posix() for p in files()}, "Delivery scope")
        verify_files(manifest)
    else:
        check(
            not INPUTS.exists() and not AUDIT.exists() and not MANIFEST.exists(), "Cannot overwrite"
        )
    result, digests = audit()
    if args:
        csv_new(INPUTS, digests)
        save(AUDIT, result)
    else:
        check(
            result == read(AUDIT)
            and table(INPUTS) == [{k: str(v) for k, v in x.items()} for x in digests],
            "Delivery mismatch",
        )
        print(
            "Verified",
            len(manifest),
            "new artifacts and",
            result["protected"],
            "protected references",
        )
    print(
        result["window_inputs"],
        "legal input checks",
        result["endpoints"],
        "endpoints",
        result["replayed"],
        "replays",
    )


if __name__ == "__main__":
    main()

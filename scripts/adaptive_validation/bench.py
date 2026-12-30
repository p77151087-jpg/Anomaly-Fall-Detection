"""Four independent forwards per clip. No training or feature-cache reader."""

import sys
from itertools import islice
from time import perf_counter

import cv2
import numpy as np
import torch

from scripts.adaptive_validation.protocol import (
    CUTS,
    IDS,
    LOCK,
    MODES,
    QA,
    RUN,
    eligible,
    fixed,
    live,
    lock,
    locked,
    order,
)
from scripts.predictive_ae.protocol import check, csv_new, hashes, save, sha256
from scripts.sample_pose.measure import obs as restore


def capture(rep, frame, arm):
    adaptive = arm == "adaptive"
    pre = fixed.fork(rep) if adaptive else None
    obs, meta = rep.observe(frame)
    dec = None
    if adaptive:
        main = {"obs": obs, "meta": meta, "event": rep.model.tracker.event}
        dec, _ = fixed.choose(main, pre, frame, None, "local")
        actual = fixed.output(dec, False)
        obs, meta = actual["obs"], actual["meta"]
    return {
        "fid": frame.source_frame_id,
        "ms": frame.timestamp_ms,
        "estimated": frame.timestamp_estimated,
        "yolo": rep.yolo,
        "arms": {arm: obs},
        "meta": {arm: meta},
        "decision": dec,
    }


def ae_only(sample, builder, det, wide, features):
    rows = []
    for win in builder.push(sample):
        value = index = None
        if win.quality == "valid":
            feat = det.extractor.extract_features(win.keypoints, win.frame_size_wh)
            value = float(det.scorer.score(feat)[0])
            index = len(features)
            features.append(feat[0].copy())
        r = wide.update(
            win.sequence_id,
            win.track_id,
            win.sample_index,
            win.end_ms,
            value,
            win.quality if value is None else None,
        )
        k = r["event_score"]
        rows.append(
            {
                "sequence_id": win.sequence_id,
                "track_id": win.track_id,
                "sample_index": win.sample_index,
                "available_at_ms": win.end_ms,
                "start_ms": win.start_ms,
                "source_frame_id": sample.source_frame_id,
                "reference_source_frame_id": None,
                "row_index": index,
                "quality": win.quality,
                "good_frame_ratio": win.good_frame_ratio,
                "wide_raw": r["raw_score"],
                "wide_k3": k,
                "wide_state": r["state"],
                "wide_reason": r["reason"],
                "shoulder_raw": None,
                "shoulder_k3": None,
                "shoulder_state": None,
                "shoulder_reason": None,
                "combined_k3_ratio": None if k is None else k / CUTS[0],
                "combined_state": r["state"],
            }
        )
    return rows


def render(img, row):
    out = img.copy()
    h, w = img.shape[:2]
    red = (25, 35, 231)
    for obj in row["poses"]:
        color = red if obj["alert"] else (115, 241, 38)
        p = [None if xy is None else (round(xy[0] * w), round(xy[1] * h)) for xy in obj["points"]]
        for a, b in live.EDGES:
            if p[a] and p[b]:
                cv2.line(out, p[a], p[b], color, 3, cv2.LINE_AA)
        for xy in p:
            if xy:
                cv2.circle(out, xy, 4, (255, 246, 230), -1, cv2.LINE_AA)
                cv2.circle(out, xy, 3, color, -1, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (w, 31), red if row["visible"] else (54, 45, 22), -1)
    label = "ALERT" if row["visible"] else row["state"].upper()
    cv2.putText(
        out,
        f"{label}   {row['ms'] / 1000:.3f}s    RGB {row['source']}",
        (15, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return live.thumbnail(out)


def clip(det, sid, mode, folder, limit=None):
    eligible(sid, mode)
    folder.mkdir(exist_ok=False)
    frames = folder / "frames"
    frames.mkdir()
    src, sync = live.preset(sid)
    live.check_source(det.scorer.index, sid, live.source_identity(src, sync))
    cfg = det.scorer.config
    sk = cfg["skeleton"]
    arm, model = mode.split("-")
    rep = fixed.init(det.pose) if arm == "adaptive" else fixed.ScaleReplay(det.pose, False)
    det.extractor.forward_verified = False
    wide = live.EventState(CUTS[0], 3, 1)
    pair = live.ShoulderDemo.from_candidate(live.BRANCH, det.scorer) if model == "pair" else None
    res = live.CausalResampler(
        sk["target_fps"], sk["resampling_hold_policy"], sk["timestamp_tolerance_ms"]
    )
    builder = live.WindowBuilder(cfg)
    raw, rows, ticks = [], [], []
    features = pair.features if pair else []
    last = None
    det.sync()
    t = perf_counter()
    stream = live.read_source(
        src,
        sync_path=sync,
        sequence_id=sid,
        fallback_fps=cfg["data"]["fallback_fps"],
        allow_missing_timestamp_tail=cfg["data"]["allow_missing_timestamp_tail"],
    )
    for frame in islice(stream, limit):
        check(not frame.source_missing and (frame.width, frame.height) == (640, 480), "Missing RGB")
        record = capture(rep, frame, arm)
        _, poses = restore(sid, frame.sample_index, record, arm, cfg)
        raw.append(record)
        if pair:
            pair.observe_source(frame, poses)
        for s in res.push(frame, poses):
            check(s.sample_index == len(ticks), "Grid gap")
            batch = (
                live.evaluate(s, builder, det.extractor, det.scorer, wide, pair)
                if pair
                else ae_only(s, builder, det, wide, features)
            )
            rows.extend(batch)
            origin = frame if frame.source_frame_id == s.source_frame_id else last
            if s.missing:
                image = np.zeros_like(frame.image_bgr)
            else:
                check(
                    origin is not None
                    and s.source_frame_id == origin.source_frame_id
                    and origin.timestamp_ms <= s.timestamp_ms + 1e-6,
                    "Causality",
                )
                image = origin.image_bgr
            tick = dict(
                i=s.sample_index,
                ms=s.timestamp_ms,
                source=s.source_frame_id,
                decoded=len(raw),
                **live.display(s, batch, QA),
            )
            with (frames / f"{len(ticks):05d}.jpg").open("xb") as f:
                f.write(render(image, tick))
            tick["elapsed"] = perf_counter() - t
            ticks.append(tick)
        last = frame
    base_events = wide.finish(last.timestamp_ms)
    events = pair.finish(last.timestamp_ms) if pair else base_events
    det.sync()
    seconds = perf_counter() - t
    matrix = np.asarray(features, dtype=np.float32)
    check(
        rep.model.forward_verified
        and det.extractor.forward_verified
        and matrix.shape == (len(features), 512)
        and len(features) > 0
        and np.isfinite(matrix).all(),
        "Real forward missing",
    )
    check(
        len(raw) == limit
        if limit
        else len(ticks) == det.scorer.index["sequences"][sid]["n_samples"],
        "Incomplete",
    )
    save(folder / "observations.json", raw)
    save(folder / "display.json", ticks)
    csv_new(folder / "windows.csv", rows)
    csv_new(folder / "events.csv", events, live.FIELDS)
    with (folder / "features.npy").open("xb") as f:
        np.save(f, matrix, allow_pickle=False)
    summary = {
        "sid": sid,
        "mode": mode,
        "split": "validation",
        "rgb": len(raw),
        "samples": len(ticks),
        "track_windows": len(rows),
        "features": len(features),
        "events": len(events),
        "seconds": seconds,
        "fps": len(raw) / seconds,
        "forward": True,
        "lock": sha256(LOCK),
    }
    save(folder / "timing.json", summary)
    return summary


def block(det, sid, root, modes, limit=None):
    output = root / sid
    output.mkdir()
    results = []
    for mode in modes:
        info = clip(det, sid, mode, output / mode, limit)
        results.append(info)
        print(sid, mode, info["features"], info["events"], round(info["fps"], 2), flush=True)
    for arm in ("current", "adaptive"):
        for key in ("features.npy", "observations.json"):
            check(
                len({sha256(output / (arm + "-" + m) / key) for m in ["wide", "pair"]}) == 1,
                "Paired upstream mismatch",
            )
    save(
        output / "complete.json",
        {"runs": results, "files": hashes(p for p in output.rglob("*") if p.is_file())},
    )
    return results


def run():
    spec = locked()
    warm = RUN / "smoke"
    full = RUN / "forward"
    check(not full.exists(), "Existing data")
    warm.mkdir(exist_ok=False)
    det = live.Detector("cuda")
    cue = live.ShoulderDemo.from_candidate(live.BRANCH, det.scorer)
    check(
        (cue.wide_threshold, cue.shoulder_threshold) == CUTS and det.scorer.config["quality"] == QA,
        "Rule drift",
    )
    save(
        RUN / "weights.json",
        {
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cv2": cv2.__version__,
            "loads": det.loads,
            "feature_recipe": det.recipe,
            "recipes": spec["recipes"],
            "thresholds": CUTS,
        },
    )
    block(det, "fall-09", warm, MODES, 156)
    full.mkdir(exist_ok=False)
    all_rows = []
    for i, sid in enumerate(IDS):
        all_rows.extend(block(det, sid, full, order(i)))
    check(locked() == spec, "Run changed")
    csv_new(RUN / "timing.csv", all_rows)
    save(
        RUN / "complete.json",
        hashes(
            [RUN / "timing.csv", RUN / "weights.json", LOCK, warm / "fall-09" / "complete.json"]
            + [full / sid / "complete.json" for sid in IDS]
        ),
    )
    print("Finished", len(all_rows), flush=True)


if __name__ == "__main__":
    {"lock": lock, "run": run}[sys.argv[1]]()

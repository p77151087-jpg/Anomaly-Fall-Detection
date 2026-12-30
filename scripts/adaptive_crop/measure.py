"""Frozen-grid accounting of whole-pose replacements, frame quality and legal windows."""

from fall_detect.io_utils import sha256
from scripts.predictive_ae.protocol import check, csv_new, hashes, read, save, verify_files
from scripts.sample_pose.measure import measure
from scripts.track_association.measure import data as old_data
from scripts.track_association.measure import human, observations, traces
from scripts.track_boundary.measure import intervals, iou
from scripts.track_scale.audit import input_digests
from scripts.track_scale.measure import tracking_summary

from .capture import ARMS, IDS, OUT, RUN, clear, output, related
from .execute import LOCK, locked

PIN = "1225baaded86f42cc1fe56e52f18ff69b7624dd2e41cb2318527f3a9fc247417"
ALL = ("current", "associate", *ARMS)


def data(sid):
    check(sid in IDS, "Selection")
    saved = read(RUN / "capture" / (sid + ".json"))
    check(
        saved["sid"] == sid
        and saved["split"] == "validation"
        and saved["source_hash"] == read(LOCK)["source"][sid]
        and saved["lock"] == PIN,
        "Identity",
    )
    rows = saved["frames"]
    for f, old in zip(rows, old_data(sid), strict=True):
        check(
            all(f[q] == old[q] for q in ("fid", "ms", "bgr_sha256", "yolo", "estimated")),
            "Frame alignment",
        )
        for field, key in (("arms", "obs"), ("events", "event"), ("meta", "meta")):
            f[field] = {k: old[field][k] for k in ("current", "associate") if k in old[field]}
            check(f[field]["associate"] == f["states"]["control"][key], "Baseline changed")
        for k, p in f["policies"].items():
            step = output(dict(**p, main=f["states"][p["state"]]), k.endswith("_feedback"))
            f["arms"][k], f["events"][k], f["meta"][k] = step["obs"], step["event"], step["meta"]
    return rows


def decisions(sid, rows):
    for f in rows:
        for k, d in f["policies"].items():
            base = f["states"][d["state"]]
            retry = d["retry"]
            if retry is None:
                continue
            p = base["meta"]["proposals"][0]
            v = {
                "sid": sid,
                "arm": k,
                "fid": f["fid"],
                "ms": f["ms"],
                "origin": d["state"],
                "reason": d["reason"],
                "accepted": int(d["reason"] == "accepted"),
                "box_iou": iou(p["clip"], d["area"]),
                "native": p["clip"],
                "protected": p["search"],
                "alternative": d["area"],
                "same_input": int(base["meta"]["actual_digest"] == retry["meta"]["actual_digest"]),
            }
            for name, x in [("base", base), ("retry", retry)]:
                points = x["obs"]["poses"][0]["points"] if len(x["obs"]["poses"]) == 1 else []
                v[name + "_confidence_count"] = sum(c >= 0.2 for _, _, c in points)
                v[name + "_inside"] = sum(map(clear, points))
                v[name + "_wrist"] = points[5][-1] if points else None
                v[name + "_ankle"] = points[11][-1] if points else None
            pair = (
                related(base["event"]["dets"][0], retry["event"]["dets"][0])
                if len(retry["event"]["dets"]) == 1
                else None
            )
            v.update(
                pair_iou=pair["pair_iou"] if pair else None,
                common=len(pair["common"]) if pair else 0,
                near=len(pair["near"]) if pair else 0,
            )
            yield v


def join(a):
    return "|".join(map(str, sorted(a)))


def compare(sid, store):
    sel = lambda name, k: [x for x in store[name] if x["sid"] == sid and x["arm"] == k]
    ticks = {k: sel("endpoints", k) for k in ALL}
    valid = {k: {x["tick"] for x in ticks[k] if x["valid"]} for k in ALL}
    good = {k: {x["tick"] for x in ticks[k] if x["valid_good"]} for k in ALL}
    inputs = {
        k: {
            (x["tick"], x["track"]): tuple(x[q] for q in ("observed", "position", "motion"))
            for x in sel("window-inputs", k)
        }
        for k in ALL
    }
    for k in ARMS:
        v = valid[k]
        prev = valid["associate"]
        g = good[k]
        common = inputs[k].keys() & inputs["associate"].keys()
        changed = [j for j in common if inputs[k][j] != inputs["associate"][j]]
        raw = sel("frames", k)
        store["deltas"].append(
            {
                "sid": sid,
                "arm": k,
                "added": join(v - prev),
                "lost": join(prev - v),
                "lost_original": join(valid["current"] - v),
                "added_now": join(g - good["associate"]),
                "lost_now": join(good["associate"] - g),
                "lost_original_now": join(good["current"] - g),
                "retained_gain": join((prev - valid["current"]) & v),
                "main_gaps": join(
                    [x["fid"] for x in raw if x["fid"] >= 3 and not x["main_update"]]
                ),
                "common": len(common),
                "same": len(common) - len(changed),
                "changed": join(j[0] for j in changed),
            }
        )
    for block in zip(*ticks.values(), strict=True):
        rec = {z: block[0][z] for z in ("sid", "tick", "ms", "source")}
        for x in block:
            check(all(x[z] == rec[z] for z in ("sid", "tick", "ms", "source")), "Clock pairing")
            for q in ("valid", "valid_good", "status"):
                rec[x["arm"] + "_" + q] = x[q]
        store["comparison"].append(rec)
    if sid != "fall-09":
        return
    for k in ALL:
        h = {v["tick"]: v for v in sel("history", k) if v["track"] == 1}
        s = sel("samples", k)
        for x in ticks[k]:
            i = x["tick"]
            if not 145 <= i <= 176:
                continue
            store["focus"].append(
                {
                    "sid": sid,
                    "arm": k,
                    "tick": i,
                    "ms": x["ms"],
                    "source": x["source"],
                    "seen": h[i]["seen"],
                    "good": h[i]["good"],
                    "low_ticks": join(v["tick"] for v in s[i - 29 : i + 1] if not v["good"]),
                    "valid": x["valid"],
                    "valid_good": x["valid_good"],
                    "status": x["status"],
                }
            )


def decision(store, k, totals):
    def one(t, s, arm=k):
        return next(x for x in store[t] if x["sid"] == s and x["arm"] == arm)

    def clip(s, arm=k):
        return one("clips", s, arm)

    def delta(s):
        return one("deltas", s)

    def retained(s):
        return all(
            clip(s)[col] >= clip(s, "associate")[col] for col in ("good", "inside_good")
        ) and all(
            clip(s)[col] <= clip(s, "associate")[col]
            for col in ("offscreen_reliable", "coincident")
        )

    target = "fall-09"
    fid = next(
        x for x in store["frames"] if x["sid"] == target and x["arm"] == k and x["fid"] == 150
    )
    ends = {x["tick"]: x for x in store["focus"] if x["arm"] == k}
    hits = sum(int(ends[j]["valid"]) for j in range(154, 175))
    checks = {
        "frame150": bool(fid["good"] and fid["inside_good"] and ends[150]["valid_good"]),
        "all21": hits == 21,
        "track": not delta(target)["main_gaps"]
        and one("tracking", target)["fresh_including_tentative"]
        <= one("tracking", target, "associate")["fresh_including_tentative"]
        and not totals["multi"],
        "protected": all(
            not any(
                delta(s)[col] for col in ("lost", "lost_original", "lost_now", "lost_original_now")
            )
            for s in IDS
        ),
        "retained": delta("fall-18")["retained_gain"] == "47|48|49"
        and delta("fall-30")["retained_gain"] == join(range(57, 70)),
        "quality": all(retained(s) for s in IDS),
        "manual": all(
            x["distance_px"] is not None and x["distance_px"] <= x["ref_px"] + 1e-6
            for x in store["human"]
            if x["arm"] == k
        ),
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "hits": hits,
        "rank": [
            totals["valid"],
            totals["valid_with_good_now"],
            sum(delta(s)["same"] for s in IDS),
            -ARMS.index(k),
        ],
    }


def main():
    idx = locked()
    cert = read(RUN / "capture/verified.json")
    check(
        sha256(LOCK) == cert["lock"] == PIN and cert["passed"] and not any(OUT.iterdir()),
        "Invalid capture or existing output",
    )
    verify_files(cert["files"])
    store = {
        n: []
        for n in (
            "clips",
            "frames",
            "tracking",
            "association",
            "actions",
            "samples",
            "endpoints",
            "history",
            "human",
            "intervals",
            "deltas",
            "comparison",
            "proposals",
            "selection",
            "window-inputs",
            "focus",
        )
    }
    for sid in IDS:
        rows = data(sid)
        store["selection"].extend(decisions(sid, rows))
        for k in ALL:
            stats, raw, ticks, ends = measure(sid, rows, k, idx["preparation_config"])
            observations(sid, k, rows, raw, store)
            for name, value in (
                ("frames", raw),
                ("samples", ticks),
                ("endpoints", ends),
                ("history", traces(sid, k, rows, ticks)),
            ):
                store[name].extend(value)
            hist = {
                (x["sid"], x["arm"], x["tick"], x["track"]): x
                for x in store["history"]
                if x["sid"] == sid and x["arm"] == k
            }
            store["window-inputs"].extend(input_digests(sid, k, rows, ticks, hist))
            check(not hist, "Extra history")
            stats.update(
                inside_good=sum(x["inside_good"] for x in raw),
                coincident=sum(x["collisions"] for x in raw),
                actions=sum(x["actions"] for x in raw),
                swaps=sum(x["swaps"] for x in raw),
            )
            store["clips"].append(stats)
            store["tracking"].append(tracking_summary(sid, k, rows))
            for v in intervals(sid, "current" if k == "current" else "boundary", raw, ends):
                store["intervals"].append(dict(v, arm=k))
            if sid == "fall-19":
                store["human"].extend(human(rows, k))
        compare(sid, store)
    check(len(store["comparison"]) == 620, "Missing endpoints")
    totals = {
        k: {
            col: sum(x[col] for x in store["clips"] if x["arm"] == k)
            for col in (
                "rgb",
                "good",
                "no_pose",
                "inside_good",
                "samples",
                "scheduled",
                "valid",
                "valid_with_good_now",
                "multi",
                "coincident",
                "actions",
                "swaps",
                "offscreen_reliable",
            )
        }
        for k in ALL
    }
    gates = {k: decision(store, k, totals[k]) for k in ARMS}
    chosen = max(
        [k for k in ARMS if gates[k]["passed"]], key=lambda k: gates[k]["rank"], default=None
    )
    for name, items in store.items():
        csv_new(OUT / (name + ".csv"), items)
    save(
        OUT / "measure.json",
        {
            "lock": PIN,
            "files": hashes(OUT.glob("*.csv")),
            "totals": totals,
            "gates": gates,
            "expand": chosen,
        },
    )
    print(gates, chosen)


if __name__ == "__main__":
    main()

"""Per-frame, per-track and paired endpoint accounting for both fixed interventions."""

from itertools import combinations
from math import dist

from fall_detect.io_utils import sha256
from fall_detect.skeleton.preprocessing import HUMAN13_NAMES
from scripts.predictive_ae.protocol import check, csv_new, hashes, read, save, table, verify_files
from scripts.sample_pose.measure import measure
from scripts.track_boundary.measure import augment, intervals
from scripts.track_scale.measure import geometry, tracking, tracking_summary

from .capture import ARMS, PROBE, locked
from .observe import IDS, OUT, RUN, scale

PIN = "86066557dd36b4432be51f00a13d4101fbabd22e91e0e8355175ee74c098abab"
ALL = ("current", "scale", *ARMS)


def data(sid):
    check(sid in IDS, "Selection")
    item = read(RUN / "capture" / (sid + ".json"))
    check(
        item["sid"] == sid
        and item["split"] == "validation"
        and item["source_hash"] == read(RUN / "lock.json")["source"][sid]
        and item["lock"] == PIN,
        "Capture identity",
    )
    old = read(scale.RUN / "capture" / (sid + ".json"))["frames"]
    probe = read(PROBE / (sid + ".json"))["frames"]
    for f, ref, obs in zip(item["frames"], old, probe, strict=True):
        check(
            f["fid"] == ref["fid"] == obs["fid"]
            and f["bgr_sha256"] == ref["bgr_sha256"] == obs["bgr_sha256"]
            and f["ms"] == ref["ms"],
            "Control sync",
        )
        for key in ("arms", "meta"):
            f[key].update({k: ref[key][k] for k in ("current", "scale")})
        f["events"]["scale"] = obs
    return item["frames"]


def traces(sid, k, rows, ticks):
    sources = [x["source"] for x in ticks]
    for j in range(29, len(sources)):
        src = sources[j - 29 : j + 1]
        track_map = [
            {v["id"]: v["quality"] == "valid" for v in rows[i - 1]["arms"][k]["poses"]} for i in src
        ]
        for track in sorted(set().union(*track_map)):
            missing = [
                idx for idx, status in zip(src, track_map, strict=True) if track not in status
            ]
            good = sum(v.get(track, False) for v in track_map)
            yield {
                "sid": sid,
                "arm": k,
                "tick": j,
                "source": src[-1],
                "track": track,
                "seen": 30 - len(missing),
                "good": good,
                "missing_sources": "|".join(map(str, missing)),
                "valid": int(not missing and good >= 24),
            }


def observations(sid, k, rows, raw, store):
    for f, v in zip(rows, raw, strict=True):
        augment(v, f, k)
        tracking(f, k, v)
        store["proposals"].extend(geometry(sid, k, f))
        v["main_update"] = int(any(p["id"] == 1 for p in f["arms"][k]["poses"]))
        v["collisions"] = sum(
            1
            for p in f["arms"][k]["poses"]
            if p["quality"] == "valid"
            and any(
                min(x[2], y[2]) >= 0.2 and x[:2] == y[:2] for x, y in combinations(p["points"], 2)
            )
        )
        ev = f["events"].get(k, {})
        v["actions"] = 0 if ev.get("fallback") else len(ev.get("decisions", []))
        v["swaps"] = 0 if not v["actions"] else sum(d["swapped"] for d in ev["decisions"])
        if k == "current":
            continue
        final = dict(ev.get("final", ev["matched"]))
        v_dets = ev["dets"]
        births = ev.get("births", [j for j in ev["unmatched"] if v_dets[j]["score"] >= 0.4])
        store["association"].append(
            {
                "sid": sid,
                "arm": k,
                "fid": f["fid"],
                "ms": f["ms"],
                "post_nms": len(v_dets),
                "original": "|".join(f"{ev['tracks'][i]['id']}={j}" for i, j in ev["matched"]),
                "unmatched": "|".join(map(str, ev["unmatched"])),
                "final": "|".join(f"{ev['tracks'][i]['id']}={j}" for i, j in final.items()),
                "births": "|".join(map(str, births)),
                "fallback": int(ev.get("fallback", False)),
                "actions": v["actions"],
                "swaps": v["swaps"],
            }
        )
        for d in ev.get("decisions", []):
            rec = {
                "sid": sid,
                "arm": k,
                "fid": f["fid"],
                "ms": f["ms"],
                "track": d["track"],
                "original": d["original"],
                "competitor": d["competitor"],
                "pair_iou": d["pair_iou"],
                "tolerance": d["tolerance"],
                "shared": len(d["common"]),
                "near": len(d["near"]),
                "near_joints": "|".join(HUMAN13_NAMES[i] for i in d["near"]),
                "kept": final[d["track_index"]],
                "swapped": int(d["swapped"] and not ev["fallback"]),
                "fallback": int(ev["fallback"]),
            }
            for label in ("original", "competitor"):
                (
                    rec[label + "_visible"],
                    rec[label + "_confidence"],
                    rec[label + "_predicted_iou"],
                ) = d[label + "_rank"]
            store["actions"].append(rec)


def human(rows, k):
    refs = [v for v in table(scale.OUT / "human.csv") if v["arm"] == "current"]
    for x in refs:
        poses = rows[int(x["fid"]) - 1]["arms"][k]["poses"]
        pt = poses[0]["points"][HUMAN13_NAMES.index(x["joint"])] if len(poses) == 1 else None
        target = [float(x["reviewed_" + z]) for z in ("x", "y")]
        yield {
            "group": x["group"],
            "fid": x["fid"],
            "joint": x["joint"],
            "arm": k,
            "tracks": len(poses),
            "distance_px": dist(pt[:2], target) if pt else None,
            "ref_px": float(x["distance_px"]),
        }


def compare(sid, store):
    sel = lambda name, k: [x for x in store[name] if x["sid"] == sid and x["arm"] == k]
    valid = {}
    now = {}
    for k in ALL:
        ends = sel("endpoints", k)
        valid[k] = {x["tick"] for x in ends if x["valid"]}
        now[k] = {x["tick"] for x in ends if x["valid_good"]}
    lost = valid["current"] - valid["scale"]
    gain = valid["scale"] - valid["current"]
    join = lambda items: "|".join(map(str, sorted(items)))
    for k in ARMS:
        v = valid[k]
        raw = sel("frames", k)
        main_gap = [x["fid"] for x in raw if x["fid"] >= 3 and not x["main_update"]]
        evidence = {
            "sid": sid,
            "arm": k,
            "original_loss": join(lost),
            "recovered": join(lost & v),
            "still_missing": join(lost - v),
            "new_loss_vs_scale": join(valid["scale"] - v),
            "added_vs_scale": join(v - valid["scale"]),
            "missing_vs_current": join(valid["current"] - v),
            "missed_now_vs_current": join(now["current"] - now[k]),
            "added_now_vs_current": join(now[k] - now["current"]),
            "scale_gain": join(gain),
            "retained_gain": join(gain & v),
            "missed_now_vs_scale": join(now["scale"] - now[k]),
            "main_gap": join(main_gap),
        }
        store["deltas"].append(evidence)
    for block in zip(*(sel("endpoints", k) for k in ALL), strict=True):
        rec = {z: block[0][z] for z in ("sid", "tick", "ms", "source")}
        for x in block:
            check(all(x[z] == rec[z] for z in ("sid", "tick", "ms", "source")), "Endpoint pairing")
            for q in ("valid", "valid_good", "status"):
                rec[x["arm"] + "_" + q] = x[q]
        store["comparison"].append(rec)


def decision(store, k):
    def at(table_name, s, arm):
        return next(x for x in store[table_name] if x["sid"] == s and x["arm"] == arm)

    def clip(s, arm=k):
        return at("clips", s, arm)

    def delta(s):
        return at("deltas", s, k)

    checks = {
        "no_multi": all(clip(s)["multi"] == 0 for s in IDS),
        "main_continuous": not delta("fall-09")["main_gap"],
        "fall09_recovery": not delta("fall-09")["still_missing"]
        and clip("fall-09")["valid"] >= 133
        and clip("fall-09")["valid_with_good_now"] >= 127,
        "original_valid": all(not delta(s)["missing_vs_current"] for s in IDS),
        "original_now": all(not delta(s)["missed_now_vs_current"] for s in IDS),
        "retained": all(
            delta(s)["scale_gain"] == delta(s)["retained_gain"]
            and all(
                clip(s)[z] >= clip(s, "scale")[z]
                for z in ("valid", "valid_with_good_now", "good", "inside_good")
            )
            for s in ("fall-18", "fall-30")
        ),
        "others": all(
            all(
                clip(s)[z] >= clip(s, "scale")[z]
                for z in ("valid", "valid_with_good_now", "good", "inside_good")
            )
            for s in ("fall-19", "fall-08", "adl-35")
        ),
        "manual": all(
            x["distance_px"] is not None and x["distance_px"] <= x["ref_px"] + 1e-6
            for x in store["human"]
            if x["arm"] == k
        ),
    }
    d = delta("fall-09")
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "rank": [
            len(d["recovered"].split("|")) if d["recovered"] else 0,
            clip("fall-09")["valid_with_good_now"],
            clip("fall-09")["valid"],
            int(k == "suppress"),
        ],
    }


def main():
    idx = locked()
    cert = read(RUN / "capture/verified.json")
    check(
        sha256(RUN / "lock.json") == cert["lock"] == PIN
        and cert["passed"]
        and not any(OUT.iterdir()),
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
        )
    }
    for sid in IDS:
        rows = data(sid)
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
    gates = {k: decision(store, k) for k in ARMS}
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
    print(totals, gates, chosen)


if __name__ == "__main__":
    main()

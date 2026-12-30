"""Produce time-aligned observations and endpoints from the sealed Validation replay."""

from collections import Counter
from itertools import combinations

from fall_detect.io_utils import sha256
from scripts.predictive_ae.protocol import check, csv_new, hashes, read, save, verify_files
from scripts.sample_pose.measure import measure, obs, paired, source_record
from scripts.track_boundary import measure as tools

from .capture import ARMS, OUT, RUN, locked, prev, prior

PIN_LOCK = "d31d0763269d6110be838221b2756b308ea1e326bc2d8a40bcf6efe0cfea7b14"
CONT = ARMS[:2]


def data(sid):
    check(sid in prev.IDS, "Outside fixed Validation")
    item = read(RUN / "capture" / (sid + ".json"))
    check(
        item["sid"] == sid
        and item["lock"] == PIN_LOCK
        and item["split"] == "validation"
        and item["source_hash"] == read(RUN / "lock.json")["source"][sid],
        "Wrong replay",
    )
    return item["frames"]


def tracking(row, arm, raw):
    result = row["arms"][arm]
    poses = result["poses"]
    tracks = result["tracks"]
    simultaneous = [i for i, _, age in tracks if age == 0]
    pairs = [tools.iou(x["box"], y["box"]) for x, y in combinations(poses, 2)]
    raw.update(
        tentative_now=sum(not ok and age == 0 for _, ok, age in tracks),
        confirmed_stale=sum(ok and age != 0 for _, ok, age in tracks),
        live_tracks=len(tracks),
        updated_including_tentative=len(simultaneous),
        current_ids="|".join(map(str, simultaneous)),
        state="|".join(f"{i}:{int(ok)}:{age}" for i, ok, age in tracks),
        visible_best=max((tools.count_visible(p) for p in poses), default=0),
        max_pair_iou=max(pairs, default=None),
        protected=sum(p["search"] != p["clip"] for p in row["meta"][arm]["proposals"]),
    )


def geometry(sid, k, row):
    for p in row["meta"][k]["proposals"]:
        record = {
            "sid": sid,
            "arm": k,
            "fid": row["fid"],
            "ms": row["ms"],
            "track": p["id"],
            "age": p["age"],
            "confirmed": int(p["confirmed"]),
            "updated": int(any(p["id"] == v["id"] for v in row["arms"][k]["poses"])),
            "protected": int(p["search"] != p["clip"]),
        }
        record.update(
            dict(zip(("ref_fid", "ref_w", "ref_h"), p["ref"] or ("", "", ""), strict=True))
        )
        for key in ("raw", "clip", "search", "before", "actual"):
            x, y, u, v = p[key]
            for suffix, z in zip(
                ("x1", "y1", "x2", "y2", "w", "h"), (x, y, u, v, u - x, v - y), strict=True
            ):
                record[f"{key}_{suffix}"] = z
        yield record


def tracking_summary(sid, k, rows):
    raw = []
    ids = set()
    new = []
    for f in rows:
        v = f["arms"][k]
        for i, _, _ in v["tracks"]:
            if i not in ids:
                new.append(f"{f['fid']}#{i}")
                ids.add(i)
        raw.append((f["fid"], v))

    def collect_if(fn):
        return [i for i, v in raw if fn(v)]

    item = {"sid": sid, "arm": k, "frames": len(rows), "first_seen": "|".join(new)}
    groups = {
        "live_multiple": lambda v: len(v["tracks"]) > 1,
        "fresh_including_tentative": lambda v: sum(age == 0 for _, _, age in v["tracks"]) > 1,
        "fresh_confirmed": lambda v: len(v["poses"]) > 1,
        "simultaneous_good": lambda v: sum(p["quality"] == "valid" for p in v["poses"]) > 1,
    }
    for name, fn in groups.items():
        hits = collect_if(fn)
        item[name] = len(hits)
        item[name + "_fids"] = "|".join(map(str, hits))
    return item


def adapted(rows, alias):
    # Legacy geometry estimators use fixed pair names. Adapt local copies, never saved frames.
    return [
        {
            "fid": r["fid"],
            "arms": {
                "current": r["arms"]["current"],
                alias: r["arms"]["scale"],
                "single_step": r["arms"]["single_step"],
            },
        }
        for r in rows
    ]


def rename(obj, src="boundary", dst="scale"):
    if isinstance(obj, dict):
        return {dst if k == src else k: rename(v, src, dst) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rename(x, src, dst) for x in obj]
    return dst if obj == src else obj


def outcome(store):
    clips, intervals, human = (
        rename(store[k], "scale", "boundary") for k in ("clips", "intervals", "human")
    )
    result = rename(tools.gate(clips, intervals, human))
    totals = {}
    for k in ARMS:
        raw = [x for x in store["frames"] if x["arm"] == k]
        totals[k] = {
            key: sum(x[key] for x in raw)
            for key in (
                "good",
                "inside_good",
                "changed_crop",
                "offscreen_reliable",
                "reliable",
                "protected",
                "demo_dots",
            )
        }
        totals[k].update(
            rgb=len(raw),
            missing=sum(x["tracks"] == 0 for x in raw),
            multi=sum(x["tracks"] > 1 for x in raw),
        )
        if k in CONT:
            ends = [x for x in store["endpoints"] if x["arm"] == k]
            totals[k].update(
                scheduled=len(ends),
                valid=sum(x["valid"] for x in ends),
                valid_good=sum(x["valid_good"] for x in ends),
            )
    result["totals"] = totals
    return result


def calculate(sid, rows, cfg, store):
    raw_by_arm, ends_by_arm = {}, {}
    for k in ARMS:
        if k in CONT:
            stats, raw, ticks, ends = measure(sid, rows, k, cfg)
            store["clips"].append(stats)
            store["samples"].extend(ticks)
            store["endpoints"].extend(ends)
        else:
            raw = [source_record(*obs(sid, i, f, k, cfg), f, k, cfg) for i, f in enumerate(rows)]
            ends = []
        for rec, row in zip(raw, rows, strict=True):
            tools.augment(rec, row, k)
            tracking(row, k, rec)
            store["proposals"].extend(geometry(sid, k, row))
        store["frames"].extend(raw)
        parts = tools.intervals(sid, "boundary" if k == "scale" else k, raw, ends)
        store["intervals"].extend(rename(list(parts)))
        raw_by_arm[k], ends_by_arm[k] = raw, ends
    for k in CONT:
        store["tracking"].append(tracking_summary(sid, k, rows))
    old = read(prior.RUN / "capture" / (sid + ".json"))["frames"]
    store["tracking"].append(tracking_summary(sid, "boundary", old))
    if sid == "fall-19":
        store["human"].extend(rename(tools.manual(adapted(rows, "boundary"))))
    for item in paired(sid, adapted(rows, "sample")):
        store["joints"].append({key.replace("sample_", "scale_"): v for key, v in item.items()})
    for k in ARMS[1:]:
        for field in ("good", "inside_good", "valid", "valid_good"):
            window = field.startswith("valid")
            if window and k not in CONT:
                continue
            unit = "tick" if window else "fid"
            src = ends_by_arm if window else raw_by_arm
            gain, loss = tools.changes(src["current"], src[k], field, unit)
            store["deltas"].append(
                {
                    "sid": sid,
                    "arm": k,
                    "field": field,
                    "unit": unit,
                    "gains": len(gain),
                    "losses": len(loss),
                    "gained": "|".join(map(str, gain)),
                    "lost": "|".join(map(str, loss)),
                }
            )
    for a, b in zip(*(ends_by_arm[k] for k in CONT), strict=True):
        check(all(a[t] == b[t] for t in ("tick", "ms", "source")), "Causal mismatch")
        line = {z: a[z] for z in ("sid", "tick", "ms", "source")}
        for v in (a, b):
            for name in ("valid", "valid_good", "status"):
                line[v["arm"] + "_" + name] = v[name]
        line.update(
            delta_valid=b["valid"] - a["valid"], delta_now=b["valid_good"] - a["valid_good"]
        )
        store["comparison"].append(line)


def main():
    idx = locked()
    check(
        sha256(RUN / "lock.json") == PIN_LOCK and not any(OUT.iterdir()),
        "Existing output or changed lock",
    )
    cert = read(RUN / "capture/verified.json")
    check(
        cert["passed"] and cert["lock"] == PIN_LOCK and set(cert["counts"]) == set(prev.IDS),
        "Capture not ready",
    )
    verify_files(cert["files"])
    store = {
        k: []
        for k in (
            "clips",
            "samples",
            "endpoints",
            "frames",
            "intervals",
            "tracking",
            "proposals",
            "human",
            "joints",
            "deltas",
            "comparison",
        )
    }
    for sid in prev.IDS:
        calculate(sid, data(sid), idx["preparation_config"], store)
    check(
        Counter(x["arm"] for x in store["endpoints"]) == dict.fromkeys(CONT, 620),
        "Unique endpoint denominators",
    )
    result = outcome(store)
    for key, values in store.items():
        csv_new(OUT / (key + ".csv"), values)
    save(OUT / "measure.json", dict(lock=PIN_LOCK, files=hashes(OUT.glob("*.csv")), **result))
    print(result)


if __name__ == "__main__":
    main()

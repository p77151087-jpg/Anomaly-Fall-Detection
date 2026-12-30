"""Build a file:// comparison using only the fixed Validation overlays."""

import json
from collections import defaultdict

from scripts.adaptive_validation.protocol import IDS, MODES, OUT, SRC, TAG
from scripts.predictive_ae.protocol import check, read, table


def main():
    summary = read(OUT / "summary.json")
    clips = {sid: {} for sid in IDS}
    views = defaultdict(list)
    for t in table(OUT / "display.csv"):
        views[t["sid"], t["mode"]].append(
            [t["source"], int(bool(json.loads(t["visible"]))), t["state"]]
        )
    for c in table(OUT / "clips.csv"):
        sid, mode = c["sid"], c["mode"]
        check(sid in IDS and mode in MODES, "Scope")
        n = int(c["samples"])
        clips[sid][mode] = {
            "meta": c,
            "grid": views[sid, mode],
            "score": [None] * n,
            "active": [False] * n,
        }
    for w in table(OUT / "windows.csv"):
        i = int(w["sample_index"])
        view = clips[w["sequence_id"]][w["mode"]]
        if w["combined_k3_ratio"]:
            view["score"][i] = max(view["score"][i] or 0, float(w["combined_k3_ratio"]))
        if w["combined_state"] == "suspected_fall":
            view["active"][i] = True
    for q in summary["quality"]:
        clips[q["sid"]]["quality"] = q
    check(
        all(
            len(clips[sid][m]["grid"]) == len(clips[sid][m]["score"]) for sid in IDS for m in MODES
        ),
        "Empty panel",
    )
    payload = json.dumps(
        {"data": clips, "metrics": summary["metrics"], "tag": TAG},
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).replace("</", "<\\/")
    template = (SRC / "viewer.html").read_text(encoding="utf-8")
    with (OUT / "index.html").open("x", encoding="utf-8") as f:
        f.write(template.replace("DATA_HERE", payload))


if __name__ == "__main__":
    main()

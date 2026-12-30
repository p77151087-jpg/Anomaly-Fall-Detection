"""Write-once plots and diagnostics. All estimates come from frozen CSVs."""

from collections import defaultdict
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties

from scripts.kinematic_ae import experiment as full
from scripts.predictive_ae.protocol import check, csv_new, read, table, verify_files

from .experiment import FIT, KEPT, OUT, RUN

BLUE = "#2759AB"
GREEN = "#007164"
OCHRE = "#B0610F"
RED = "#AC351E"
INK = "#152D44"
RULE = "#DCE5EF"
GRAY = "#485E70"
FONT = FontProperties(fname="C:/Windows/Fonts/msjh.ttc").get_name()
plt.rcParams.update(
    {
        "font.family": [FONT, "DejaVu Sans"],
        "text.color": INK,
        "axes.labelcolor": GRAY,
        "xtick.color": GRAY,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "axes.edgecolor": RULE,
    }
)
NAMES = {
    "wide": ("Wide AE", BLUE, "o"),
    "five": ("五類動態", OCHRE, "^"),
    "four": ("四類動態", GREEN, "D"),
}


def store(fig, name):
    with (OUT / name).open("xb") as fp:
        fig.savefig(fp, format="png", dpi=122, facecolor="white")
    plt.close(fig)


def match_windows(data):
    rows = []
    d = {}
    for name, p in [("five", full.OUT), ("four", OUT)]:
        d[name] = {
            (r["sequence_id"], r["track_id"], r["sample_index"]): r
            for r in table(p / "residuals.csv")
        }
    check(set(d["five"]) == set(d["four"]), "Identical original observations")
    for sid in ("adl-35", "fall-19"):
        selection = (
            [r for r in data["five"][sid] if r["state"] == "suspected_fall"]
            if sid == "adl-35"
            else [r for r in data["five"][sid] if r["raw_score"]][-3:]
        )
        keys = [(sid, r["track_id"], r["sample_index"]) for r in selection]
        for name in ("five", "four"):
            chosen = [d[name][k] for k in keys]
            record = {
                "sequence_id": sid,
                "model": name,
                "count": len(keys),
                "raw_mse_mean": mean(float(r["raw_score"]) for r in chosen),
            }
            for k in ("stgcn", *KEPT, "relative_joint_speed"):
                source = "stgcn_contribution" if k == "stgcn" and name == "five" else k
                record[k] = mean(float(r[source]) for r in chosen) if source in chosen[0] else None
            rows.append(record)
    return rows


def diagnostics(rows, s, data):
    out = []
    for r in rows:
        sid = r["sequence_id"]
        for name in NAMES:
            legal = [w for w in data[name][sid] if w["raw_score"]]
            threshold = s[name]["threshold"]
            peak = float(r[name + "_sequence_score"])
            higher = [
                a["sequence_id"]
                for a in rows
                if a["label"] == "0" and float(a[name + "_sequence_score"]) > peak
            ]
            out.append(
                {
                    "sequence_id": sid,
                    "model": name,
                    "outcome": r[name],
                    "track_scores": len(legal),
                    "max_raw": max(float(w["raw_score"]) for w in legal),
                    "above": sum(float(w["raw_score"]) > threshold for w in legal),
                    "last_legal_ms": max(float(w["available_at_ms"]) for w in legal),
                    "peak_k3": peak,
                    "threshold": threshold,
                    "ratio": peak / threshold,
                    "higher_normal": " ".join(higher),
                    "alarm_s": r[name + "_s"],
                    "visible_s": r[name + "_visible_s"],
                    "events": r[name + "_events"],
                }
            )
    return out


def loss():
    hist = table(FIT / "training-history.csv")
    best = read(FIT / "training.json")["best_epoch"]
    epochs = np.arange(1, len(hist) + 1)
    fig, ax = plt.subplots(figsize=(10.4, 5.7))
    fig.subplots_adjust(left=0.09, right=0.962, top=0.79, bottom=0.21)
    fig.text(
        0.055, 0.90, f"四類動態 AE 的正常驗證誤差在第 {best} 輪最低", fontsize=19, weight="bold"
    )
    fig.text(
        0.055,
        0.835,
        "612 維重建    /    24 支訓練 ADL    /    8 支正常驗證 ADL    /    第 65 輪停止",
        color=GRAY,
        fontsize=11,
    )
    ax.axvspan(best, len(hist), color="#EFF4F9")
    ax.grid(axis="y", color=RULE, lw=0.7)
    ax.axvline(best, ls="--", lw=1, color=GRAY, ymax=0.53)
    for k, c, off, label in [
        ("train_loss", BLUE, -0.027, "訓練 MSE"),
        ("val_normal_loss", GREEN, 0.030, "正常驗證 MSE"),
    ]:
        vals = [float(r[k]) for r in hist]
        v = vals[best - 1]
        ax.plot(epochs, vals, lw=2.1, color=c, label=label)
        ax.scatter(best, v, s=36, color=c, zorder=4)
        ax.text(best + 1.1, v + off, f"{v:.5f}", color=c, weight="bold", ha="left", fontsize=11)
    ax.set(
        xlim=(1, len(hist)),
        ylim=(0, 0.36),
        xticks=[1, 10, 20, 30, 40, 50, 55, 60, 65],
        xlabel="Epoch",
        ylabel="MSE",
    )
    ax.legend(ncol=2, frameon=False, loc="upper center", fontsize=11)
    fig.text(
        0.055,
        0.044,
        "每輪按影片等期望權重抽樣 3,638 窗。正常驗證使用全部 1,427 窗，連續 10 輪未改善即停止。",
        color=GRAY,
        fontsize=10.4,
    )
    store(fig, "loss.png")


def timing_chart(rows):
    fig = plt.figure(figsize=(13.0, 12.7))
    fig.text(
        0.04,
        0.95,
        "移除關節相對速度後，adl-35 恢復正確，fall-19 仍漏報",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.04,
        0.91,
        "23 支 Validation    /    四類版與 Wide 同為 22／23    /    14 支共同檢出的跌倒片中，四類版有 9 支先觸發",
        color=GRAY,
        fontsize=11,
    )
    ax = fig.add_axes([0.224, 0.139, 0.35, 0.694])
    ax.set(xscale="log", xlim=(0.157, 20), ylim=(22.64, -0.64), yticks=[])
    ax.set_xticks([0.2, 0.5, 1, 2, 5, 10], ["0.2", "0.5", "1", "2", "5", "10"])
    ax.tick_params(axis="x", which="both", length=0, pad=7)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=RULE, lw=0.6)
    ax.axvline(1, lw=1.4, color=INK)
    tr = ax.get_yaxis_transform()
    cols = [
        (-0.49, "影片", INK),
        (-0.23, "三版判定", INK),
        (0.5, "K3 峰值／各自門檻", INK),
        (1.12, "Wide 秒", BLUE),
        (1.35, "五類秒", OCHRE),
        (1.58, "四類秒", GREEN),
        (1.83, "四類可見秒", INK),
        (2.085, "四類事件", INK),
    ]
    for x, title, col in cols:
        ax.text(x, -1.22, title, color=col, weight="bold", fontsize=10.6, transform=tr, ha="center")
    summary = read(OUT / "summary.json")
    for i, r in enumerate(rows):
        wrong = r["four"] == "FN"
        changed = r["five"] != r["four"]
        if wrong or changed or i % 2:
            ax.fill_between(
                [-0.60, 2.19],
                i - 0.49,
                i + 0.49,
                transform=tr,
                clip_on=False,
                color="#FDEDE5" if wrong else "#E0F4ED" if changed else "#F3F7FB",
                zorder=-1,
            )
        if i == 8:
            ax.plot(
                [-0.60, 2.19], [7.5, 7.5], color="#B2C1CE", lw=0.85, transform=tr, clip_on=False
            )
        for j, (name, (_, color, marker)) in enumerate(NAMES.items()):
            ax.scatter(
                float(r[name + "_sequence_score"]) / summary[name]["threshold"],
                i + (j - 1) * 0.21,
                marker=marker,
                s=22,
                facecolor="white" if j == 0 else color,
                edgecolor=color,
                linewidth=1.1,
                zorder=4,
            )

        def fmt(v):
            return f"{float(v):.3f}" if v else "—"

        values = [
            r["sequence_id"],
            " / ".join(r[n] for n in NAMES),
            "",
            *[fmt(r[n + "_s"]) for n in NAMES],
            fmt(r["four_visible_s"]),
            r["four_events"],
        ]
        for j, ((x, _, col), v) in enumerate(zip(cols, values, strict=True)):
            ax.text(
                x,
                i,
                v,
                color=RED if j <= 1 and wrong else GREEN if j <= 1 and changed else col,
                transform=tr,
                fontsize=10.2,
                ha="center",
                va="center",
            )
    fig.text(
        0.04,
        0.077,
        "由上到下依序為藍圓 Wide、橘三角五類、綠菱形四類，判定順序相同。比值嚴格大於 1 才觸發，橫軸採對數刻度。",
        fontsize=10.5,
    )
    fig.text(
        0.04,
        0.047,
        "首警示自影片開始起算，破折號為未觸發或無法顯示。四類可見時間另檢查當下骨架品質，事件數包含中斷後再次觸發。",
        color=GRAY,
        fontsize=10.5,
    )
    store(fig, "comparison.png")


def curves(data, s):
    fig, axes = plt.subplots(2, 1, figsize=(11.6, 8.3))
    fig.subplots_adjust(left=0.085, right=0.96, top=0.80, bottom=0.13, hspace=0.63)
    fig.text(0.052, 0.93, "正常片的誤報消失，漏報片仍未達門檻", fontsize=20, weight="bold")
    fig.text(
        0.052,
        0.88,
        "曲線為各版 K3 分數除以自己的門檻。超過虛線才觸發。灰底時段沒有合法的連續三窗。",
        color=GRAY,
        fontsize=11,
    )
    for ax, (sid, top, title) in zip(
        axes,
        [
            ("adl-35", 2.62, "正常活動    /    五類版兩次觸發，四類版零次"),
            ("fall-19", 1.25, "跌倒    /    1.767 秒後沒有合法分數"),
        ],
        strict=True,
    ):
        ax.set_title(sid + "    " + title, loc="left", fontsize=13, weight="bold", pad=10)
        for name, (label, color, _) in NAMES.items():
            rows = data[name][sid]
            n = max(int(r["sample_index"]) for r in rows) + 1
            y = np.full(n, np.nan)
            for r in rows:
                if r["event_score"]:
                    j = int(r["sample_index"])
                    y[j] = np.fmax(y[j], float(r["event_score"]) / s[name]["threshold"])
            ax.plot(
                np.arange(n) / 30,
                y,
                color=color,
                lw=2,
                label=label,
                ls="--" if name == "five" else "-",
            )
        boundaries = np.flatnonzero(np.diff(np.r_[False, np.isnan(y), False].astype(int)))
        for i, j in boundaries.reshape(-1, 2):
            ax.axvspan(i / 30, j / 30, color="#E6EBF1", lw=0, zorder=-1)
        ax.grid(axis="y", lw=0.7, color=RULE)
        ax.axhline(1, ls=":", lw=1.45, color=RED)
        ax.set(xlim=(0, n / 30), ylim=(0, top), ylabel="K3 / 門檻", xlabel="時間（秒）")
        ax.legend(frameon=False, loc="upper right", ncol=3, fontsize=9)
    fig.text(
        0.052,
        0.037,
        "Wide 只用 ST-GCN。五類與四類均加入全身動態，四類版刪除關節相對速度。比值表示相對警示門檻的大小。",
        fontsize=10.5,
        color=GRAY,
    )
    store(fig, "cases.png")


if __name__ == "__main__":
    verify_files(read(OUT / "result-hashes.json"))
    verify_files(read(RUN / "fit-hashes.json"))
    names = ["matched-residuals.csv", "diagnostics.csv", "comparison.png", "cases.png", "loss.png"]
    check(not any((OUT / n).exists() for n in names), "Existing diagnostics")
    data = {}
    for model in NAMES:
        data[model] = defaultdict(list)
        for w in table(OUT / f"{model}-windows.csv"):
            data[model][w["sequence_id"]].append(w)
    s = read(OUT / "summary.json")
    rows = table(OUT / "comparison.csv")
    csv_new(OUT / "matched-residuals.csv", match_windows(data))
    csv_new(OUT / "diagnostics.csv", diagnostics(rows, s, data))
    timing_chart(rows)
    curves(data, s)
    loss()

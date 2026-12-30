"""Generate write-once diagnostics from the sealed comparison, without fitting or scoring."""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties

from scripts.predictive_ae.protocol import check, csv_new, read, save, table, verify_files

from .experiment import FIT, OUT, RUN
from .features import CHANNELS

BLUE = "#2254AE"
TEAL = "#03736A"
RED = "#AC351E"
INK = "#152D44"
RULE = "#DCE5EF"
GRAY = "#4D6477"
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


def store(fig, name):
    with (OUT / name).open("xb") as fp:
        fig.savefig(fp, format="png", dpi=124, facecolor="white")
    plt.close(fig)


def share(records):
    total = sum(float(r["raw_score"]) for r in records)
    vals = {
        k: sum(float(r[k]) for r in records) / total
        for k in ["stgcn_contribution", "motion_contribution", *CHANNELS]
    }
    check(
        math.isclose(vals["motion_contribution"] + vals["stgcn_contribution"], 1, abs_tol=1.0e-6),
        "Residual totals",
    )
    return vals


def diagnostics(rows, s):
    windows = table(OUT / "kinematic-windows.csv")
    errors = {
        (d["sequence_id"], d["track_id"], d["sample_index"]): d
        for d in table(OUT / "residuals.csv")
    }
    threshold = s["kinematic"]["threshold"]
    diag = []
    for r in rows:
        sid = r["sequence_id"]
        legal = [w for w in windows if w["sequence_id"] == sid and w["raw_score"]]
        peak = max((w for w in legal if w["event_score"]), key=lambda w: float(w["event_score"]))
        j = int(peak["sample_index"])
        triple = [errors[sid, peak["track_id"], str(i)] for i in range(j - 2, j + 1)]
        check(
            min(float(w["raw_score"]) for w in triple) == float(r["kinematic_sequence_score"]), "K3"
        )
        d = {
            "sequence_id": sid,
            "outcome": r["kinematic"],
            "legal_track_windows": len(legal),
            "max_raw": max(float(w["raw_score"]) for w in legal),
            "count_strict_gt": sum(float(w["raw_score"]) > threshold for w in legal),
            "k3_track": peak["track_id"],
            "k3_peak_ms": peak["available_at_ms"],
            "k3_peak": peak["event_score"],
            "last_legal_ms": max(float(w["available_at_ms"]) for w in legal),
        }
        for name in ("wide", "kinematic"):
            value = float(r[name + "_sequence_score"])
            d[name + "_ratio"] = value / s[name]["threshold"]
            d[name + "_higher_normal"] = " ".join(
                a["sequence_id"]
                for a in rows
                if a["label"] == "0" and float(a[name + "_sequence_score"]) > value
            )
        d.update({"peak_triple_share_" + k: v for k, v in share(triple).items()})
        diag.append(d)
    active = [
        errors[w["sequence_id"], w["track_id"], w["sample_index"]]
        for w in windows
        if w["sequence_id"] == "adl-35" and w["state"] == "suspected_fall"
    ]
    csv_new(OUT / "diagnostics.csv", diag)
    save(
        OUT / "false-alarm-shares.json",
        {"id": "adl-35", "active_rows": len(active), "contribution": share(active)},
    )
    return diag


def comparison(rows, diag):
    fig = plt.figure(figsize=(13.15, 12.35))
    fig.text(
        0.04,
        0.948,
        "加入動態特徵後，14 支跌倒仍判對，正常影片新增 1 支誤報",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.04,
        0.908,
        "UR-FALL    /    同一組 23 支 Validation    /    分數除以各自的門檻，只有超過 1 才觸發警示",
        fontsize=11,
        color=GRAY,
    )
    ax = fig.add_axes([0.20, 0.14, 0.355, 0.69])
    ax.set(xscale="log", xlim=(0.17, 18), ylim=(22.6, -0.6), yticks=[])
    ax.set_xticks([0.2, 0.5, 1, 2, 5, 10], ["0.2", "0.5", "1", "2", "5", "10"])
    ax.tick_params(axis="x", which="both", length=0, pad=7)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=RULE, lw=0.6)
    ax.axvline(1, lw=1.6, color=INK)
    trans = ax.get_yaxis_transform()
    columns = [
        (-0.43, "影片", INK),
        (-0.217, "判定", INK),
        (0.46, "K3 峰值／門檻", INK),
        (1.17, "Wide 秒", BLUE),
        (1.42, "動態秒", TEAL),
        (1.66, "差值秒", INK),
        (1.93, "可見首報秒", INK),
        (2.17, "事件數", INK),
    ]
    for x, title, c in columns:
        ax.text(x, -1.20, title, color=c, fontsize=11, weight="bold", transform=trans, ha="center")

    def fmt(s):
        return f"{float(s):.3f}" if s else "—"

    for i, (r, d) in enumerate(zip(rows, diag, strict=True)):
        a, b = r["wide"], r["kinematic"]
        wrong = b in ("FN", "FP")
        if wrong or i % 2:
            ax.fill_between(
                [-0.535, 2.29],
                i - 0.485,
                i + 0.485,
                transform=trans,
                clip_on=False,
                color="#FFF0E7" if wrong else "#F3F7FB",
                zorder=-1,
            )
        if i == 8:
            ax.plot(
                [-0.535, 2.29], [7.5, 7.5], color="#B2C1CE", transform=trans, clip_on=False, lw=0.9
            )
        xs = [d[k + "_ratio"] for k in ("wide", "kinematic")]
        ax.plot(xs, [i, i], color="#8CA1B4", lw=1.3, zorder=1)
        ax.scatter(xs[0], i, s=42, facecolor="white", edgecolor=BLUE, linewidth=1.8, zorder=3)
        ax.scatter(xs[1], i, s=38, c=TEAL, marker="D", linewidth=0, zorder=4)
        vals = [
            r["sequence_id"],
            a + " → " + b,
            "",
            fmt(r["wide_s"]),
            fmt(r["kinematic_s"]),
            fmt(r["delta_s"]),
            fmt(r["kinematic_visible_s"]),
            r["wide_events"] + " → " + r["kinematic_events"],
        ]
        for j, ((x, _, c), v) in enumerate(zip(columns, vals, strict=True)):
            ax.text(
                x,
                i,
                v,
                color=RED if j <= 1 and wrong else c,
                transform=trans,
                ha="center",
                va="center",
                fontsize=10.5,
            )
    fig.text(
        0.04,
        0.079,
        "藍色空心圓為 Wide AE，綠色菱形為動態特徵 AE。淡橘列為動態版判錯。判定和事件數由 Wide 指向動態版。",
        fontsize=10.5,
        color=INK,
    )
    fig.text(
        0.04,
        0.049,
        "時間自片頭起算。差值為動態版減 Wide，負值代表較早。可見首報另套用原骨架品質條件，僅列動態版。破折號表示無事件或無法配對。",
        fontsize=10.5,
        color=GRAY,
    )
    store(fig, "comparison.png")


def loss():
    hist = table(FIT / "training-history.csv")
    best = read(FIT / "training.json")["best_epoch"]
    val = [float(r["val_normal_loss"]) for r in hist]
    train = [float(r["train_loss"]) for r in hist]
    epochs = np.arange(1, len(hist) + 1)
    fig, ax = plt.subplots(figsize=(10.6, 5.8))
    fig.subplots_adjust(left=0.09, right=0.962, top=0.785, bottom=0.21)
    fig.text(0.055, 0.899, "動態特徵 AE 在第 17 輪得到最低正常驗證誤差", fontsize=19, weight="bold")
    fig.text(
        0.055,
        0.833,
        "637 維重建    /    24 支正常訓練片    /    8 支正常驗證片    /    第 27 輪停止",
        color=GRAY,
        fontsize=11,
    )
    ax.axvspan(best, len(hist), color="#F2F6FA")
    ax.grid(axis="y", color=RULE, lw=0.7)
    ax.axvline(best, ls="--", lw=1, color=GRAY, ymax=0.72)
    ax.plot(epochs, train, lw=2.4, color=BLUE, label="訓練 MSE")
    ax.plot(epochs, val, lw=2.4, color=TEAL, label="正常驗證 MSE")
    for vals, c, off in [(val, TEAL, 0.034), (train, BLUE, -0.032)]:
        ax.scatter(best, vals[best - 1], s=36, color=c, zorder=4)
        ax.text(
            best,
            vals[best - 1] + off,
            f"{vals[best - 1]:.5f}",
            color=c,
            weight="bold",
            ha="center",
            fontsize=11,
        )
    ax.text(22, 0.286, "連續 10 輪未改善", ha="center", color=GRAY, fontsize=11)
    ax.set(
        xlim=(1, len(hist)),
        ylim=(0, 0.4),
        xticks=[1, 5, 10, 15, 17, 20, 25, 27],
        xlabel="Epoch",
        ylabel="MSE",
    )
    ax.legend(ncol=2, frameon=False, loc="upper center", fontsize=11)
    fig.text(
        0.055,
        0.045,
        "訓練以影片等期望權重抽樣，每輪 3,638 窗。正常驗證使用全部 1,427 窗，跌倒片不參與模型權重更新或輪次選擇。",
        color=GRAY,
        fontsize=10,
    )
    store(fig, "loss.png")


def errors(s):
    fig, axes = plt.subplots(2, 1, figsize=(11.8, 8.3))
    fig.subplots_adjust(left=0.09, right=0.962, top=0.812, bottom=0.131, hspace=0.63)
    fig.text(0.052, 0.93, "一支跌倒漏報，一支正常活動誤報", fontsize=20, weight="bold")
    fig.text(
        0.052,
        0.878,
        "兩版 K3 峰值曲線以各自門檻為單位，超過虛線才警示。灰底為兩版都無合法 K3 的時間。",
        fontsize=11,
        color=GRAY,
    )
    for ax, (sid, top, label) in zip(
        axes,
        [
            ("fall-19", 1.25, "跌倒影片    /    分數上升，隨後失去合法窗口"),
            ("adl-35", 2.53, "正常影片    /    3.300 秒起出現兩次誤報"),
        ],
        strict=True,
    ):
        ax.set_title(sid + "    " + label, fontsize=13, loc="left", weight="bold", pad=11)
        for name, c, title in [("wide", BLUE, "Wide AE"), ("kinematic", TEAL, "動態特徵 AE")]:
            rows = [r for r in table(OUT / f"{name}-windows.csv") if r["sequence_id"] == sid]
            n = max(int(r["sample_index"]) for r in rows) + 1
            y = np.full(n, np.nan)
            for r in rows:
                if r["event_score"]:
                    j = int(r["sample_index"])
                    y[j] = np.fmax(y[j], float(r["event_score"]) / s[name]["threshold"])
            t = np.arange(n) / 30.0
            ax.plot(t, y, lw=2.1, c=c, label=title)
        starts = np.flatnonzero(np.diff(np.r_[False, np.isnan(y), False].astype(int)))
        for i, j in starts.reshape(-1, 2):
            ax.axvspan(i / 30, j / 30, color="#E6EBF1", zorder=-1, lw=0)
        ax.axhline(1, ls="--", lw=1.2, c=RED)
        ax.grid(axis="y", color=RULE, lw=0.7)
        ax.set(xlim=(0, n / 30), ylim=(0, top), ylabel="K3 / 門檻", xlabel="時間（秒）")
        ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=9)
    fig.text(
        0.052,
        0.039,
        "K3 取同一軌跡最近三個連續合法重建誤差的最小值。這是演算法分數，畫面是否顯示警示另按當下關節信心判定。",
        fontsize=10,
        color=GRAY,
    )
    store(fig, "errors.png")


if __name__ == "__main__":
    verify_files(read(OUT / "result-hashes.json"))
    verify_files(read(RUN / "fit-hashes.json"))
    check(
        not any(
            (OUT / f).exists()
            for f in [
                "loss.png",
                "comparison.png",
                "errors.png",
                "diagnostics.csv",
                "false-alarm-shares.json",
            ]
        ),
        "Refuse overwrite",
    )
    s = read(OUT / "summary.json")
    rows = table(OUT / "comparison.csv")
    comparison(rows, diagnostics(rows, s))
    loss()
    errors(s)

"""Produce write-once figures using only saved CSV/JSON results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FixedLocator, NullFormatter

from .protocol import OUT, RUN, check, read, table, verify_files

BLUE = "#235CBD"
GREEN = "#007B73"
INK = "#152D45"
LIGHT = "#546A80"
RED = "#B53923"
RULE = "#DCE5EF"
FONT = FontProperties(fname="C:/Windows/Fonts/msjh.ttc").get_name()
plt.rcParams.update(
    {
        "font.family": [FONT, "DejaVu Sans"],
        "text.color": INK,
        "axes.labelcolor": LIGHT,
        "xtick.color": LIGHT,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "axes.edgecolor": RULE,
    }
)


def write(fig, path):
    with path.open("xb") as f:
        fig.savefig(f, format="png", dpi=145, facecolor="white")
    plt.close(fig)


def loss():
    hist = table(RUN / "fit/loss.csv")
    best = read(RUN / "fit/training.json")["best_epoch"]
    epochs = [int(r["epoch"]) for r in hist]
    val = [float(r["validation_adl_mse"]) for r in hist]
    train = [float(r["train_mse"]) for r in hist]
    fig, ax = plt.subplots(figsize=(10, 5.7))
    fig.subplots_adjust(left=0.09, right=0.96, top=0.78, bottom=0.21)
    fig.text(0.06, 0.90, "下一窗預測誤差在第 19 輪達到驗證最低點", fontsize=19, weight="bold")
    fig.text(
        0.06,
        0.833,
        "UR-FALL    /    24 支訓練 ADL    /    8 支正常驗證 ADL    /    512 維標準化特徵",
        color=LIGHT,
        fontsize=11,
    )
    ax.grid(axis="y", color=RULE, linewidth=0.8)
    ax.axvspan(best, len(hist), color="#F3F6FA")
    ax.axvline(best, ls="--", lw=1.1, color=LIGHT)
    ax.plot(epochs, train, lw=2.3, color=BLUE, label="訓練 MSE")
    ax.plot(epochs, val, lw=2.3, color=GREEN, label="正常驗證 MSE")
    ax.scatter([best, best], [val[best - 1], train[best - 1]], s=42, color=[GREEN, BLUE], zorder=4)
    for vals, c, dy in [(val, GREEN, 0.033), (train, BLUE, -0.033)]:
        ax.text(
            best,
            vals[best - 1] + dy,
            f"{vals[best - 1]:.5f}",
            ha="center",
            fontsize=11,
            color=c,
            weight="bold",
        )
    ax.text(24, 0.305, "連續 10 輪未改善", fontsize=11, color=LIGHT, ha="center")
    ax.set(
        xlim=(1, len(hist)),
        ylim=(0, 0.40),
        xticks=[1, 5, 10, 15, 19, 25, 29],
        ylabel="MSE",
        xlabel="Epoch",
    )
    ax.legend(loc="upper center", frameon=False, ncol=2, fontsize=11)
    fig.text(
        0.06,
        0.047,
        "模型只看過去 8 個連續窗口。訓練曲線採樣後計算，驗證曲線使用全部 1,355 筆正常配對。",
        fontsize=10,
        color=LIGHT,
    )
    write(fig, OUT / "loss.png")


def comparison():
    rows = table(OUT / "comparison.csv")
    summary = read(OUT / "summary.json")
    fig = plt.figure(figsize=(12.6, 12.1))
    fig.text(
        0.046, 0.948, "預測式 AE 多漏報 1 支跌倒，也多誤報 1 支正常活動", fontsize=20, weight="bold"
    )
    fig.text(
        0.046,
        0.908,
        "23 支 Validation    /    峰值除以各自門檻，嚴格大於 1 才警示    /    橫軸採對數刻度",
        fontsize=11,
        color=LIGHT,
    )
    ax = fig.add_axes([0.20, 0.13, 0.416, 0.70])
    ax.set(xscale="log", xlim=(0.132, 88), ylim=(22.6, -0.6))
    ax.xaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 5, 10, 20, 50]))
    ax.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10", "20", "50"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([])
    ax.tick_params(axis="x", which="both", length=0, pad=7)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=RULE, lw=0.6)
    ax.axvline(1, lw=1.5, color=INK)
    trans = ax.get_yaxis_transform()
    columns = [
        (-0.365, "影片", INK),
        (-0.182, "判定變化", INK),
        (0.47, "K3 峰值／門檻", INK),
        (1.15, "Wide 秒", BLUE),
        (1.38, "預測秒", GREEN),
        (1.61, "差值秒", INK),
        (1.83, "可見變化", INK),
    ]
    for x, title, c in columns:
        ax.text(
            x, -1.18, title, color=c, fontsize=10.5, weight="bold", transform=trans, ha="center"
        )

    def fmt(s):
        return f"{float(s):.3f}" if s else "—"

    for i, r in enumerate(rows):
        a, b = r["wide"], r["predictive"]
        if b in ("FN", "FP"):
            ax.fill_between(
                [-0.445, 1.94],
                i - 0.475,
                i + 0.475,
                transform=trans,
                clip_on=False,
                color="#FEF0E8",
                zorder=-1,
            )
        elif i % 2 == 1:
            ax.fill_between(
                [-0.445, 1.94],
                i - 0.475,
                i + 0.475,
                transform=trans,
                clip_on=False,
                color="#F4F7FB",
                zorder=-1,
            )
        if i == 8:
            ax.plot(
                [-0.445, 1.94], [7.5, 7.5], color="#B2C1CE", transform=trans, clip_on=False, lw=0.85
            )
        xs = [
            float(r[k + "_sequence_score"]) / summary[k]["threshold"]
            for k in ("wide", "predictive")
        ]
        ax.plot(xs, [i, i], color="#92A6B9", lw=1.1, zorder=1)
        ax.scatter(xs[0], i, s=38, facecolor="white", edgecolor=BLUE, linewidth=1.7, zorder=3)
        ax.scatter(xs[1], i, s=36, c=GREEN, marker="D", linewidth=0, zorder=4)
        visible = " → ".join("有" if r[k + "_visible_s"] else "無" for k in ("wide", "predictive"))
        dt = f"{float(r['delta_s']):+.3f}" if r["delta_s"] else "—"
        if dt == "+0.000":
            dt = "0.000"
        data = [
            r["sequence_id"],
            a + " → " + b,
            "",
            fmt(r["wide_s"]),
            fmt(r["predictive_s"]),
            dt,
            visible,
        ]
        for j, ((x, _, c), val) in enumerate(zip(columns, data, strict=True)):
            ax.text(
                x,
                i,
                val,
                color=RED if j in (0, 1) and b in ("FN", "FP") else c,
                transform=trans,
                ha="center",
                va="center",
                fontsize=10.2,
            )
    fig.text(
        0.046,
        0.072,
        "藍色空心圓為 Wide AE，綠色菱形為預測式 AE。淡橘列為預測版判錯。差值為預測式減 Wide，負值表示較早。",
        fontsize=10.5,
        color=INK,
    )
    fig.text(
        0.046,
        0.043,
        "時間自片頭起算，破折號表示未觸發或無法配對。可見欄另檢查當下骨架品質。較早觸發無法單獨證明落地前預警。",
        fontsize=10.5,
        color=LIGHT,
    )
    write(fig, OUT / "comparison.png")


if __name__ == "__main__":
    verify_files(read(OUT / "result-hashes.json"))
    verify_files(read(RUN / "fit-hashes.json"))
    for name in ["loss", "comparison"]:
        check(not Path(OUT / f"{name}.png").exists(), "No replacing figures")
    loss()
    comparison()

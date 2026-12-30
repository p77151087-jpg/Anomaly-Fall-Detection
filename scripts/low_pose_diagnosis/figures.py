"""Generate report charts from the diagnostic tables only."""

import sys

import numpy as np
from matplotlib.patches import Patch

from scripts.dual_branch_ae.figures import (
    BLUE,
    BOLD,
    CN,
    GRAY,
    INK,
    LINE,
    ORANGE,
    TEAL,
    clean,
    plt,
    text,
)
from scripts.predictive_ae.protocol import check, table

from .sources import CASES, OUT

GRAYBLUE = "#9aafc3"


def head(title, sub, num, height=8.25):
    fig = plt.figure(figsize=(14, height), facecolor="white")
    text(
        fig,
        0.052,
        0.945,
        f"UR-FALL    /    708-D AUTOENCODER    •    VALIDATION    /    {num}    /    03",
        11,
        TEAL,
        True,
    )
    text(fig, 0.05, 0.877, title, 22, INK, True)
    text(fig, 0.052, 0.811, sub, 12.5, GRAY)
    return fig


def compare():
    fig = head(
        "方向版把 adl-35 排在 fall-19 前面，差距主要來自幀間動作",
        "各片先找最高 K3，再拆解該組三窗中分數最低的一窗。長條總長等於影片最高 K3，虛線為各版門檻。",
        "01",
    )
    peaks = table(OUT / "peaks.csv")
    keys = ["points", "motion", "body", "shoulders"]
    colors = [GRAYBLUE, BLUE, TEAL, ORANGE]
    ax = fig.add_axes([0.23, 0.245, 0.684, 0.425])
    clean(ax)
    ax.grid(False)
    ax.grid(axis="x", color=LINE, lw=0.6)
    ax.set_yticks([])
    ax.set_xlim(0, 0.685)
    ax.set_ylim(-0.55, 4.54)
    ax.set_xticks(np.arange(0, 0.61, 0.1))
    for j, name in enumerate(["signed", "directional"]):
        for i, sid in enumerate(CASES):
            a = next(q for q in peaks if q["model"] == name and q["sequence_id"] == sid)
            y = 4 - (2.9 * j + i)
            acc = 0
            for k, c in zip(keys, colors, strict=True):
                v = float(a["limiting_" + k])
                ax.barh(y, v, left=acc, height=0.7, color=c, ec="white", lw=1, zorder=2)
                ax.text(
                    acc + v / 2,
                    y,
                    f"{v:.3f}",
                    va="center",
                    ha="center",
                    color=INK if k == "points" else "white",
                    weight="bold",
                    fontsize=9.5,
                )
                acc += v
            ax.text(
                acc + 0.010,
                y,
                f"{acc:.4f}",
                va="center",
                ha="left",
                color=INK,
                weight="bold",
                fontsize=12,
            )
            label = ("原版" if j == 0 else "方向版") + "   " + sid
            ax.text(
                -0.011,
                y + 0.077,
                label,
                ha="right",
                va="center",
                color=INK,
                fontproperties=BOLD,
                fontsize=12,
            )
            ax.text(
                -0.011,
                y - 0.18,
                f"第 {a['limiting_tick']} 格",
                ha="right",
                va="center",
                color=GRAY,
                fontproperties=CN,
                fontsize=10,
            )
        tau = float(a["threshold"])
        ax.vlines(tau, y - 0.49, y + 1.47, colors=INK, linestyle=(0, (4, 3)), lw=1.3, zorder=4)
    ax.axhline(2.05, lw=0.8, color=LINE)
    ax.legend(
        handles=[
            Patch(color=c, label=l)
            for c, l in zip(
                colors,
                ["ST-GCN 關節座標與信心", "ST-GCN 幀間動作", "全身動態", "雙肩動態"],
                strict=True,
            )
        ],
        frameon=False,
        bbox_to_anchor=(0.5, 1.05),
        loc="lower center",
        ncol=4,
        prop=CN,
        labelcolor=INK,
    )
    text(fig, 0.052, 0.135, "方向版的誤差差額（adl-35 減去 fall-19）", 13, INK, True)
    rows = {r["sequence_id"]: r for r in peaks if r["model"] == "directional"}

    def gap(key):
        return float(rows[CASES[0]][key]) - float(rows[CASES[1]][key])

    labels = ["關節座標", "幀間動作", "全身動態", "雙肩動態", "合計"]
    fields = ["limiting_" + k for k in keys] + ["peak_k3"]
    caption = "　　 ".join(f"{l} {gap(k):+.4f}" for l, k in zip(labels, fields, strict=True))
    text(fig, 0.052, 0.08, caption, 14, BLUE, True)
    return fig


def journey():
    fig = head(
        "fall-19 下降較快，adl-35 的骨架動作特徵偏離正常分布更遠",
        "左右兩欄共用縱軸尺度。橫軸為各影片的 30 Hz 取樣格號。上排速度只畫可靠觀測，缺值留白。",
        "02",
        9.6,
    )
    frames = table(OUT / "frames.csv")
    data = table(OUT / "windows.csv")
    for i, (sid, left, lo, hi) in enumerate(
        [("adl-35", 0.102, 68, 121), ("fall-19", 0.57, 31, 58)]
    ):
        text(fig, left, 0.746, sid + "    /    " + ["正常低姿態", "快速下降"][i], 14, INK, True)
        vals = {int(a["tick"]): a for a in data if a["sequence_id"] == sid}
        f = {int(a["tick"]): a for a in frames if a["sequence_id"] == sid}
        ticks = list(range(lo, hi + 1))

        def series(rows, name, ticks=ticks):
            return [float(rows.get(j, {}).get(name) or "nan") for j in ticks]

        for ii, y in enumerate([0.549, 0.348, 0.147]):
            ax = fig.add_axes([left, y, 0.372, 0.155])
            clean(ax)
            ax.set_xlim(lo, hi)
            ax.tick_params(labelbottom=ii == 2)
            if i == 1:
                ax.axvspan(54, hi, color=LINE, alpha=0.55)
            ax.axvspan(*[(103, 105), (51, 53)][i], color="#f7ddc5", alpha=0.52)
            if ii == 0:
                ax.plot(ticks, series(f, "shoulder_v3"), color=TEAL, lw=2, marker=".", ms=4)
                ax.set_ylim(-0.75, 4.25)
                ax.set_yticks([0, 1, 2, 3, 4])
                ax.axhline(0, color=GRAY, lw=0.5)
                label = "肩部向下速度\n參考框高／秒"
            elif ii == 1:
                ax.plot(ticks, series(vals, "motion_rms_z"), color=BLUE, lw=2)
                ax.axhline(3.28641342, color=GRAY, linestyle="--", lw=1)
                ax.set_ylim(0, 5.75)
                ax.set_yticks([0, 1, 2, 3, 4, 5])
                label = "動作通道\n標準化 RMS"
            else:
                ax.plot(ticks, series(vals, "directional_raw"), color=GRAYBLUE, lw=1.5)
                ax.plot(ticks, series(vals, "directional_k3"), color=ORANGE, lw=2.2)
                ax.axhline(0.590180993, color=GRAY, linestyle="--", lw=1)
                ax.set_ylim(0, 1)
                ax.set_yticks([0, 0.3, 0.6, 0.9])
                label = "方向版\n重建誤差"
            ax.set_ylabel(label, fontproperties=CN, color=INK, fontsize=10)
    text(
        fig,
        0.052,
        0.081,
        "虛線分別是 Train 動作特徵 RMS 最大值 3.2864 與方向版門檻 0.5902。橘色區域為最高 K3 三窗，灰底為後續無合法窗口。",
        11,
        GRAY,
    )
    text(
        fig,
        0.052,
        0.04,
        "下排淺藍線為單窗分數，橘線為連續三窗的最低分。fall-19 僅有兩窗超線，追蹤在第 54 格中斷。",
        11,
        GRAY,
    )
    return fig


def context():
    fig = head(
        "正常低姿態和快速跌倒，在兩種特徵上的差異",
        "每點一支影片。兩軸分別取全片合法窗口的最大值，最大值可能發生在不同時刻。",
        "03",
    )
    rows = table(OUT / "video-context.csv")
    ax = fig.add_axes([0.097, 0.185, 0.577, 0.551])
    clean(ax)
    ax.grid(axis="x", color=LINE, lw=0.6)
    ax.set_xlim(0.0, 0.685)
    ax.set_ylim(0, 14.9)
    ax.set_xlabel("雙肩六格共同下降峰值（參考框高）", fontproperties=CN, color=INK, fontsize=11)
    ax.set_ylabel(
        "ST-GCN 動作特徵 RMS 峰值（Train 標準化後）", fontproperties=CN, color=INK, fontsize=11
    )
    for r in rows:
        color = GRAYBLUE if r["split"] == "train" else TEAL if r["label"] == "0" else ORANGE
        x, y = [float(r[q]) for q in ("common_d6_max", "motion_rms_z")]
        special = r["sequence_id"] in CASES
        ax.scatter(
            x,
            y,
            s=90 if special else 50,
            ec=INK if special else "white",
            lw=1.5 if special else 0.6,
            color=color,
            zorder=4 if special else 3,
        )
        if special:
            ax.annotate(
                r["sequence_id"],
                (x, y),
                xytext=(-45, 14) if x > 0.5 else (10, 4),
                textcoords="offset points",
                color=color,
                fontsize=11,
                weight="bold",
            )
    for j, (c, k, note) in enumerate(
        [
            (GRAYBLUE, "24 支正常 Train", "0.0741 – 0.2048"),
            (TEAL, "8 支正常 Validation", "0.0918 – 0.1881"),
            (ORANGE, "15 支跌倒 Validation", "0.2623 – 0.6191"),
        ]
    ):
        text(fig, 0.718, 0.615 - 0.16 * j, k, 13, INK, True)
        text(fig, 0.718, 0.558 - 0.16 * j, note, 15, c, True)
    text(fig, 0.718, 0.711, "共同下降峰值範圍", 12, GRAY)
    text(
        fig,
        0.052,
        0.041,
        "此圖只描述已看過的 Train／Validation 分布。沒有用雙肩峰值設定警示，亦沒有評估 Test。",
        11,
        GRAY,
    )
    return fig


def main():
    check(sys.argv[1:] in (["export"], ["detail"]), "Select export or detail")
    makers = {"reconstruction": compare}
    if sys.argv[1:] == ["export"]:
        makers.update(timeline=journey, distribution=context)
    check(not any((OUT / (k + ".png")).exists() for k in makers), "Existing diagrams")
    for k, func in makers.items():
        fig = func()
        with (OUT / (k + ".png")).open("xb") as handle:
            fig.savefig(handle, format="png", dpi=145)
        plt.close(fig)


if __name__ == "__main__":
    main()

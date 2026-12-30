"""Read-only sources. Export study charts once."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

TAG = "ur-dual-branch-ae-20261222-001"
OUT = Path("outputs") / TAG
RUN = Path("runs") / TAG
INK = "#142e44"
GRAY = "#516d7e"
TEAL = "#007b6d"
BLUE = "#345bb1"
ORANGE = "#c74a22"
LINE = "#d8e3e7"
CN = FontProperties(fname="C:/Windows/Fonts/msjh.ttc")
BOLD = FontProperties(fname="C:/Windows/Fonts/msjhbd.ttc")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def text(fig, x, y, s, size=12, color=INK, bold=False, ha="left"):
    fig.text(
        x, y, s, fontsize=size, color=color, fontproperties=BOLD if bold else CN, va="center", ha=ha
    )


def header(fig, title, desc):
    text(
        fig,
        0.055,
        0.945,
        "UR-FALL    /    VALIDATION     •     DUAL-BRANCH AE     /     2026.12.22",
        11,
        TEAL,
        True,
    )
    text(fig, 0.054, 0.884, title, 22, INK, True)
    text(fig, 0.055, 0.824, desc, 12, GRAY)


def clean(ax):
    ax.grid(axis="y", color=LINE, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10, colors=GRAY, length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)


def loss():
    data = rows(RUN / "fit/training-history.csv")
    best = read(RUN / "fit/training.json")["best_epoch"]
    fig = plt.figure(figsize=(13, 7.6), facecolor="white")
    header(
        fig,
        "第 18 輪正常驗證誤差最低，第 28 輪停止訓練",
        "原始訓練資料為 24 支正常活動影片。以 8 支正常驗證影片選模，兩個分支共用同一輪權重。",
    )
    for j, (tr, va, title) in enumerate(
        [
            ("train_loss", "val_normal_loss", "等權平均 MSE"),
            ("train_pose", "val_pose", "骨架分支  /  512 維"),
            ("train_motion", "val_motion", "動態分支  /  100 維"),
        ]
    ):
        x, y, w, h = [
            (0.079, 0.17, 0.48, 0.516),
            (0.65, 0.483, 0.31, 0.204),
            (0.65, 0.17, 0.31, 0.204),
        ][j]
        text(fig, x, y + h + 0.056, title, 14, INK, True)
        ax = fig.add_axes([x, y, w, h])
        clean(ax)
        ax.axvline(best, color=ORANGE, linestyle="--", alpha=0.65)
        for col, key in ((BLUE, tr), (TEAL, va)):
            values = [float(v[key]) for v in data]
            ax.plot(range(1, len(data) + 1), values, lw=2.2 if not j else 1.8, color=col)
            ax.scatter(best, values[best - 1], s=40, edgecolors="white", color=col, zorder=4)
            if not j:
                ax.text(
                    best + 0.7,
                    values[best - 1] + (0.035 if key == va else -0.036),
                    f"{values[best - 1]:.6f}",
                    fontsize=10,
                    color=col,
                )
        ax.set_ylim(0, [0.48, 0.38, 0.6][j])
        ax.set_xticks([1, 5, 10, 15, 18, 23, 28] if not j else [1, 9, 18, 28])
        ax.set_xlim(0.7, 28.3)
    text(fig, 0.078, 0.063, "藍線   Train ADL", 12, BLUE, True)
    text(fig, 0.26, 0.063, "綠線   正常 Validation", 12, TEAL, True)
    text(fig, 0.49, 0.063, "虛線   選定輪次", 12, ORANGE, True)
    text(fig, 0.96, 0.063, "橫軸為訓練輪次，縱軸為重建誤差", 11, GRAY, ha="right")
    return fig


def cases():
    fig = plt.figure(figsize=(13.5, 10), facecolor="white")
    header(
        fig,
        "雙分支漏報兩支跌倒片，正常片 adl-35 的 K3 峰值等於門檻",
        "每個點對應一個合法窗。合成分數為兩分支 MSE 的平均，連續三窗嚴格高於 0.435418 才確認。門檻僅套用於合成分數。",
    )
    data = rows(OUT / "branches.csv")
    tau = read(OUT / "summary.json")["dual"]["threshold"]
    text(fig, 0.055, 0.765, "骨架 MSE", 12, BLUE, True)
    text(fig, 0.21, 0.765, "動態 MSE", 12, TEAL, True)
    text(fig, 0.366, 0.765, "合成分數", 12, INK, True)
    text(fig, 0.52, 0.765, "虛線為門檻，橘點為嚴格超標", 12, ORANGE, True)
    text(fig, 0.95, 0.765, "橫軸為片頭起算秒數", 11, GRAY, ha="right")
    for j, (sid, mid, title) in enumerate(
        [
            ("fall-08", 75, "兩窗超標後，合成分數回落，沒有觸發"),
            ("fall-19", 49, "所有合法窗都低於門檻，最後一窗在 1.767 秒"),
            ("adl-35", 186, "6.200 秒的分數等於門檻，兩側分別只有兩窗超標"),
        ]
    ):
        y = 0.554 - j * 0.227
        text(fig, 0.056, y + 0.148, sid, 14, ORANGE if j < 2 else TEAL, True)
        text(fig, 0.17, y + 0.148, title, 13, INK, True)
        ax = fig.add_axes([0.086, y - 0.017, 0.862, 0.13])
        clean(ax)
        sub = [
            v for v in data if v["sequence_id"] == sid and abs(int(v["sample_index"]) - mid) <= 5
        ]
        xx = [int(v["sample_index"]) for v in sub]
        ax.axhline(tau, color=ORANGE, linestyle="--", linewidth=1.6)
        for f, c in [("pose_mse", BLUE), ("motion_mse", TEAL), ("raw_score", INK)]:
            yy = [float(v[f]) for v in sub]
            ax.plot(xx, yy, lw=2.7 if f == "raw_score" else 1.6, c=c, marker="o", ms=4)
            if f == "raw_score":
                for a, b in zip(xx, yy, strict=True):
                    ax.scatter(a, b, s=40, c=ORANGE if b > tau else INK, zorder=6)
        ax.set_xlim(min(xx) - 0.35, max(xx) + 0.35)
        ax.set_xticks(xx, [f"{x / 30:.3f}" for x in xx])
        ax.set_ylim(0, 1.01)
        ax.set_yticks([0, 0.2, tau, 0.7, 1], ["0", ".2", ".4354", ".7", "1.0"])
    text(
        fig,
        0.055,
        0.020,
        "圖中為局部片段。實際判定使用整支影片及未四捨五入的分數。分支沒有獨立警示規則。",
        11,
        GRAY,
    )
    return fig


def comparison():
    d = rows(OUT / "comparison.csv")
    fig = plt.figure(figsize=(14, 10), facecolor="white")
    header(
        fig,
        "雙分支判對 21/23，比兩個純 AE 基準少一支",
        "8 支正常片均無誤報，15 支跌倒片中新增漏報 fall-08。每列為首次事件確認時間，單位為秒。",
    )
    headers = [
        (0.055, "影片"),
        (0.215, "Wide AE"),
        (0.369, "612 維 AE"),
        (0.515, "雙分支"),
        (0.698, "雙分支畫面可見"),
        (0.878, "相較 612 維"),
    ]
    for x, name in headers:
        text(fig, x, 0.755, name, 13, INK, True, "left" if x < 0.1 else "center")
    for j, row in enumerate(v for v in d if v["label"] == "1"):
        y = 0.71 - j * 0.0375
        if not j % 2:
            fig.add_artist(
                plt.Rectangle(
                    (0.048, y - 0.018),
                    0.902,
                    0.036,
                    fc="#eef4f6",
                    ec="none",
                    transform=fig.transFigure,
                    zorder=-1,
                )
            )
        isnew = row["dual"] != row["four"]
        text(fig, 0.055, y, row["sequence_id"], 12, ORANGE if isnew else INK, True)
        for i, key in enumerate(("wide_s", "four_s", "dual_s", "dual_visible_s"), 1):
            val = row[key]
            text(
                fig,
                headers[i][0],
                y,
                f"{float(val):.3f}"
                if val
                else ("不可見" if i == 4 and row["dual"] == "TP" else "—"),
                12,
                (INK if i != 3 else TEAL) if val else GRAY,
                i == 3,
                "center",
            )
        delta = row["delta_four_s"]
        msg = (
            "新增漏報"
            if isnew
            else (
                "均漏報" if not delta else (f"{float(delta):+.3f}" if float(delta) != 0 else "同時")
            )
        )
        text(fig, 0.878, y, msg, 12, ORANGE if isnew else GRAY, True, "center")
    text(
        fig,
        0.055,
        0.115,
        "差值為雙分支減 612 維的首次確認時間，負值表示較早。共同檢出 13 支中，7 支較早、4 支同時、2 支較晚。",
        12,
        INK,
    )
    text(
        fig,
        0.055,
        0.073,
        "破折號代表無事件。畫面可見性以當前骨架品質回放，沒有精確人工落地時間可據此判斷預警。",
        11,
        GRAY,
    )
    return fig


if __name__ == "__main__":
    for plot in (loss, cases, comparison):
        f = plot()
        with (OUT / (plot.__name__ + ".png")).open("xb") as fp:
            f.savefig(fp, format="png", dpi=150)
        plt.close(f)

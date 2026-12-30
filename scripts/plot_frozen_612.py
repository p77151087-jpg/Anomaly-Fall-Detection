"""Generate the two Test figures from saved CSV files only. Refuse replacement."""

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

ROOT = Path("outputs/ur-kinematic-ablation-test-20261222-001")
CN = FontProperties(fname="C:/Windows/Fonts/msjh.ttc")
BOLD = FontProperties(fname="C:/Windows/Fonts/msjhbd.ttc")
INK = "#142d42"
GRAY = "#536b7a"
BG = "#f5f7fa"
LINE = "#d6e0e5"
GREEN = "#00796b"
RED = "#b74426"
BLUE = "#365ca6"
COLORS = ["#5a7289", GREEN, BLUE]
KEYS = ["wide", "ae612", "combo"]


def table(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def label(fig, x, y, s, size=12, color=INK, bold=False, ha="left"):
    fig.text(
        x, y, s, fontsize=size, color=color, fontproperties=BOLD if bold else CN, ha=ha, va="center"
    )


def box(fig, x, y, w, h, color):
    fig.add_artist(
        Rectangle(
            (x, y), w, h, facecolor=color, edgecolor="none", transform=fig.transFigure, zorder=-1
        )
    )


def comparison():
    results = json.loads((ROOT / "verification.json").read_text(encoding="utf8"))["models"]
    rows = sorted(
        (r for r in table("comparison") if r["label"] == "1"), key=lambda v: v["sequence_id"]
    )
    fig = plt.figure(figsize=(14, 11), facecolor="white")
    label(
        fig,
        0.041,
        0.959,
        "UR-FALL    /    TEST     •     23 支影片     /     2026.12.22",
        11,
        GREEN,
        True,
    )
    label(fig, 0.04, 0.906, "612 維純 AE 比 Wide 多偵測 2 支跌倒，8 支正常片均判對", 23, INK, True)
    label(
        fig,
        0.041,
        0.86,
        "原始切分中有 15 支跌倒影片。表格時間從片頭起算，單位為秒，未對齊人工落地時刻。",
        13,
        GRAY,
    )
    for i, (key, name) in enumerate(
        zip(KEYS, ["Wide AE", "612 維純 AE", "Wide AE + 雙肩"], strict=True)
    ):
        x = 0.041 + 0.31 * i
        box(fig, x, 0.704, 0.297, 0.122, ["#f0f4f7", "#e3f5ef", "#eef3fb"][i])
        m = results[key]
        label(fig, x + 0.014, 0.802, name, 13, COLORS[i], True)
        label(fig, x + 0.014, 0.762, f"{m['accuracy']:.2%}", 20, INK, True)
        label(fig, x + 0.148, 0.762, f"F1   {m['fall_f1']:.4f}", 13, INK, True)
        label(
            fig,
            x + 0.014,
            0.727,
            f"漏報 {len(m['false_negatives'])}   /   誤報 {len(m['false_positives'])}   /   可見 {m['visible_falls']} 支跌倒",
            11,
            GRAY,
        )
    label(fig, 0.041, 0.661, "跌倒片的首次警示", 16, INK, True)
    label(fig, 0.956, 0.661, "左欄為事件確認，右欄為畫面可見", 12, GRAY, ha="right")
    xs = [0.261, 0.486, 0.714]
    label(fig, 0.058, 0.617, "影片", 12, INK, True)
    for x, name, col in zip(xs, ["Wide AE", "612 維純 AE", "Wide AE + 雙肩"], COLORS, strict=True):
        label(fig, x, 0.617, name, 13, col, True, "center")
    label(fig, 0.9, 0.617, "612 維結果", 12, INK, True, "center")

    def sec(v):
        return f"{float(v):.3f}" if v else "—"

    for i, r in enumerate(rows):
        y = 0.581 - 0.0306 * i
        if i % 2 == 0:
            box(fig, 0.041, y - 0.015, 0.916, 0.030, BG)
        label(fig, 0.058, y, r["sequence_id"], 12, INK, True)
        for x, key, col in zip(xs, KEYS, COLORS, strict=True):
            for offset, field in [(-0.052, "_first_s"), (0.052, "_visible_s")]:
                v = r[key + field]
                label(
                    fig,
                    x + offset,
                    y,
                    sec(v),
                    12,
                    col if v else GRAY,
                    bool(v and key == "ae612"),
                    "center",
                )
            label(fig, x, y, "/", 10, "#7992a0", False, "center")
        msg = "維持檢出"
        color = GRAY
        if r["ae612"] == "FN":
            msg, color = "仍漏報", RED
        elif r["wide"] == "FN":
            msg, color = "新增檢出", GREEN
        if r["ae612"] == "TP" and not r["ae612_visible_s"]:
            msg += " *"
        label(fig, 0.9, y, msg, 11, color, True, "center")
    box(fig, 0.041, 0.128, 0.916, 0.0012, LINE)
    label(
        fig,
        0.042,
        0.099,
        "*  fall-17、fall-27 的 612 維事件發生時，當前骨架未達顯示條件。破折號代表未觸發或無可見警示。",
        11,
        GRAY,
    )
    label(
        fig,
        0.042,
        0.067,
        "正常片中，雙肩版在 adl-14 下蹲時於 5.567 秒誤報。另兩版均未誤報。三版 unknown 皆為 0。",
        11,
        GRAY,
    )
    label(
        fig,
        0.042,
        0.032,
        "資料來自同一批已查看過的 Test。畫面時間依既有品質規則回放，不能據此判斷是否早於落地。",
        10,
        GRAY,
    )
    return fig


def windows():
    rows = table("window-results")
    t = json.loads((ROOT / "metrics.json").read_text(encoding="utf8"))["threshold"]
    fig = plt.figure(figsize=(14, 10), facecolor="white")
    label(
        fig,
        0.05,
        0.957,
        "UR-FALL    /    TEST     •     612 維純 AE     /     逐窗診斷",
        11,
        GREEN,
        True,
    )
    label(fig, 0.05, 0.903, "三個連續合法窗都超過門檻，才會觸發警示", 22, INK, True)
    label(
        fig,
        0.05,
        0.856,
        "每點間距約 0.033 秒。橫軸為片頭起算秒數，縱軸為重建誤差。灰點未超標，橘點超標，綠圈標示正式觸發。",
        12,
        GRAY,
    )
    cases = [
        ("fall-03", 139, "首次檢出，畫面可見", GREEN),
        ("fall-27", 80, "剛好連續三窗，畫面未顯示", GREEN),
        ("fall-23", 60, "只超過兩窗，接著骨架信心不足", RED),
        ("fall-21", 46, "只超過兩窗，接著追蹤中斷", RED),
        ("fall-20", 58, "最高單窗也低於門檻", RED),
        ("adl-13", 251, "正常片連續兩窗超標，未誤報", BLUE),
    ]
    for i, (sid, j, note, color) in enumerate(cases):
        x = 0.083 + 0.48 * (i % 2)
        y = 0.616 - 0.248 * (i // 2)
        label(fig, x - 0.032, y + 0.184, sid + "    " + note, 13, color, True)
        ax = fig.add_axes([x, y, 0.387, 0.15])
        vals = {
            int(v["sample_index"]): v
            for v in rows
            if v["sequence_id"] == sid and v["track_id"] == "1"
        }
        ticks = list(range(j - 6, j + 3))
        data = [
            float(vals[k]["raw_score"]) if k in vals and vals[k]["raw_score"] else math.nan
            for k in ticks
        ]
        ax.axhline(t, ls=(0, (4, 3)), lw=1.5, c=RED)
        ax.plot(ticks, data, lw=1.6, c="#8ba2b5")
        for k, v in zip(ticks, data, strict=True):
            if math.isnan(v):
                ax.axvspan(k - 0.5, k + 0.5, color="#edf1f4", lw=0)
                continue
            ax.scatter(k, v, c=RED if v > t else "#577487", s=43, zorder=5)
            if k == j and vals[k]["state"] == "suspected_fall":
                ax.scatter(k, v, edgecolors=GREEN, facecolors="none", s=167, lw=2, zorder=6)
        ax.set_ylim(0, 1.12)
        ax.set_xlim(ticks[0] - 0.5, ticks[-1] + 0.5)
        ax.set_xticks(ticks[::2], [f"{k / 30:.3f}" for k in ticks[::2]])
        ax.set_yticks([0, 0.25, t, 0.8, 1.05], ["0", ".25", ".5595", ".80", "1.05"])
        ax.tick_params(axis="both", colors=GRAY, length=0, labelsize=10, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.6, color=LINE)
        for spine in ax.spines.values():
            spine.set_visible(False)
    label(
        fig,
        0.05,
        0.052,
        "紅色虛線為固定門檻 0.559486。灰色底代表該追蹤沒有合法分數。各圖只呈現選定片段，判定仍使用整支影片。",
        11,
        GRAY,
    )
    return fig


if __name__ == "__main__":
    for name, draw in [("comparison", comparison), ("windows", windows)]:
        fig = draw()
        with (ROOT / (name + ".png")).open("xb") as f:
            fig.savefig(f, format="png", dpi=150)
        plt.close(fig)

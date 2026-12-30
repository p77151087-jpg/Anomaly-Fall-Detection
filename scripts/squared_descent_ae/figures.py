"""Post-training diagrams made from immutable paired CSVs."""

import numpy as np

from scripts.dual_branch_ae.figures import BLUE, GRAY, INK, LINE, ORANGE, TEAL, clean, plt, text
from scripts.predictive_ae.protocol import check, read, table, verify_files

from .experiment import FIT, OUT


def figure(title, sub):
    fig = plt.figure(figsize=(13, 7.4), facecolor="white")
    text(
        fig,
        0.056,
        0.946,
        "UR-FALL     /     SQUARED DESCENT    /    PURE AE     /     708 D     /     2026.12.22",
        11,
        TEAL,
        True,
    )
    text(fig, 0.055, 0.88, title, 22, INK, True)
    text(fig, 0.056, 0.815, sub, 12, GRAY)
    return fig


def chart_loss():
    hist = table(FIT / "training-history.csv")
    best = read(FIT / "training.json")["best_epoch"]
    fig = figure(
        f"第 {best} 輪正常驗證誤差最低，第 {len(hist)} 輪停止訓練",
        "只用 24 支正常 Train 影片更新權重。以 8 支正常 Validation 影片選擇 checkpoint。",
    )
    ax = fig.add_axes([0.078, 0.17, 0.645, 0.54])
    clean(ax)
    text(fig, 0.078, 0.75, "有效維度平均平方重建誤差（MSE）", 13, INK, True)
    ax.axvline(best, color=ORANGE, linestyle="--", lw=1.3)
    for n, key, color in [(0, "train_loss", BLUE), (1, "val_normal_loss", TEAL)]:
        y = [float(x[key]) for x in hist]
        ax.plot(np.arange(1, len(y) + 1), y, color=color, lw=2.2)
        ax.scatter([best], [y[best - 1]], s=65, color=color, edgecolor="white", zorder=4)
        text(fig, 0.76, 0.60 - 0.155 * n, ["Train ADL", "Validation ADL"][n], 12, color, True)
        text(fig, 0.76, 0.546 - 0.155 * n, f"{y[best - 1]:.6f}", 21, color, True)
    ax.set_ylim(bottom=0)
    ax.set_xlim(0.8, len(hist) + 0.2)
    ax.set_xticks(
        sorted(
            set(
                [1, best, len(hist)]
                + [n for n in range(5, len(hist), 5) if min(abs(n - best), len(hist) - n) >= 3]
            )
        )
    )
    text(fig, 0.76, 0.711, f"選用第 {best} 輪", 15, INK, True)
    text(fig, 0.76, 0.27, "Seed 42   /   Patience 10", 11, GRAY)
    text(fig, 0.76, 0.218, "708 → 256 → 64 → 256 → 708", 11, GRAY)
    text(
        fig,
        0.078,
        0.07,
        "橫軸為訓練輪次，虛線標記保存的權重。訓練值取自該輪抽樣批次，驗證值使用全部正常驗證窗口。",
        11,
        GRAY,
    )
    return fig


NAMES = (("signed", "原版", BLUE), ("directional", "方向版", TEAL), ("new", "平方版", ORANGE))


def comparison():
    rows = table(OUT / "focus.csv")
    fig = figure(
        "第 49 格，平方版在 fall-19 首次觸發警示",
        "每點為連續三窗最低分除以該版門檻。比值必須大於 1。各圖的橫軸為 30 Hz 取樣格，右圖縱軸使用對數刻度。",
    )
    for j, (_, label, color) in enumerate(NAMES):
        text(fig, 0.07 + 0.113 * j, 0.751, "●  " + label, 12, color, True)
    text(fig, 0.94, 0.751, "虛線為觸發界線 1    /    灰底為無合法窗口", 11, GRAY, ha="right")
    for col, (sid, lo, hi, step) in enumerate(
        [("adl-16", 200, 232, 8), ("adl-35", 88, 120, 8), ("fall-19", 40, 56, 4)]
    ):
        left = 0.065 + 0.31 * col
        data = [v for v in rows if v["sequence_id"] == sid]
        ax = fig.add_axes([left, 0.306, 0.253, 0.321])
        text(fig, left, 0.671, sid, 15, INK, True)
        text(
            fig,
            left + 0.254,
            0.671,
            ["正常起身", "正常低姿態", "快速下降"][col],
            11,
            GRAY,
            ha="right",
        )
        clean(ax)
        if col == 2:
            ax.axvspan(54, hi, color=LINE, alpha=0.52)
            ax.set_yscale("log", base=2)
            ax.set_ylim(0.06, 16)
            ax.set_yticks([0.0625, 0.25, 1, 4, 16], labels=["0.063", "0.25", "1", "4", "16"])
            ax.minorticks_off()
            ax.axvspan(49, 51, color="#f9dccf", alpha=0.6)
        else:
            ax.set_ylim(0, [2.12, 1.18][col])
            ax.set_yticks([[0, 0.5, 1, 1.5, 2], [0, 0.25, 0.5, 0.75, 1]][col])
        ax.set_xlim(lo, hi)
        ax.set_xticks(range(lo, hi + 1, step))
        ax.axhline(1, linestyle="--", lw=1.2, color=INK, zorder=3)
        for j, (key, label, c) in enumerate(NAMES):
            q = {
                int(v["tick"]): float(v[key + "_k3"]) / float(v[key + "_threshold"])
                for v in data
                if v[key + "_k3"]
            }
            x = np.arange(lo, hi + 1)
            ax.plot(x, [q.get(i, np.nan) for i in x], lw=1.9, color=c, marker=".", ms=4.3, zorder=4)
            peak = max(q, key=q.get)
            ax.scatter([peak], [q[peak]], s=43, ec="white", color=c, zorder=5)
            y = 0.225 - 0.052 * j
            text(fig, left, y, label, 11, c, True)
            text(fig, left + 0.137, y, f"{q[peak]:.3f} ×", 12, c, True, ha="right")
            outcome = (
                ("正常" if q[peak] <= 1 else "誤報")
                if col < 2
                else ("漏報" if q[peak] <= 1 else "檢出")
            )
            text(fig, left + 0.253, y, outcome, 11, c, True, ha="right")
    text(
        fig,
        0.065,
        0.043,
        "下方數值為全片最高 K3 相對門檻的倍數。右圖橘底為平方版可見的第 49–51 格，後兩格仍有事件，當下骨架品質不足。",
        11,
        GRAY,
    )
    return fig


def timing():
    data = table(OUT / "comparison.csv")
    check(len(data) == 23, "Scope")
    fig = plt.figure(figsize=(13, 12.6), facecolor="white")
    text(
        fig,
        0.055,
        0.965,
        "UR-FALL    /    VALIDATION    /    23 VIDEOS    /    PURE AE",
        12,
        TEAL,
        True,
    )
    text(fig, 0.054, 0.918, "首次警示時刻與畫面可見性", 22, INK, True)
    text(
        fig,
        0.055,
        0.877,
        "每格為首次事件秒數  /  首次可見秒數。橫線表示沒有事件或沒有顯示。右欄比較平方版與方向版的首次事件。",
        12,
        GRAY,
    )
    cols = [0.267, 0.473, 0.677]
    text(fig, 0.057, 0.824, "影片", 13, INK, True)
    for pos, (_, label, c) in zip(cols, NAMES, strict=True):
        text(fig, pos, 0.824, label + "   (s)", 13, c, True, ha="center")
    text(fig, 0.936, 0.824, "時間差 (ms)", 12, INK, True, ha="right")
    step = 0.0304
    for i, a in enumerate(data):
        y = 0.784 - i * step - (0.01 if i >= 8 else 0)
        sid = a["sequence_id"]
        mark = sid in ("adl-16", "adl-35", "fall-19", "fall-18", "fall-30")
        bg = "#fff0e7" if mark else ("#eff5f8" if i % 2 == 0 else "white")
        fig.add_artist(
            plt.Rectangle(
                (0.044, y - step / 2),
                0.908,
                step,
                transform=fig.transFigure,
                facecolor=bg,
                edgecolor="none",
                zorder=0,
            )
        )
        text(fig, 0.057, y, sid, 12, INK, mark)
        for pos, (key, _, c) in zip(cols, NAMES, strict=True):
            times = [
                f"{float(a[key + k]):.3f}" if a[key + k] else "—" for k in ("_s", "_visible_s")
            ]
            note = "  /  ".join(times) if a[key] != "TN" else "正常"
            if a[key] == "FN":
                note = "漏報"
            if a[key] == "FP":
                note = "誤報  " + note
            text(fig, pos, y, note, 11.5, c if mark else INK, mark, ha="center")
        q = a["delta_directional_s"]
        result = (
            (f"{float(q) * 1000:+.0f}" if float(q) else "0")
            if q
            else "新增檢出"
            if sid == "fall-19"
            else "—"
        )
        text(fig, 0.936, y, result, 11.5, TEAL if q and float(q) < 0 else INK, mark, ha="right")
    text(
        fig,
        0.055,
        0.062,
        "共同檢出的 14 支跌倒影片中，平方版有 12 支較早、2 支持平。首次事件時間差中位數為 -50 ms。",
        12,
        INK,
        True,
    )
    text(
        fig,
        0.055,
        0.031,
        "fall-18 僅顯示 1 格，fall-19 顯示 3 格，fall-30 有事件但未顯示。時間差為影片內時刻之差，無法推算實際跌倒延遲。",
        11,
        GRAY,
    )
    return fig


def main():
    verify_files(read(OUT / "result-hashes.json"))
    charts = {"loss": chart_loss, "comparison": comparison, "timing": timing}
    check(not any((OUT / (k + ".png")).exists() for k in charts), "Existing charts")
    for name, make in charts.items():
        fig = make()
        with (OUT / (name + ".png")).open("xb") as f:
            fig.savefig(f, format="png", dpi=155)
        plt.close(fig)


if __name__ == "__main__":
    main()

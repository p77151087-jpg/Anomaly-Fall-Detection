"""Post-training diagrams made from immutable paired CSVs."""

import numpy as np

from scripts.dual_branch_ae.figures import BLUE, GRAY, INK, LINE, ORANGE, TEAL, clean, plt, text
from scripts.predictive_ae.audit import grouped
from scripts.predictive_ae.protocol import check, read, table, verify_files

from .experiment import FIT, OUT, ref


def figure(title, sub):
    fig = plt.figure(figsize=(13, 7.4), facecolor="white")
    text(
        fig,
        0.056,
        0.946,
        "UR-FALL     /     DIRECTIONAL AE     /     708 D     /     2026.12.22",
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
    ax.set_xticks([1, 5, 10, 15, 20, 25, best, 35, len(hist)])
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


def comparison():
    meta = read(OUT / "summary.json")
    windows = {
        "signed": grouped(table(ref.OUT / "new-windows.csv")),
        "new": grouped(table(OUT / "new-windows.csv")),
    }
    pairs = {s["sequence_id"]: s for s in table(OUT / "comparison.csv")}
    fig = figure(
        "起身誤報消失，fall-19 也失去警示",
        "每一點是連續三窗最低分除以該版門檻。嚴格大於 1 才觸發，虛線上仍判為正常。",
    )
    text(fig, 0.07, 0.748, "原 708 維", 12, BLUE, True)
    text(fig, 0.19, 0.748, "方向版 708 維", 12, TEAL, True)
    text(fig, 0.937, 0.748, "橫軸為影片時間（秒）", 11, GRAY, ha="right")
    for i, (sid, lo, hi, note) in enumerate(
        [
            ("adl-16", 6.6, 7.96, "起身誤報消失"),
            ("fall-19", 1.36, 1.84, "僅兩個單窗超過門檻"),
            ("adl-35", 3.0, 4.16, "正常片最高分等於門檻"),
        ]
    ):
        left = 0.068 + 0.315 * i
        ax = fig.add_axes([left, 0.305, 0.251, 0.306])
        clean(ax)
        text(fig, left, 0.66, sid, 16, INK, True)
        text(fig, left + 0.25, 0.66, note, 10.5, ORANGE if i == 1 else GRAY, ha="right")
        ax.axhline(1, color=ORANGE, lw=1.3, ls="--")
        for j, (k, col) in enumerate([("signed", BLUE), ("new", TEAL)]):
            tau = meta[k]["threshold"]
            w = [
                x
                for x in windows[k][sid]
                if x["track_id"] == "1" and lo <= float(x["available_at_ms"]) / 1000 <= hi
            ]
            times = [float(x["available_at_ms"]) / 1000 for x in w]
            val = [float(x["event_score"] or "nan") / tau for x in w]
            ax.plot(times, val, marker="o", ms=3.0, lw=1.75, color=col)
            peak = float(pairs[sid][k + "_sequence_score"])
            check(np.isclose(np.nanmax(val), peak / tau), "Segment misses peak")
            idx = int(np.nanargmax(val))
            ax.scatter(times[idx], val[idx], s=56, color=col, ec="white", lw=1, zorder=4)
            text(fig, left, 0.206 - 0.053 * j, ["原版", "方向版"][j], 11, col, True)
            text(fig, left + 0.063, 0.206 - 0.053 * j, f"{peak / tau:.3f} ×", 12, col, True)
            label = {"TN": "正常", "TP": "檢出", "FP": "誤報", "FN": "漏報"}[pairs[sid][k]]
            text(fig, left + 0.25, 0.206 - 0.053 * j, label, 11, col, True, ha="right")
        ax.set_xlim(lo, hi)
        ax.set_ylim(0, 2.1 if i == 0 else 1.2)
        ax.set_xticks([[6.6, 7, 7.4, 7.8], [1.4, 1.5, 1.6, 1.7, 1.8], [3.0, 3.3, 3.6, 3.9]][i])
        ax.set_yticks([0, 0.5, 1, 1.5, 2] if i == 0 else [0, 0.25, 0.5, 0.75, 1])
        if i == 1:
            ax.axvspan(1.8, hi, color=LINE, alpha=0.5)
    text(
        fig,
        0.067,
        0.063,
        "原版門檻 0.507211，方向版門檻 0.590181。灰底表示追蹤中斷。各圖下方為全片最高分與門檻的比值。",
        11,
        GRAY,
    )
    return fig


def timing():
    rows = [p for p in table(OUT / "comparison.csv") if p["label"] == "1"]
    fig = plt.figure(figsize=(13, 10), facecolor="white")
    text(
        fig,
        0.05,
        0.955,
        "UR-FALL     /     15 VALIDATION FALLS     /     FIRST ALARM",
        11,
        TEAL,
        True,
    )
    text(fig, 0.05, 0.904, "共同檢出的 14 支跌倒片中，9 支較晚警示，5 支持平", 20, INK, True)
    text(
        fig,
        0.05,
        0.855,
        "左側為首次事件，右側為當下骨架達標且可顯示的首次時間。兩版均有事件才比較差值。",
        12,
        GRAY,
    )
    cols = [0.05, 0.23, 0.331, 0.475, 0.628, 0.772, 0.895]
    for x, label, col in zip(
        cols,
        ["影片", "原版事件", "方向版事件", "事件差值", "原版可見", "方向版可見", "可見差值"],
        [INK, BLUE, TEAL, INK, BLUE, TEAL, INK],
        strict=True,
    ):
        text(fig, x, 0.785, label, 11.5, col, True, "left" if x == cols[0] else "right")
    for i, r in enumerate(rows):
        y = 0.74 - 0.042 * i
        if i % 2 == 0 or r["new"] == "FN":
            fig.add_artist(
                plt.Rectangle(
                    (0.04, y - 0.019),
                    0.874,
                    0.038,
                    fc="#fff1e8" if r["new"] == "FN" else "#f2f6f8",
                    transform=fig.transFigure,
                    zorder=-1,
                )
            )
        text(fig, cols[0], y, r["sequence_id"], 11.5, INK, True)
        for k, prefix in enumerate(["", "visible_"]):
            for j, name in enumerate(["signed", "new"]):
                val = r[name + "_" + prefix + "s"]
                text(
                    fig,
                    cols[1 + 3 * k + j],
                    y,
                    f"{float(val):.3f} s" if val else "—",
                    11.5,
                    BLUE if j == 0 else TEAL,
                    ha="right",
                )
            d = r[prefix + "delta_signed_s"]
            diff = round(float(d) * 1000) if d else None
            msg = (
                ("漏報" if k == 0 else "—") if diff is None else (f"+{diff} ms" if diff else "持平")
            )
            text(
                fig,
                cols[3 + 3 * k],
                y,
                msg,
                11.2,
                GRAY if msg in ("—", "持平") else ORANGE,
                msg == "漏報",
                "right",
            )
    text(
        fig,
        0.05,
        0.081,
        "正差代表較晚。雙方均可見的 12 支中，8 支較晚、4 支持平。破折號表示沒有事件或沒有可見警示。",
        11,
        GRAY,
    )
    text(
        fig,
        0.05,
        0.049,
        "正常片另有一項變化。原版 adl-16 在 7.100 秒誤報，方向版 8 支正常片均無事件。",
        11,
        GRAY,
    )
    return fig


def main():
    verify_files(read(OUT / "result-hashes.json"))
    for name, create in [("loss", chart_loss), ("comparison", comparison), ("timing", timing)]:
        fig = create()
        with (OUT / (name + ".png")).open("xb") as stream:
            fig.savefig(stream, format="png", dpi=145)
        plt.close(fig)


if __name__ == "__main__":
    main()

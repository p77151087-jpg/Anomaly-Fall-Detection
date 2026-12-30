"""Read-only score evidence. Optional exclusive chart export."""

import sys

import numpy as np

from scripts.dual_branch_ae.figures import GRAY, INK, ORANGE, TEAL, clean, plt, text
from scripts.verify_frozen_squared import COMBO, OUT, TAU, T, check, read, rows, verify_hashes


def comparison():
    verify_hashes(read(OUT / "result-hashes.json"))
    models = read(OUT / "verification.json")["models"]
    fig = plt.figure(figsize=(13, 9), facecolor="white")
    text(
        fig,
        0.055,
        0.952,
        "UR-FALL     /     TEST     /     23 VIDEOS     /     2026.12.22",
        11,
        TEAL,
        True,
    )
    text(fig, 0.053, 0.888, "平方版純 AE 判對 22 支，唯一漏報為 fall-20", 22, INK, True)
    text(
        fig,
        0.055,
        0.832,
        "兩個模型同為 22/23。平方版沒有誤報，正式展示版檢出全部跌倒，但誤報了正常下蹲影片 adl-14。",
        12,
        GRAY,
    )
    headers = [
        ("模型", 0.06),
        ("Accuracy", 0.32),
        ("Fall F1", 0.464),
        ("誤報", 0.594),
        ("漏報", 0.694),
        ("可見跌倒警示", 0.854),
    ]
    for word, x in headers:
        text(fig, x, 0.762, word, 12, GRAY, True, ha="left" if x < 0.1 else "center")
    for i, (key, name) in enumerate(
        [
            ("wide", "Wide AE"),
            ("ae612", "612 維純 AE"),
            ("squared", "708 維平方純 AE"),
            ("combo", "Wide AE＋雙肩"),
        ]
    ):
        m = models[key]
        y = 0.709 - i * 0.054
        fig.add_artist(
            plt.Rectangle(
                (0.045, y - 0.027),
                0.91,
                0.054,
                transform=fig.transFigure,
                facecolor="#e4f5ef" if i == 2 else ("#f3f6fa" if i % 2 == 0 else "white"),
                edgecolor="none",
                zorder=0,
            )
        )
        cells = [
            name,
            f"{m['accuracy'] * 100:.2f}%",
            f"{m['fall_f1']:.4f}",
            str(len(m["false_positives"])),
            str(len(m["false_negatives"])),
            f"{m['visible_falls']} / 15",
        ]
        for val, (_, x) in zip(cells, headers, strict=True):
            text(
                fig,
                x,
                y,
                val,
                13,
                TEAL if i == 2 else INK,
                i == 2,
                ha="left" if x < 0.1 else "center",
            )
    text(fig, 0.055, 0.461, "fall-20 的 79 個合法窗都未超過平方版門檻", 15, INK, True)
    text(
        fig,
        0.055,
        0.415,
        "平方版單窗最高 0.630457，連續三窗最低分的峰值 0.581483。正式展示版透過雙肩分支在 1.600 秒觸發。",
        11.5,
        GRAY,
    )
    a = [
        v
        for v in rows(OUT / "window-results.csv")
        if v["sequence_id"] == "fall-20" and v["raw_score"]
    ]
    old = [
        v
        for v in rows(COMBO / "window-results.csv")
        if v["sequence_id"] == "fall-20" and v["wide_raw"]
    ]
    check(
        len(a) == len(old) == 79
        and [q["sample_index"] for q in old] == [q["sample_index"] for q in a],
        "Timeline",
    )
    x = np.array([float(v["available_at_ms"]) / 1000 for v in a])
    ax = fig.add_axes([0.091, 0.133, 0.836, 0.219])
    clean(ax)

    def series(rows, key, scale):
        return [float(v[key]) / scale if v[key] else float("nan") for v in rows]

    ax.plot(x, series(a, "raw_score", T), color="#93a6bd", lw=1.6)
    ax.plot(x, series(a, "event_score", T), color=TEAL, lw=2.4)
    ax.plot(x, series(old, "shoulder_k3", TAU["shoulder"]), color=ORANGE, lw=1.7)
    ax.axhline(1, color=INK, ls="--", lw=1.35)
    ax.set_xlim(1, 3.7)
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1, 1.25])
    ax.axvline(1.6, ls=":", lw=1.3, color=ORANGE)
    text(fig, 0.095, 0.078, "平方版單窗", 10.5, GRAY, True)
    text(fig, 0.245, 0.078, "平方版 K3", 10.5, TEAL, True)
    text(fig, 0.398, 0.078, "正式版雙肩 K3", 10.5, ORANGE, True)
    text(fig, 0.927, 0.078, "橫軸為影片時間（秒）", 10.5, GRAY, ha="right")
    text(
        fig,
        0.055,
        0.032,
        "各線分別除以該模型的固定門檻。警示需 K3 大於 1。此處比較同一批已查看過的 Test，未調整任何門檻。",
        10.5,
        GRAY,
    )
    return fig


if __name__ == "__main__":
    check(sys.argv[1:] == ["export"], "One-time chart")
    with (OUT / "comparison.png").open("xb") as f:
        comparison().savefig(f, format="png", dpi=155)

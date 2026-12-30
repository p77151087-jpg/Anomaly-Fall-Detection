"""Export diagnostics for the frozen model only. No model selection here."""

import numpy as np

from scripts.dual_branch_ae.figures import BLUE, GRAY, INK, ORANGE, TEAL, clean, plt, text
from scripts.predictive_ae.audit import grouped
from scripts.predictive_ae.protocol import check, csv_new, read, table

from .experiment import CACHE, FIT, OUT, RUN


def diagnostics():
    w = grouped(table(OUT / "new-windows.csv"))
    sums = grouped(table(OUT / "residuals.csv"))
    tau = read(OUT / "summary.json")["new"]["threshold"]
    cols = ["pose", "body", "left_dy6", "right_dy6", "midpoint_v3", "common_down6"]
    stats = []
    focus = []
    for r in table(OUT / "comparison.csv"):
        sid = r["sequence_id"]
        hit = max(w[sid], key=lambda z: float(z["event_score"] or -1))
        j = int(hit["sample_index"])
        tid = hit["track_id"]
        tri = [
            z for z in sums[sid] if z["track_id"] == tid and j - 2 <= int(z["sample_index"]) <= j
        ]
        check(
            len(tri) == 3
            and min(float(z["raw_score"]) for z in tri) == float(r["new_sequence_score"]),
            "Peak K3",
        )
        contributions = np.array([[float(z[c]) for c in cols] for z in tri]).sum(0)
        fractions = contributions / contributions.sum()
        with np.load(CACHE / (sid + ".npz")) as f:
            x = f["observations"][int(tri[-1]["row"]), 612:].reshape(24, 4)
        stats.append(
            dict(
                sequence_id=sid,
                outcome=r["new"],
                track=tid,
                peak_tick=j,
                peak_s=float(hit["available_at_ms"]) / 1000,
                peak_k3=float(hit["event_score"]),
                ratio=float(hit["event_score"]) / tau,
                min_velocity=float(np.nanmin(x[:, 2])),
                max_velocity=float(np.nanmax(x[:, 2])),
                max_joint_descent=float(np.nanmax(x[:, 3])),
                shoulder_share=float(fractions[2:].sum()),
                **{k + "_share": float(z) for k, z in zip(cols, fractions, strict=True)},
            )
        )
        if sid in ("fall-19", "adl-16"):
            ticks = table(RUN / "raw-validation" / sid / "display.csv")
            for i, a in enumerate(x, j - 23):
                focus.append(
                    dict(
                        sequence_id=sid,
                        peak_tick=j,
                        track=tid,
                        sample_index=i,
                        source=ticks[i]["source"],
                        ms=ticks[i]["ms"],
                        joints=ticks[i]["joints"],
                        **{
                            k: float(v) if np.isfinite(v) else None
                            for k, v in zip(cols[2:], a, strict=True)
                        },
                    )
                )
    return stats, focus


def figure(title, sub):
    fig = plt.figure(figsize=(13, 7.4), facecolor="white")
    text(
        fig,
        0.056,
        0.946,
        "UR-FALL     /     PURE AUTOENCODER     •     708 D     /     2026.12.22",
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
    ax.set_xticks([1, 5, 10, 15, 20, best, 28, len(hist)])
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


def chart_compare(stats):
    fig = figure(
        "15 支跌倒全數檢出，彎腰後起身的 adl-16 出現誤報",
        "23 支 Validation 仍判對 22 支。每支取同軌連續三窗最低分的全片峰值，除以各模型自己的門檻。",
    )
    rows = sorted(
        table(OUT / "comparison.csv"),
        key=lambda v: (int(v["label"]), float(v["new_sequence_score"])),
    )
    summary = read(OUT / "summary.json")
    ax = fig.add_axes([0.098, 0.18, 0.548, 0.56])
    ids = [r["sequence_id"] for r in rows]
    ax.set_xlim(
        -0.06,
        max(
            1.25,
            max(
                float(r[k + "_sequence_score"]) / summary[k]["threshold"]
                for k in ("four", "new")
                for r in rows
            ),
        )
        * 1.05,
    )
    ax.axvspan(0, 1, color="#eaf5f2")
    ax.axvline(1, color=ORANGE, linestyle="--", lw=1.4)
    for i, row in enumerate(rows):
        vals = [
            float(row[k + "_sequence_score"]) / summary[k]["threshold"] for k in ("four", "new")
        ]
        ax.plot(vals, [i, i], color="#bacad4", lw=1.6)
        ax.scatter(vals[0], i, edgecolor=BLUE, facecolor="white", s=33, lw=1.1, zorder=3)
        ax.scatter(
            vals[1], i, color=ORANGE if ids[i] in ("adl-16", "fall-19") else TEAL, s=22, zorder=4
        )
    ax.axhline(7.5, color=INK, alpha=0.28)
    clean(ax)
    ax.set_yticks(range(len(ids)), labels=ids)
    ax.tick_params(axis="y", labelsize=9, pad=6)
    ax.set_ylim(len(ids) - 0.45, -0.65)
    for tick in ax.get_yticklabels():
        if tick.get_text() in ("fall-19", "adl-16"):
            tick.set_color(ORANGE)
            tick.set_fontweight("bold")
    text(fig, 0.696, 0.719, "兩個改變判定的案例", 14, INK, True)
    for n, sid in enumerate(["fall-19", "adl-16"]):
        row = next(r for r in stats if r["sequence_id"] == sid)
        top = 0.636 - 0.211 * n
        text(
            fig,
            0.696,
            top,
            sid + "    /    " + ("漏報 → 檢出" if not n else "正常 → 誤報"),
            13,
            ORANGE,
            True,
        )
        text(fig, 0.696, top - 0.049, f"K3 峰值為門檻的 {row['ratio']:.3f} 倍", 11, INK)
        text(
            fig,
            0.696,
            top - 0.096,
            "事件 1.733 秒，畫面無警示" if not n else "事件與畫面警示均在 7.100 秒",
            11,
            GRAY,
        )
    text(fig, 0.696, 0.218, "門檻比值 > 1 觸發。比值並非機率。", 10, GRAY)
    text(fig, 0.055, 0.071, "空心   612 維", 11, BLUE, True)
    text(fig, 0.217, 0.071, "實心   708 維", 11, TEAL, True)
    text(fig, 0.387, 0.071, "橘色   判定改變", 11, ORANGE, True)
    text(fig, 0.58, 0.071, "各模型採用原本的 Validation 校準結果，未使用 Test。", 10, GRAY)
    return fig


def chart_cases(stats, focus):
    fig = figure(
        "跌倒與起身方向相反，兩者都可能產生高重建誤差",
        "上圖為 K3 峰值所對應末窗的肩中點速度，下圖為峰值三窗合計的重建誤差占比。",
    )
    for i, sid in enumerate(("fall-19", "adl-16")):
        left = 0.078 + i * 0.468
        ax = fig.add_axes([left, 0.385, 0.383, 0.257])
        clean(ax)
        points = [x for x in focus if x["sequence_id"] == sid]
        x = [float(v["ms"]) / 1000 for v in points]
        y = [np.nan if v["midpoint_v3"] is None else v["midpoint_v3"] for v in points]
        ax.axhline(0, color=GRAY, lw=1)
        ax.plot(x, y, "o-", color=[TEAL, ORANGE][i], lw=2, ms=4)
        ax.set_xlim(min(x) - 0.02, max(x) + 0.02)
        ax.set_ylim(-4, 4)
        ax.set_yticks([-4, -2, 0, 2, 4])
        text(fig, left, 0.731, sid + ["   /   向下移動", "   /   向上移動"][i], 15, INK, True)
        text(fig, left, 0.675, "每秒移動的參考框高度，向下為正", 10, GRAY)
        info = next(z for z in stats if z["sequence_id"] == sid)
        text(fig, left, 0.301, f"雙肩相關殘差占 {info['shoulder_share'] * 100:.2f}%", 13, INK, True)
        bx = fig.add_axes([left, 0.213, 0.383, 0.055])
        bx.axis("off")
        bx.set_xlim(0, 1)
        pos = 0.0
        for k, c in zip(
            ("pose", "body", "signed", "common_down6"), (BLUE, "#74869b", TEAL, ORANGE), strict=True
        ):
            frac = (
                info[k + "_share"]
                if k != "signed"
                else info["shoulder_share"] - info["common_down6_share"]
            )
            bx.barh(0, frac, left=pos, color=c, height=1)
            if frac >= 0.095:
                bx.text(
                    pos + frac / 2,
                    0,
                    f"{frac:.1%}",
                    color="white",
                    ha="center",
                    va="center",
                    fontsize=10,
                )
            pos += frac
    for x, k, c in zip(
        (0.078, 0.24, 0.433, 0.731),
        ("ST-GCN", "全身動態", "雙肩有號位移與速度", "雙肩共同下降"),
        (BLUE, "#74869b", TEAL, ORANGE),
        strict=True,
    ):
        text(fig, x, 0.151, "■  " + k, 11, c, True)
    text(
        fig,
        0.078,
        0.063,
        "時間軸以秒為單位。缺值依遮罩保留空白。殘差占比用於診斷，沒有額外分支或雙肩門檻。",
        11,
        GRAY,
    )
    return fig


def main():
    stats, focus = diagnostics()
    for name, rows in (("diagnostics", stats), ("focus", focus)):
        path = OUT / (name + ".csv")
        if path.exists():
            check(
                table(path)
                == [{k: "" if v is None else str(v) for k, v in row.items()} for row in rows],
                "Diagnostic mismatch",
            )
        else:
            csv_new(path, rows)
    for name, fig in [
        ("loss", chart_loss()),
        ("comparison", chart_compare(stats)),
        ("cases", chart_cases(stats, focus)),
    ]:
        with (OUT / (name + ".png")).open("xb") as f:
            fig.savefig(f, dpi=145, format="png")
        plt.close(fig)


if __name__ == "__main__":
    main()

"""Replot the frozen wide AE log, without fitting or rescoring any data."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib as mpl
from common import FONTS, LABEL, OUT, RUN, digest, write_json
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

LOG = RUN / "training-history.csv"
SHA = "e82cee506fd67a0564ad8ea11d63d78829f734393dd284d83b977ad7dbd02091"
NAVY, GREY, PAPER, RULE = "#10293B", "#425D69", "#FAFAF6", "#CCD8D7"
TEAL, RUST = "#007264", "#B74317"


def checked_log():
    frozen = json.loads((RUN / "frozen-artifacts.json").read_bytes())
    status = json.loads((RUN / "status.json").read_bytes())
    if digest(LOG) != SHA or frozen[LOG.name] != SHA:
        raise ValueError("Source run integrity failure")
    with LOG.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    epochs = [int(r["epoch"]) for r in rows]
    train = [float(r["train_loss"]) for r in rows]
    val = [float(r["val_normal_loss"]) for r in rows]
    if (
        epochs != list(range(1, 35))
        or status["epochs"] != len(rows)
        or status["training"] != "complete"
        or status["source_kind"] != "real"
        or not all(math.isfinite(v) and v >= 0 for v in train + val)
        or min(val) != status["best_val_normal_loss"]
        or val.index(min(val)) != 23
    ):
        raise ValueError("Unexpected log or checkpoint")
    return epochs, train, val, val.index(min(val))


def plot(lang, folder, data):
    epochs, train, val, best = data
    zh = lang == "zh"
    W, H = 1600, 778
    fig = Figure(figsize=(W / 100, H / 100), dpi=100, facecolor=PAPER)

    def font(bold=False, latin=False):
        path = (
            ("msjhbd.ttc" if bold else "msjh.ttc")
            if zh and not latin
            else ("segoeuib.ttf" if bold else "segoeui.ttf")
        )
        return FontProperties(fname=FONTS / path)

    def label(x, y, s, size=18, c=NAVY, bold=False, latin=False, **kw):
        fig.text(
            x / W,
            1 - y / H,
            s,
            va="center",
            fontsize=size,
            color=c,
            fontproperties=font(bold, latin),
            **kw,
        )

    def line(x, y, x2, y2, c=RULE, width=1):
        fig.add_artist(
            Line2D(
                [x / W, x2 / W],
                [1 - y / H, 1 - y2 / H],
                lw=width,
                color=c,
                solid_capstyle="round",
                transform=fig.transFigure,
            )
        )

    line(62, 46, 103, 46, TEAL, 5)
    label(122, 45, "UR-FALL     /     WIDE AUTOENCODER", 14, TEAL, True, True)
    label(62, 105, "訓練與驗證 Loss" if zh else "Training and validation loss", 35, NAVY, True)
    label(
        1535,
        105,
        ("重建誤差越低，骨架特徵重建得越好" if zh else "Lower error means a closer reconstruction"),
        17,
        GREY,
        False,
        ha="right",
    )
    line(62, 159, 1538, 159)
    ax = fig.add_axes([128 / W, (H - 626) / H, 882 / W, 383 / H], facecolor=PAPER)
    ax.set_xlim(0.5, 34.5)
    ax.set_ylim(0, 0.32)
    ax.set_yticks([i / 100 for i in range(0, 31, 5)])
    ax.set_xticks([1, 5, 10, 15, 20, 24, 30, 34])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.tick_params(length=0, pad=11, colors=GREY)
    for t in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        t.set_fontproperties(font(t.get_text() == "24", True))
        t.set_fontsize(15)
        if t.get_text() == "24":
            t.set_color(RUST)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", lw=1, color=RULE)
    ax.set_axisbelow(True)
    ax.axvline(24, lw=1.65, linestyle=(0, (4, 4)), color="#718894", zorder=1)
    ax.axhline(0, color=GREY, lw=1.3)
    label(63, 202, "MSE", 16, GREY, True, True)
    for series, color, mark, x, title in [
        (
            train,
            TEAL,
            "o",
            235,
            "訓練集（24 支日常活動）" if zh else "Training  ·  24 normal clips",
        ),
        (val, RUST, "D", 610, "驗證集（8 支日常活動）" if zh else "Validation  ·  8 normal clips"),
    ]:
        ax.plot(epochs, series, color=color, lw=3, marker=mark, ms=4.3, markeredgewidth=0)
        ax.plot(epochs[best], series[best], marker=mark, ms=12, mfc=color, mec=PAPER, mew=2.1)
        line(x, 202, x + 41, 202, color, 3.6)
        fig.add_artist(
            Line2D(
                [(x + 20.5) / W],
                [1 - 202 / H],
                marker=mark,
                ms=7,
                color=color,
                transform=fig.transFigure,
            )
        )
        label(x + 57, 202, title, 15.3, color, True)
    label(565, 703, "訓練輪次（Epoch）" if zh else "Epoch", 16, GREY, True, ha="center")
    line(1065, 201, 1065, 707)
    label(1120, 217, "選用的模型" if zh else "Selected checkpoint", 19, GREY, True)
    label(1116, 295, "第 24 輪" if zh else "Epoch 24", 39, NAVY, True)
    label(1120, 364, "正常驗證誤差最低" if zh else "Lowest validation error", 18, RUST, True)
    line(1120, 406, 1538, 406)
    label(1120, 456, "訓練 MSE" if zh else "Training MSE", 17, TEAL, True)
    label(1537, 456, f"{train[best]:.5f}", 24, TEAL, True, True, ha="right")
    label(1120, 522, "驗證 MSE" if zh else "Validation MSE", 17, RUST, True)
    label(1537, 522, f"{val[best]:.5f}", 24, RUST, True, True, ha="right")
    line(1120, 572, 1538, 572)
    label(1120, 626, "接續 10 輪未再創新低，" if zh else "No new low for 10 epochs.", 17, GREY)
    label(1120, 674, "於第 34 輪停止訓練。" if zh else "Training stopped at epoch 34.", 17, GREY)
    for ext in ("png", "pdf", "svg"):
        path = folder / f"Wide_AE_Loss_{LABEL[lang]}.{ext}"
        with path.open("xb") as stream:
            fig.savefig(
                stream,
                format=ext,
                dpi=200,
                facecolor=PAPER,
                metadata={"Creator": "UR-FALL / " + RUN.name},
            )
    fig.clear()


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--out", type=Path, default=OUT)
    folder = args.parse_args().out
    folder.mkdir(exist_ok=True, parents=True)
    data = checked_log()
    with (folder / LOG.name).open("xb") as f:
        f.write(LOG.read_bytes())
    with mpl.rc_context({"pdf.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "ur-wide-24"}):
        for lang in LABEL:
            plot(lang, folder, data)
    e, t, v, b = data
    meta = {
        "run": RUN.name,
        "sha256": SHA,
        "loss": "MSE",
        "epochs": len(e),
        "checkpoint": e[b],
        "selector": "minimum val_normal_loss",
        "train_loss": t[b],
        "val_normal_loss": v[b],
        "last_train_loss": t[-1],
        "last_val_normal_loss": v[-1],
        "smoothing": False,
    }
    write_json(folder / "loss.json", meta)
    print(meta)


if __name__ == "__main__":
    main()

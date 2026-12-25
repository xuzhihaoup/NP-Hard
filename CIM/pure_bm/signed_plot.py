"""Plot learned pre-rounding biases and actual hardware boards from JSON records."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from onehot_boards import plot
from signed_train import BASE


def bias_curves():
    plt.rcParams["font.family"] = ["DejaVu Sans", "Noto Sans CJK SC"]
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.7), facecolor="#f4f7fa")
    fig.subplots_adjust(top=0.72, left=0.07, right=0.975, bottom=0.20, wspace=0.18)
    fig.text(
        0.06,
        0.895,
        "三个独立训练的模型如何学习偏置",
        weight="bold",
        fontsize=18,
        color="#163149",
    )
    fig.text(
        0.06,
        0.806,
        "种子 17   /   每条线代表一个候选状态，纵轴为舍入前的偏置除以 Δ。底色区域为硬门控训练。",
        fontsize=11,
        color="#465c71",
    )
    for ax, (task, heading) in zip(
        axes,
        [("queens", "N 皇后"), ("graph", "三着色"), ("sudoku", "数独")],
        strict=True,
    ):
        history = json.loads((BASE / f"{task}-calibrated-17/history.json").read_text())
        values = np.array([r["bias_real"] for r in history])
        x = [0] + [r["step"] for r in history]
        ax.axvspan(1000, 1200, color="#d9ebf8")
        ax.axhspan(-0.5, 0.5, color="#d3eee6", alpha=0.52)
        for i, trace in enumerate(values.T):
            label = ["空格", "皇后"][i] if task == "queens" else str(i + 1)
            ax.plot(
                x,
                np.r_[0, trace],
                lw=1.8,
                color=plt.get_cmap("viridis")(0.12 + 0.73 * i / (len(values.T) - 1)),
                label=label,
            )
        ax.set_xlim(0, 1200)
        ax.set_xticks([0, 400, 800, 1000, 1200])
        ax.set_ylim(-2.13, 2.13)
        ax.grid(axis="y", color="#b3c7d5", alpha=0.5)
        ax.set_title(heading, loc="left", fontsize=13, color="#15324e")
        ax.tick_params(labelsize=9, colors="#3a5166", length=0, pad=6)
        for s in ax.spines.values():
            s.set_visible(False)
        if task == "queens":
            ax.legend(loc="center right", fontsize=9, frameon=False)
    fig.text(
        0.065,
        0.04,
        "绿色区间内的偏置会舍入到 0。横轴为参数更新步数，包含初始值、第 1 步和每 50 步的记录。",
        color="#405769",
        size=10,
    )
    fig.savefig(BASE / "bias.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    bias_curves()
    folder = BASE / "hardware/sudoku-calibrated-17"
    if all((folder / m / "review.json").exists() for m in ("optimization", "sampling")):
        plot(folder, "离散 BM  /  数独真机最低能量候选")

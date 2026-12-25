"""Plot actual minimum-energy readouts. Missing cells stay empty."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from hardware import ROOT, ONEHOT, MODES
from cases import CONFIRM


def plot(out=None, title_text="9×9 数独  /  完整 one-hot 真机推理"):
    if out is None:
        out = ROOT / ONEHOT
    with np.load(CONFIRM) as z:
        boards = {
            f"test-{i}": given
            for i, given in zip(z["indices"], z["given"], strict=True)
        }
    plt.rcParams["font.family"] = ["DejaVu Sans", "Noto Sans CJK SC"]
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 11.8), facecolor="#f4f7fa")
    fig.subplots_adjust(
        left=0.055, right=0.945, top=0.83, bottom=0.05, hspace=0.17, wspace=0.15
    )
    fig.text(
        0.055,
        0.951,
        title_text,
        size=21,
        color="#142d44",
        weight="bold",
    )
    fig.text(
        0.055,
        0.916,
        "每题单独取最低整数能量行，保留原始读出。红色仅标出同组重复数字。",
        size=12,
        color="#405769",
    )
    for idx, (title, bg, fg) in enumerate(
        [
            ("固定线索", "#dce6ef", "#133047"),
            ("真机填入", "#ffffff", "#096e86"),
            ("冲突格", "#ffdfda", "#ba3329"),
            ("漏选格", "#ffebbc", "#8a5700"),
        ]
    ):
        left = 0.055 + 0.204 * idx
        fig.add_artist(
            Rectangle(
                (left, 0.878),
                0.018,
                0.016,
                facecolor=bg,
                edgecolor="#a2afba",
                lw=0.7,
                transform=fig.transFigure,
            )
        )
        fig.text(left + 0.026, 0.886, title, color=fg, va="center", size=11)
    for r, mode in enumerate(MODES):
        report = json.loads((out / mode / "review.json").read_text())
        for col, b in enumerate(report["blocks"]):
            ax = axes[r, col]
            ax.set(xlim=(0, 9), ylim=(9, 0), aspect="equal")
            ax.axis("off")
            given = boards[b["name"]]
            conflicts = {i for pair in b["selected_conflicting_pairs"] for i in pair}
            label = "优化" if mode == "optimization" else "采样"
            ax.text(
                0,
                -0.34,
                f"{label}  ·  {b['name'][5:]}",
                color="#15354e",
                weight="bold",
                fontsize=14,
                va="center",
            )
            ax.text(
                9,
                -0.34,
                f"{len(b['selected_conflicting_pairs'])} 对冲突   {b['selected_missing']} 格漏选"
                + (
                    f"   {b['selected_multiple']} 格多选"
                    if b.get("selected_multiple")
                    else ""
                ),
                ha="right",
                va="center",
                color="#42596d",
                fontsize=11,
            )
            for i, digit in enumerate(b["selected_partial_assignment"]):
                y, x = divmod(i, 9)
                bg, fg = (
                    ("#dce6ef", "#133047") if given[i] >= 0 else ("white", "#096e86")
                )
                if i in conflicts:
                    bg, fg = "#ffdfda", "#ba3329"
                if digit < 0:
                    bg, fg = "#ffebbc", "#8a5700"
                ax.add_patch(Rectangle((x, y), 1, 1, facecolor=bg, edgecolor="none"))
                ax.text(
                    x + 0.5,
                    y + 0.51,
                    str(digit + 1) if digit >= 0 else "–",
                    ha="center",
                    va="center",
                    color=fg,
                    weight="bold" if given[i] >= 0 or i in conflicts else "normal",
                    fontsize=16,
                )
            for i in range(10):
                color, lw = ("#263f56", 1.6) if i % 3 == 0 else ("#afbfcc", 0.58)
                ax.plot([0, 9], [i, i], lw=lw, color=color, clip_on=False)
                ax.plot([i, i], [0, 9], lw=lw, color=color, clip_on=False)
    fig.savefig(out / "boards.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot()

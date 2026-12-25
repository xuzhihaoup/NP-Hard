"""Summarize the two different measurements without treating an edge as a solved instance."""

import sys
from pathlib import Path
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def plot(root):
    data = json.loads((root / "verified.json").read_text())["summary"]
    for font in (
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Microsoft YaHei",
        "PingFang SC",
    ):
        if font in font_manager.get_font_names():
            plt.rcParams["font.family"] = font
            break
    plt.rcParams.update(
        {"font.size": 11, "text.color": "#162C42", "axes.edgecolor": "#DAE2EB"}
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.70, bottom=0.235, wspace=0.24)
    fig.text(
        0.045,
        0.884,
        "统一 G17    /    学对约束后，能否找到完整解？",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.045,
        0.79,
        "独立确认集    ·    图着色 60 张图，数独 100 道题    ·    三个种子分别训练    ·    本地推理",
        color="#506883",
    )
    for ax, task, title in zip(
        axes, ["color", "sudoku"], ["图着色", "9×9 数独"], strict=True
    ):
        sims = [
            data[f"relations/{task}/balanced_bm/confirm/{solver}"]["counts"]
            for solver in ("gibbs", "exchange")
        ]
        n = sims[0]["n"]
        stats = [sims[0]["exact"], sims[0]["solved"], sims[1]["solved"]]
        bars = ax.bar(
            np.arange(3),
            np.array(stats) / n,
            0.65,
            color=["#365679", "#BB5428", "#087769"],
        )
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E3EAF0")
        ax.set_ylim(0, 1.20)
        ax.set_yticks(np.arange(0, 1.01, 0.25), ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xticks(range(3), ["约束图完全正确", "逐位 Gibbs 解出", "交换搜索解出"])
        ax.tick_params(length=0, pad=6, colors="#3F5466")
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.bar_label(bars, labels=[f"{s}/{n}" for s in stats], padding=4, fontsize=12)
    fig.text(
        0.045,
        0.06,
        "第一列要求全部互斥边零错分。其余两列按完整合法解计分，使用相同权重和不同搜索预算。",
        color="#506883",
    )
    fig.savefig(root / "confirm.png", dpi=132)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/relations"))

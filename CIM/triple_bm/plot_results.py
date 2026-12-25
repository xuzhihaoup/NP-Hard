"""Plot exactly what the raw batches and local score files say."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import numpy as np

from energy import OUT
from data import TASKS, SIZES


def counts(path, task):
    cases = json.loads(path.read_text())["cases"]
    return [
        sum(x["valid"] for x in cases if x["task"] == task and x["n"] == n)
        for n in SIZES
    ]


def main():
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    ink, gray, teal, blue, red = "#102E44", "#4B6479", "#007564", "#4572A3", "#BC5225"
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": ink,
            "xtick.color": gray,
            "ytick.color": gray,
            "axes.labelcolor": gray,
        }
    )
    dev = json.loads((OUT / "kaiwu500/review.json").read_text())
    labels = ["Positive 1-in-3 SAT", "超图二着色"]
    fig = plt.figure(figsize=(13.6, 8.7), facecolor="white")
    gs = fig.add_gridspec(
        2,
        2,
        left=0.143,
        right=0.963,
        bottom=0.141,
        top=0.807,
        height_ratios=[1.45, 0.86],
        hspace=0.62,
        wspace=0.22,
    )
    a, b, c = (
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, :]),
    )
    fig.text(
        0.055,
        0.933,
        "同一套三元组能量模型    /    从小规模训练到 960 变量真机求解",
        size=21,
        weight="bold",
    )
    fig.text(
        0.055,
        0.889,
        "独立训练    ·    每项 10 道有解题    ·    每题只按能量选一行    ·    全部约束满足才计成功",
        size=12,
        color=gray,
    )
    for ax in (a, b, c):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
    for ax in (a, b):
        ax.grid(axis="y", color="#DFE7EF")
        ax.set_ylim(0, 12.5)
        ax.set_yticks(list(range(0, 11, 2)), [f"{10 * i}%" for i in range(0, 11, 2)])
    a.set_title("960 变量，整题成功率", loc="left", weight="bold", pad=18, color=ink)
    for offset, metric, color, lab in [
        (-0.18, "solved", teal, "真机 CIM"),
        (0.18, "local_solved", blue, "本地 Gibbs"),
    ]:
        ys = [dev["summary"][t][metric] for t in TASKS]
        bars = a.bar(np.arange(2) + offset, ys, width=0.32, color=color, label=lab)
        a.bar_label(bars, labels=[f"{v}/10" for v in ys], padding=3)
    a.set_xticks([0, 1], labels)
    a.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    b.set_title(
        "本地 Gibbs，加大预算前后的 1-in-3",
        loc="left",
        weight="bold",
        pad=18,
        color=ink,
    )
    for budget, color, title in [
        ("80x3200", blue, "80 链 × 3,200"),
        ("20x800", red, "20 链 × 800"),
    ]:
        ys = counts(OUT / f"local-A-17-{budget}.json", "exact1")
        b.plot(
            range(len(SIZES)),
            ys,
            color=color,
            marker="o",
            linewidth=2.2,
            markersize=6,
            label=title,
        )
    b.set_xticks(range(len(SIZES)), [str(n) for n in SIZES])
    b.set_xlabel("变量数")
    b.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    c.set_title(
        "真机原始读出   /   每格显示 500 行中满足全部约束的行数",
        pad=14,
        loc="left",
        weight="bold",
        color=ink,
    )
    c.set_xlim(-0.5, 9.5)
    c.set_ylim(1.5, -0.5)
    c.set_xticks(range(10), [f"{j:02d}" for j in range(10)])
    c.set_yticks([0, 1], labels)
    for i, t in enumerate(TASKS):
        for j, r in enumerate(x for x in dev["cases"] if x["task"] == t):
            v = r["valid_rows"]
            c.add_patch(
                Rectangle(
                    (j - 0.48, i - 0.46),
                    0.96,
                    0.92,
                    fc=teal if v else "#EDF2F6",
                    alpha=0.16 + 0.84 * (v / 500) ** 0.5 if v else 1,
                )
            )
            c.text(
                j,
                i,
                str(v),
                ha="center",
                va="center",
                size=13,
                color="white" if v >= 180 else ink,
            )
    for k in (3.5, 6.5):
        c.axvline(k, lw=1, color="#A5BAC8")
    for x, label in [
        (1.5, "两项共用三元组"),
        (5, "度 3，各任务独立出题"),
        (8, "度 6，各任务独立出题"),
    ]:
        c.text(x, 1.94, label, ha="center", va="center", color=gray, size=10.5)
    fig.text(
        0.055,
        0.021,
        "度数表示一个变量出现的次数。训练规模为 6、9、12、15。图中本地评估使用首个推理种子，五次重跑统计见报告。",
        color=gray,
        size=10,
    )
    fig.savefig(OUT / "comparison.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()

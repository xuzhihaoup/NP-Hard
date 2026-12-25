"""Comparison of the fixed integer BM on held-out graph families."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

from model import OUT
from instances import TASKS


def main():
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.is_file():
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    ink = "#142F47"
    gray = "#506682"
    colors = ["#3266A0", "#B24B32", "#007766", "#7952A0"]
    plt.rcParams.update(
        {
            "text.color": ink,
            "axes.labelcolor": gray,
            "xtick.color": gray,
            "ytick.color": ink,
            "font.size": 11,
            "axes.unicode_minus": False,
        }
    )
    fig = plt.figure(figsize=(12.4, 8.8), facecolor="white")
    grid = fig.add_gridspec(
        2, 1, left=0.18, right=0.955, bottom=0.095, top=0.808, hspace=0.58
    )
    a, b = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    fig.text(
        0.055,
        0.931,
        "四种图优化任务   /   从 6–12 个节点训练到 960 个节点推理",
        size=20,
        weight="bold",
    )
    fig.text(
        0.055,
        0.886,
        "同一套模型结构，权重分别学习。冻结参数后使用本地单比特 Gibbs，80 条链，每链 3,200 次扫描。",
        size=11.6,
        color=gray,
    )
    data = json.loads((OUT / "checks.json").read_text())["designs"][
        "integer-17-80x3200"
    ]
    tasks = ["最大独立集", "最大割", "最大团", "最小顶点覆盖"]
    for ax in a, b:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.set_yticks(np.arange(4), tasks, fontsize=12.5)
        ax.set_ylim(3.5, -0.5)
    a.set_title("达到已知最优值的题数", loc="left", pad=15, weight="bold", color=ink)
    sizes = [16, 48, 192, 480, 960]
    a.set_xlim(-0.5, len(sizes) - 0.5)
    a.set_xticks(range(len(sizes)), [f"{n} 节点" for n in sizes])
    for i, t in enumerate(TASKS):
        for j, n in enumerate(sizes):
            r = data[t][str(n)]
            fraction = r["solved"] / r["total"]
            a.add_patch(
                plt.Rectangle(
                    (j - 0.49, i - 0.46),
                    0.98,
                    0.92,
                    color=colors[i],
                    alpha=0.12 + 0.83 * fraction**3,
                    lw=0,
                )
            )
            a.text(
                j,
                i,
                f"{r['solved']} / {r['total']}",
                color="white" if fraction >= 0.88 else ink,
                ha="center",
                va="center",
                fontsize=13,
            )
    b.set_title(
        "960 节点按图分组    /    12 张分块图较易，另 8 张随机图更难",
        loc="left",
        pad=15,
        weight="bold",
        color=ink,
    )
    b.set_xlim(-0.5, 2.5)
    b.set_xticks(range(3), ["分块图", "随机带状图", "随机带状图的稠密版本"])
    for i, t in enumerate(TASKS):
        for j, (key, count) in enumerate(
            [("block960", 12), ("band_sparse960", 4), ("band_dense960", 4)]
        ):
            k = data[t][key]
            b.add_patch(
                plt.Rectangle(
                    (j - 0.49, i - 0.46),
                    0.98,
                    0.92,
                    color=colors[i],
                    alpha=0.09 + 0.86 * k / count,
                    lw=0,
                )
            )
            b.text(
                j,
                i,
                f"{k} / {count}",
                color="white" if k / count > 0.6 else ink,
                ha="center",
                va="center",
                fontsize=13,
            )
    fig.text(
        0.055,
        0.019,
        "16 节点使用一般随机图。更大尺寸每档 20 张有最优值的图。另 24 张未核定最优值的一般随机图不计入命中率。",
        color=gray,
        size=10.4,
    )
    fig.savefig(OUT / "extrapolation.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()

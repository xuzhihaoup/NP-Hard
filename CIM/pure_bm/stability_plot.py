"""Plot all 20 measured batches from the local audit JSON, grouped by requested row count."""

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np

from stability import OUT, COUNTS


def plot():
    data = json.loads((OUT / "summary.json").read_text())
    rows = sorted(data["jobs"], key=lambda r: (r["requested_rows"], r["repeat"]))
    if len(rows) != 20:
        raise ValueError("need all 20 jobs")
    plt.rcParams["font.family"] = ["DejaVu Sans", "Noto Sans CJK SC"]
    fig = plt.figure(figsize=(12.2, 9.5), facecolor="#f7f9fb")
    fig.text(
        0.062,
        0.947,
        "30 皇后  /  1000 bit 真机采样稳定性",
        weight="bold",
        size=20,
        color="#15364a",
    )
    fig.text(
        0.063,
        0.907,
        "同一张 901 阶矩阵，固定 3 个皇后。每档 5 次新提交，重复编号按各自的提交顺序排列。",
        size=11.8,
        color="#405a70",
    )
    ink = "#18394f"

    def heat(ax, title, metric, fmt, high, palette):
        values = np.array([r[metric] for r in rows]).reshape(4, 5)
        cmap = LinearSegmentedColormap.from_list("custom", palette)
        ax.imshow(values, vmin=0, vmax=high, cmap=cmap, aspect="auto")
        for i in range(4):
            for j in range(5):
                v = values[i, j]
                ax.text(
                    j,
                    i,
                    format(v, fmt),
                    va="center",
                    ha="center",
                    fontsize=12,
                    color="white" if v > high * 0.61 else ink,
                    weight="bold",
                )
        ax.set_title(title, loc="left", fontsize=13, color=ink, pad=10, weight="bold")
        ax.set_xticks(np.arange(5), [f"第 {i} 次" for i in range(1, 6)])
        ax.set_yticks(np.arange(4), [f"{n:,} 行" for n in COUNTS])
        ax.set_xticks(np.arange(-0.5, 5), minor=True)
        ax.set_yticks(np.arange(-0.5, 4), minor=True)
        ax.grid(which="minor", color="white", linewidth=2.5)
        ax.tick_params(which="both", length=0, pad=6, labelsize=10, colors="#405a70")
        for spine in ax.spines.values():
            spine.set_visible(False)

    heat(
        fig.add_axes([0.09, 0.57, 0.378, 0.26]),
        "合法终局占全部返回行的比例",
        "legal_rate",
        ".2%",
        max(0.01, max(r["legal_rate"] for r in rows)),
        ["#e3f1f3", "#75c5b4", "#056254"],
    )
    heat(
        fig.add_axes([0.58, 0.57, 0.378, 0.26]),
        "每次提交的皇后数量中位数",
        "median_queens",
        "g",
        max(30, max(r["median_queens"] for r in rows)),
        ["#e9f1fa", "#8eb6df", "#234c87"],
    )
    ax = fig.add_axes([0.09, 0.135, 0.868, 0.31])
    xx = np.arange(len(rows)) + np.repeat(np.arange(4), 5) * 0.6
    bottom = np.zeros(len(rows))
    for low, high, name, color in [
        (3, 3, "仅 3 个线索", "#b94d40"),
        (4, 15, "4～15 个", "#e59855"),
        (16, 27, "16～27 个", "#f2cd81"),
        (28, 29, "28～29 个", "#6398c6"),
        (30, 30, "30 个", "#097d70"),
        (31, 900, "超过 30 个", "#5e516c"),
    ]:
        h = np.array(
            [
                sum(v for k, v in r["count_hist"].items() if low <= int(k) <= high)
                / r["aligned"]
                for r in rows
            ]
        )
        ax.bar(xx, h, bottom=bottom, width=0.86, label=name, color=color, zorder=2)
        bottom += h
    np.testing.assert_allclose(bottom, 1)
    ax.set_title(
        "皇后数量分布  /  每根柱对应一次提交，仅统计参考位对齐的行",
        loc="left",
        size=13,
        pad=12,
        weight="bold",
        color=ink,
    )
    ax.set_ylim(0, 1.01)
    ax.set_xlim(-0.6, xx[-1] + 0.6)
    ax.set_xticks(xx[2::5], [f"{n:,} 行" for n in COUNTS])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.tick_params(length=0, pad=6, colors="#405a70")
    ax.grid(axis="y", color="#dce4eb")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(
        ncol=6,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.09,
        0.025,
        "皇后数包含给定的 3 个线索。放满 30 个且不存在攻击对，才计作合法终局。",
        fontsize=10,
        color="#445e72",
    )
    fig.savefig(OUT / "stability.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot()

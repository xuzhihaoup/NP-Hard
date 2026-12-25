"""Exact-hit rates and per-instance scores for the 500-row experiment."""

from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import numpy as np
from sample500 import OUT, TASKS


def plot():
    report = json.loads((OUT / "review.json").read_text())
    data = report["summary"]
    assert all(
        r["prefix_rows"] == 500 and r["prefix_pick"] == r["picked"]
        for r in report["cases"]
    )
    rows = {r["job"]: r for r in report["cases"]}
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    ink, gray, teal, blue = "#162E47", "#486581", "#007B6A", "#486FA4"
    labels = ["最大割", "最大独立集", "最大团", "最小顶点覆盖"]
    plt.rcParams.update(
        {"text.color": ink, "xtick.color": ink, "ytick.color": gray, "font.size": 11}
    )
    fig = plt.figure(figsize=(13, 8.7), facecolor="white")
    spec = fig.add_gridspec(
        2,
        1,
        left=0.135,
        right=0.961,
        top=0.80,
        bottom=0.115,
        hspace=0.58,
        height_ratios=[1.18, 1],
    )
    a, b = fig.add_subplot(spec[0]), fig.add_subplot(spec[1])
    fig.text(
        0.05,
        0.93,
        "960 节点图优化   /   达到全局最优值的成功率",
        size=21,
        weight="bold",
    )
    fig.text(
        0.05,
        0.884,
        "同一批 10 张图 × 4 个任务   ·   CIM 每次采样 500 行   ·   本地 Gibbs 每题 80 条链，每链 3,200 次扫描",
        color=gray,
        size=12,
    )
    for ax in a, b:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    a.grid(axis="y", color="#DFE7ED")
    a.set_axisbelow(True)
    a.set_ylim(0, 110)
    a.set_yticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    a.set_xticks(range(5), labels + ["合计"])
    for off, key, color, title in [
        (-0.17, "prefix_optimal", teal, "开物 CIM"),
        (0.17, "local_optimal", blue, "本地 Gibbs"),
    ]:
        vals = [100 * data[t][key] / data[t]["total"] for t in (*TASKS, "all")]
        bars = a.bar(np.arange(5) + off, vals, width=0.30, color=color, label=title)
        a.bar_label(bars, labels=[f"{v:g}%" for v in vals], padding=3)
    a.axvline(3.5, color="#CCD7DF", lw=1, ls="--")
    a.legend(loc="upper right", bbox_to_anchor=(1, 1.23), ncol=2, frameon=False)
    b.set_title(
        "各张图中，500 行有多少行达到全局最优？",
        loc="left",
        pad=18,
        weight="bold",
        color=ink,
    )
    b.set_xlim(-0.5, 9.5)
    b.set_ylim(3.5, -0.5)
    b.set_xticks(
        range(10),
        [f"分块 {i}" for i in range(1, 7)] + ["稀疏 1", "稀疏 2", "稠密 1", "稠密 2"],
    )
    b.set_yticks(range(4), labels, color=ink)
    for r, t in enumerate(TASKS):
        for col in range(10):
            item = rows[f"g{col + 1:02d}_{t}"]
            v = item["prefix_optimal_rows"]
            opacity = (0.22 + 0.75 * (v / 500) ** 0.5) if v else 1
            b.add_patch(
                Rectangle(
                    (col - 0.485, r - 0.46),
                    0.97,
                    0.92,
                    fc=teal if v else "#EFF3F6",
                    alpha=opacity,
                )
            )
            b.text(
                col,
                r,
                str(v),
                ha="center",
                va="center",
                color="white" if v and opacity > 0.62 else ink,
                size=12,
            )
    for col in [5.5, 7.5]:
        b.axvline(col, color="#A4B8C6", lw=0.9)
    fig.text(
        0.052,
        0.035,
        "上图每个任务每张图只计一次。下图保留重复行，0 表示该次的 500 个候选都没有达到最优。",
        fontsize=10.5,
        color=gray,
    )
    fig.savefig(OUT / "success.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    plot()

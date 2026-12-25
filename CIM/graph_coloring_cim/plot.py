"""Generate local plots from the verified experiment and the seed-17 distribution audit."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np


def canvas(title, subtitle):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.9))
    fig.subplots_adjust(left=0.068, right=0.978, top=0.690, bottom=0.19, wspace=0.21)
    fig.text(0.038, 0.887, title, fontsize=19, weight="bold")
    fig.text(0.038, 0.803, subtitle, fontsize=11, color="#435774")
    for a, label in zip(ax, ["标准三着色", "多类型约束"], strict=True):
        a.set_title(label, loc="left", fontsize=13, pad=9)
        a.spines[["left", "top", "right"]].set_visible(False)
        a.set_axisbelow(True)
        a.grid(axis="y", color="#E0E7EF")
        a.tick_params(length=0, pad=6, colors="#435774")
        a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    return fig, ax


def save(fig, axes, path):
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.985, 0.969),
        frameon=False,
        ncol=3,
    )
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(root):
    plt.rcParams.update(
        {"font.size": 11, "text.color": "#17273F", "axes.edgecolor": "#D2DBE7"}
    )
    for font in (
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Microsoft YaHei",
        "PingFang SC",
    ):
        if font in font_manager.get_font_names():
            plt.rcParams["font.family"] = font
            break
    tasks = ["standard", "typed"]
    colors = ["#076CBE", "#BC4B21", "#15816E"]
    summary = json.loads((root / "verified.json").read_text())
    fig, axes = canvas(
        "小图训练后的大图求解率",
        "分档能量模型   ·   本地 20 链退火 Gibbs   ·   每柱 20 张图 × 3 个种子   ·   柱顶数字为 60 次中解出的次数",
    )
    for a, task in zip(axes, tasks, strict=True):
        ns = [50, 100, 200, 250]
        for d, color in zip((3, 4, 5), colors, strict=True):
            groups = [summary[task]["groups"][f"gate/n{n}/d{d}"] for n in ns]
            bars = a.bar(
                np.arange(len(ns)) + (d - 4) * 0.25,
                [r["solved"] / r["total"] for r in groups],
                0.228,
                label=f"平均度 {d}",
                color=color,
            )
            a.bar_label(
                bars, labels=[str(r["solved"]) for r in groups], padding=3, fontsize=10
            )
        a.set_xticks(np.arange(len(ns)), ns)
        a.set_xlabel("节点数")
        a.set_ylim(0, 1.13)
    save(fig, axes, root / "scaling.png")
    fig, axes = canvas(
        "8 节点图的精确分布与采样频率",
        "原始浮点能量   ·   温度 1   ·   种子 17   ·   每种预热设置保留 128,000 个样本   ·   逐一列出所有合法解",
    )
    for a, task in zip(axes, tasks, strict=True):
        data = np.load(root / f"{task}-17/audit.npz")
        mask = data["legal"]
        ticks = np.arange(mask.sum() + 1)
        for j, (key, label) in enumerate(
            [
                ("raw_exact", "精确概率"),
                ("raw_empirical", "预热 200"),
                ("long_empirical", "预热 20,000"),
            ]
        ):
            p = data[key]
            a.bar(
                ticks + (j - 1) * 0.265,
                np.r_[p[mask], p[~mask].sum()],
                0.25,
                label=label,
                color=colors[j],
            )
        a.set_xticks(ticks, [f"S{i + 1}" for i in ticks[:-1]] + ["违规合计"])
        a.set_ylim(0, 0.30)
        a.set_xlabel("合法状态编号按列举顺序排列")
    save(fig, axes, root / "distribution.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    main(p.parse_args().root)

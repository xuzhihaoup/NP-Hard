"""Plot matched 8-queen Fourier-S5 runs from their saved audits and inference records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    steps = [200, 400, 600, 800, 1000]
    seeds = (17, 29, 43)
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
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.8))
    fig.subplots_adjust(left=0.058, right=0.97, bottom=0.22, top=0.72, wspace=0.32)
    fig.text(
        0.035, 0.885, "8 皇后   /   Fourier-S5 + Centered RBM", size=19, weight="bold"
    )
    fig.text(
        0.035,
        0.045,
        "仅用 8 阶训练   ·   每个点汇总 3 个训练种子   ·   每个种子使用相同的 384 次退火测试   ·   每题 20 条链",
        size=10,
        color="#435774",
    )
    puzzle_hashes = set()
    for code, label, color in (
        ("gray", "格雷码", "#076CBE"),
        ("binary", "普通二进制", "#BC4B21"),
    ):
        points = []
        for step in steps:
            rows = []
            for seed in seeds:
                run = args.root / f"n8-{code}-{seed}"
                base = run if step == steps[-1] else run / f"at{step}"
                audit = read(base / "audit-n8.json")
                result = read(
                    (run / "test" if base == run else base) / "n8/results.json"
                )
                protocol = result["protocol"]
                puzzle_hashes.add(protocol["puzzle_sha256"])
                if (
                    audit["checkpoint_sha256"] != protocol["checkpoint_sha256"]
                    or audit["step"] != step
                    or audit["variant"] != "fourier-centered"
                    or result["seed"] != seed
                    or result["encoding"] != code
                    or result["train_sizes"] != [8]
                    or protocol["chains"] != 20
                    or protocol["sweeps"] != 100
                    or result["summary"]["total"] != 384
                ):
                    raise ValueError(f"unmatched audit and evaluation in {base}")
                rows.append(
                    [
                        audit["legal_probability_mass"],
                        audit["only_legal_ground_states"],
                        result["summary"]["solved"] / 384,
                    ]
                )
            mass, legal, solved = np.asarray(rows).mean(0)
            points.append([mass, round(legal * len(seeds)), solved])
        for ax, series in zip(axes, np.asarray(points).T, strict=True):
            if ax is axes[1]:
                offset = -32 if code == "gray" else 32
                ax.bar(np.asarray(steps) + offset, series, 58, color=color, zorder=3)
                continue
            ax.plot(
                steps,
                series,
                label=label,
                marker="o" if code == "gray" else "s",
                lw=2.3,
                markersize=6,
                color=color,
                zorder=3,
            )
    if len(puzzle_hashes) != 1:
        raise ValueError("puzzle lists differ")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.972, 0.967),
        frameon=False,
        ncol=2,
    )
    for ax, title in zip(
        axes,
        (
            "合法棋盘的精确概率总和  (T = 1)",
            "全局最低点合法的种子数",
            "退火 Gibbs 求解率",
        ),
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=13, pad=14)
        ax.set_xticks(steps)
        ax.set_xlabel("训练轮数")
        ax.grid(axis="y", color="#E1E8EF")
        ax.tick_params(length=0, pad=6, colors="#435774")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_ylim(bottom=0)
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes[1].set_yticks(range(4))
    axes[1].set_ylim(0, 3)
    axes[2].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    fig.savefig(args.root / "n8-comparison.png", dpi=150)


if __name__ == "__main__":
    main()

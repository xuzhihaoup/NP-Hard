"""Plot actual per-puzzle outcomes and saved discrete forward weights."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np


ROOT = Path(__file__).resolve().parent / "outputs/bit-bm-v1"
DEST = ROOT / "multilevel"
MODELS = [
    "sudoku-17",
    "ml2-1000-sudoku-17",
    "bin4-1000-sudoku-17",
    "ml4-1000-sudoku-17",
]
NAVY, TEAL, GRAY, ORANGE = "#173456", "#00796E", "#5B728A", "#C26425"


def load(name, dataset, budget):
    return json.loads((DEST / name / f"{dataset}-{budget}.json").read_text())["cases"]


def scores(dataset, budget):
    baseline = {row["index"]: row["valid"] for row in load(MODELS[0], dataset, budget)}
    final = {row["index"]: row["valid"] for row in load(MODELS[-1], dataset, budget)}
    assert baseline.keys() == final.keys()
    counts = [
        sum(baseline[i] == old and final[i] == new for i in baseline)
        for old, new in ((1, 1), (1, 0), (0, 1), (0, 0))
    ]
    return dict(
        both=counts[0], original_only=counts[1], new_only=counts[2], neither=counts[3]
    )


def main():
    paired = {
        f"{data}-{budget}": scores(data, budget)
        for data in ("confirm100", "independent1000")
        for budget in ("20x800", "80x3200")
    }
    (DEST / "paired.json").write_text(json.dumps(paired, indent=2))
    print(paired)
    family = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if family.exists():
        plt.rcParams["font.family"] = FontProperties(fname=family).get_name()
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": NAVY,
            "axes.labelcolor": GRAY,
            "xtick.color": NAVY,
            "ytick.color": GRAY,
            "axes.unicode_minus": False,
        }
    )
    fig = plt.figure(figsize=(12, 7.8), facecolor="white")
    spec = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.12, 1],
        width_ratios=[1.35, 1],
        left=0.075,
        right=0.966,
        top=0.82,
        bottom=0.095,
        hspace=0.61,
        wspace=0.24,
    )
    a, b, c = (
        fig.add_subplot(spec[0, 0]),
        fig.add_subplot(spec[0, 1]),
        fig.add_subplot(spec[1, :]),
    )
    fig.text(
        0.055,
        0.936,
        "9 × 9 数独   /   离散耦合与单比特退火",
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.056,
        0.892,
        "训练种子 17    ·    上图使用第 1,000 步权重    ·    解题率按完整合法终盘统计",
        color=GRAY,
        fontsize=11.5,
    )
    for ax in (a, b, c):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", color="#DFE7EF", linewidth=0.9)
        ax.set_axisbelow(True)
    for ax, dataset, subset, labels, title in [
        (
            a,
            "confirm100",
            MODELS,
            ["原模型", "仅扩耦合", "仅扩偏置", "两者都扩"],
            "同一批 100 道题",
        ),
        (
            b,
            "independent1000",
            [MODELS[0], MODELS[-1]],
            ["原模型", "两者都扩"],
            "另 1,000 道题",
        ),
    ]:
        for k, (budget, color) in enumerate((("20x800", "#88A9CC"), ("80x3200", TEAL))):
            rows = [load(m, dataset, budget) for m in subset]
            vals = [100 * sum(t["valid"] for t in r) / len(r) for r in rows]
            bars = ax.bar(
                np.arange(len(vals)) + (k - 0.5) * 0.33,
                vals,
                width=0.29,
                color=color,
                label=budget.replace("x", " 链 × ") + " 次扫描",
            )
            ax.bar_label(bars, labels=[f"{v:g}%" for v in vals], padding=3, fontsize=11)
        ax.set_xticks(np.arange(len(subset)), labels)
        ax.set_ylim(0, 50)
        ax.set_yticks([0, 10, 20, 30, 40, 50], [f"{v}%" for v in range(0, 51, 10)])
        ax.set_title(title, loc="left", pad=12, color=NAVY, weight="bold", fontsize=14)
    a.legend(
        loc="upper right",
        frameon=False,
        ncol=2,
        bbox_to_anchor=(1.03, 1.22),
        fontsize=9.5,
        handlelength=1,
        columnspacing=1,
    )
    hist = json.loads((ROOT / "ml4-3000-sudoku-17/history.json").read_text())
    steps = np.array([t["step"] for t in hist])
    h = np.array([t["group_histogram_after"] for t in hist])
    c.set_title(
        "同时扩展耦合和偏置后，各档位的关系数量",
        loc="left",
        pad=16,
        color=NAVY,
        fontsize=14,
        weight="bold",
    )
    c.plot(steps, h[:, 7], color=TEAL, linewidth=2.5, label="强度 7")
    c.plot(
        steps, h[:, 1:7].sum(1), color=ORANGE, linewidth=2.2, label="强度 1 至 6 合计"
    )
    c.set_yscale("symlog", linthresh=1)
    c.set_yticks([0, 1, 5, 28, 100, 728], [0, 1, 5, 28, 100, 728])
    c.set_xlim(0, 3100)
    c.set_ylim(-0.06, 880)
    c.set_xlabel("训练步数", labelpad=8)
    c.legend(loc="upper right", bbox_to_anchor=(1, 1.25), frameon=False, ncol=2)
    c.axvline(1000, color=GRAY, linestyle="--", linewidth=1.1)
    c.text(
        1040,
        128,
        "第 1,000 步仅剩 28 组非零关系，强度均为 7",
        color=NAVY,
        fontsize=10.3,
    )
    c.text(2230, 0.36, "第 3,000 步多出 11 组弱耦合", color=ORANGE, fontsize=10.3)
    fig.savefig(DEST / "comparison.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()

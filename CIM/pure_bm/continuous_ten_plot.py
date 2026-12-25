"""Draw the ten actual minimum-energy candidates, preserving every activated bit."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

from continuous_ten import ROOT, SAMPLE_ROOT


def plot(sampling=False):
    out = SAMPLE_ROOT if sampling else ROOT
    report = json.loads((out / "review.json").read_text())
    summary = report["summary"]
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    ink, slate, green, red = "#11304A", "#485F77", "#007464", "#AF3534"
    bg = "#F4F7FB"
    palette = [
        ("#DDE7F2", ink, "固定线索"),
        ("#FFFFFF", green, "真机填入"),
        ("#FFE6A4", "#895600", "漏填"),
        ("#E5D7FF", "#6036AC", "多选"),
        ("#FFD6D0", red, "重复数字"),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(17, 9.3), facecolor=bg)
    fig.subplots_adjust(
        left=0.033, right=0.967, top=0.812, bottom=0.108, wspace=0.126, hspace=0.325
    )
    fig.text(
        0.033,
        0.935,
        "9 × 9 数独    /    第 400 步模型，真机采样 2,000 行"
        if sampling
        else "9 × 9 数独    /    第 400 步模型的真机推理",
        size=23,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.967,
        0.935,
        f"解出  {summary['solved']} / 10  题",
        ha="right",
        size=22,
        color=green,
        weight="bold",
    )
    fig.text(
        0.033,
        0.886,
        "每列共用一次开物采样任务，各题独立取整数能量最低的首个候选。"
        if sampling
        else "每列共用一次开物优化任务，各题独立取整数能量最低的首个候选。",
        size=13,
        color=slate,
    )
    for k, (back, front, label) in enumerate(palette):
        lx = 0.547 + k * 0.086
        fig.add_artist(
            Rectangle(
                (lx, 0.882),
                0.012,
                0.021,
                transform=fig.transFigure,
                facecolor=back,
                edgecolor="#AFBECF",
                lw=0.8,
            )
        )
        fig.text(lx + 0.017, 0.892, label, color=front, va="center", size=11)
    for ax, row in zip(axes.T.flat, report["cases"], strict=True):
        ax.set(xlim=(0, 9), ylim=(9, 0), aspect="equal")
        ax.axis("off")
        ax.text(
            0,
            -0.48,
            f"#{row['index']}",
            va="center",
            fontsize=14,
            weight="bold",
            color=ink,
        )
        label = "解出" if row["valid"] else "未解出"
        ax.text(
            9,
            -0.48,
            label,
            ha="right",
            va="center",
            size=12,
            color=green if row["valid"] else red,
            weight="bold",
        )
        clashes = {a for u, v, _ in row["conflicts"] for a in (u, v)}
        for i, values in enumerate(row["digits"]):
            y, x = divmod(i, 9)
            style = (
                2
                if not values
                else 3
                if len(values) > 1
                else 4
                if i in clashes
                else 0
                if i in row["givens"]
                else 1
            )
            back, front, _ = palette[style]
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=back, edgecolor="none"))
            ax.text(
                x + 0.5,
                y + 0.52,
                "/".join(map(str, values)) if values else "–",
                ha="center",
                va="center",
                color=front,
                fontsize=12 if len(values) < 2 else 9,
                weight="bold" if style != 1 else "normal",
            )
        for pos in range(10):
            color, width = (ink, 1.25) if pos % 3 == 0 else ("#ADBDCE", 0.5)
            ax.plot([0, 9], [pos, pos], lw=width, color=color, clip_on=False)
            ax.plot([pos, pos], [0, 9], lw=width, color=color, clip_on=False)
        ax.text(
            0,
            9.52,
            f"合法读出  {row['valid_rows']}/{row['returned']}",
            size=10.3,
            color=slate,
            va="center",
        )
        ax.text(
            9,
            9.52,
            f"能量差  {row['gap']}",
            ha="right",
            size=10.3,
            color=slate,
            va="center",
        )
    fig.text(
        0.033,
        0.031,
        "能量差为真机候选与本题整数矩阵全局最低能量之差。分数线分隔同格选中的多个数字，未作补解。",
        size=11,
        color=slate,
    )
    fig.savefig(out / "boards.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sampling-2000", action="store_true")
    plot(parser.parse_args().sampling_2000)

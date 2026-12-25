"""绘制一次真机提交中按能量选出的五张终盘。"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle


def draw(folder):
    result = json.loads((folder / "results.json").read_text())
    for font in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei"):
        if font in font_manager.get_font_names():
            plt.rcParams["font.family"] = font
            break
    ink, blue = "#162F45", "#006DB8"
    fig, axes = plt.subplots(1, 5, figsize=(15, 5), facecolor="white")
    fig.subplots_adjust(left=0.025, right=0.975, top=0.70, bottom=0.18, wspace=0.12)
    fig.text(
        0.025,
        0.876,
        "9×9 数独    /    一次 CIM 真机提交",
        fontsize=20,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.025,
        0.79,
        f"668 个自旋    ·    每题两个副本    ·    返回 {result['returned']:,} 行    ·    深色为线索，蓝色为真机填数",
        fontsize=12,
        color="#48647D",
    )
    fig.text(
        0.975,
        0.87,
        f"{result['solved']} / 5  题解出",
        fontsize=18,
        color="#007663",
        ha="right",
    )
    for ax, r in zip(axes, result["records"], strict=True):
        ax.set(xlim=(-0.05, 9.05), ylim=(9.05, -0.05), aspect="equal")
        ax.axis("off")
        ax.set_title(
            f"题号 {r['index']}    ·    {r['spins']} 自旋",
            fontsize=11,
            color=ink,
            pad=7,
        )
        for i, (clue, value) in enumerate(zip(r["question"], r["output"], strict=True)):
            row, col = divmod(i, 9)
            fixed = clue != "."
            if fixed:
                ax.add_patch(Rectangle((col, row), 1, 1, color="#E7EFF5"))
            ax.text(
                col + 0.5,
                row + 0.5,
                value,
                ha="center",
                va="center",
                fontsize=12,
                color=ink if fixed else blue,
                fontfamily="DejaVu Sans",
                weight="bold" if fixed else "normal",
            )
        for j in range(10):
            style = dict(
                color="#385773" if j % 3 == 0 else "#B8C9D4",
                linewidth=1.3 if j % 3 == 0 else 0.48,
            )
            ax.plot([0, 9], [j, j], **style)
            ax.plot([j, j], [0, 9], **style)
        total = result["returned"] * 2
        ax.text(
            0.5,
            -0.105,
            f"正确样本 {r['valid_rows']:,} / {total:,}",
            transform=ax.transAxes,
            ha="center",
            color="#007663",
            fontsize=11,
        )
    fig.savefig(folder / "solutions.png", dpi=132)


if __name__ == "__main__":
    draw(Path(__file__).resolve().parent / "outputs/cim1000-five-v1")

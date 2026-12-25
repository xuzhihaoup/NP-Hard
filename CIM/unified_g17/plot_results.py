"""Plot audited solution counts and the full-feature seed-17 training trace."""

import json
from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def plot(root):
    for font in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei"):
        if font in font_manager.get_font_names():
            plt.rcParams["font.family"] = font
            break
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": "#152E48",
            "axes.labelcolor": "#36536C",
            "axes.edgecolor": "#CBD5E1",
        }
    )
    data = json.loads((root / "independent_verified.json").read_text())["summary"]
    lanes = [
        ("first/full/solo", "BM 400 轮"),
        ("decay/full/solo", "BM 1200 轮"),
        ("evidence/evidence/solo", "加统计特征 400 轮"),
        ("evidence_decay/evidence/solo", "加统计特征 1200 轮"),
        ("probe/full/solo", "共现标签拟合"),
        ("controls/count/solo", "共现计数"),
        ("controls/ideal/solo", "正确约束图对照"),
    ]
    families = [
        ("queens", "N 皇后", "#137063"),
        ("color", "图着色", "#C04323"),
        ("sudoku", "数独", "#1D67B7"),
    ]
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.4]}
    )
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.19, top=0.74, wspace=0.28)
    fig.text(0.035, 0.89, "统一 G17    /    三个任务的本地验证", size=18, weight="bold")
    fig.text(
        0.035,
        0.82,
        "每题 20 链，每链 800 个 sweep。左图合计三个种子，右图为独立训练种子 17 的更新前记录。",
        color="#476681",
    )
    arr = np.array(
        [
            [data[f"{k}/{f}"]["solved"] / data[f"{k}/{f}"]["n"] for f, _, _ in families]
            for k, _ in lanes
        ]
    )
    a.imshow(arr, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    a.set_xticks(range(3), [t for _, t, _ in families])
    a.set_yticks(range(len(lanes)), [label for _, label in lanes])
    a.tick_params(length=0, pad=8)
    a.set_title("解出次数 / 测试次数", loc="left", pad=10)
    for i, (k, _) in enumerate(lanes):
        for j, (f, _, _) in enumerate(families):
            v = data[f"{k}/{f}"]
            a.text(
                j,
                i,
                f"{v['solved']}/{v['n']}",
                ha="center",
                va="center",
                color="white" if arr[i, j] > 0.55 else "#152E48",
            )
    for f, name, color in families:
        history = json.loads(
            (root / "first" / f"{f}-full-17/history.json").read_text()
        )["history"]
        b.plot(
            [r["step"] for r in history],
            [100 * r["metrics"][f]["edge_fraction"] for r in history],
            lw=1.6,
            label=name,
            color=color,
        )
    b.set_title("打开的门占所有候选对的比例", loc="left", pad=10)
    b.set_ylim(-3, 104)
    b.set_yticks(np.arange(0, 101, 20), [str(t) + "%" for t in range(0, 101, 20)])
    b.grid(axis="y", color="#DAE3EB")
    b.set_xlabel("训练轮数")
    fig.legend(
        *b.get_legend_handles_labels(),
        loc="upper right",
        frameon=False,
        bbox_to_anchor=(0.975, 0.965),
        ncol=3,
    )
    fig.savefig(root / "independent.png", dpi=125)


if __name__ == "__main__":
    plot(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs"))

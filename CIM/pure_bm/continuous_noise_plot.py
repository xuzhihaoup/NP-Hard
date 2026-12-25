"""Offline comparison of the completed or balanced interim perturbation study."""

from pathlib import Path
import json
import argparse
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from continuous_noise import ROOT, TEN, LEVELS, write_json
from continuous_eval import FRESH
from cases import judge


def compare(report):
    # Pool the three arms once for a descriptive 30-trial result. This costs triple
    # the per-arm number of calls and is not another matched treatment.
    cases = report["cases"]
    summary = report["summary"]
    old = json.loads((TEN / "review.json").read_text())["cases"]
    ids = [x["index"] for x in old]
    pooled = []
    by_key = {(r["index"], r["level"]): r for r in cases}
    with np.load(FRESH) as z:
        given = dict(zip(z["indices"].tolist(), z["given"], strict=True))
    for i in ids:
        rows = [by_key[i, a] for a in LEVELS]
        freq = np.mean([r["frequency"] for r in rows], axis=0)
        top = freq.max(1)
        board = np.isclose(freq, top[:, None], atol=1e-12, rtol=0).argmax(1)
        board[top == 0] = -1
        pooled.append(
            dict(
                index=i,
                vote_valid=judge(board, given[i], 9),
                int_valid=min(rows, key=lambda r: r["min_original"])["int_valid"],
                float_valid=min(rows, key=lambda r: r["float_min"])["float_valid"],
            )
        )
    depth = report["rounds"]
    metrics = {}
    certs = json.loads((ROOT / "offline.json").read_text())
    for a in LEVELS:
        group = [by_key[i, a] for i in ids]
        info = summary[str(a)]
        expected = []
        for k in range(1, depth + 1):
            # Exact expected solved count for a uniform subset of k of the completed trials.
            from math import comb

            expected.append(
                sum(
                    1 - comb(depth - r["hit_submissions"], k) / comb(depth, k)
                    for r in group
                )
            )
        trials = [t for t in certs if t["level"] == a and t["repeat"] <= depth]
        assert all(t["optimal"] for t in trials)
        assert len(trials) == (depth * len(group) if a else 0)
        reached = wrong_target = 0
        table = {(t["index"], t["repeat"]): t for t in trials}
        for r in group:
            for rep, energies in enumerate(r["noisy_scores"], 1):
                cert = table[r["index"], rep] if a else None
                minimum = cert["minimum"] if a else r["min_original"] - r["gap"]
                assert min(energies) >= minimum
                if min(energies) == minimum:
                    reached += 1
                    if cert and cert["gap"] > 0:
                        wrong_target += 1
        metrics[a] = dict(
            submitted_minimum_reached=reached,
            reached_below_reference=wrong_target,
            expected=expected,
            local_loss=sum(t["old_down"] > 0 for t in trials),
            reference_ground=sum(t["gap"] == 0 for t in trials) if a else depth * 10,
            min_flip=min((t["answer_min_flip"] for t in trials), default=None),
            hit_count=info["hit_submissions"],
            per_task_hits=[r["hit_submissions"] for r in group],
        )
    return ids, pooled, metrics


def plot(report):
    ids, pooled, metrics = compare(report)
    depth = report["rounds"]
    summary = report["summary"]
    tag = "results" if depth == 10 else "interim"
    write_json(ROOT / (tag + "-metrics.json"), dict(pooled=pooled, by_level=metrics))
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    blue, teal, orange, ink, gray = (
        "#38649B",
        "#007C70",
        "#C85924",
        "#163048",
        "#536B83",
    )
    colors = [blue, teal, orange]
    labels = ["无扰动", "±2", "±4"]
    plt.rcParams.update(
        {
            "text.color": ink,
            "font.size": 11,
            "axes.labelcolor": gray,
            "xtick.color": gray,
            "ytick.color": gray,
            "axes.unicode_minus": False,
        }
    )
    fig = plt.figure(figsize=(13.2, 8.7), facecolor="white")
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.1, 1],
        width_ratios=[1.03, 1],
        left=0.084,
        right=0.968,
        bottom=0.093,
        top=0.81,
        hspace=0.6,
        wspace=0.24,
    )
    ax, ay, az = (
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, :]),
    )
    fig.text(
        0.055,
        0.937,
        "真机数独   /   扰动偏置后，合并候选能解出几道题？",
        size=21,
        weight="bold",
    )
    fig.text(
        0.055,
        0.889,
        f"第 400 步连续 BM   ·   同一批 10 题   ·   每档每题 {depth} 次提交   ·   每次提交打包 2 题",
        color=gray,
        size=12,
    )
    for panel in [ax, ay, az]:
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, pad=6)
        panel.set_axisbelow(True)
    for panel in (ax, ay):
        panel.grid(axis="y", color="#E0E7EF")
    ax.set_title("合并后完整解出的题数", loc="left", pad=18, color=ink, weight="bold")
    scores = [
        [summary[str(a)][key] for key in ["int_valid", "vote_valid"]] for a in LEVELS
    ]
    for j, (a, lab, color) in enumerate(zip(LEVELS, labels, colors, strict=True)):
        bars = ax.bar(
            np.arange(2) + 0.235 * (j - 1),
            scores[j],
            width=0.213,
            color=color,
            label=lab,
        )
        ax.bar_label(bars, padding=3, fontsize=12)
    ax.legend(
        loc="upper right",
        ncol=3,
        frameon=False,
        fontsize=10,
        handlelength=1,
        columnspacing=0.9,
    )
    ax.set_xticks([0, 1], ["无扰动整数能量最低", "逐格投票"])
    ymax = max(3, 1 + max(max(v) for v in scores))
    ax.set_ylim(0, ymax + 0.2)
    ax.set_yticks(range(ymax + 1))
    ay.set_title(
        "至少出现一次正确终盘的期望题数", loc="left", pad=18, color=ink, weight="bold"
    )
    for j, a in enumerate(LEVELS):
        ay.plot(
            range(1, depth + 1),
            metrics[a]["expected"],
            marker="o",
            label=labels[j],
            markersize=5,
            linewidth=2.2,
            color=colors[j],
        )
    ay.set_xticks(np.arange(1, depth + 1))
    ay.set_xlim(0.8, depth + 0.25)
    ay.set_ylim(-0.1, ymax + 0.2)
    ay.set_yticks(range(ymax + 1))
    ay.legend(loc="upper left", ncol=3, frameon=False, fontsize=10)
    ay.set_xlabel("从每档已有提交中随机取若干次（无放回）")
    az.set_title(
        "逐题命中次数    /    该次提交中至少一行合法即计一次",
        loc="left",
        color=ink,
        weight="bold",
        pad=13,
    )
    az.set(xlim=(-0.5, 9.5), ylim=(2.5, -0.5))
    az.set_xticks(range(10), [str(i) for i in ids])
    az.set_yticks(range(3), labels)
    for j, a in enumerate(LEVELS):
        for k, hits in enumerate(metrics[a]["per_task_hits"]):
            az.add_patch(
                Rectangle(
                    (k - 0.486, j - 0.47),
                    0.972,
                    0.94,
                    fc=colors[j] if hits else "#ECF1F7",
                    alpha=0.26 + 0.74 * hits / depth if hits else 1,
                )
            )
            az.text(
                k,
                j,
                f"{hits}/{depth}",
                color="white" if hits / depth > 0.48 else ink,
                ha="center",
                va="center",
                fontsize=12.5,
            )
    fig.text(
        0.055,
        0.021,
        "命中率按任务统计。右上角曲线对已完成的提交做子集平均，未外推到其他题目。",
        color=gray,
        fontsize=10,
    )
    fig.savefig(ROOT / (tag + ".png"), dpi=150)
    plt.close(fig)
    print(
        "pooled",
        {
            k: sum(t[k] for t in pooled)
            for k in ["int_valid", "float_valid", "vote_valid"]
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    plot(
        json.loads(
            (ROOT / ("partial.json" if args.partial else "review.json")).read_text()
        )
    )

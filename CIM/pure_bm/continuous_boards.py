"""Compare the raw first minimum from both Kaiwu runs without filling or repairing."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import numpy as np

from bit_device_review import decode
from cases import CONFIRM, judge, peers
from continuous_device import MODE, paths, read, sha
from hardware_review import costs


def summary(steps):
    plan, matrix = read(steps)
    root = paths(steps)[1]
    with np.load(root / MODE / "raw.npz") as ds:
        spins = ds["spins"]
        meta = json.loads(ds["record"].item())
    assert sha(spins) == meta["result_sha256"] and sha(matrix) == meta["matrix_sha256"]
    info = json.loads((root / MODE / "review.json").read_text())
    cert = json.loads((root / "offline-optimum.json").read_text())
    assert cert["matrix_sha256"] == plan["sha"]
    result = []
    with np.load(CONFIRM) as ds:
        for block, r, c in zip(plan["blocks"], info, cert["blocks"], strict=True):
            idx = block["index"]
            assert idx == r["index"] == c["index"]
            j = ds["indices"].tolist().index(idx)
            g, answer = ds["given"][j], ds["answers"][j]
            assert sha(g) == block["given_sha"]
            sl = slice(block["start"], block["stop"])
            e = costs(spins[:, sl], matrix[sl, sl])
            k = int(e.argmin())
            bits, boards, counts = decode(spins[:, sl], g)
            assert k == r["selected_row"] and e[k] == r["energy"]
            assert np.flatnonzero(bits[k]).tolist() == r["candidate"]["active"]
            assert c["minimum"] == r["reference"] <= r["energy"] and c["matched"]
            assert np.all(boards[:, g >= 0] == g[g >= 0])
            valid = sum(judge(y, g, 9) for y in boards)
            assert valid == r["valid_rows"]
            # A multi-selected cell remains a list of all its activated digits.
            y = bits[k].reshape(81, 9)
            cells = [(np.flatnonzero(a) + 1).tolist() for a in y]
            i, jj = np.triu_indices(81, 1)
            clashes = []
            for a, b in zip(i[peers(9)], jj[peers(9)], strict=True):
                for digit in sorted(set(cells[a]) & set(cells[b])):
                    clashes.append([int(a), int(b), digit])
            result.append(
                dict(
                    steps=steps,
                    index=idx,
                    returned=len(e),
                    legal=valid,
                    matches=int((boards == answer).all(1).sum()),
                    selected_row=k,
                    tied_minima=int((e == e[k]).sum()),
                    energy=int(e[k]),
                    minimum=c["minimum"],
                    distinct=r["distinct_rows"],
                    energy_gap=int(e[k] - c["minimum"]),
                    digits=cells,
                    givens=np.flatnonzero(g >= 0).tolist(),
                    clashes=clashes,
                    missing=np.flatnonzero(counts[k] == 0).tolist(),
                    multi=np.flatnonzero(counts[k] > 1).tolist(),
                )
            )
    return result


def main():
    rows = summary(400) + summary(1000)
    out = paths(400)[1]
    (out / "comparison.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    ink, slate, teal = "#142E46", "#4C6477", "#007568"
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 12.4), facecolor="#f4f7fa")
    fig.subplots_adjust(
        left=0.06, right=0.94, top=0.843, bottom=0.065, hspace=0.24, wspace=0.17
    )
    fig.text(
        0.06,
        0.949,
        "真实 CIM 推理   /   400 步与 1,000 步",
        size=22,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.06,
        0.916,
        "同两道数独，每次提交 992 个自旋。每题选本块整数能量最低的首行，保留原始激活位。",
        size=11,
        color=slate,
    )
    colors = [
        ("#DFE8F0", ink, "题面线索"),
        ("#FFFFFF", teal, "真机填入"),
        ("#FFE7A6", "#875C03", "漏填"),
        ("#E7DEFF", "#603BA3", "多选"),
        ("#FFDCD7", "#B8322B", "重复数字"),
    ]
    for m, (bg, fg, title) in enumerate(colors):
        left = 0.06 + 0.175 * m
        fig.add_artist(
            Rectangle(
                (left, 0.879),
                0.019,
                0.015,
                facecolor=bg,
                edgecolor="#ACC0CD",
                lw=0.65,
                transform=fig.transFigure,
            )
        )
        fig.text(left + 0.028, 0.887, title, va="center", color=fg, size=10.5)
    for ax, row in zip(axes.flat, rows, strict=True):
        ax.set(xlim=(0, 9), ylim=(9, 0), aspect="equal")
        ax.axis("off")
        bad = {i for a, b, _ in row["clashes"] for i in (a, b)}
        ax.text(
            0,
            -0.41,
            f"{row['steps']:,} 步   ·   题号 {row['index']}",
            color=ink,
            fontsize=13,
            weight="bold",
            va="center",
        )
        ax.text(
            9,
            -0.41,
            f"合法读出  {row['legal']}/{row['returned']}",
            color=teal if row["legal"] else slate,
            ha="right",
            va="center",
            fontsize=11,
        )
        for i, v in enumerate(row["digits"]):
            cat = (
                2
                if not v
                else 3
                if len(v) > 1
                else 4
                if i in bad
                else 0
                if i in row["givens"]
                else 1
            )
            bg, fg, _ = colors[cat]
            a, b = divmod(i, 9)
            ax.add_patch(Rectangle((b, a), 1, 1, facecolor=bg, edgecolor="none"))
            ax.text(
                b + 0.5,
                a + 0.51,
                "/".join(map(str, v)) if v else "–",
                va="center",
                ha="center",
                fontsize=12 if len(v) > 1 else 16,
                color=fg,
                weight="bold" if cat != 1 else "normal",
            )
        for line in range(10):
            color, lw = (ink, 1.4) if line % 3 == 0 else ("#BACBD5", 0.55)
            ax.plot([0, 9], [line, line], lw=lw, color=color, clip_on=False)
            ax.plot([line, line], [0, 9], lw=lw, color=color, clip_on=False)
        ax.text(
            0,
            9.37,
            f"漏填 {len(row['missing'])} 格    多选 {len(row['multi'])} 格    重复 {len(row['clashes'])} 对",
            color=slate,
            va="center",
            size=10.5,
        )
        ax.text(
            9,
            9.37,
            f"距基态 {row['energy_gap']}",
            color=teal if row["energy_gap"] == 0 else slate,
            ha="right",
            va="center",
            size=10.5,
        )
    fig.text(
        0.06,
        0.016,
        "能量差按各自的整数矩阵计算。每个训练步数对应一次优化任务，10 行读出共享同一份矩阵。",
        size=10,
        color=slate,
    )
    fig.savefig(out / "comparison.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()

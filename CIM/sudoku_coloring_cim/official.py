"""固定新题单。测试 CSV 的数据行号从 0 开始，排除训练和开发数据中的终盘。"""

import csv
from pathlib import Path

import numpy as np

from train import DATA, load_solutions
from evaluate import is_valid


def official_cases(path: Path):
    with np.load(path, allow_pickle=False) as z:
        return [
            (int(i), q, y)
            for i, q, y in zip(z["indices"], z["given"], z["answers"], strict=True)
        ]


def build(out):
    excluded = {
        "".join(map(str, row + 1))
        for file in ("split/train-s0.npz", "dev10k/dev.npz")
        for row in load_solutions(DATA / file)
    }
    # 单遍蓄水池抽样，不按题目难度、线索数、模型输出筛选。
    rng = np.random.default_rng(20261222)
    chosen = []
    count = 0
    with (DATA.parent / "sudoku-extreme/test.csv").open(newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if row["answer"] in excluded or i in (289608, 72462, 99692):
                continue
            count += 1
            if count <= 100:
                chosen.append((i, row))
            else:
                j = int(rng.integers(count))
                if j < 100:
                    chosen[j] = (i, row)
    if len(chosen) != 100 or len({r["question"] for _, r in chosen}) != 100:
        raise ValueError("missing or duplicate puzzles")
    ids = [i for i, r in chosen]
    x = (
        np.array(
            [list(map(int, r["question"].replace(".", "0"))) for i, r in chosen],
            np.int32,
        )
        - 1
    )
    y = np.array([list(map(int, r["answer"])) for i, r in chosen], np.int32) - 1
    assert all(is_valid(a, q) for a, q in zip(y, x, strict=True))
    out.parent.mkdir(exist_ok=True, parents=True)
    np.savez(out, indices=ids, given=x, answers=y, eligible=count)
    print(out, count, "eligible; clues", np.percentile((x >= 0).sum(1), [0, 50, 100]))


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]))

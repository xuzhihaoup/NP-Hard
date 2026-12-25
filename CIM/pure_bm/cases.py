"""Test-only data, independent of training. Standard Sudoku requires square boxes."""

import csv
from math import isqrt
import numpy as np
from train import DATA, OUT

TEST = OUT / "test100.npz"
CONFIRM = OUT / "confirm100.npz"


def collect(extra=None):
    seen = set()
    for path in ("split/train-s0.npz", "dev10k/dev.npz"):
        with np.load(DATA / "frm" / path) as d:
            seen.update("".join(map(str, row)) for row in d["solutions"])
    # Exclude three prior samples in unified_g17/holdout.py. Reconstruct by seed
    # rather than depending on ignored results. Only identities are used.
    seeds = (20261222, 20261224, 20261225, 20261226, 20261227)
    for seed in seeds + ((20261223,) if extra is not None else ()):
        size = 1000 if seed == 20261223 else 100
        rng = np.random.default_rng(seed)
        sample = []
        count = 0
        with (DATA / "sudoku-extreme/test.csv").open() as f:
            for i, row in enumerate(csv.DictReader(f)):
                if i in (289608, 72462, 99692) or row["answer"] in seen:
                    continue
                count += 1
                j = count - 1 if count <= size else int(rng.integers(count))
                if j < size:
                    if count <= size:
                        sample.append((i, row))
                    else:
                        sample[j] = (i, row)
        seen.update(r["answer"] for _, r in sample)
        if extra is not None and seed == 20261223:
            extra.parent.mkdir(parents=True, exist_ok=True)
            save_sample(extra, sample, size)
        elif extra is None and seed in (20261226, 20261227):
            save_sample(TEST if seed == 20261226 else CONFIRM, sample)


def save_sample(path, sample, size=100):
    if len({r["question"] for _, r in sample}) != size:
        raise ValueError(f"need {size} different puzzles")

    def parse(key):
        return (
            np.array([list(map(int, r[key].replace(".", "0"))) for _, r in sample]) - 1
        )

    OUT.mkdir(exist_ok=True)
    np.savez_compressed(
        path,
        indices=[i for i, _ in sample],
        given=parse("question"),
        answers=parse("answer"),
    )
    print(path)


def synthetic(d, i):
    """Random solvable clues, no uniqueness filter. Scores allow alternate solutions."""
    rng = np.random.default_rng([20261226, d, i])
    b = isqrt(d)

    def order():
        return np.concatenate([a * b + rng.permutation(b) for a in rng.permutation(b)])

    r = order()[:, None]
    x = rng.permutation(d)[(r % b * b + r // b + order()[None, :]) % d].ravel()
    given = x.copy()
    given[rng.choice(d * d, d * d // 2, replace=False)] = -1
    return given, x


def puzzles(d, confirm=False):
    if d == 9:
        with np.load(CONFIRM if confirm else TEST) as data:
            yield from zip(data["indices"], data["given"], data["answers"], strict=True)
    else:
        for i in range(40 if d == 4 else 20):
            index = i + 1000 if confirm else i
            yield index, *synthetic(d, index)


def judge(x, given, d):
    b = isqrt(d)
    grid = x.reshape(d, d)
    groups = np.vstack(
        [grid, grid.T, grid.reshape(b, b, b, b).transpose(0, 2, 1, 3).reshape(d, d)]
    )
    return bool(
        np.all((given < 0) | (x == given))
        and np.all(np.sort(groups, axis=1) == np.arange(d))
    )


def peers(d):
    i, j = np.triu_indices(d * d, 1)
    b = isqrt(d)
    return (
        (i // d == j // d)
        | (i % d == j % d)
        | ((i // d // b == j // d // b) & (i % d // b == j % d // b))
    )


if __name__ == "__main__":
    collect()

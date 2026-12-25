"""A fixed evaluation-only sample. Eligible Sudoku records are selected by a separate seed."""

import csv
from pathlib import Path
import numpy as np

from data import board, network, DATA
from evaluation import Example


DEFAULT = Path("outputs/relations/holdout.npz")


def collect_csv(path=DEFAULT, confirm=False):
    seen = set()
    for f in ("split/train-s0.npz", "dev10k/dev.npz"):
        with np.load(DATA / f) as z:
            seen.update("".join(map(str, x)) for x in z["solutions"])

    # Reproduce the earlier 100-row sample's indices, then exclude its answers.
    # Both scans are sequential; never select by a model score or a difficulty.
    def reservoir(seed):
        rng = np.random.default_rng(seed)
        out = []
        count = 0
        with (DATA.parent / "sudoku-extreme/test.csv").open() as f:
            for i, row in enumerate(csv.DictReader(f)):
                if i in (289608, 72462, 99692) or row["answer"] in seen:
                    continue
                count += 1
                if count <= 100:
                    out.append((i, row))
                else:
                    j = int(rng.integers(count))
                    if j < 100:
                        out[j] = (i, row)
        return out

    seen.update(r["answer"] for _, r in reservoir(20261222))
    sample = reservoir(20261224)
    if confirm:
        seen.update(r["answer"] for _, r in sample)
        sample = reservoir(20261225)
    if len({r["question"] for _, r in sample}) != 100:
        raise ValueError("incomplete sample")
    indices = np.array([i for i, r in sample])
    question = (
        np.array([list(map(int, r["question"].replace(".", "0"))) for i, r in sample])
        - 1
    )
    answer = np.array([list(map(int, r["answer"])) for i, r in sample]) - 1
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, indices=indices, given=question, answers=answer)
    print(path, len(indices), np.percentile((question >= 0).sum(1), [0, 50, 100]))


def cases_for(task, path=DEFAULT, confirm=False):
    if task == "color":
        from graph_coloring_cim.graph import planted

        for kind in ("standard", "typed"):
            sets = (
                [(n, d) for n in (150, 300) for d in (3, 4, 5)]
                if confirm
                else [(n, 4) for n in (50, 100, 200, 250)]
            )
            for n, d in sets:
                for i in range(5 if confirm else 10):
                    graph, colors = planted(
                        kind, n, d, [20261225 if confirm else 20261224, n, d, i]
                    )
                    group = f"{kind}{n}-d{d}" if confirm else f"{kind}{n}"
                    yield Example(
                        f"{group}-{i}" if confirm else f"{kind}-{n}-{i}",
                        group,
                        task,
                        network(graph, kind == "typed"),
                        np.full(3 * n, -1),
                        np.eye(3, dtype=np.uint8)[colors].ravel(),
                        graph,
                    )
    elif task == "sudoku":
        inst = board(9, 9)
        with np.load(path) as z:
            for i, given, answer in zip(
                z["indices"], z["given"], z["answers"], strict=True
            ):
                fixed = np.full((81, 9), -1, dtype=int)
                mask = given >= 0
                fixed[mask] = np.eye(9, dtype=int)[given[mask]]
                yield Example(
                    f"test-{i}",
                    "official100",
                    task,
                    inst,
                    fixed.ravel(),
                    np.eye(9, dtype=np.uint8)[answer].ravel(),
                    given=given,
                )
    else:
        raise ValueError(task)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("path", type=Path, nargs="?", default=DEFAULT)
    cli.add_argument("--confirm", action="store_true")
    args = cli.parse_args()
    if args.confirm and args.path == DEFAULT:
        cli.error("use a separate filename for confirmation")
    collect_csv(args.path, args.confirm)

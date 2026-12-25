"""Fixed evaluation problems. Rules and witnesses are only used for data creation and scoring."""

from pathlib import Path
from dataclasses import dataclass
import numpy as np
from data import DATA, board, network


@dataclass
class Example:
    name: str
    group: str
    family: str
    inst: object
    fixed: np.ndarray  # -1 free, 0 forced off, 1 forced on
    witness: np.ndarray
    graph: object = None
    given: object = None


def examples(family, fresh=False):
    if family == "queens":
        import json

        for n in (8, 12, 30):
            inst = board(n)
            path = (
                Path(__file__).resolve().parents[1]
                / f"nqueens_cim/outputs/multi-G17/test/n{n}/puzzles.json"
            )
            if path.exists():
                tests = json.loads(path.read_text())["cases"]
            else:
                from nqueens_cim.multisize_inference import puzzles

                tests = puzzles(n)
            offset = 10 if fresh else 0
            selected = [(i, t) for i, t in enumerate(tests) if len(t["clues"]) == 3][
                offset : offset + 10
            ]
            for i, t in selected:
                f = np.full(n * n, -1)
                f[t["clues"]] = 1
                solution = np.zeros(n * n, np.uint8)
                solution[t["reference"]] = 1
                yield Example(f"q{n}-{i}", f"q{n}", family, inst, f, solution)
    elif family == "color":
        from graph_coloring_cim.graph import planted

        for task in ("standard", "typed"):
            for n in [50, 100]:
                for i in range(10):
                    g, x = planted(
                        task, n, 4, [20261223 if fresh else 20261221, n, 4, i]
                    )
                    yield Example(
                        f"{task}{n}-{i}",
                        f"{task}{n}",
                        family,
                        network(g, task == "typed"),
                        np.full(n * 3, -1),
                        np.eye(3, dtype=np.uint8)[x].ravel(),
                        g,
                    )
    elif family == "sudoku":
        inst = board(9, 9)
        with np.load(DATA / "dev10k/dev.npz") as z:
            labels = z["solutions"].astype(int) - 1
            masks = z["clue_mask"].astype(bool)
        old = [8014, 6133, 9750, 3522, 5921]
        pool = np.setdiff1d(np.arange(1000, len(labels)), old)
        extra = np.random.default_rng(20261221).choice(pool, 100, replace=False)[:20]
        if fresh:
            used = np.random.default_rng(20261221).choice(pool, 100, replace=False)
            extra = np.random.default_rng(20261223).choice(
                np.setdiff1d(pool, used), 25, replace=False
            )
            old = []
        for i in old + extra.tolist():
            x = np.eye(9, dtype=np.uint8)[labels[i]]
            fixed = np.where(masks[i, :, None], x.astype(int), -1)
            yield Example(
                f"sdk-{i}",
                "history" if i in old else ("fresh25" if fresh else "dev20"),
                family,
                inst,
                fixed.ravel(),
                x.ravel(),
                given=np.where(masks[i], labels[i], -1),
            )
    else:
        raise ValueError(family)


def target(ex):
    """Held-out edge labels. These functions do not participate in sampling or training."""
    inst = ex.inst
    i, j = np.triu_indices(inst.width, 1)
    if ex.family == "queens":
        dr, dc = np.abs(inst.coords[i] - inst.coords[j]).T
        return (dr == 0) | (dc == 0) | (dr == dc)
    a, b = inst.sites[i], inst.sites[j]
    if ex.family == "sudoku":
        from cram_sudoku.data import sudoku_peer_mask

        return (a == b) | (
            sudoku_peer_mask()[a, b] & (inst.labels[i] == inst.labels[j])
        )
    from graph_coloring_cim.graph import rules

    tab = rules("typed" if inst.directed else "standard")
    actual = np.zeros((inst.width, inst.width), bool)
    for u, v, t in inst.relations:
        x = 3 * u + np.arange(3)
        y = 3 * v + tab[t]
        actual[x, y] = actual[y, x] = True
    return (a == b) | actual[i, j]


def grading(ex, states):
    if not np.all(states[:, ex.fixed >= 0] == ex.fixed[ex.fixed >= 0]):
        raise ValueError("fixed variables changed")
    if ex.family == "queens":
        from nqueens_cim.problem import is_valid_board

        return np.array([is_valid_board(x, ex.inst.side) for x in states])
    if ex.family == "color":
        from graph_coloring_cim.graph import violations

        task = "typed" if ex.inst.directed else "standard"
        return np.array(
            [
                bool(
                    (x.sum(1) == 1).all()
                    and violations(task, ex.graph, x.argmax(1)) == 0
                )
                for x in states.reshape(len(states), -1, 3)
            ]
        )
    from cram_sudoku.data import is_valid_solution

    return np.array(
        [
            bool((x.sum(1) == 1).all() and is_valid_solution(x.argmax(1), ex.given))
            for x in states.reshape(len(states), 81, 9)
        ]
    )

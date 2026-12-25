"""Candidate descriptions and positive data. No compatibility matrix in the model input."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data" / "frm"
SIZES = (10, 16, 24, 30)
FAMILIES = ("queens", "color", "sudoku")


@dataclass
class Instance:
    sites: np.ndarray  # logical variable identity, used only for grouping
    coords: np.ndarray | None = None
    side: int = 0
    labels: np.ndarray | None = None
    relations: np.ndarray | None = None
    directed: bool = False

    @property
    def width(self):
        return len(self.sites)


def board(n, values=1):
    sites = np.repeat(np.arange(n * n), values)
    labels = np.tile(np.arange(values), n * n) if values > 1 else None
    return Instance(sites, np.column_stack(np.divmod(sites, n)), n, labels)


def network(g, directed):
    return Instance(
        np.repeat(np.arange(g.n), 3),
        labels=np.tile(np.arange(3), g.n),
        relations=g.edges.copy(),
        directed=directed,
    )


def occupancy(labels, q):
    x = np.atleast_2d(labels).astype(int)
    if (x < 0).any() or (x >= q).any():
        raise ValueError("bad training assignment")
    return np.eye(q, dtype=np.int8)[x].reshape(len(x), -1)


def positives(family):
    """Yield (group, instance, samples). Only dataset construction varies by source."""
    if family == "queens":
        from nqueens_cim.problem import enumerate_solutions

        for n in (6, 7, 8, 9):
            yield n, board(n), enumerate_solutions(n)
    elif family == "color":
        from graph_coloring_cim.graph import planted

        for task in ("standard", "typed"):
            for n in SIZES:
                for i in range(8):
                    for degree in (3, 4, 5):
                        g, x = planted(task, n, degree, [721, n, degree, i])
                        yield (task, n), network(g, task == "typed"), occupancy(x, 3)
    elif family == "sudoku":
        with np.load(DATA / "split/train-s0.npz", allow_pickle=False) as f:
            x = f["solutions"].astype(int) - 1
        yield 9, board(9, 9), occupancy(x, 9)
    else:
        raise ValueError(family)

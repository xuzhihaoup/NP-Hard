"""Only structure encoders and positive datasets depend on the problem."""

from pathlib import Path
import sys
from dataclasses import dataclass

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "outputs/v1"
TRIPLES = ROOT / "triple_bm/outputs/v1"
# Keep this package's stability.py ahead of the legacy module of the same name.
sys.path.insert(1, str(ROOT / "pure_bm"))
from signed_train import geometry, enumerate_solutions  # noqa: E402

TASKS = ("queens", "exact1", "nae")
SEEDS = (17, 29, 43)


@dataclass
class Structure:
    n: int
    pairs: np.ndarray
    features: torch.Tensor
    group: np.ndarray
    counts: torch.Tensor | None = None
    # Only needed when the unary readout uses the individual input scopes.
    memberships: torch.Tensor | None = None
    arity: int | None = None


def board(n):
    geo = geometry(n)
    return Structure(n * n, geo.pairs, geo.features, geo.inverse.numpy())


def incidence(n, rows, pool=False):
    """All unordered pairs, including pairs never appearing in a common row."""
    t = np.asarray(rows)
    if (
        t.ndim != 2
        or t.shape[1] != 3
        or not len(t)
        or t.min() < 0
        or t.max() >= n
        or not np.issubdtype(t.dtype, np.integer)
        or (np.diff(np.sort(t, axis=1), axis=1) == 0).any()
    ):
        raise ValueError("invalid incidence indices")
    i, j = np.triu_indices(n, 1)
    degree = np.bincount(t.ravel(), minlength=n)
    both = np.zeros((n, n), np.int64)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        np.add.at(both, (t[:, a], t[:, b]), 1)
    together = both[i, j] + both[j, i]
    different = degree[i] + degree[j] - 2 * together
    # Intersection size and symmetric-difference size of incidence columns.
    # No edge mask or preassigned coupling. Repeated pairs use a single MLP prediction.
    raw = np.column_stack((together, different))
    kinds, g = np.unique(raw, axis=0, return_inverse=True)
    if pool:
        # Every row of the incidence matrix provides an unordered pair of
        # observations, including 00 and 01. Compress repeated inputs, not edges.
        # Include the total to distinguish otherwise identical counts on two graphs.
        cnt = np.column_stack((len(t) - kinds.sum(1), kinds[:, 1], kinds[:, 0]))
        tokens = torch.tensor([[0.0, 0.0], [0.0, 0.5], [0.5, 0.5]], dtype=torch.double)
        return Structure(
            n,
            np.column_stack((i, j)),
            tokens,
            g.ravel(),
            torch.tensor(cnt, dtype=torch.double),
            torch.tensor(
                np.column_stack((len(t) - degree, degree)), dtype=torch.double
            ),
            t.shape[1],
        )
    feat = torch.tensor(kinds, dtype=torch.double)
    return Structure(n, np.column_stack((i, j)), feat / (1 + feat), g.ravel())


def batches(task, seed, pool=False):
    if task == "queens":
        for n in (6, 7, 8, 9):
            yield n, [(board(n), enumerate_solutions(n).astype(np.int64))]
    elif task in ("exact1", "nae"):
        with np.load(
            TRIPLES / f"seed-{seed}" / "positives.npz", allow_pickle=False
        ) as z:
            for a, n in enumerate((6, 9, 12, 15)):
                yield (
                    n,
                    [
                        (
                            incidence(n, z[f"h{j}"], pool),
                            z[f"{task}_{j}"].astype(np.int64),
                        )
                        for j in range(32 * a, 32 * (a + 1))
                    ],
                )
    else:
        raise ValueError(task)

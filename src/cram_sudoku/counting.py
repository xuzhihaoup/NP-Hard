"""Optimizer-free empirical exclusion energy inspired by catid/hopfield."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import N_CELLS, N_VALUES


@dataclass(frozen=True)
class CountFit:
    adjacency: np.ndarray
    pairs: np.ndarray
    equality_counts: np.ndarray

    @property
    def edge_count(self) -> int:
        return int(self.adjacency.sum() // 2)


def fit_never_equal(labels: np.ndarray) -> CountFit:
    """Connect cell pairs that never share a digit in completed training boards."""
    boards = np.asarray(labels)
    if boards.ndim != 2 or boards.shape[0] == 0 or boards.shape[1] != N_CELLS:
        raise ValueError("labels must be a nonempty array with shape (examples, 81)")
    if not np.issubdtype(boards.dtype, np.integer) or np.any((boards < 0) | (boards >= N_VALUES)):
        raise ValueError("labels must contain integer digits 0..8")
    left, right = np.triu_indices(N_CELLS, 1)
    counts = (boards[:, left] == boards[:, right]).sum(0, dtype=np.int64)
    excluded = counts == 0
    adjacency = np.zeros((N_CELLS, N_CELLS), dtype=bool)
    adjacency[left[excluded], right[excluded]] = True
    adjacency |= adjacency.T
    pairs = np.column_stack((left[excluded], right[excluded])).astype(np.int64, copy=False)
    return CountFit(adjacency, pairs, counts)


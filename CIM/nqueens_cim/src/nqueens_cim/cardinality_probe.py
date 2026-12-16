"""Exact energy probes over every nonattacking partial N-Queens board."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from .energy import BinaryEnergy


@lru_cache(maxsize=None)
def enumerate_nonattacking_partial_boards(n: int) -> np.ndarray:
    """Enumerate every board with zero row/column/diagonal attack pairs."""

    size = int(n)
    if size < 1:
        raise ValueError("n must be positive")
    board = np.zeros(size * size, dtype=np.int8)
    collected: list[np.ndarray] = []

    def visit(row: int, columns: int, down: int, up: int) -> None:
        if row == size:
            collected.append(board.copy())
            return
        # A row may remain empty because this probe covers cardinalities 0..N.
        visit(row + 1, columns, down, up)
        for column in range(size):
            column_bit = 1 << column
            down_bit = 1 << (row - column + size - 1)
            up_bit = 1 << (row + column)
            if columns & column_bit or down & down_bit or up & up_bit:
                continue
            board[row * size + column] = 1
            visit(
                row + 1,
                columns | column_bit,
                down | down_bit,
                up | up_bit,
            )
            board[row * size + column] = 0

    visit(0, 0, 0, 0)
    states = np.stack(collected).astype(np.int8, copy=False)
    states.setflags(write=False)
    return states


def nonattacking_cardinality_probe(
    energy: BinaryEnergy,
    *,
    n: int,
    batch_size: int = 4096,
) -> dict[str, Any]:
    """Return exact minimum energy for every queen count from zero through N."""

    states = enumerate_nonattacking_partial_boards(n)
    if states.shape[1] != energy.n_bits or batch_size < 1:
        raise ValueError("probe board size or batch size is invalid")
    coupling = np.zeros((energy.n_bits, energy.n_bits), dtype=np.float64)
    if len(energy.pairs):
        left, right = energy.pairs.T
        coupling[left, right] = energy.pair_costs
        coupling[right, left] = energy.pair_costs
    queen_counts = states.sum(axis=1, dtype=np.int64)
    minima = np.full(n + 1, np.inf, dtype=np.float64)
    argmin = np.full(n + 1, -1, dtype=np.int64)
    for start in range(0, len(states), batch_size):
        stop = min(start + batch_size, len(states))
        values = states[start:stop].astype(np.float64)
        energies = values @ energy.unary
        energies += 0.5 * np.sum((values @ coupling) * values, axis=1)
        counts = queen_counts[start:stop]
        for count in np.unique(counts):
            local = np.flatnonzero(counts == count)
            local_best = int(local[np.argmin(energies[local])])
            candidate = float(energies[local_best])
            if candidate < minima[int(count)]:
                minima[int(count)] = candidate
                argmin[int(count)] = start + local_best
    if not np.isfinite(minima).all() or np.any(argmin < 0):
        raise RuntimeError("cardinality probe did not cover every count")
    counts = np.bincount(queen_counts, minlength=n + 1)[: n + 1]
    best_partial_count = int(np.argmin(minima[:n]))
    best_partial_energy = float(minima[best_partial_count])
    legal_minimum = float(minima[n])
    margin = legal_minimum - best_partial_energy
    return {
        "nonattacking_state_count": int(len(states)),
        "state_count_by_queen_count": {
            f"q{count}": int(counts[count]) for count in range(n + 1)
        },
        "minimum_energy_by_queen_count": {
            f"q{count}": float(minima[count]) for count in range(n + 1)
        },
        "argmin_state_by_queen_count": {
            f"q{count}": states[argmin[count]].astype(int).tolist()
            for count in range(n + 1)
        },
        "best_partial_queen_count": best_partial_count,
        "best_partial_energy": best_partial_energy,
        "legal_qn_minimum_energy": legal_minimum,
        "legal_minus_best_partial_margin": float(margin),
        "legal_below_every_partial": bool(margin < 0.0),
    }


__all__ = [
    "enumerate_nonattacking_partial_boards",
    "nonattacking_cardinality_probe",
]

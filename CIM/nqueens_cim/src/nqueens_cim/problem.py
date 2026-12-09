"""N-Queens board generation and rule diagnostics.

The learned energy model does not call these rules during its negative phase.
They are used only to construct positive data and to evaluate generated boards.
"""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np


def _checked_size(n: int) -> int:
    if not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise ValueError("n must be a positive integer")
    return int(n)


@lru_cache(maxsize=None)
def _solution_columns(n: int) -> tuple[tuple[int, ...], ...]:
    """Return one queen-column tuple per row using deterministic backtracking."""

    size = _checked_size(n)
    solutions: list[tuple[int, ...]] = []
    columns: list[int] = []

    def place(row: int, used_columns: int, used_down: int, used_up: int) -> None:
        if row == size:
            solutions.append(tuple(columns))
            return
        for column in range(size):
            column_bit = 1 << column
            down_bit = 1 << (row - column + size - 1)
            up_bit = 1 << (row + column)
            if (
                used_columns & column_bit
                or used_down & down_bit
                or used_up & up_bit
            ):
                continue
            columns.append(column)
            place(
                row + 1,
                used_columns | column_bit,
                used_down | down_bit,
                used_up | up_bit,
            )
            columns.pop()

    place(0, 0, 0, 0)
    return tuple(solutions)


def enumerate_solutions(n: int) -> np.ndarray:
    """Enumerate every labelled N-Queens solution as flattened binary boards."""

    size = _checked_size(n)
    columns = _solution_columns(size)
    boards = np.zeros((len(columns), size * size), dtype=np.int8)
    for index, solution in enumerate(columns):
        boards[index, np.arange(size) * size + np.asarray(solution)] = 1
    return boards


def _board_matrix(board: np.ndarray, n: int) -> np.ndarray:
    size = _checked_size(n)
    values = np.asarray(board)
    if values.size != size * size:
        raise ValueError(f"board must contain exactly {size * size} cells")
    matrix = values.reshape(size, size)
    if np.any((matrix != 0) & (matrix != 1)):
        raise ValueError("board cells must be binary")
    return matrix.astype(np.int8, copy=False)


def conflict_counts(board: np.ndarray, n: int) -> dict[str, int]:
    """Count attacking queen pairs and cardinality errors on one board."""

    matrix = _board_matrix(board, n)
    size = matrix.shape[0]
    queen_count = int(matrix.sum())
    row_pairs = sum(math.comb(int(value), 2) for value in matrix.sum(axis=1))
    column_pairs = sum(math.comb(int(value), 2) for value in matrix.sum(axis=0))
    descending: dict[int, int] = {}
    ascending: dict[int, int] = {}
    for row, column in np.argwhere(matrix == 1):
        descending[int(row - column)] = descending.get(int(row - column), 0) + 1
        ascending[int(row + column)] = ascending.get(int(row + column), 0) + 1
    diagonal_pairs = sum(math.comb(value, 2) for value in descending.values())
    diagonal_pairs += sum(math.comb(value, 2) for value in ascending.values())
    return {
        "queen_count": queen_count,
        "queen_count_error": abs(queen_count - size),
        "row_attack_pairs": int(row_pairs),
        "column_attack_pairs": int(column_pairs),
        "diagonal_attack_pairs": int(diagonal_pairs),
        "total_attack_pairs": int(row_pairs + column_pairs + diagonal_pairs),
    }


def is_valid_board(board: np.ndarray, n: int) -> bool:
    """Return whether a binary board is a complete legal N-Queens solution."""

    try:
        counts = conflict_counts(board, n)
    except ValueError:
        return False
    return bool(
        counts["queen_count_error"] == 0
        and counts["total_attack_pairs"] == 0
    )


def attack_pair_mask(n: int) -> np.ndarray:
    """Return a symmetric mask for pairs of cells that attack one another."""

    size = _checked_size(n)
    cells = size * size
    rows = np.arange(cells) // size
    columns = np.arange(cells) % size
    row_delta = np.abs(rows[:, None] - rows[None, :])
    column_delta = np.abs(columns[:, None] - columns[None, :])
    mask = (
        (row_delta == 0)
        | (column_delta == 0)
        | (row_delta == column_delta)
    )
    np.fill_diagonal(mask, False)
    return mask


__all__ = [
    "attack_pair_mask",
    "conflict_counts",
    "enumerate_solutions",
    "is_valid_board",
]

"""Standard 4x4 Sudoku geometry, parsing, and exhaustive solution enumeration."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

SIDE = 4
BOX = 2
N_CELLS = SIDE * SIDE
N_VALUES = SIDE
ALL_DIGITS_MASK = (1 << N_VALUES) - 1


def _flat_board(board: np.ndarray) -> np.ndarray:
    values = np.asarray(board, dtype=np.int64).reshape(-1)
    if values.shape != (N_CELLS,):
        raise ValueError(f"board must contain {N_CELLS} cells")
    return values


def parse_puzzle(text: str) -> np.ndarray:
    """Parse 16 cells; digits 1..4 are clues and '.', '0', '_' are blanks."""

    compact = "".join(text.split())
    if len(compact) != N_CELLS:
        raise ValueError(f"puzzle must contain {N_CELLS} cells, got {len(compact)}")
    values: list[int] = []
    for char in compact:
        if char in ".0_":
            values.append(-1)
        elif char in "1234":
            values.append(int(char) - 1)
        else:
            raise ValueError(f"unsupported puzzle character: {char!r}")
    puzzle = np.asarray(values, dtype=np.int64)
    if not is_consistent_partial(puzzle):
        raise ValueError("puzzle clues violate a row, column, or 2x2 box")
    return puzzle


def format_board(board: np.ndarray) -> str:
    """Format an internal 0..3/-1 board using a visible 2x2-box layout."""

    grid = _flat_board(board).reshape(SIDE, SIDE)
    rows: list[str] = []
    for row in range(SIDE):
        cells = ["." if value < 0 else str(int(value) + 1) for value in grid[row]]
        rows.append(" ".join(cells[:BOX]) + " | " + " ".join(cells[BOX:]))
        if row == BOX - 1:
            rows.append("----+----")
    return "\n".join(rows)


def _no_duplicate_known(group: np.ndarray) -> bool:
    known = group[group >= 0]
    return len(known) == len(np.unique(known))


def is_consistent_partial(board: np.ndarray) -> bool:
    """Return whether all known entries obey 4x4 row/column/box constraints."""

    try:
        grid = _flat_board(board).reshape(SIDE, SIDE)
    except (TypeError, ValueError):
        return False
    if np.any((grid < -1) | (grid >= N_VALUES)):
        return False
    groups = [grid[row] for row in range(SIDE)]
    groups += [grid[:, column] for column in range(SIDE)]
    groups += [
        grid[row : row + BOX, column : column + BOX].reshape(-1)
        for row in range(0, SIDE, BOX)
        for column in range(0, SIDE, BOX)
    ]
    return all(_no_duplicate_known(group) for group in groups)


def is_valid_solution(board: np.ndarray, puzzle: np.ndarray | None = None) -> bool:
    """Check a complete board and, optionally, preservation of all puzzle clues."""

    try:
        flat = _flat_board(board)
    except (TypeError, ValueError):
        return False
    if np.any((flat < 0) | (flat >= N_VALUES)):
        return False
    if puzzle is not None:
        try:
            clues = _flat_board(puzzle)
        except (TypeError, ValueError):
            return False
        if np.any((clues >= 0) & (flat != clues)):
            return False
    grid = flat.reshape(SIDE, SIDE)
    target = np.arange(N_VALUES)
    groups = [grid[row] for row in range(SIDE)]
    groups += [grid[:, column] for column in range(SIDE)]
    groups += [
        grid[row : row + BOX, column : column + BOX].reshape(-1)
        for row in range(0, SIDE, BOX)
        for column in range(0, SIDE, BOX)
    ]
    return all(np.array_equal(np.sort(group), target) for group in groups)


def sudoku_peer_mask() -> np.ndarray:
    """Return the symmetric 16x16 row/column/2x2-box peer mask."""

    peers = np.zeros((N_CELLS, N_CELLS), dtype=bool)
    for left in range(N_CELLS):
        left_row, left_column = divmod(left, SIDE)
        for right in range(left + 1, N_CELLS):
            right_row, right_column = divmod(right, SIDE)
            same_box = (left_row // BOX, left_column // BOX) == (
                right_row // BOX,
                right_column // BOX,
            )
            if left_row == right_row or left_column == right_column or same_box:
                peers[left, right] = peers[right, left] = True
    return peers


def conflict_count(board: np.ndarray) -> int:
    """Count peer pairs that currently contain the same categorical value."""

    flat = _flat_board(board)
    if np.any((flat < 0) | (flat >= N_VALUES)):
        raise ValueError("conflict_count requires a complete 0..3 board")
    left, right = np.triu_indices(N_CELLS, 1)
    peer = sudoku_peer_mask()[left, right]
    return int(np.count_nonzero(peer & (flat[left] == flat[right])))


def _box_index(row: int, column: int) -> int:
    return (row // BOX) * BOX + column // BOX


@lru_cache(maxsize=1)
def _solution_rows() -> tuple[tuple[int, ...], ...]:
    """Backtrack all complete boards once and cache an immutable representation."""

    board = [-1] * N_CELLS
    row_masks = [0] * SIDE
    column_masks = [0] * SIDE
    box_masks = [0] * SIDE
    solutions: list[tuple[int, ...]] = []

    def visit(cell: int) -> None:
        if cell == N_CELLS:
            solutions.append(tuple(board))
            return
        row, column = divmod(cell, SIDE)
        box = _box_index(row, column)
        available = ALL_DIGITS_MASK & ~(row_masks[row] | column_masks[column] | box_masks[box])
        while available:
            bit = available & -available
            available ^= bit
            digit = bit.bit_length() - 1
            board[cell] = digit
            row_masks[row] |= bit
            column_masks[column] |= bit
            box_masks[box] |= bit
            visit(cell + 1)
            row_masks[row] ^= bit
            column_masks[column] ^= bit
            box_masks[box] ^= bit
            board[cell] = -1

    visit(0)
    return tuple(solutions)


def enumerate_solutions() -> np.ndarray:
    """Return all 288 standard 4x4 Sudoku solutions as a fresh (288,16) array."""

    solutions = np.asarray(_solution_rows(), dtype=np.int64).copy()
    if solutions.shape != (288, N_CELLS):
        raise AssertionError(f"expected 288 solutions, generated {solutions.shape}")
    return solutions


def solutions_matching(puzzle: np.ndarray, *, limit: int | None = None) -> np.ndarray:
    """Return complete solutions consistent with a partial board."""

    clues = _flat_board(puzzle)
    if not is_consistent_partial(clues):
        raise ValueError("puzzle is inconsistent")
    solutions = enumerate_solutions()
    known = clues >= 0
    matched = solutions[np.all(solutions[:, known] == clues[known], axis=1)]
    return matched if limit is None else matched[:limit]


def save_solutions(path: str | Path) -> Path:
    """Save the deterministic 288-board corpus for later experiments."""

    destination = Path(path)
    if not str(destination).endswith(".npy"):
        destination = Path(str(destination) + ".npy")
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.save(destination, enumerate_solutions())
    return destination

"""9x9 Sudoku data, validation, and official-subset loading helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

SIDE = 9
BOX = 3
N_CELLS = SIDE * SIDE
N_VALUES = SIDE


def parse_puzzle(text: str) -> np.ndarray:
    compact = "".join(text.split())
    if len(compact) != N_CELLS:
        raise ValueError(f"puzzle must contain 81 cells, got {len(compact)}")
    values = np.asarray(
        [-1 if char in ".0_" else int(char) - 1 for char in compact],
        dtype=np.int64,
    )
    if any(char not in ".0_123456789" for char in compact):
        raise ValueError("puzzle contains an unsupported character")
    if not is_consistent_partial(values):
        raise ValueError("puzzle clues violate a row, column, or box")
    return values


def compact_board(board: np.ndarray, *, blanks: str = ".") -> str:
    values = np.asarray(board, dtype=np.int64).reshape(-1)
    if values.shape != (N_CELLS,):
        raise ValueError("board must contain 81 cells")
    return "".join(blanks if value < 0 else str(int(value) + 1) for value in values)


def format_board(board: np.ndarray) -> str:
    values = np.asarray(board, dtype=np.int64).reshape(SIDE, SIDE)
    rows: list[str] = []
    for row in range(SIDE):
        text = ["." if value < 0 else str(int(value) + 1) for value in values[row]]
        rows.append(" ".join(text[:3]) + " | " + " ".join(text[3:6]) + " | " + " ".join(text[6:]))
        if row in (2, 5):
            rows.append("------+-------+------")
    return "\n".join(rows)


def _unique_known(values: np.ndarray) -> bool:
    known = values[values >= 0]
    return len(known) == len(np.unique(known))


def is_consistent_partial(board: np.ndarray) -> bool:
    values = np.asarray(board, dtype=np.int64).reshape(-1)
    if values.shape != (N_CELLS,) or np.any((values < -1) | (values >= N_VALUES)):
        return False
    grid = values.reshape(SIDE, SIDE)
    if not all(_unique_known(grid[index]) for index in range(SIDE)):
        return False
    if not all(_unique_known(grid[:, index]) for index in range(SIDE)):
        return False
    return all(
        _unique_known(grid[row : row + BOX, col : col + BOX].reshape(-1))
        for row in range(0, SIDE, BOX)
        for col in range(0, SIDE, BOX)
    )


def is_valid_solution(board: np.ndarray, puzzle: np.ndarray | None = None) -> bool:
    values = np.asarray(board, dtype=np.int64).reshape(-1)
    if values.shape != (N_CELLS,) or np.any((values < 0) | (values >= N_VALUES)):
        return False
    if puzzle is not None:
        clues = np.asarray(puzzle, dtype=np.int64).reshape(-1)
        if clues.shape != (N_CELLS,) or np.any((clues >= 0) & (values != clues)):
            return False
    grid = values.reshape(SIDE, SIDE)
    target = np.arange(N_VALUES)
    groups = [grid[row] for row in range(SIDE)]
    groups.extend(grid[:, col] for col in range(SIDE))
    groups.extend(
        grid[row : row + BOX, col : col + BOX].reshape(-1)
        for row in range(0, SIDE, BOX)
        for col in range(0, SIDE, BOX)
    )
    return all(np.array_equal(np.sort(group), target) for group in groups)


def peer_mask() -> np.ndarray:
    mask = np.zeros((N_CELLS, N_CELLS), dtype=bool)
    for left in range(N_CELLS):
        left_row, left_col = divmod(left, SIDE)
        for right in range(left + 1, N_CELLS):
            right_row, right_col = divmod(right, SIDE)
            peers = (
                left_row == right_row
                or left_col == right_col
                or (left_row // BOX, left_col // BOX)
                == (right_row // BOX, right_col // BOX)
            )
            mask[left, right] = mask[right, left] = peers
    return mask


def load_official_npz(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return 0-based completed boards and boolean clue masks."""

    with np.load(Path(path)) as payload:
        if "solutions" not in payload or "clue_mask" not in payload:
            raise ValueError("NPZ must contain solutions and clue_mask")
        solutions = np.asarray(payload["solutions"], dtype=np.int64)
        clues = np.asarray(payload["clue_mask"], dtype=bool)
    if solutions.ndim != 2 or solutions.shape[1:] != (N_CELLS,):
        raise ValueError("solutions must have shape (N,81)")
    if clues.shape != solutions.shape:
        raise ValueError("clue_mask must match solutions")
    if solutions.size and solutions.min() >= 1 and solutions.max() <= 9:
        solutions = solutions - 1
    if np.any((solutions < 0) | (solutions >= N_VALUES)):
        raise ValueError("solutions must use 0..8 or 1..9")
    return solutions, clues

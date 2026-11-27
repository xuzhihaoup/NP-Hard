"""Sudoku data helpers. Geometry is used only for validation and diagnostics."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np

SIDE = 9
BOX = 3
N_CELLS = SIDE * SIDE
N_VALUES = SIDE

# A conventional, uniquely solvable example used only by the smoke test.
DEFAULT_PUZZLE = (
    "53..7...."
    "6..195..."
    ".98....6."
    "8...6...3"
    "4..8.3..1"
    "7...2...6"
    ".6....28."
    "...419..5"
    "....8..79"
)


def parse_puzzle(text: str) -> np.ndarray:
    """Parse 81 characters; '.', '0', and '_' are blanks, digits are 1..9."""
    compact = "".join(text.split())
    if len(compact) != N_CELLS:
        raise ValueError(f"Puzzle must contain 81 cells, got {len(compact)}")
    values: list[int] = []
    for char in compact:
        if char in ".0_":
            values.append(-1)
        elif char in "123456789":
            values.append(int(char) - 1)
        else:
            raise ValueError(f"Unsupported puzzle character: {char!r}")
    board = np.asarray(values, dtype=np.int64)
    if not is_consistent_partial(board):
        raise ValueError("Puzzle givens already violate a row, column, or box")
    return board


def format_board(board: np.ndarray) -> str:
    values = np.asarray(board).reshape(SIDE, SIDE)
    rows = []
    for row in range(SIDE):
        cells = ["." if int(v) < 0 else str(int(v) + 1) for v in values[row]]
        rows.append(" ".join(cells[0:3]) + " | " + " ".join(cells[3:6]) + " | " + " ".join(cells[6:9]))
        if row in (2, 5):
            rows.append("------+-------+------")
    return "\n".join(rows)


def _no_duplicate_known(values: np.ndarray) -> bool:
    known = values[values >= 0]
    return len(known) == len(np.unique(known))


def is_consistent_partial(board: np.ndarray) -> bool:
    grid = np.asarray(board).reshape(SIDE, SIDE)
    if np.any((grid < -1) | (grid >= N_VALUES)):
        return False
    if not all(_no_duplicate_known(grid[r]) for r in range(SIDE)):
        return False
    if not all(_no_duplicate_known(grid[:, c]) for c in range(SIDE)):
        return False
    return all(
        _no_duplicate_known(grid[r : r + BOX, c : c + BOX].reshape(-1))
        for r in range(0, SIDE, BOX)
        for c in range(0, SIDE, BOX)
    )


def is_valid_solution(board: np.ndarray, puzzle: np.ndarray | None = None) -> bool:
    flat = np.asarray(board).reshape(-1)
    if flat.shape != (N_CELLS,) or np.any((flat < 0) | (flat >= N_VALUES)):
        return False
    if puzzle is not None:
        given = np.asarray(puzzle).reshape(-1)
        if given.shape != (N_CELLS,) or np.any((given >= 0) & (flat != given)):
            return False
    grid = flat.reshape(SIDE, SIDE)
    target = np.arange(N_VALUES)
    groups = [grid[r] for r in range(SIDE)] + [grid[:, c] for c in range(SIDE)]
    groups += [
        grid[r : r + BOX, c : c + BOX].reshape(-1)
        for r in range(0, SIDE, BOX)
        for c in range(0, SIDE, BOX)
    ]
    return all(np.array_equal(np.sort(group), target) for group in groups)


def sudoku_peer_mask() -> np.ndarray:
    """True exactly for cell pairs sharing a row, column, or box.

    This is an evaluator/oracle. Training and the learned search never call it.
    """
    mask = np.zeros((N_CELLS, N_CELLS), dtype=bool)
    for i in range(N_CELLS):
        ri, ci = divmod(i, SIDE)
        for j in range(i + 1, N_CELLS):
            rj, cj = divmod(j, SIDE)
            peer = ri == rj or ci == cj or (ri // BOX, ci // BOX) == (rj // BOX, cj // BOX)
            mask[i, j] = mask[j, i] = peer
    return mask


def generate_completed_board(seed: int) -> np.ndarray:
    """Generate one legal completed board from the standard Sudoku symmetry orbit."""
    rng = random.Random(seed)
    pattern = lambda row, col: (BOX * (row % BOX) + row // BOX + col) % SIDE

    def shuffled(values: range) -> list[int]:
        return rng.sample(list(values), len(values))

    rows = [band * BOX + row for band in shuffled(range(BOX)) for row in shuffled(range(BOX))]
    cols = [stack * BOX + col for stack in shuffled(range(BOX)) for col in shuffled(range(BOX))]
    digits = shuffled(range(SIDE))
    board = np.asarray([[digits[pattern(row, col)] for col in cols] for row in rows], dtype=np.int64)
    if rng.randrange(2):
        board = board.T
    return board.reshape(-1).copy()


def synthetic_training_set(
    n_boards: int = 1_000,
    clue_count: int = 30,
    *,
    seed: int = 0,
    mask_seed: int = 123,
) -> tuple[np.ndarray, np.ndarray]:
    """Return completed labels and free-cell masks for the local smoke test."""
    if n_boards < 1 or not 0 <= clue_count < N_CELLS:
        raise ValueError("Need positive n_boards and 0 <= clue_count < 81")
    labels = np.stack([generate_completed_board(seed * 1_000_003 + i) for i in range(n_boards)])
    free = np.ones((n_boards, N_CELLS), dtype=bool)
    rng = np.random.default_rng(mask_seed + seed)
    for row in free:
        row[rng.choice(N_CELLS, clue_count, replace=False)] = False
    return labels, free


def load_npz(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """加载作者数据脚本写出的 NPZ，返回完整答案和自由格掩码。

    ``solutions`` 是形状为 ``(N, 81)`` 的完整正确棋盘；``clue_mask=True``
    表示题面给定格。训练代码需要的是哪些格子计入伪似然，因此返回
    ``free = ~clue_mask``。
    """

    with np.load(Path(path)) as data:
        if "solutions" not in data or "clue_mask" not in data:
            raise ValueError("NPZ must contain solutions and clue_mask")
        solutions = np.asarray(data["solutions"], dtype=np.int64)
        clue_mask = np.asarray(data["clue_mask"], dtype=bool)
    if solutions.ndim != 2 or solutions.shape[1] != N_CELLS or clue_mask.shape != solutions.shape:
        raise ValueError("solutions and clue_mask must both have shape (N, 81)")

    # 兼容外部文件常用的显示编码 1..9；模型内部统一使用类别索引 0..8。
    if solutions.size and solutions.min() >= 1 and solutions.max() <= 9:
        solutions = solutions - 1
    if np.any((solutions < 0) | (solutions >= N_VALUES)):
        raise ValueError("solutions must use either digits 0..8 or 1..9")

    # free=True 的格子贡献训练损失；线索格仍保留在完整答案中作为条件上下文。
    return solutions, ~clue_mask


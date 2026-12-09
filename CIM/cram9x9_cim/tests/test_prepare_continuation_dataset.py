from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_continuation_dataset.py"
SPEC = importlib.util.spec_from_file_location("prepare_continuation_dataset", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _write(path: Path, rows: list[np.ndarray]) -> None:
    solutions = np.stack(rows)
    np.savez_compressed(
        path,
        solutions=solutions,
        clue_mask=np.ones_like(solutions),
        ratings=np.arange(len(solutions)),
    )


def test_merge_datasets_is_stable_and_deduplicates(tmp_path: Path) -> None:
    first = np.tile(np.arange(1, 10), 9)
    second = np.roll(first, 1)
    left = tmp_path / "left.npz"
    right = tmp_path / "right.npz"
    _write(left, [first, second])
    _write(right, [second, np.roll(first, 2)])

    merged = MODULE.merge_datasets([left, right])

    assert merged["solutions"].shape == (3, 81)
    assert np.array_equal(merged["source_file_index"], [0, 0, 1])
    assert np.array_equal(merged["source_row_index"], [0, 1, 1])
    assert merged["solutions"].min() == 1
    assert merged["solutions"].max() == 9

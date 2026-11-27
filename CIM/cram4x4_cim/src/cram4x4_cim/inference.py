"""Conditional 4x4 inference by exact categorical clue elimination."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .energy import CategoricalEnergy
from .sampling import NegativePhaseSampler
from .sudoku import N_CELLS, is_consistent_partial, is_valid_solution


@dataclass(frozen=True)
class ConditionalResult:
    """One reconstructed full-board result plus conditional-sampling diagnostics."""

    board: np.ndarray
    energy: float
    valid: bool
    samples: int
    valid_samples: int
    diagnostics: dict[str, Any] = field(default_factory=dict)


def solve_conditionally(
    energy: CategoricalEnergy,
    puzzle: np.ndarray,
    sampler: NegativePhaseSampler,
    *,
    n_samples: int,
    temperature: float,
    seed: int = 0,
    selection_policy: str = "valid_then_energy",
    sampler_step: int = 0,
) -> ConditionalResult:
    """Eliminate clues, sample free cells, and select one reconstructed board.

    ``valid_then_energy`` preserves the historical behavior: if at least one
    sampled board is a valid Sudoku solution, only valid boards compete on
    energy.  ``energy_only`` instead selects the global minimum-energy sample
    without consulting Sudoku validity.  Validity is still computed after
    sampling so experiments can report it as a diagnostic metric.
    """

    clues = np.asarray(puzzle, dtype=np.int64).reshape(-1)
    if n_samples < 1 or temperature <= 0 or not np.isfinite(temperature):
        raise ValueError("n_samples and temperature must be positive")
    if selection_policy not in {"energy_only", "valid_then_energy"}:
        raise ValueError(
            "selection_policy must be 'energy_only' or 'valid_then_energy'"
        )
    if (
        isinstance(sampler_step, (bool, np.bool_))
        or not isinstance(sampler_step, (int, np.integer))
        or sampler_step < 0
    ):
        raise ValueError("sampler_step must be a nonnegative integer")
    if clues.shape != (N_CELLS,):
        raise ValueError("puzzle must have 16 cells")
    if not is_consistent_partial(clues):
        raise ValueError("puzzle clues violate a row, column, or 2x2 box")
    if np.all(clues >= 0):
        valid = is_valid_solution(clues, clues)
        board_energy = float(energy.evaluate(clues))
        return ConditionalResult(
            board=clues.copy(),
            energy=board_energy,
            valid=valid,
            samples=1,
            valid_samples=int(valid),
            diagnostics={
                "free_variables": 0,
                "free_cells": [],
                "requested_samples": n_samples,
                "returned_samples": 1,
                "valid_solution_rate": float(valid),
                "selected_index": 0,
                "selection_policy": selection_policy,
                "selected_without_sudoku_oracle": True,
                "solution_oracle_used_for_selection": False,
                "candidate_valid_mask": [bool(valid)],
                "candidate_energies": [board_energy],
                "candidate_boards": [clues.tolist()],
                "sampler": {"sampler": "none_fully_clued"},
            },
        )
    reduced, free_cells = energy.reduce_clues(clues)
    rng = np.random.default_rng(seed)
    sampled = sampler.sample(
        reduced,
        n_samples,
        temperature,
        rng,
        step=int(sampler_step),
    )
    if sampled.states.shape[1] != len(free_cells):
        raise ValueError(
            "conditional sampler returned states with width "
            f"{sampled.states.shape[1]}, expected {len(free_cells)} free variables"
        )
    boards = np.broadcast_to(clues, (len(sampled.states), N_CELLS)).copy()
    boards[:, free_cells] = sampled.states
    energies = np.asarray(energy.evaluate(boards), dtype=np.float64)
    solution_oracle_used_for_selection = selection_policy == "valid_then_energy"
    if solution_oracle_used_for_selection:
        valid = np.asarray(
            [is_valid_solution(board, clues) for board in boards], dtype=bool
        )
        pool = np.flatnonzero(valid) if valid.any() else np.arange(len(boards))
        selected = int(pool[np.argmin(energies[pool])])
    else:
        # Select before invoking the Sudoku validator.  The oracle-derived mask
        # below is reporting-only and cannot influence this index.
        selected = int(np.argmin(energies))
        valid = np.asarray(
            [is_valid_solution(board, clues) for board in boards], dtype=bool
        )
    return ConditionalResult(
        board=boards[selected].copy(),
        energy=float(energies[selected]),
        valid=bool(valid[selected]),
        samples=len(boards),
        valid_samples=int(valid.sum()),
        diagnostics={
            "free_variables": int(len(free_cells)),
            "free_cells": free_cells.tolist(),
            "requested_samples": n_samples,
            "returned_samples": int(len(boards)),
            "valid_solution_rate": float(valid.mean()),
            "selected_index": selected,
            "selection_policy": selection_policy,
            "selected_without_sudoku_oracle": (
                not solution_oracle_used_for_selection
            ),
            "solution_oracle_used_for_selection": solution_oracle_used_for_selection,
            "candidate_valid_mask": valid.tolist(),
            "candidate_energies": energies.tolist(),
            "candidate_boards": boards.tolist(),
            "sampler": dict(sampled.diagnostics),
        },
    )

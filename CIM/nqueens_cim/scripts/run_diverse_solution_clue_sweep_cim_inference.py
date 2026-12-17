#!/usr/bin/env python3
"""Run eight clue-conditioned problems whose legal outputs must be distinct."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

import run_clue_sweep_cim_inference as base
from run_two_clue_cim_inference import condition_on_ones
from nqueens_cim.encoding import (
    encode_binary_energy,
    maximum_zero_preserving_scale,
    quantize_zero_preserving,
)
from nqueens_cim.inference import load_trained_model
from nqueens_cim.problem import enumerate_solutions, is_valid_board
from cram4x4_cim.kaiwu_backend import pack_blocks


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "n8-diverse-clues1to8-packed-1000-real-20261216"
RUN_PREFIX = "nq8_diverse_clues1to8_20261216"
ROW_ORDER = (0, 4, 2, 6, 1, 5, 3, 7)


def _choose_target_solutions() -> np.ndarray:
    """Choose one diverse legal target for every possible first-row column."""

    solutions = enumerate_solutions(8)
    selected: list[np.ndarray] = []
    for column in range(8):
        candidates = solutions[solutions[:, column] == 1]
        if not len(candidates):
            raise RuntimeError(f"no N=8 solution has a row-1 queen in column {column}")
        if not selected:
            chosen = candidates[0]
        else:
            previous = np.stack(selected)
            # Maximize the minimum Hamming distance to targets already chosen.
            distances = np.not_equal(candidates[:, None, :], previous[None, :, :]).sum(axis=2)
            scores = distances.min(axis=1)
            chosen = candidates[int(np.flatnonzero(scores == scores.max())[0])]
        selected.append(chosen.copy())
    targets = np.stack(selected).astype(np.int8)
    if len(np.unique(targets, axis=0)) != 8:
        raise RuntimeError("target-solution selection is not diverse")
    return targets


def compile_experiment() -> tuple[
    dict[str, Any], list[np.ndarray], list[np.ndarray], list[np.ndarray], Any
]:
    model, payload = load_trained_model(base.CHECKPOINT, require_complete=True)
    if model.n != 8 or int(payload.get("step", -1)) != 79:
        raise ValueError("the completed 80-round N=8 checkpoint is required")
    full_energy = model.to_binary_energy()
    targets = _choose_target_solutions()

    blocks: list[np.ndarray] = []
    free_indices: list[np.ndarray] = []
    clue_indices: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    for block_index, clue_count in enumerate(range(1, 9)):
        target = targets[block_index]
        target_columns = np.argmax(target.reshape(8, 8), axis=1)
        clue_rows = np.asarray(ROW_ORDER[:clue_count], dtype=np.int64)
        clues = clue_rows * 8 + target_columns[clue_rows]
        clues = clues.astype(np.int64)
        if int(clues[0]) != block_index:
            raise RuntimeError("the first-row clue does not identify its target column")
        conditioned, free = condition_on_ones(full_energy, clues)
        encoded = encode_binary_energy(
            conditioned,
            reference_spins=base.REFERENCE_SPINS,
            synchronization_penalty=base.SYNCHRONIZATION_PENALTY,
        )
        scale = min(128.0, maximum_zero_preserving_scale(encoded.matrix))
        quantized = quantize_zero_preserving(encoded.matrix, scale=scale)
        blocks.append(quantized.integer)
        free_indices.append(free)
        clue_indices.append(clues)
        records.append(
            {
                "block_index": block_index,
                "clue_count": clue_count,
                "target_first_row_column_zero_based": block_index,
                "target_solution": target.astype(int).tolist(),
                "target_queen_indices_zero_based": np.flatnonzero(target).astype(int).tolist(),
                "clue_rows_zero_based": clue_rows.astype(int).tolist(),
                "clue_indices_zero_based": clues.astype(int).tolist(),
                "free_logical_spins": int(len(free)),
                "reference_spins": base.REFERENCE_SPINS,
                "physical_spins": int(len(free) + base.REFERENCE_SPINS),
                "quantization_scale": float(scale),
                "integer_minimum": int(quantized.integer.min()),
                "integer_maximum": int(quantized.integer.max()),
                "nonzero_to_zero": int(quantized.nonzero_to_zero),
                "matrix_sha256": base.array_sha256(quantized.integer),
            }
        )

    packed, slices = pack_blocks(blocks, max_spins=1000)
    if packed.shape != (508, 508):
        raise RuntimeError(f"unexpected packed shape: {packed.shape}")
    packed_hash = base.array_sha256(packed)
    plan = {
        "schema": "nqueens-n8-diverse-solution-clue-sweep-plan-v1",
        "clue_schedule": "eight-targets-distinct-first-row-columns-v1",
        "design_guarantee": (
            "Every block fixes row 1 to a different column, so any eight legal "
            "outputs are necessarily pairwise distinct."
        ),
        "checkpoint": str(base.CHECKPOINT.resolve()),
        "checkpoint_sha256": base.base.sha256_file(base.CHECKPOINT),
        "row_order_for_additional_clues_zero_based": list(ROW_ORDER),
        "blocks": records,
        "packed_shape": list(packed.shape),
        "packed_matrix_sha256": packed_hash,
        "slice_bounds": [[int(location.start), int(location.stop)] for location in slices],
        "task_name": f"{RUN_PREFIX}_{packed_hash[:12]}",
        "sample_number": base.SAMPLE_NUMBER,
        "task_mode": "sampling",
        "requested_device_profile": "spqc-1000",
        "max_spins": 1000,
        "planned_remote_tasks": 1,
        "candidate_policy": "first integer-energy minimum per block",
        "nqueens_oracle_used_for_selection": False,
        "post_cim_gibbs_sweeps": 0,
        "post_cim_local_moves": 0,
    }
    return plan, blocks, free_indices, clue_indices, full_energy


def _audit_completed_results() -> None:
    results_path = OUTPUT / "results.json"
    if not results_path.is_file():
        return
    results = json.loads(results_path.read_text(encoding="utf-8"))
    states = np.asarray([record["selected_state"] for record in results["blocks"]], dtype=np.int8)
    valid = np.asarray([is_valid_board(state, 8) for state in states], dtype=bool)
    first_columns = np.argmax(states.reshape(8, 8, 8)[:, 0, :], axis=1)
    distinct = int(len(np.unique(states, axis=0)))
    results["clue_schedule"] = "eight-targets-distinct-first-row-columns-v1"
    results["unique_solution_count"] = distinct
    results["all_eight_distinct"] = bool(distinct == 8)
    results["selected_first_row_columns_zero_based"] = first_columns.astype(int).tolist()
    results["design_guarantee_verified"] = bool(
        valid.all() and np.array_equal(np.sort(first_columns), np.arange(8))
    )
    base.base._atomic_json(results_path, results)
    if not results["design_guarantee_verified"] or not results["all_eight_distinct"]:
        raise RuntimeError("diverse clue experiment did not produce eight distinct legal solutions")


base.OUTPUT = OUTPUT
base.RUN_PREFIX = RUN_PREFIX
base.compile_experiment = compile_experiment


if __name__ == "__main__":
    status = base.main()
    if len(sys.argv) > 1 and sys.argv[1] == "inference-run":
        _audit_completed_results()
    raise SystemExit(status)

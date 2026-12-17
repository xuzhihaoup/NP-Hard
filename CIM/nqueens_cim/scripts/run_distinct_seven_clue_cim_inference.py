#!/usr/bin/env python3
"""Solve eight distinct N=8 targets from seven fixed queens each."""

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
OUTPUT = ROOT / "outputs" / "n8-distinct-seven-clue-packed-1000-real-20261216"
RUN_PREFIX = "nq8_distinct_c7_20261216"
# Never omit row 0: its distinct column guarantees pairwise-distinct outputs.
OMITTED_ROWS = (1, 2, 3, 4, 5, 6, 7, 1)


def compile_experiment() -> tuple[
    dict[str, Any], list[np.ndarray], list[np.ndarray], list[np.ndarray], Any
]:
    model, payload = load_trained_model(base.CHECKPOINT, require_complete=True)
    if model.n != 8 or int(payload.get("step", -1)) != 79:
        raise ValueError("the completed 80-round N=8 checkpoint is required")
    full_energy = model.to_binary_energy()
    solutions = enumerate_solutions(8)

    blocks: list[np.ndarray] = []
    free_indices: list[np.ndarray] = []
    clue_indices: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    targets: list[np.ndarray] = []
    for first_column, omitted_row in enumerate(OMITTED_ROWS):
        candidates = solutions[solutions[:, first_column] == 1]
        candidate_energies = np.asarray(full_energy.evaluate(candidates), dtype=np.float64)
        target = candidates[int(np.flatnonzero(candidate_energies == candidate_energies.min())[0])]
        targets.append(target.copy())
        target_columns = np.argmax(target.reshape(8, 8), axis=1)
        clue_rows = np.asarray([row for row in range(8) if row != omitted_row], dtype=np.int64)
        clues = (clue_rows * 8 + target_columns[clue_rows]).astype(np.int64)
        if first_column not in clues:
            raise RuntimeError("the distinct first-row queen must remain a clue")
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
                "block_index": first_column,
                "clue_count": 7,
                "target_first_row_column_zero_based": first_column,
                "omitted_row_zero_based": int(omitted_row),
                "target_solution": target.astype(int).tolist(),
                "target_float_energy": float(full_energy.evaluate(target)),
                "target_queen_indices_zero_based": np.flatnonzero(target).astype(int).tolist(),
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

    target_bank = np.stack(targets)
    if len(np.unique(target_bank, axis=0)) != 8:
        raise RuntimeError("target solutions are not pairwise distinct")
    packed, slices = pack_blocks(blocks, max_spins=1000)
    if packed.shape != (488, 488):
        raise RuntimeError(f"unexpected packed shape: {packed.shape}")
    packed_hash = base.array_sha256(packed)
    plan = {
        "schema": "nqueens-n8-distinct-seven-clue-packed-plan-v1",
        "clue_schedule": "seven-clues-eight-distinct-first-row-columns-v1",
        "design_guarantee": (
            "Each problem fixes seven queens including a different row-1 column; "
            "any eight legal outputs must therefore be pairwise distinct."
        ),
        "checkpoint": str(base.CHECKPOINT.resolve()),
        "checkpoint_sha256": base.base.sha256_file(base.CHECKPOINT),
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


def audit_completed_results() -> None:
    path = OUTPUT / "results.json"
    if not path.is_file():
        return
    results = json.loads(path.read_text(encoding="utf-8"))
    states = np.asarray([record["selected_state"] for record in results["blocks"]], dtype=np.int8)
    valid = np.asarray([is_valid_board(state, 8) for state in states], dtype=bool)
    first_columns = np.argmax(states.reshape(8, 8, 8)[:, 0, :], axis=1)
    unique_count = int(len(np.unique(states, axis=0)))
    plan = json.loads((OUTPUT / "preflight.json").read_text(encoding="utf-8"))
    targets = np.asarray([record["target_solution"] for record in plan["blocks"]], dtype=np.int8)
    results["clue_schedule"] = plan["clue_schedule"]
    results["unique_solution_count"] = unique_count
    results["all_eight_distinct"] = bool(unique_count == 8)
    results["selected_first_row_columns_zero_based"] = first_columns.astype(int).tolist()
    results["matched_target_count"] = int(np.all(states == targets, axis=1).sum())
    results["design_guarantee_verified"] = bool(
        valid.all() and np.array_equal(np.sort(first_columns), np.arange(8))
    )
    base.base._atomic_json(path, results)
    if not results["design_guarantee_verified"] or not results["all_eight_distinct"]:
        raise RuntimeError("seven-clue experiment did not produce eight distinct legal solutions")


base.OUTPUT = OUTPUT
base.RUN_PREFIX = RUN_PREFIX
base.compile_experiment = compile_experiment


if __name__ == "__main__":
    status = base.main()
    if len(sys.argv) > 1 and sys.argv[1] == "inference-run":
        audit_completed_results()
    raise SystemExit(status)

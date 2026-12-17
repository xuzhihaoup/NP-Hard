#!/usr/bin/env python3
"""Solve diverse legal 1..7 clue problems and combine with formal zero-clue inference."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

import run_clue_sweep_cim_inference as base
from run_two_clue_cim_inference import condition_on_ones
from nqueens_cim.cardinality_probe import enumerate_nonattacking_partial_boards
from nqueens_cim.encoding import (
    encode_binary_energy,
    maximum_zero_preserving_scale,
    quantize_zero_preserving,
)
from nqueens_cim.inference import load_trained_model
from nqueens_cim.problem import is_valid_board
from cram4x4_cim.kaiwu_backend import pack_blocks


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "n8-diverse-clues0to7-packed-1000-real-20261216"
RUN_PREFIX = "nq8_diverse_clues0to7_20261216"
ZERO_SOURCE = ROOT / "outputs" / "n8-rawfreq-x80-zero104-r2000-1000-real-20261215" / "results.json"

# Each row is a legal subset from a different complete solution.  The first
# clue alone already makes that solution the minimum over every compatible
# nonattacking partial board under the learned float energy.
CLUE_SETS = (
    (1,),
    (5, 35),
    (12, 2, 61),
    (25, 5, 44, 59),
    (8, 3, 31, 46, 61),
    (55, 2, 13, 30, 32, 60),
    (6, 11, 17, 31, 37, 40, 50),
)


def compile_experiment() -> tuple[
    dict[str, Any], list[np.ndarray], list[np.ndarray], list[np.ndarray], Any
]:
    model, payload = load_trained_model(base.CHECKPOINT, require_complete=True)
    if model.n != 8 or int(payload.get("step", -1)) != 79:
        raise ValueError("the completed 80-round N=8 checkpoint is required")
    full_energy = model.to_binary_energy()
    partials = enumerate_nonattacking_partial_boards(8)
    partial_energies = np.asarray(full_energy.evaluate(partials), dtype=np.float64)

    blocks: list[np.ndarray] = []
    free_indices: list[np.ndarray] = []
    clue_indices: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    expected_solutions: list[np.ndarray] = []
    for clue_count, configured in enumerate(CLUE_SETS, start=1):
        clues = np.asarray(configured, dtype=np.int64)
        if len(clues) != clue_count or len(np.unique(clues)) != clue_count:
            raise ValueError(f"clue set {clue_count} is malformed")
        compatible = np.all(partials[:, clues] == 1, axis=1)
        ids = np.flatnonzero(compatible)
        if not len(ids):
            raise RuntimeError(f"clue set {clue_count} has no nonattacking completion")
        best = ids[int(np.argmin(partial_energies[ids]))]
        expected = partials[best].copy()
        if not is_valid_board(expected, 8):
            raise RuntimeError(
                f"clue set {clue_count} does not have a complete legal float-energy minimum"
            )
        expected_solutions.append(expected)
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
                "block_index": clue_count - 1,
                "clue_count": clue_count,
                "clue_indices_zero_based": clues.astype(int).tolist(),
                "compatible_nonattacking_state_count": int(len(ids)),
                "expected_float_minimum_solution": expected.astype(int).tolist(),
                "expected_float_minimum_queen_indices": np.flatnonzero(expected).astype(int).tolist(),
                "expected_float_minimum_energy": float(partial_energies[best]),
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

    if len(np.unique(np.stack(expected_solutions), axis=0)) != 7:
        raise RuntimeError("the seven expected conditioned solutions are not distinct")
    zero_payload = json.loads(ZERO_SOURCE.read_text(encoding="utf-8"))
    zero_state = np.asarray(zero_payload["selection"]["selected_state"], dtype=np.int8)
    if not is_valid_board(zero_state, 8):
        raise RuntimeError("formal zero-clue source is not a legal solution")
    if any(np.array_equal(zero_state, state) for state in expected_solutions):
        raise RuntimeError("zero-clue source duplicates a conditioned target")

    packed, slices = pack_blocks(blocks, max_spins=1000)
    if packed.shape != (448, 448):
        raise RuntimeError(f"unexpected packed shape: {packed.shape}")
    packed_hash = base.array_sha256(packed)
    plan = {
        "schema": "nqueens-n8-diverse-zero-to-seven-clue-plan-v1",
        "clue_schedule": "diverse-legal-subsets-zero-to-seven-v1",
        "design": (
            "Zero clues reuse the completed 104-replica formal result.  The seven "
            "new clue sets are legal subsets whose exact nonattacking float-energy "
            "minima are seven distinct complete solutions."
        ),
        "checkpoint": str(base.CHECKPOINT.resolve()),
        "checkpoint_sha256": base.base.sha256_file(base.CHECKPOINT),
        "zero_clue_source": str(ZERO_SOURCE.resolve()),
        "zero_clue_source_sha256": base.base.sha256_file(ZERO_SOURCE),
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
        "candidate_policy": "first integer-energy minimum per conditioned block",
        "nqueens_oracle_used_for_selection": False,
        "post_cim_gibbs_sweeps": 0,
        "post_cim_local_moves": 0,
    }
    return plan, blocks, free_indices, clue_indices, full_energy


def combine_and_audit_results() -> None:
    path = OUTPUT / "results.json"
    if not path.is_file():
        return
    results = json.loads(path.read_text(encoding="utf-8"))
    if results.get("combined_zero_clue_source") is None:
        zero_payload = json.loads(ZERO_SOURCE.read_text(encoding="utf-8"))
        zero_selection = zero_payload["selection"]
        zero_record = {
            "clue_count": 0,
            "clue_indices_zero_based": [],
            "selected_row_index": None,
            "selected_integer_energy": None,
            "minimum_frequency": None,
            "selected_float_energy": float(zero_selection["selected_float_energy"]),
            "selected_state": zero_selection["selected_state"],
            "clues_preserved": True,
            "valid_reporting_only": bool(zero_selection["selected_valid_reporting_only"]),
            "conflicts_reporting_only": zero_selection["selected_conflicts_reporting_only"],
            "source": "completed 104-replica formal zero-clue real-CIM inference",
        }
        results["blocks"] = [zero_record, *results["blocks"]]
        results["combined_zero_clue_source"] = str(ZERO_SOURCE.resolve())
        results["combined_zero_clue_source_sha256"] = base.base.sha256_file(ZERO_SOURCE)
        results["conditioned_packed_spins"] = int(results["packed_spins"])
        results["conditioned_remote_tasks"] = 1
        results["zero_clue_remote_tasks"] = 8
        results["single_packed_remote_task"] = False

    states = np.asarray([record["selected_state"] for record in results["blocks"]], dtype=np.int8)
    valid = np.asarray([is_valid_board(state, 8) for state in states], dtype=bool)
    unique_count = int(len(np.unique(states, axis=0)))
    results["clue_schedule"] = "diverse-legal-subsets-zero-to-seven-v1"
    results["valid_count"] = int(valid.sum())
    results["all_eight_valid"] = bool(valid.all())
    results["unique_solution_count"] = unique_count
    results["all_eight_distinct"] = bool(unique_count == 8)
    results["clue_counts"] = [len(record["clue_indices_zero_based"]) for record in results["blocks"]]
    base.base._atomic_json(path, results)
    if len(states) != 8 or not valid.all() or unique_count != 8:
        raise RuntimeError("diverse zero-to-seven experiment did not yield eight distinct legal results")


base.OUTPUT = OUTPUT
base.RUN_PREFIX = RUN_PREFIX
base.compile_experiment = compile_experiment


if __name__ == "__main__":
    status = base.main()
    if len(sys.argv) > 1 and sys.argv[1] == "inference-run":
        combine_and_audit_results()
    raise SystemExit(status)

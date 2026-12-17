#!/usr/bin/env python3
"""Solve N=8 boards with 0..7 fixed queens in one packed real-CIM call."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

import run_real_cim_inference as base
from run_two_clue_cim_inference import condition_on_ones
from cram4x4_cim.encoding import matrix_energy, spins_to_binary
from cram4x4_cim.kaiwu_backend import CIMRequest, KaiwuBackend, normalize_spin_result, pack_blocks
from nqueens_cim.encoding import (
    decode_multi_reference_spins,
    encode_binary_energy,
    maximum_zero_preserving_scale,
    multi_reference_alignment_mask,
    quantize_zero_preserving,
)
from nqueens_cim.inference import load_trained_model
from nqueens_cim.problem import conflict_counts, is_valid_board


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "outputs" / "n8-rawfreq-p50-r2000-x80-1000-real-20261215" / "model.pt"
SOURCE_RESULT = ROOT / "outputs" / "n8-rawfreq-x80-zero104-r2000-1000-real-20261215" / "results.json"
OUTPUT = ROOT / "outputs" / "n8-clues0to7-packed-1000-real-20261215"
REFERENCE_SPINS = 4
SYNCHRONIZATION_PENALTY = 1.984375
SAMPLE_NUMBER = 2000
RUN_PREFIX = "nq8_clues0to7_packed_20261215"
SCHEDULE_NAME = "nested-prefix"
CLUE_ORDINALS_BY_COUNT = tuple(tuple(range(count)) for count in range(8))


def array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def compile_experiment() -> tuple[dict[str, Any], list[np.ndarray], list[np.ndarray], list[np.ndarray], Any]:
    model, payload = load_trained_model(CHECKPOINT, require_complete=True)
    if model.n != 8 or int(payload.get("step", -1)) != 79:
        raise ValueError("the completed 80-round N=8 checkpoint is required")
    full_energy = model.to_binary_energy()
    source = json.loads(SOURCE_RESULT.read_text(encoding="utf-8"))
    reference = np.asarray(source["selection"]["selected_state"], dtype=np.int8)
    if reference.shape != (64,) or not is_valid_board(reference, 8):
        raise ValueError("the clue source is not a valid N=8 solution")
    ordered_queens = np.flatnonzero(reference)
    if len(ordered_queens) != 8:
        raise ValueError("the clue source must contain eight queens")

    blocks: list[np.ndarray] = []
    free_indices: list[np.ndarray] = []
    clue_indices: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    if (
        len(CLUE_ORDINALS_BY_COUNT) != 8
        or any(len(values) != count for count, values in enumerate(CLUE_ORDINALS_BY_COUNT))
        or any(
            len(set(values)) != len(values)
            or any(value < 0 or value >= 8 for value in values)
            for values in CLUE_ORDINALS_BY_COUNT
        )
    ):
        raise ValueError("clue ordinal schedule is malformed")
    for clue_count in range(8):
        ordinals = np.asarray(CLUE_ORDINALS_BY_COUNT[clue_count], dtype=np.int64)
        clues = ordered_queens[ordinals].astype(np.int64)
        if clue_count:
            conditioned, free = condition_on_ones(full_energy, clues)
        else:
            conditioned, free = full_energy, np.arange(64, dtype=np.int64)
        encoded = encode_binary_energy(
            conditioned,
            reference_spins=REFERENCE_SPINS,
            synchronization_penalty=SYNCHRONIZATION_PENALTY,
        )
        scale = min(128.0, maximum_zero_preserving_scale(encoded.matrix))
        quantized = quantize_zero_preserving(encoded.matrix, scale=scale)
        blocks.append(quantized.integer)
        free_indices.append(free)
        clue_indices.append(clues)
        records.append(
            {
                "clue_count": clue_count,
                "clue_ordinals_within_reference_solution": ordinals.tolist(),
                "clue_indices_zero_based": clues.tolist(),
                "free_logical_spins": int(len(free)),
                "reference_spins": REFERENCE_SPINS,
                "physical_spins": int(len(free) + REFERENCE_SPINS),
                "quantization_scale": float(scale),
                "integer_minimum": int(quantized.integer.min()),
                "integer_maximum": int(quantized.integer.max()),
                "nonzero_to_zero": int(quantized.nonzero_to_zero),
                "matrix_sha256": array_sha256(quantized.integer),
            }
        )

    packed, slices = pack_blocks(blocks, max_spins=1000)
    if packed.shape != (516, 516):
        raise RuntimeError(f"unexpected packed shape: {packed.shape}")
    packed_hash = array_sha256(packed)
    task_name = f"{RUN_PREFIX}_{packed_hash[:12]}"
    plan = {
        "schema": "nqueens-n8-clue-sweep-packed-cim-plan-v1",
        "clue_schedule": SCHEDULE_NAME,
        "checkpoint": str(CHECKPOINT.resolve()),
        "checkpoint_sha256": base.sha256_file(CHECKPOINT),
        "source_result": str(SOURCE_RESULT.resolve()),
        "source_result_sha256": base.sha256_file(SOURCE_RESULT),
        "reference_solution": reference.astype(int).tolist(),
        "reference_queen_indices_zero_based": ordered_queens.astype(int).tolist(),
        "blocks": records,
        "packed_shape": list(packed.shape),
        "packed_matrix_sha256": packed_hash,
        "slice_bounds": [[int(location.start), int(location.stop)] for location in slices],
        "task_name": task_name,
        "sample_number": SAMPLE_NUMBER,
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


def preflight() -> int:
    plan, blocks, free, clues, _ = compile_experiment()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    base._atomic_json(OUTPUT / "preflight.json", plan)
    arrays: dict[str, np.ndarray] = {}
    for index, (block, free_cells, clue_cells) in enumerate(zip(blocks, free, clues, strict=True)):
        arrays[f"block_{index}"] = block
        arrays[f"free_{index}"] = free_cells
        arrays[f"clues_{index}"] = clue_cells
    packed, _ = pack_blocks(blocks, max_spins=1000)
    arrays["packed"] = packed
    base._atomic_npz(OUTPUT / "compiled.npz", **arrays)
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    return 0


def load_reviewed_plan(current: dict[str, Any], blocks: list[np.ndarray]) -> None:
    path = OUTPUT / "preflight.json"
    if not path.is_file():
        raise ValueError("run preflight before inference-run")
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved != current:
        raise ValueError("reviewed preflight differs from current compilation")
    with np.load(OUTPUT / "compiled.npz", allow_pickle=False) as archive:
        packed, _ = pack_blocks(blocks, max_spins=1000)
        if not np.array_equal(archive["packed"], packed):
            raise ValueError("reviewed packed matrix changed")


def inference_run() -> int:
    plan, blocks, free_indices, clue_indices, full_energy = compile_experiment()
    load_reviewed_plan(plan, blocks)
    results_path = OUTPUT / "results.json"
    if results_path.is_file():
        print(results_path.read_text(encoding="utf-8"))
        return 0
    if not os.environ.get("LICENSE_USER_ID") or not os.environ.get("LICENSE_SDK_CODE"):
        raise SystemExit("Kaiwu credentials are required")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    packed, slices = pack_blocks(blocks, max_spins=1000)
    np.save(OUTPUT / "submitted_matrix.npy", packed, allow_pickle=False)
    base._clear_proxy_environment_for_kaiwu()
    backend = KaiwuBackend(
        checkpoint_dir=OUTPUT / "kaiwu_checkpoints",
        poll_seconds=3.0,
        timeout_seconds=1800.0,
        max_attempts=20,
        project_no=None,
    )
    request = CIMRequest(
        matrix=packed,
        task_name=str(plan["task_name"]),
        sample_number=SAMPLE_NUMBER,
        sort_solutions=False,
        max_spins=1000,
        task_mode="sampling",
        requested_device_profile="spqc-1000",
    )
    raw = normalize_spin_result(backend.solve(request), packed.shape[0])
    base._atomic_npz(OUTPUT / "raw_spins.npz", spins=raw)

    restored: list[np.ndarray] = []
    block_results: list[dict[str, Any]] = []
    for block_index, (block, location, free, clues) in enumerate(
        zip(blocks, slices, free_indices, clue_indices, strict=True)
    ):
        clue_count = int(len(clues))
        candidates = raw[:, location]
        integer_energies = np.asarray(matrix_energy(candidates, block), dtype=np.float64)
        selected_row = int(np.flatnonzero(integer_energies == integer_energies.min())[0])
        physical = candidates[selected_row]
        if not bool(multi_reference_alignment_mask(physical, REFERENCE_SPINS)):
            raise RuntimeError(
                f"block {block_index} with {clue_count} clues has unaligned references"
            )
        logical = decode_multi_reference_spins(physical, REFERENCE_SPINS)
        free_state = spins_to_binary(logical).astype(np.int8)
        board = np.zeros(64, dtype=np.int8)
        board[free] = free_state
        board[clues] = 1
        restored.append(board)
        block_results.append(
            {
                "clue_count": clue_count,
                "clue_indices_zero_based": clues.astype(int).tolist(),
                "selected_row_index": selected_row,
                "selected_integer_energy": float(integer_energies[selected_row]),
                "minimum_frequency": float(np.mean(integer_energies == integer_energies.min())),
                "selected_float_energy": float(full_energy.evaluate(board)),
                "selected_state": board.astype(int).tolist(),
                "clues_preserved": bool(np.all(board[clues] == 1)),
                "valid_reporting_only": bool(is_valid_board(board, 8)),
                "conflicts_reporting_only": conflict_counts(board, 8),
            }
        )
    states = np.stack(restored)
    valid = np.asarray([item["valid_reporting_only"] for item in block_results], dtype=bool)
    base._atomic_npz(OUTPUT / "selected_boards.npz", states=states, valid=valid)
    results = {
        "schema": "nqueens-n8-clue-sweep-packed-real-cim-v1",
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": RUN_PREFIX,
        "single_packed_remote_task": True,
        "packed_spins": int(packed.shape[0]),
        "returned_rows": int(len(raw)),
        "all_eight_valid": bool(valid.all()),
        "valid_count": int(valid.sum()),
        "blocks": block_results,
        "evidence": {
            "preflight": str((OUTPUT / "preflight.json").resolve()),
            "preflight_sha256": base.sha256_file(OUTPUT / "preflight.json"),
            "submitted_matrix_sha256": array_sha256(packed),
            "raw_spins_sha256": array_sha256(raw),
            "backend_record": backend.solve_records[-1],
            "post_cim_gibbs_sweeps": 0,
            "post_cim_local_moves": 0,
        },
    }
    base._atomic_json(results_path, results)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "inference-run"))
    args = parser.parse_args()
    return preflight() if args.mode == "preflight" else inference_run()


if __name__ == "__main__":
    raise SystemExit(main())

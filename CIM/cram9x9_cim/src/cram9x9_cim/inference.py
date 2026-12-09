"""Conditional clue elimination and oracle-free candidate selection for 9x9."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any

import numpy as np

from cram4x4_cim.kaiwu_backend import pack_blocks

from .energy import CategoricalEnergy
from .sampling import RealCIMFactorSampler
from .sudoku import N_CELLS, is_consistent_partial, is_valid_solution


@dataclass(frozen=True)
class ConditionalInferenceResult:
    board: np.ndarray
    energy: float
    valid: bool
    diagnostics: dict[str, Any]


def _sha256_array(array: np.ndarray) -> str:
    """Hash the exact bytes submitted to the CIM backend."""

    return hashlib.sha256(
        np.ascontiguousarray(array).tobytes(order="C")
    ).hexdigest()


def verify_clue_reduction_identity(
    energy: CategoricalEnergy,
    puzzle: np.ndarray,
    *,
    seed: int,
    random_states: int = 8,
) -> dict[str, Any]:
    """Prove that substituting clues preserves the floating CRAM energy.

    The identity is checked on deterministic, nontrivial assignments rather
    than only on the dataset solution.  This catches incorrect offset, unary,
    and free/free pair handling before a hardware backend is constructed.
    """

    clues = np.asarray(puzzle, dtype=np.int64).reshape(-1)
    if clues.shape != (N_CELLS,) or not is_consistent_partial(clues):
        raise ValueError("puzzle must be a consistent 81-cell partial board")
    if random_states < 2:
        raise ValueError("random_states must be at least two")
    reduced, free_cells = energy.reduce_clues(clues)
    rng = np.random.default_rng(seed)
    reduced_states = rng.integers(
        0,
        energy.n_values,
        size=(random_states, len(free_cells)),
        dtype=np.int64,
    )
    # Add two structured assignments so the check is not solely random.
    reduced_states[0] = np.arange(len(free_cells)) % energy.n_values
    reduced_states[1] = (
        np.arange(len(free_cells))[::-1] + 3
    ) % energy.n_values
    full_states = np.broadcast_to(clues, (random_states, N_CELLS)).copy()
    full_states[:, free_cells] = reduced_states
    full_values = np.asarray(energy.evaluate(full_states), dtype=np.float64)
    reduced_values = np.asarray(reduced.evaluate(reduced_states), dtype=np.float64)
    errors = np.abs(full_values - reduced_values)
    maximum_error = float(errors.max(initial=0.0))
    if maximum_error > 1e-8:
        raise RuntimeError(
            "clue reduction energy identity exceeded 1e-8: "
            f"{maximum_error:.12g}"
        )
    return {
        "tested_states": int(random_states),
        "free_cells": int(len(free_cells)),
        "maximum_absolute_error": maximum_error,
        "tolerance": 1e-8,
        "passed": True,
    }


def compile_fixed_scale_preflight(
    energy: CategoricalEnergy,
    puzzle: np.ndarray,
    sampler: Any,
    *,
    replicas: int,
    seed: int,
    minimum_learned_k_survival_rate: float,
    maximum_nonzero_to_zero_rate: float,
) -> dict[str, Any]:
    """Compile every zero-perturbation inference matrix without a backend.

    This intentionally reuses the sampler's compiler, but never calls
    :meth:`sample`; therefore it cannot submit a task.  The returned hashes are
    the contract later compared with both the formal recompilation and every
    backend submission.
    """

    if replicas < 1:
        raise ValueError("replicas must be positive")
    if not 0.0 <= minimum_learned_k_survival_rate <= 1.0:
        raise ValueError("minimum learned-K survival rate must be in [0,1]")
    if not 0.0 <= maximum_nonzero_to_zero_rate <= 1.0:
        raise ValueError("maximum nonzero-to-zero rate must be in [0,1]")
    clues = np.asarray(puzzle, dtype=np.int64).reshape(-1)
    if clues.shape != (N_CELLS,) or not is_consistent_partial(clues):
        raise ValueError("puzzle must be a consistent 81-cell partial board")
    reduced, free_cells = energy.reduce_clues(clues)
    identity = verify_clue_reduction_identity(energy, clues, seed=seed + 1_000_003)

    # Validate all frozen integer levels before invoking the compiler so an
    # invalid manifest fails with a precise contract error instead of a lower
    # level int8 overflow.
    references = int(sampler.reference_spins)
    if references != 8:
        raise RuntimeError("formal 9x9 inference requires exactly 8 reference spins")
    scale_ceiling = float(sampler.quantization_scale)
    if scale_ceiling != 48.0:
        raise RuntimeError(
            "formal 9x9 inference requires quantization scale ceiling 48"
        )
    onehot_penalty = float(sampler.onehot_penalty)
    if onehot_penalty <= 0 or not np.isfinite(onehot_penalty):
        raise RuntimeError("formal inference one-hot penalty must be positive and finite")
    ceiling_onehot = int(np.rint(-onehot_penalty * scale_ceiling / 4.0))
    if not -128 <= ceiling_onehot <= -1:
        raise RuntimeError(
            "formal inference one-hot integer edge must be in [-128,-1]"
        )
    synchronization_penalty = float(sampler.synchronization_penalty)
    if synchronization_penalty <= 0 or not np.isfinite(synchronization_penalty):
        raise RuntimeError(
            "formal inference synchronization penalty must be positive and finite"
        )
    ceiling_sync = int(
        np.rint(synchronization_penalty * scale_ceiling / 2.0)
    )
    if ceiling_sync != 127:
        raise RuntimeError(
            "formal inference synchronization edge is not 127 at the ceiling"
        )

    # _compile_blocks is the single compiler used by sample(); calling it here
    # makes preflight and runtime byte-for-byte comparable without introducing
    # a second encoding implementation.
    blocks, metadata, logical_spins = sampler._compile_blocks(  # noqa: SLF001
        reduced,
        replicas,
        1.0,
        np.random.default_rng(seed),
    )
    if len(blocks) != replicas or len(metadata) != replicas:
        raise RuntimeError("preflight compiler returned the wrong replica count")
    effective_scales = {
        float(record["common_step_scale"]) for record in metadata
    }
    if len(effective_scales) != 1:
        raise RuntimeError("compiled replicas did not share one effective scale")
    effective_scale = effective_scales.pop()
    if not 0.0 < effective_scale <= scale_ceiling:
        raise RuntimeError("compiled effective scale exceeds its declared ceiling")
    expected_onehot = int(np.rint(-onehot_penalty * effective_scale / 4.0))
    expected_sync = int(
        np.rint(synchronization_penalty * effective_scale / 2.0)
    )
    physical_spins = int(logical_spins + references)
    max_physical_spins = int(sampler.max_physical_spins)
    if physical_spins > max_physical_spins or max_physical_spins > 1000:
        raise RuntimeError("conditioned matrix exceeds the declared CIM spin limit")
    capacity = max_physical_spins // physical_spins
    if capacity < 1:
        raise RuntimeError("conditioned matrix cannot fit one hardware replica")

    logical_variables = np.arange(logical_spins) // reduced.n_values
    logical_upper = np.triu(np.ones((logical_spins, logical_spins), dtype=bool), 1)
    same_variable = logical_upper & (
        logical_variables[:, None] == logical_variables[None, :]
    )
    reference_upper = np.triu(np.ones((references, references), dtype=bool), 1)
    individual_hashes: list[str] = []
    for block, record in zip(blocks, metadata, strict=True):
        if block.shape != (physical_spins, physical_spins):
            raise RuntimeError("compiled block has an unexpected physical width")
        if int(block.min(initial=0)) < -128 or int(block.max(initial=0)) > 127:
            raise RuntimeError("compiled block exceeds signed int8")
        block_hash = _sha256_array(block)
        if block_hash != record["integer_matrix_sha256"]:
            raise RuntimeError("compiler metadata matrix hash mismatch")
        individual_hashes.append(block_hash)
        if float(record["common_step_scale"]) != effective_scale:
            raise RuntimeError("compiled block used a different effective scale")
        if (
            record.get("quantization_scale_policy")
            != "adaptive-under-fixed-ceiling"
        ):
            raise RuntimeError("compiled block did not use the scale-ceiling policy")
        if int(record.get("exact_zero_to_nonzero", -1)) != 0:
            raise RuntimeError("zero-preserving compilation leaked an exact zero")
        if float(record["nonzero_to_zero_rate"]) > maximum_nonzero_to_zero_rate:
            raise RuntimeError("nonzero-to-zero rate exceeded the manifest gate")
        if (
            float(record["learned_k_cross_variable_logical_edge_survival_rate"])
            < minimum_learned_k_survival_rate
        ):
            raise RuntimeError("conditioned learned-K survival fell below the manifest gate")
        if float(record["same_variable_onehot_edge_survival_rate"]) != 1.0:
            raise RuntimeError("one-hot edge survival is not exactly one")
        if float(record["reference_sync_coupling_survival_rate"]) != 1.0:
            raise RuntimeError("reference-sync edge survival is not exactly one")
        if (
            int(record.get("expected_onehot_same_variable_integer_edge", 0))
            != expected_onehot
        ):
            raise RuntimeError("compiler metadata one-hot integer edge is inconsistent")
        if not np.all(
            block[:logical_spins, :logical_spins][same_variable]
            == expected_onehot
        ):
            raise RuntimeError(
                "submitted one-hot edges differ from the manifest-bound level"
            )
        reference_block = block[logical_spins:, logical_spins:]
        if not np.all(reference_block[reference_upper] == expected_sync):
            raise RuntimeError(
                "submitted reference-sync edges differ from the effective scale"
            )

    packed_hashes: list[str] = []
    packed_shapes: list[list[int]] = []
    packed_replica_counts: list[int] = []
    for start in range(0, replicas, capacity):
        stop = min(start + capacity, replicas)
        packed, _ = pack_blocks(blocks[start:stop], max_spins=max_physical_spins)
        packed_hashes.append(_sha256_array(packed))
        packed_shapes.append([int(value) for value in packed.shape])
        packed_replica_counts.append(stop - start)

    learned_survival = min(
        float(record["learned_k_cross_variable_logical_edge_survival_rate"])
        for record in metadata
    )
    maximum_zero_loss = max(float(record["nonzero_to_zero_rate"]) for record in metadata)
    return {
        "compiler": "MultiReferenceCIMFactorSampler._compile_blocks",
        "candidate_policy": "blockwise_map",
        "perturbation_during_inference": False,
        "replicas": int(replicas),
        "free_cells": int(len(free_cells)),
        "logical_spins_per_replica": int(logical_spins),
        "reference_spins_per_replica": references,
        "physical_spins_per_replica": physical_spins,
        "max_physical_spins": max_physical_spins,
        "replicas_per_task": capacity,
        "planned_remote_tasks": len(packed_hashes),
        "quantization_scale": scale_ceiling,
        "effective_quantization_scale": effective_scale,
        "quantization_scale_policy": "adaptive-under-fixed-ceiling",
        "integer_minimum": min(int(block.min(initial=0)) for block in blocks),
        "integer_maximum": max(int(block.max(initial=0)) for block in blocks),
        "expected_onehot_integer_edge": expected_onehot,
        "observed_onehot_integer_values": [expected_onehot],
        "expected_reference_sync_integer_edge": expected_sync,
        "observed_reference_sync_integer_values": [expected_sync],
        "exact_zero_to_nonzero": int(
            sum(int(record["exact_zero_to_nonzero"]) for record in metadata)
        ),
        "minimum_onehot_edge_survival_rate": min(
            float(record["same_variable_onehot_edge_survival_rate"])
            for record in metadata
        ),
        "minimum_reference_sync_survival_rate": min(
            float(record["reference_sync_coupling_survival_rate"])
            for record in metadata
        ),
        "minimum_learned_k_cross_variable_edge_survival_rate": learned_survival,
        "required_minimum_learned_k_cross_variable_edge_survival_rate": float(
            minimum_learned_k_survival_rate
        ),
        "maximum_nonzero_to_zero_rate": maximum_zero_loss,
        "allowed_maximum_nonzero_to_zero_rate": float(
            maximum_nonzero_to_zero_rate
        ),
        "integer_matrix_sha256": individual_hashes,
        "unique_integer_matrix_sha256": sorted(set(individual_hashes)),
        "packed_matrix_sha256": packed_hashes,
        "packed_shapes": packed_shapes,
        "packed_replica_counts": packed_replica_counts,
        "clue_reduction_energy_identity": identity,
        "passed": True,
    }


def validate_runtime_matrix_hashes(
    preflight: dict[str, Any], diagnostics: dict[str, Any]
) -> dict[str, Any]:
    """Bind every matrix actually submitted by ``sample`` to preflight."""

    records = diagnostics.get("task_records")
    if not isinstance(records, list) or not records:
        raise RuntimeError("runtime sampler omitted task matrix evidence")
    actual_packed = [str(record["packed_matrix_sha256"]) for record in records]
    expected_packed = [str(value) for value in preflight["packed_matrix_sha256"]]
    if actual_packed != expected_packed:
        raise RuntimeError("runtime packed matrices differ from offline preflight")
    actual_individual = [
        str(block["integer_matrix_sha256"])
        for record in records
        for block in record.get("blocks", [])
    ]
    expected_individual = [
        str(value) for value in preflight["integer_matrix_sha256"]
    ]
    if actual_individual != expected_individual:
        raise RuntimeError("runtime replica matrices differ from offline preflight")
    backend_hashes: list[str] = []
    for record in records:
        backend_record = record.get("backend_record")
        if not isinstance(backend_record, dict):
            raise RuntimeError("formal inference lacks backend matrix-hash evidence")
        backend_hash = str(backend_record.get("matrix_sha256"))
        if backend_hash != str(record["packed_matrix_sha256"]):
            raise RuntimeError("backend matrix hash differs from sampler task record")
        backend_hashes.append(backend_hash)
    return {
        "offline_preflight_match": True,
        "individual_replica_matrix_sha256": actual_individual,
        "submitted_packed_matrix_sha256": actual_packed,
        "backend_record_matrix_sha256": backend_hashes,
        "submitted_tasks": len(records),
    }


def evaluate_states_chunked(
    energy: CategoricalEnergy, states: np.ndarray, *, edge_chunk: int = 256
) -> np.ndarray:
    values = np.asarray(states, dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != energy.n_variables:
        raise ValueError("states and energy width differ")
    result = np.full(len(values), energy.offset, dtype=np.float64)
    result += energy.unary[
        np.arange(energy.n_variables)[None, :], values
    ].sum(axis=1)
    for start in range(0, len(energy.pairs), edge_chunk):
        stop = min(start + edge_chunk, len(energy.pairs))
        pairs = energy.pairs[start:stop]
        edge_ids = np.arange(stop - start)[None, :]
        result += energy.pair_costs[start:stop][
            edge_ids,
            values[:, pairs[:, 0]],
            values[:, pairs[:, 1]],
        ].sum(axis=1)
    return result


def solve_with_real_cim(
    energy: CategoricalEnergy,
    puzzle: np.ndarray,
    sampler: RealCIMFactorSampler,
    *,
    replicas: int,
    seed: int,
    task_step: int,
) -> ConditionalInferenceResult:
    """Use clue reduction, real CIM rows, and learned energy only for selection."""

    clues = np.asarray(puzzle, dtype=np.int64).reshape(-1)
    if clues.shape != (N_CELLS,) or not is_consistent_partial(clues):
        raise ValueError("puzzle must be a consistent 81-cell partial board")
    if np.all(clues >= 0):
        value = float(energy.evaluate(clues))
        valid = is_valid_solution(clues, clues)
        return ConditionalInferenceResult(
            clues.copy(),
            value,
            valid,
            {
                "free_cells": [],
                "selection_policy": "learned_float_energy_only",
                "solution_oracle_used_for_selection": False,
                "candidate_count": 1,
                "unique_candidate_count": 1,
                "selected_index": 0,
                "selected_valid_reporting_only": valid,
                "sampler": {"sampler": "none_fully_clued"},
            },
        )
    reduced, free_cells = energy.reduce_clues(clues)
    batch = sampler.sample(
        reduced,
        perturbations=replicas,
        temperature=1.0,
        rng=np.random.default_rng(seed),
        step=task_step,
        candidate_policy="blockwise_map",
    )
    if len(batch.states) > replicas:
        raise RuntimeError(
            f"sampler returned {len(batch.states)} candidates for only {replicas} replicas"
        )
    if batch.states.ndim != 2 or batch.states.shape[1] != len(free_cells):
        raise RuntimeError(
            "conditional sampler returned an invalid categorical-state shape: "
            f"{batch.states.shape}, expected (*,{len(free_cells)})"
        )
    # A strict hardware decoder may reject a replica when its integer-MAP row
    # has misaligned references or is not one-hot.  Keep the surviving MAP
    # winners instead of silently replacing a defective minimum by a
    # higher-energy row.  The sampler already raises if no replica survives.
    boards = np.broadcast_to(clues, (len(batch.states), N_CELLS)).copy()
    boards[:, free_cells] = batch.states
    unique_boards, first_indices, raw_to_unique, multiplicities = np.unique(
        boards,
        axis=0,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    unique_energies = evaluate_states_chunked(energy, unique_boards)
    raw_energies = unique_energies[raw_to_unique]
    selected_unique = int(np.argmin(unique_energies))
    selected = int(first_indices[selected_unique])
    board = unique_boards[selected_unique].copy()
    # The selected index is frozen before any Sudoku rule check.  Everything
    # below is reporting-only and cannot affect the returned board.
    valid_mask = np.asarray(
        [is_valid_solution(candidate, clues) for candidate in unique_boards],
        dtype=bool,
    )
    selected_valid = bool(valid_mask[selected_unique])
    top_order = np.argsort(unique_energies, kind="stable")[: min(64, len(unique_boards))]
    histogram_counts, histogram_edges = np.histogram(
        unique_energies, bins=min(40, max(1, int(np.sqrt(len(unique_energies)))))
    )
    logical_spins = int(len(free_cells) * energy.n_values)
    physical_spins = int(
        batch.diagnostics.get(
            "physical_spins_per_block",
            logical_spins + int(getattr(sampler, "reference_spins", 1)),
        )
    )
    reference_spins = physical_spins - logical_spins
    return ConditionalInferenceResult(
        board=board,
        energy=float(unique_energies[selected_unique]),
        valid=selected_valid,
        diagnostics={
            "free_cells": free_cells.tolist(),
            "free_variables": int(len(free_cells)),
            "logical_spins": logical_spins,
            "reference_spins": reference_spins,
            "physical_spins": physical_spins,
            "selection_policy": "learned_float_energy_only",
            "candidate_generation_policy": (
                "at_most_one_strictly_decoded_integer_MAP_winner_per_"
                "zero_perturbation_replica"
            ),
            "solution_oracle_used_for_selection": False,
            "requested_replicas": int(replicas),
            "retained_replica_candidates": int(len(boards)),
            "rejected_replica_candidates": int(replicas - len(boards)),
            "all_replicas_retained": bool(len(boards) == replicas),
            "candidate_count": int(len(boards)),
            "unique_candidate_count": int(len(unique_boards)),
            "duplicate_rate": float(1.0 - len(unique_boards) / len(boards)),
            "selected_raw_first_index": selected,
            "selected_unique_index": selected_unique,
            "selected_multiplicity": int(multiplicities[selected_unique]),
            "selected_valid_reporting_only": selected_valid,
            "unique_valid_candidates_reporting_only": int(valid_mask.sum()),
            "unique_valid_rate_reporting_only": float(valid_mask.mean()),
            "minimum_energy": float(unique_energies[selected_unique]),
            "energy_median": float(np.median(unique_energies)),
            "energy_maximum": float(unique_energies.max()),
            "energy_quantiles": {
                str(quantile): float(np.quantile(unique_energies, quantile))
                for quantile in (0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)
            },
            "energy_histogram_counts": histogram_counts.tolist(),
            "energy_histogram_edges": histogram_edges.tolist(),
            "candidate_boards": unique_boards.tolist(),
            "candidate_float_energies": unique_energies.tolist(),
            "candidate_multiplicities": multiplicities.tolist(),
            "candidate_valid_reporting_only": valid_mask.tolist(),
            "raw_candidate_boards": boards.tolist(),
            "raw_candidate_float_energies": raw_energies.tolist(),
            "raw_candidate_to_unique_index": raw_to_unique.tolist(),
            "top_candidate_boards": unique_boards[top_order].tolist(),
            "top_candidate_energies": unique_energies[top_order].tolist(),
            "top_candidate_valid_reporting_only": valid_mask[top_order].tolist(),
            "replica_winner_records": [
                block
                for task in batch.diagnostics["task_records"]
                for block in task["blocks"]
            ],
            "sampler": batch.diagnostics,
        },
    )


__all__ = [
    "ConditionalInferenceResult",
    "compile_fixed_scale_preflight",
    "evaluate_states_chunked",
    "solve_with_real_cim",
    "validate_runtime_matrix_hashes",
    "verify_clue_reduction_identity",
]

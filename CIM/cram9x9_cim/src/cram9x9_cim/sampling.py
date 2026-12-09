"""Real-Kaiwu factor-perturbed sampling for 9x9 categorical energies."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from cram4x4_cim.kaiwu_backend import (
    CIMBackend,
    CIMRequest,
    KaiwuBackend,
    normalize_spin_result,
    pack_blocks,
    perturb_ising_factors,
)

from .encoding import (
    categorical_to_qubo,
    compile_reference_matrix,
    decode_onehot,
    decode_reference_spin,
    matrix_energy,
    onehot_valid_mask,
    maximum_zero_preserving_scale,
    quantize_zero_preserving,
    qubo_to_ising,
    spins_to_binary,
)
from .energy import CategoricalEnergy


@dataclass(frozen=True)
class HardwareSampleBatch:
    states: np.ndarray
    diagnostics: dict[str, Any]
    # For training, this is parallel to ``states`` and records the independent
    # perturbation Hamiltonian that produced each retained row.  Keeping it out
    # of ``diagnostics`` avoids turning a potentially large integer vector into
    # JSON while still making the nested-Monte-Carlo sampling unit explicit.
    # Inference and legacy callers may leave it unset.
    source_perturbation_ids: np.ndarray | None = None


def _sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes(order="C")).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


@dataclass
class RealCIMFactorSampler:
    """Submit independently perturbed Hamiltonians and retain their real rows.

    The full 9x9 energy needs 729 logical one-hot spins and one reference spin,
    so a 1000-spin task holds exactly one full-board perturbation.  Reduced
    conditional inference energies may fit more than one block.
    """

    backend: CIMBackend
    evidence_dir: str | Path
    task_prefix: str
    onehot_penalty: float = 8.0
    unary_scale: float = 0.2
    pairwise_scale: float = 0.9
    quantization_scale: float | None = None
    sample_number: int = 2000
    max_physical_spins: int = 1000
    requested_device_profile: str = "spqc-1000"
    task_mode: str = "sampling"
    canonicalize_gauge: bool = True
    remote_tasks_used: int = 0

    def _compile_blocks(
        self,
        energy: CategoricalEnergy,
        perturbations: int,
        temperature: float,
        rng: np.random.Generator,
    ) -> tuple[list[np.ndarray], list[dict[str, Any]], int]:
        if perturbations < 1:
            raise ValueError("perturbations must be positive")
        if temperature <= 0 or not np.isfinite(temperature):
            raise ValueError("temperature must be finite and positive")
        canonical = energy.canonicalized() if self.canonicalize_gauge else energy
        base = qubo_to_ising(categorical_to_qubo(canonical, self.onehot_penalty))
        floating_blocks: list[np.ndarray] = []
        for block_index in range(perturbations):
            perturbed = perturb_ising_factors(
                base,
                unary_scale=self.unary_scale * temperature,
                pairwise_scale=self.pairwise_scale * temperature,
                rng=rng,
            )
            floating = compile_reference_matrix(perturbed)
            floating_blocks.append(floating)

        # One positive scale is shared by every independent perturbation.  A
        # configured fixed scale also stays unchanged across optimizer steps,
        # so increasing P cannot be cancelled by a smaller adaptive scale.
        if self.quantization_scale is not None and (
            not np.isfinite(self.quantization_scale)
            or self.quantization_scale <= 0
        ):
            raise ValueError("quantization_scale must be finite and positive")
        common_scale = (
            float(self.quantization_scale)
            if self.quantization_scale is not None
            else maximum_zero_preserving_scale(np.stack(floating_blocks))
        )
        base_matrix = compile_reference_matrix(base)
        base_integer = np.rint(base_matrix * common_scale).astype(np.int16)
        blocks: list[np.ndarray] = []
        metadata: list[dict[str, Any]] = []
        logical_pair_mask = np.triu(
            np.ones((base.n_spins, base.n_spins), dtype=bool), 1
        )
        logical_variables = np.arange(base.n_spins) // energy.n_values
        same_variable_mask = logical_pair_mask & (
            logical_variables[:, None] == logical_variables[None, :]
        )
        cross_variable_mask = logical_pair_mask & (
            logical_variables[:, None] != logical_variables[None, :]
        )
        for block_index, floating in enumerate(floating_blocks):
            quantized = quantize_zero_preserving(floating, scale=common_scale)
            blocks.append(quantized.integer)
            float_delta = floating - base_matrix
            integer_delta = quantized.integer - base_integer
            pair_float_changed = float_delta[:-1, :-1][logical_pair_mask]
            pair_integer_changed = integer_delta[:-1, :-1][logical_pair_mask]
            reference_float_changed = float_delta[:-1, -1]
            reference_integer_changed = integer_delta[:-1, -1]
            pair_before = int(np.count_nonzero(pair_float_changed))
            pair_after = int(np.count_nonzero(pair_integer_changed))
            reference_before = int(np.count_nonzero(reference_float_changed))
            reference_after = int(np.count_nonzero(reference_integer_changed))
            logical_floating = floating[:-1, :-1]
            logical_integer = quantized.integer[:-1, :-1]
            cross_float = logical_floating[cross_variable_mask]
            cross_integer = logical_integer[cross_variable_mask]
            same_float = logical_floating[same_variable_mask]
            same_integer = logical_integer[same_variable_mask]
            cross_float_nonzero = int(np.count_nonzero(cross_float))
            cross_integer_nonzero = int(np.count_nonzero(cross_integer))
            same_float_nonzero = int(np.count_nonzero(same_float))
            same_integer_nonzero = int(np.count_nonzero(same_integer))
            metadata.append(
                {
                    "block_index": block_index,
                    "float_matrix_sha256": _sha256_array(floating),
                    "integer_matrix_sha256": quantized.sha256,
                    "zero_preserving_scale": quantized.scale,
                    "integer_minimum": int(quantized.integer.min()),
                    "integer_maximum": int(quantized.integer.max()),
                    "maximum_absolute_reconstruction_error": quantized.maximum_absolute_error,
                    "root_mean_square_reconstruction_error": quantized.root_mean_square_error,
                    "nonzero_coefficients": quantized.nonzero_coefficients,
                    "nonzero_to_zero": quantized.nonzero_to_zero,
                    "nonzero_to_zero_rate": (
                        quantized.nonzero_to_zero / quantized.nonzero_coefficients
                        if quantized.nonzero_coefficients
                        else 0.0
                    ),
                    "exact_zero_to_nonzero": 0,
                    "common_step_scale": common_scale,
                    "quantization_scale_policy": (
                        "fixed-across-training"
                        if self.quantization_scale is not None
                        else "adaptive-per-step"
                    ),
                    "configured_quantization_scale": self.quantization_scale,
                    "expected_onehot_same_variable_integer_edge": int(
                        np.rint(-self.onehot_penalty * common_scale / 4.0)
                    ),
                    "logical_pair_perturbations_nonzero_before_quantization": pair_before,
                    "logical_pair_perturbations_nonzero_after_quantization": pair_after,
                    "logical_pair_perturbation_survival_rate": (
                        pair_after / pair_before if pair_before else 1.0
                    ),
                    "reference_field_perturbations_nonzero_before_quantization": reference_before,
                    "reference_field_perturbations_nonzero_after_quantization": reference_after,
                    "reference_field_perturbation_survival_rate": (
                        reference_after / reference_before if reference_before else 1.0
                    ),
                    "cross_variable_logical_edges_total": int(
                        np.count_nonzero(cross_variable_mask)
                    ),
                    "cross_variable_logical_edges_float_nonzero": (
                        cross_float_nonzero
                    ),
                    "cross_variable_logical_edges_integer_nonzero": (
                        cross_integer_nonzero
                    ),
                    "cross_variable_logical_edges_nonzero_to_zero": int(
                        np.count_nonzero((cross_float != 0.0) & (cross_integer == 0))
                    ),
                    "cross_variable_logical_edge_survival_rate": (
                        cross_integer_nonzero / cross_float_nonzero
                        if cross_float_nonzero
                        else 1.0
                    ),
                    "same_variable_onehot_edges_total": int(
                        np.count_nonzero(same_variable_mask)
                    ),
                    "same_variable_onehot_edges_float_nonzero": same_float_nonzero,
                    "same_variable_onehot_edges_integer_nonzero": same_integer_nonzero,
                    "same_variable_onehot_edges_nonzero_to_zero": int(
                        np.count_nonzero((same_float != 0.0) & (same_integer == 0))
                    ),
                    "same_variable_onehot_edge_survival_rate": (
                        same_integer_nonzero / same_float_nonzero
                        if same_float_nonzero
                        else 1.0
                    ),
                }
            )
        return blocks, metadata, base.n_spins

    def sample(
        self,
        energy: CategoricalEnergy,
        *,
        perturbations: int,
        temperature: float,
        rng: np.random.Generator,
        step: int,
        candidate_policy: str = "all_returned",
    ) -> HardwareSampleBatch:
        if self.task_mode != "sampling":
            raise ValueError("this experiment requires Kaiwu Sampling mode")
        if not 10 <= self.sample_number <= 2000:
            raise ValueError("sample_number must be in [10,2000]")
        if candidate_policy not in {"all_returned", "blockwise_map"}:
            raise ValueError("unknown candidate policy")
        blocks, block_metadata, logical_spins = self._compile_blocks(
            energy, perturbations, temperature, rng
        )
        physical_spins = logical_spins + 1
        blocks_per_task = self.max_physical_spins // physical_spins
        if blocks_per_task < 1:
            raise ValueError(
                f"one block needs {physical_spins} spins, above {self.max_physical_spins}"
            )

        evidence = Path(self.evidence_dir)
        inputs = evidence / "inputs"
        raw_dir = evidence / "raw_tasks"
        record_dir = evidence / "task_records"
        for directory in (inputs, raw_dir, record_dir):
            directory.mkdir(parents=True, exist_ok=True)

        accepted: list[np.ndarray] = []
        accepted_sources: list[int] = []
        task_records: list[dict[str, Any]] = []
        invalid_rows = 0
        candidate_rows = 0
        for shard, start in enumerate(range(0, len(blocks), blocks_per_task)):
            stop = min(start + blocks_per_task, len(blocks))
            packed, slices = pack_blocks(
                blocks[start:stop], max_spins=self.max_physical_spins
            )
            packed_hash = _sha256_array(packed)
            task_name = (
                f"{self.task_prefix}_s{step:04d}_p{shard:04d}_"
                f"b{start:04d}-{stop:04d}_{packed_hash[:12]}"
            )
            input_path = inputs / f"step_{step:04d}_task_{shard:04d}.npy"
            np.save(input_path, packed)
            request = CIMRequest(
                packed,
                task_name,
                sample_number=self.sample_number,
                sort_solutions=False,
                max_spins=self.max_physical_spins,
                task_mode="sampling",
                requested_device_profile=self.requested_device_profile,
            )
            raw = normalize_spin_result(
                self.backend.solve(request), packed.shape[0]
            )
            self.remote_tasks_used += 1
            result_hash = _sha256_array(raw)
            np.savez_compressed(
                raw_dir / f"step_{step:04d}_task_{shard:04d}.npz",
                raw=raw,
                packed_matrix=packed,
            )

            per_block: list[dict[str, Any]] = []
            for local_block, location in enumerate(slices):
                global_block = start + local_block
                block_raw = raw[:, location]
                logical = decode_reference_spin(block_raw)
                binary = spins_to_binary(logical)
                valid_mask = onehot_valid_mask(
                    binary, energy.n_variables, energy.n_values
                )
                decoded = (
                    decode_onehot(
                        binary[valid_mask], energy.n_variables, energy.n_values
                    )
                    if valid_mask.any()
                    else np.empty((0, energy.n_variables), dtype=np.int64)
                )
                integer_energies = np.asarray(
                    matrix_energy(block_raw, blocks[global_block]), dtype=np.float64
                )
                selected_row_index: int | None = None
                selected_integer_energy: float | None = None
                selected_onehot_valid: bool | None = None
                selected_state: list[int] | None = None
                if candidate_policy == "all_returned":
                    retained = decoded
                else:
                    # MAP is defined by the submitted integer Hamiltonian, not by
                    # Sudoku rules or a post-hoc constrained search.  If its first
                    # minimum row is not one-hot valid, the block contributes no
                    # categorical candidate (with P=8 the zero-perturbation minima
                    # are expected to be one-hot).
                    minimum = integer_energies.min()
                    retained_index = int(
                        np.flatnonzero(integer_energies == minimum)[0]
                    )
                    selected_row_index = retained_index
                    selected_integer_energy = float(integer_energies[retained_index])
                    selected_onehot_valid = bool(valid_mask[retained_index])
                    if valid_mask[retained_index]:
                        retained = decode_onehot(
                            binary[retained_index],
                            energy.n_variables,
                            energy.n_values,
                        )[None, :]
                        selected_state = retained[0].tolist()
                    else:
                        retained = np.empty((0, energy.n_variables), dtype=np.int64)
                accepted.extend(retained)
                accepted_sources.extend([global_block] * len(retained))
                candidate_rows += len(block_raw)
                invalid_rows += int((~valid_mask).sum())
                unique_valid = int(len(np.unique(decoded, axis=0))) if len(decoded) else 0
                per_block.append(
                    {
                        **block_metadata[global_block],
                        "perturbation_id": global_block,
                        "repeat_id": 0,
                        "returned_rows": int(len(block_raw)),
                        "onehot_valid_rows": int(valid_mask.sum()),
                        "onehot_invalid_rows": int((~valid_mask).sum()),
                        "onehot_valid_rate": float(valid_mask.mean()),
                        "unique_valid_states": unique_valid,
                        "duplicate_rate_among_valid": (
                            float(1.0 - unique_valid / len(decoded)) if len(decoded) else 0.0
                        ),
                        "integer_energy_minimum": float(integer_energies.min()),
                        "integer_energy_mean": float(integer_energies.mean()),
                        "returned_batch_minimum_frequency": float(
                            np.mean(integer_energies == integer_energies.min())
                        ),
                        "retained_states": int(len(retained)),
                        "selected_row_index": selected_row_index,
                        "selected_integer_energy": selected_integer_energy,
                        "selected_onehot_valid": selected_onehot_valid,
                        "selected_categorical_state": selected_state,
                    }
                )

            backend_record = None
            if type(self.backend) is KaiwuBackend:
                if not self.backend.solve_records:
                    raise RuntimeError("real Kaiwu solve returned no audit record")
                backend_record = dict(self.backend.solve_records[-1])
                if backend_record.get("task_name") != task_name:
                    raise RuntimeError("Kaiwu audit record/task name mismatch")
                if backend_record.get("matrix_sha256") != packed_hash:
                    raise RuntimeError("Kaiwu audit record/matrix hash mismatch")
                if backend_record.get("result_sha256") != result_hash:
                    raise RuntimeError("Kaiwu audit record/result hash mismatch")
            task_record = {
                "step": step,
                "shard": shard,
                "block_start": start,
                "block_stop": stop,
                "task_name": task_name,
                "packed_shape": list(packed.shape),
                "packed_matrix_sha256": packed_hash,
                "raw_result_sha256": result_hash,
                "returned_shape": list(raw.shape),
                "blocks": per_block,
                "backend_record": backend_record,
            }
            _write_json(
                record_dir / f"step_{step:04d}_task_{shard:04d}.json",
                task_record,
            )
            task_records.append(task_record)

        # For training, an all-invalid hardware batch is quality evidence rather
        # than an exception without diagnostics.  Return the empty categorical
        # tensor together with every raw-row/block count so the training gate can
        # record a terminal, no-update rejection.  MAP/inference callers retain
        # the historical fail-fast behavior.
        if not accepted and candidate_policy != "all_returned":
            raise RuntimeError("real CIM returned no valid one-hot state")
        states = (
            np.asarray(accepted, dtype=np.int64)
            if accepted
            else np.empty((0, energy.n_variables), dtype=np.int64)
        )
        source_perturbation_ids = np.asarray(accepted_sources, dtype=np.int64)
        perturbation_clusters: list[dict[str, Any]] = []
        for block in sorted(
            (
                block
                for task in task_records
                for block in task["blocks"]
            ),
            key=lambda record: int(record["perturbation_id"]),
        ):
            retained = int(block["retained_states"])
            perturbation_clusters.append(
                {
                    **block,
                    "hardware_repeats_planned": 1,
                    "hardware_repeats_completed": 1,
                    "repeat_records": [
                        {
                            "repeat_id": 0,
                            "integer_matrix_sha256": block[
                                "integer_matrix_sha256"
                            ],
                            "returned_rows": block["returned_rows"],
                            "onehot_valid_rows": block["onehot_valid_rows"],
                            "retained_states": retained,
                        }
                    ],
                    "repeat_integer_matrix_sha256": [
                        block["integer_matrix_sha256"]
                    ],
                    "repeat_matrix_hash_consistent": True,
                    "intended_negative_phase_total_weight": 1.0 / perturbations,
                    "negative_phase_total_weight": (
                        1.0 / perturbations if retained else 0.0
                    ),
                    "per_retained_row_weight": (
                        1.0 / (perturbations * retained) if retained else None
                    ),
                }
            )
        hardware = type(self.backend) is KaiwuBackend
        diagnostics: dict[str, Any] = {
            "sampler": "real-kaiwu-factor-perturbed-zero-preserving-int8",
            "evidence": "real-cim" if hardware else "non-hardware-backend",
            "hardware_generated": hardware,
            "candidate_policy": candidate_policy,
            "all_returned_samples_used": candidate_policy == "all_returned",
            "map_selection_energy": (
                "submitted-integer-hamiltonian"
                if candidate_policy == "blockwise_map"
                else None
            ),
            "map_tie_break": (
                "first-returned-row-at-exact-minimum"
                if candidate_policy == "blockwise_map"
                else None
            ),
            "post_cim_gibbs_sweeps": 0,
            "post_cim_local_moves": 0,
            "sudoku_oracle_filtering": False,
            "invalid_encoding_policy": "reject-invalid-onehot-only",
            "perturbations": perturbations,
            "hardware_repeats_per_perturbation": 1,
            "pre_registered_randomized_complete_block_schedule": [
                {
                    "repeat_id": 0,
                    "perturbation_order": list(range(perturbations)),
                }
            ],
            "tasks": len(task_records),
            "cumulative_remote_tasks": self.remote_tasks_used,
            "sample_number_requested_per_task": self.sample_number,
            "candidate_rows": candidate_rows,
            "onehot_valid_rows": candidate_rows - invalid_rows,
            "onehot_invalid_rows": invalid_rows,
            "onehot_valid_rate": (candidate_rows - invalid_rows) / candidate_rows,
            "retained_states": int(len(states)),
            "unique_retained_states": int(len(np.unique(states, axis=0))),
            "negative_phase_weighting_policy": (
                "equal-perturbation-nested-monte-carlo"
                if candidate_policy == "all_returned"
                else "one-winner-perturb-and-map"
            ),
            "perturbation_clusters": perturbation_clusters,
            "logical_spins_per_block": logical_spins,
            "physical_spins_per_block": physical_spins,
            "blocks_per_task": blocks_per_task,
            "max_physical_spins": self.max_physical_spins,
            "onehot_penalty": self.onehot_penalty,
            "unary_scale": self.unary_scale,
            "pairwise_scale": self.pairwise_scale,
            "temperature": temperature,
            "quantization": "one common positive scale across the optimizer step; exact zero maps to zero",
            "quantization_scale_policy": (
                "fixed-across-training"
                if self.quantization_scale is not None
                else "adaptive-per-step"
            ),
            "configured_quantization_scale": self.quantization_scale,
            "canonicalize_gauge": self.canonicalize_gauge,
            "task_records": task_records,
        }
        return HardwareSampleBatch(
            states=states,
            diagnostics=diagnostics,
            source_perturbation_ids=source_perturbation_ids,
        )


__all__ = ["HardwareSampleBatch", "RealCIMFactorSampler"]

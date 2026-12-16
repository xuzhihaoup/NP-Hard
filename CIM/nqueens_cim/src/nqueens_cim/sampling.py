"""Real-CIM negative phases for a visible binary energy model.

Every N-Queens square is already a binary variable, so this sampler has no
categorical one-hot conversion and never filters candidates with an N-Queens
oracle. Independent perturbed Hamiltonians are packed block-diagonally into
the device. ``blockwise_map`` retains one integer-energy minimum per
perturbation; ``all_returned`` retains every reference-aligned returned row,
including duplicates, so hardware frequencies contribute to the moments;
``deduplicated_all_returned`` keeps each state once inside each perturbation
and averages the resulting per-perturbation supports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from cram4x4_cim.encoding import matrix_energy, spins_to_binary
from cram4x4_cim.kaiwu_backend import (
    CIMBackend,
    CIMRequest,
    KaiwuBackend,
    normalize_spin_result,
    pack_blocks,
    perturb_ising_factors,
)
from cram9x9_cim.encoding import (
    compile_multi_reference_encoding,
    decode_multi_reference_spins,
    maximum_zero_preserving_scale,
    multi_reference_alignment_mask,
    quantize_zero_preserving,
)

from .encoding import BinaryEnergyLike, binary_energy_to_ising


def _sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(array).tobytes(order="C")
    ).hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_npy(path: Path, array: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, array)
    temporary.replace(path)


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


@dataclass(frozen=True)
class BinarySampleBatch:
    """Retained binary states and the perturbation that produced each row."""

    states: np.ndarray
    source_perturbation_ids: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)
    sample_weights: np.ndarray | None = None

    def __post_init__(self) -> None:
        states = np.asarray(self.states, dtype=np.int8)
        source = np.asarray(self.source_perturbation_ids, dtype=np.int64)
        if (
            states.ndim != 2
            or len(states) == 0
            or np.any((states != 0) & (states != 1))
        ):
            raise ValueError("states must be a nonempty rank-2 binary array")
        if source.shape != (len(states),):
            raise ValueError("source perturbation ids must parallel states")
        weights = self.sample_weights
        if weights is not None:
            weights = np.asarray(weights, dtype=np.float64).reshape(-1)
            if (
                weights.shape != (len(states),)
                or not np.isfinite(weights).all()
                or np.any(weights < 0)
                or not np.isclose(weights.sum(), 1.0, atol=1e-12, rtol=0.0)
            ):
                raise ValueError(
                    "sample_weights must be finite, nonnegative, and sum to one"
                )
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "source_perturbation_ids", source)
        object.__setattr__(self, "sample_weights", weights)


@dataclass
class BinaryCIMSampler:
    """Pack independent binary factor-Gumbel Hamiltonians on a CIM device."""

    backend: CIMBackend
    evidence_dir: str | Path
    task_prefix: str
    reference_spins: int = 4
    synchronization_penalty: float = 1.984375
    unary_scale: float = 1.0
    pairwise_scale: float = 0.0
    quantization_scale_ceiling: float = 128.0
    sample_number: int = 1000
    max_physical_spins: int = 550
    requested_device_profile: str = "spqc-550"
    task_mode: str = "sampling"
    candidate_policy: str = "blockwise_map"
    maximum_remote_tasks: int = 256
    remote_tasks_used: int = 0

    def _validate(self) -> None:
        if self.reference_spins < 2:
            raise ValueError("reference_spins must be at least two")
        if (
            self.synchronization_penalty <= 0
            or not np.isfinite(self.synchronization_penalty)
        ):
            raise ValueError("synchronization penalty must be finite and positive")
        if self.unary_scale < 0 or self.pairwise_scale < 0:
            raise ValueError("Gumbel scales must be nonnegative")
        if (
            self.quantization_scale_ceiling <= 0
            or not np.isfinite(self.quantization_scale_ceiling)
        ):
            raise ValueError("quantization scale ceiling must be positive")
        if not 10 <= self.sample_number <= 2000:
            raise ValueError("sample_number must be in [10,2000]")
        if self.task_mode != "sampling":
            raise ValueError("binary negative-phase sampling requires Sampling mode")
        if self.candidate_policy not in {
            "blockwise_map",
            "all_returned",
            "deduplicated_all_returned",
        }:
            raise ValueError(
                "candidate_policy must be blockwise_map, all_returned, or "
                "deduplicated_all_returned"
            )
        if self.maximum_remote_tasks < 1 or self.remote_tasks_used < 0:
            raise ValueError("remote task budget and usage must be nonnegative")
        if self.remote_tasks_used > self.maximum_remote_tasks:
            raise ValueError("remote task usage already exceeds its budget")
        if not 2 <= self.max_physical_spins <= 1000:
            raise ValueError("max_physical_spins must be in [2,1000]")
        profiles = {"spqc-550": 550, "spqc-1000": 1000}
        if (
            self.requested_device_profile in profiles
            and profiles[self.requested_device_profile] != self.max_physical_spins
        ):
            raise ValueError("device profile and spin capacity disagree")

    def _compile_blocks(
        self,
        energy: BinaryEnergyLike,
        *,
        perturbations: int,
        temperature: float,
        rng: np.random.Generator,
    ) -> tuple[list[np.ndarray], list[dict[str, Any]], int]:
        """Compile all perturbations with one safe zero-preserving scale."""

        self._validate()
        if perturbations < 1:
            raise ValueError("perturbations must be positive")
        if temperature <= 0 or not np.isfinite(temperature):
            raise ValueError("temperature must be finite and positive")
        base = binary_energy_to_ising(energy)
        base_encoding = compile_multi_reference_encoding(
            base,
            reference_spins=self.reference_spins,
            synchronization_penalty=self.synchronization_penalty,
        )
        floating: list[np.ndarray] = []
        offsets: list[float] = []
        for _ in range(perturbations):
            perturbed = perturb_ising_factors(
                base,
                unary_scale=self.unary_scale * temperature,
                pairwise_scale=self.pairwise_scale * temperature,
                rng=rng,
            )
            encoded = compile_multi_reference_encoding(
                perturbed,
                reference_spins=self.reference_spins,
                synchronization_penalty=self.synchronization_penalty,
            )
            floating.append(encoded.matrix)
            offsets.append(encoded.offset)

        safe_scale = maximum_zero_preserving_scale(np.stack(floating))
        common_scale = min(self.quantization_scale_ceiling, safe_scale)
        base_integer = quantize_zero_preserving(
            base_encoding.matrix, scale=common_scale
        ).integer
        logical_spins = base.n_spins
        logical_upper = np.triu(
            np.ones((logical_spins, logical_spins), dtype=bool), 1
        )
        # ``base.coupling`` contains only the unperturbed pair coefficients
        # learned by the visible BM.  Measure their survival in the quantized
        # base matrix, before adding any pair-factor Gumbel noise, so this
        # diagnostic cannot mistake perturbations for learned structure.
        learned_K_mask = logical_upper & (base.coupling != 0.0)
        learned_K_before = int(np.count_nonzero(learned_K_mask))
        learned_K_after = int(
            np.count_nonzero(
                base_integer[:logical_spins, :logical_spins][learned_K_mask]
            )
        )
        learned_K_survival = (
            learned_K_after / learned_K_before
            if learned_K_before
            else 1.0
        )
        blocks: list[np.ndarray] = []
        metadata: list[dict[str, Any]] = []
        for perturbation_id, (matrix, offset) in enumerate(
            zip(floating, offsets, strict=True)
        ):
            quantized = quantize_zero_preserving(matrix, scale=common_scale)
            integer = quantized.integer
            blocks.append(integer)
            float_delta = matrix - base_encoding.matrix
            integer_delta = integer.astype(np.int64) - base_integer.astype(np.int64)
            pair_float = float_delta[:logical_spins, :logical_spins][logical_upper]
            pair_integer = integer_delta[:logical_spins, :logical_spins][
                logical_upper
            ]
            field_float = float_delta[:logical_spins, logical_spins:]
            field_integer = integer_delta[:logical_spins, logical_spins:]
            pair_before = int(np.count_nonzero(pair_float))
            pair_after = int(np.count_nonzero(pair_integer))
            field_before = int(np.count_nonzero(field_float))
            field_after = int(np.count_nonzero(field_integer))
            metadata.append(
                {
                    "perturbation_id": perturbation_id,
                    "float_matrix_sha256": _sha256_array(matrix),
                    "integer_matrix_sha256": quantized.sha256,
                    "compiled_additive_offset": float(offset),
                    "unary_scale": float(self.unary_scale),
                    "pairwise_scale": float(self.pairwise_scale),
                    "temperature": float(temperature),
                    "quantization_scale_policy": (
                        "adaptive-under-fixed-ceiling"
                    ),
                    "configured_quantization_scale_ceiling": float(
                        self.quantization_scale_ceiling
                    ),
                    "maximum_safe_zero_preserving_scale": float(safe_scale),
                    "common_step_scale": float(common_scale),
                    "integer_minimum": int(integer.min(initial=0)),
                    "integer_maximum": int(integer.max(initial=0)),
                    "maximum_absolute_reconstruction_error": (
                        quantized.maximum_absolute_error
                    ),
                    "root_mean_square_reconstruction_error": (
                        quantized.root_mean_square_error
                    ),
                    "nonzero_coefficients": quantized.nonzero_coefficients,
                    "nonzero_to_zero": quantized.nonzero_to_zero,
                    "nonzero_to_zero_rate": (
                        quantized.nonzero_to_zero
                        / quantized.nonzero_coefficients
                        if quantized.nonzero_coefficients
                        else 0.0
                    ),
                    "exact_zero_to_nonzero": 0,
                    "pairwise_perturbations_nonzero_before_quantization": pair_before,
                    "pairwise_perturbations_nonzero_after_quantization": pair_after,
                    "pairwise_perturbation_survival_rate": (
                        pair_after / pair_before if pair_before else 1.0
                    ),
                    "unary_reference_perturbations_nonzero_before_quantization": (
                        field_before
                    ),
                    "unary_reference_perturbations_nonzero_after_quantization": (
                        field_after
                    ),
                    "unary_reference_perturbation_survival_rate": (
                        field_after / field_before if field_before else 1.0
                    ),
                    "learned_K_nonzero_before_quantization": learned_K_before,
                    "learned_K_nonzero_after_quantization": learned_K_after,
                    "learned_K_survival_rate": learned_K_survival,
                    "logical_spins": logical_spins,
                    "reference_spins": int(self.reference_spins),
                }
            )
        return blocks, metadata, logical_spins

    def _decode_task(
        self,
        *,
        raw: np.ndarray,
        ids: np.ndarray,
        slices: list[slice],
        blocks: list[np.ndarray],
        block_metadata: list[dict[str, Any]],
        task_name: str,
    ) -> tuple[dict[int, np.ndarray], list[dict[str, Any]], list[int]]:
        """Recompute every retained state from raw rows and integer matrices."""

        retained: dict[int, np.ndarray] = {}
        per_block: list[dict[str, Any]] = []
        unusable: list[int] = []
        for perturbation_id, location in zip(ids, slices, strict=True):
            index = int(perturbation_id)
            candidates = raw[:, location]
            energies = np.asarray(
                matrix_energy(candidates, blocks[index]), dtype=np.float64
            )
            if self.candidate_policy == "blockwise_map":
                selected_row = int(np.flatnonzero(energies == energies.min())[0])
                physical = candidates[selected_row]
                aligned = bool(
                    multi_reference_alignment_mask(
                        physical, self.reference_spins
                    )
                )
                decoded: list[int] | None = None
                if aligned:
                    logical = decode_multi_reference_spins(
                        physical, self.reference_spins
                    )
                    binary = spins_to_binary(logical)
                    retained[index] = binary[None, :]
                    decoded = binary.astype(int).tolist()
                else:
                    unusable.append(index)
                per_block.append(
                    {
                        **block_metadata[index],
                        "selected_row_index": selected_row,
                        "selected_integer_energy": float(
                            energies[selected_row]
                        ),
                        "returned_batch_minimum_frequency": float(
                            np.mean(energies == energies.min())
                        ),
                        "selected_reference_aligned": aligned,
                        "selected_binary_state": decoded,
                        "returned_rows": int(len(candidates)),
                        "task_name": task_name,
                    }
                )
                continue

            aligned_mask = np.asarray(
                multi_reference_alignment_mask(
                    candidates, self.reference_spins
                ),
                dtype=bool,
            )
            aligned_candidates = candidates[aligned_mask]
            if not len(aligned_candidates):
                unusable.append(index)
                binary = np.empty((0, len(candidates[0]) - self.reference_spins), dtype=np.int8)
            else:
                logical = decode_multi_reference_spins(
                    aligned_candidates, self.reference_spins
                )
                binary = spins_to_binary(logical)
                if self.candidate_policy == "deduplicated_all_returned":
                    # Repeated rows from one physical call do not receive
                    # repeated probability mass.  Keep the support once.
                    retained[index] = np.unique(binary, axis=0)
                else:
                    retained[index] = binary
            if len(binary):
                _, counts = np.unique(binary, axis=0, return_counts=True)
                probabilities = counts.astype(np.float64) / len(binary)
                unique_states = int(len(counts))
                maximum_frequency = float(probabilities.max())
                effective_states = float(1.0 / np.square(probabilities).sum())
                all_zero_rows = int(np.sum(binary.sum(axis=1) == 0))
            else:
                unique_states = 0
                maximum_frequency = 0.0
                effective_states = 0.0
                all_zero_rows = 0
            per_block.append(
                {
                    **block_metadata[index],
                    "returned_rows": int(len(candidates)),
                    "reference_aligned_rows": int(aligned_mask.sum()),
                    "reference_misaligned_rows": int((~aligned_mask).sum()),
                    "reference_alignment_rate": float(aligned_mask.mean()),
                    "retained_rows": int(len(binary)),
                    "training_retained_rows": int(
                        len(retained.get(index, binary))
                    ),
                    "discarded_aligned_rows": int(
                        len(binary) - len(retained.get(index, binary))
                    ),
                    "unique_retained_states": unique_states,
                    "duplicate_rate": float(
                        1.0 - unique_states / len(binary)
                    ) if len(binary) else 0.0,
                    "maximum_state_frequency": maximum_frequency,
                    "frequency_effective_states": effective_states,
                    "all_zero_rows": all_zero_rows,
                    "all_zero_rate": float(all_zero_rows / len(binary))
                    if len(binary)
                    else 0.0,
                    "integer_energy_minimum": float(energies.min()),
                    "integer_energy_mean": float(energies.mean()),
                    "integer_energy_standard_deviation": float(energies.std()),
                    "returned_batch_minimum_frequency": float(
                        np.mean(energies == energies.min())
                    ),
                    "task_name": task_name,
                }
            )
        return retained, per_block, unusable

    @staticmethod
    def _validate_cached_block_records(
        cached: list[dict[str, Any]],
        recomputed: list[dict[str, Any]],
    ) -> None:
        """Bind cached selections to the current matrix and raw task output."""

        if len(cached) != len(recomputed):
            raise RuntimeError("cached task block count differs from its schedule")
        for old, new in zip(cached, recomputed, strict=True):
            if old != new:
                raise RuntimeError(
                    "cached task block differs after full recomputation"
                )

    def sample(
        self,
        energy: BinaryEnergyLike,
        *,
        perturbations: int,
        temperature: float,
        rng: np.random.Generator,
        step: int,
    ) -> BinarySampleBatch:
        """Submit every perturbation once and retain rows by the policy."""

        blocks, block_metadata, logical_spins = self._compile_blocks(
            energy,
            perturbations=perturbations,
            temperature=temperature,
            rng=rng,
        )
        physical_spins = logical_spins + self.reference_spins
        blocks_per_task = self.max_physical_spins // physical_spins
        if blocks_per_task < 1:
            raise ValueError("one perturbation block exceeds the CIM spin capacity")
        evidence = Path(self.evidence_dir)
        input_dir = evidence / "inputs"
        raw_dir = evidence / "raw_tasks"
        record_dir = evidence / "task_records"
        schedule_dir = evidence / "submission_schedules"
        for directory in (input_dir, raw_dir, record_dir, schedule_dir):
            directory.mkdir(parents=True, exist_ok=True)

        order = np.asarray(rng.permutation(perturbations), dtype=np.int64)
        schedule: dict[str, Any] = {
            "step": int(step),
            "perturbations": int(perturbations),
            "blocks_per_task": int(blocks_per_task),
            "order": order.tolist(),
            "tasks": [],
        }
        planned: list[dict[str, Any]] = []
        for shard, start in enumerate(range(0, perturbations, blocks_per_task)):
            ids = order[start : start + blocks_per_task]
            packed, slices = pack_blocks(
                [blocks[int(index)] for index in ids],
                max_spins=self.max_physical_spins,
            )
            packed_hash = _sha256_array(packed)
            task_name = (
                f"{self.task_prefix}_s{step:04d}_p{shard:04d}_"
                f"{packed_hash[:12]}"
            )
            item = {
                "shard": shard,
                "perturbation_ids": ids.tolist(),
                "task_name": task_name,
                "packed_matrix_sha256": packed_hash,
                "packed_shape": list(packed.shape),
            }
            schedule["tasks"].append(item)
            planned.append(
                {
                    **item,
                    "ids": ids,
                    "packed": packed,
                    "slices": slices,
                }
            )
        schedule_path = schedule_dir / f"step_{step:04d}.json"
        if schedule_path.exists():
            try:
                cached_schedule = json.loads(
                    schedule_path.read_text(encoding="utf-8")
                )
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
                raise RuntimeError("cached submission schedule is unreadable") from error
            if cached_schedule != schedule:
                raise RuntimeError(
                    "cached submission schedule differs from deterministic replay"
                )
        else:
            _atomic_json(schedule_path, schedule)

        # Resolve the complete step budget before any new SDK call. Complete
        # cached tasks advance the unique-task ordinal but require no call.
        # This prevents a too-small budget from consuming a partial step.
        budget_floor = self.remote_tasks_used
        backend_calls_needed = 0
        for plan in planned:
            shard = int(plan["shard"])
            stem = f"step_{step:04d}_task_{shard:04d}"
            input_path = input_dir / f"{stem}.npy"
            raw_path = raw_dir / f"{stem}.npz"
            record_path = record_dir / f"{stem}.json"
            present = (
                input_path.is_file(),
                raw_path.is_file(),
                record_path.is_file(),
            )
            if all(present):
                try:
                    record = json.loads(record_path.read_text(encoding="utf-8"))
                    after = record.get("remote_tasks_used_after_submission")
                except (
                    OSError,
                    UnicodeDecodeError,
                    json.JSONDecodeError,
                ) as error:
                    raise RuntimeError(
                        "cached task record is unreadable during budget audit"
                    ) from error
                if not isinstance(after, int) or after < 1:
                    raise RuntimeError(
                        "cached task record omits its remote task ordinal"
                    )
                budget_floor = max(budget_floor, after)
            elif present == (True, False, False) or not any(present):
                backend_calls_needed += 1
            else:
                raise RuntimeError(
                    "partial task evidence is not a safe recovery state"
                )
        if budget_floor + backend_calls_needed > self.maximum_remote_tasks:
            raise RuntimeError(
                "remote task budget exhausted before submitting this step"
            )
        self.remote_tasks_used = budget_floor

        retained: dict[int, np.ndarray] = {}
        task_records: list[dict[str, Any]] = []
        misaligned: list[int] = []
        fresh_submissions = 0
        cache_reuses = 0
        input_only_recoveries = 0
        for plan in planned:
            shard = int(plan["shard"])
            ids = np.asarray(plan["ids"], dtype=np.int64)
            packed = np.asarray(plan["packed"], dtype=np.int16)
            slices = list(plan["slices"])
            stem = f"step_{step:04d}_task_{shard:04d}"
            input_path = input_dir / f"{stem}.npy"
            raw_path = raw_dir / f"{stem}.npz"
            record_path = record_dir / f"{stem}.json"
            request = CIMRequest(
                matrix=packed,
                task_name=str(plan["task_name"]),
                sample_number=self.sample_number,
                sort_solutions=False,
                max_spins=self.max_physical_spins,
                task_mode=self.task_mode,
                requested_device_profile=self.requested_device_profile,
            )
            present = (
                input_path.is_file(),
                raw_path.is_file(),
                record_path.is_file(),
            )
            cached_record: dict[str, Any] | None = None
            if all(present):
                try:
                    cached_input = np.load(input_path, allow_pickle=False)
                    with np.load(raw_path, allow_pickle=False) as archive:
                        if set(archive.files) != {"spins"}:
                            raise RuntimeError(
                                "cached raw task has unexpected arrays"
                            )
                        raw = normalize_spin_result(
                            np.asarray(archive["spins"]), packed.shape[0]
                        )
                    cached_record = json.loads(
                        record_path.read_text(encoding="utf-8")
                    )
                except (
                    OSError,
                    ValueError,
                    UnicodeDecodeError,
                    json.JSONDecodeError,
                ) as error:
                    raise RuntimeError("cached task evidence is unreadable") from error
                if (
                    cached_input.dtype != packed.dtype
                    or _sha256_array(cached_input)
                    != str(plan["packed_matrix_sha256"])
                    or not np.array_equal(cached_input, packed)
                ):
                    raise RuntimeError(
                        "cached input matrix differs from deterministic replay"
                    )
                expected_record = {
                    "step": int(step),
                    "task_index": shard,
                    "task_name": request.task_name,
                    "perturbation_ids": ids.tolist(),
                    "packed_shape": list(packed.shape),
                    "packed_matrix_sha256": str(plan["packed_matrix_sha256"]),
                    "raw_result_sha256": _sha256_array(raw),
                    "returned_shape": list(raw.shape),
                }
                for key, value in expected_record.items():
                    if cached_record.get(key) != value:
                        raise RuntimeError(
                            f"cached task record differs for {key}"
                        )
                ordinal = cached_record.get("remote_task_ordinal")
                after = cached_record.get("remote_tasks_used_after_submission")
                if (
                    not isinstance(ordinal, int)
                    or not isinstance(after, int)
                    or ordinal < 0
                    or after != ordinal + 1
                    or after > self.maximum_remote_tasks
                ):
                    raise RuntimeError("cached task has an invalid remote ordinal")
                backend_record = cached_record.get("backend_record")
                if backend_record is not None:
                    if not isinstance(backend_record, dict):
                        raise RuntimeError("cached backend record is malformed")
                    backend_expected = {
                        "task_name": request.task_name,
                        "matrix_sha256": str(plan["packed_matrix_sha256"]),
                        "result_sha256": _sha256_array(raw),
                    }
                    for key, value in backend_expected.items():
                        if backend_record.get(key) != value:
                            raise RuntimeError(
                                f"cached backend record differs for {key}"
                            )
                local_selected, per_block, local_bad = self._decode_task(
                    raw=raw,
                    ids=ids,
                    slices=slices,
                    blocks=blocks,
                    block_metadata=block_metadata,
                    task_name=request.task_name,
                )
                cached_blocks = cached_record.get("blocks")
                if not isinstance(cached_blocks, list):
                    raise RuntimeError("cached task record omits block evidence")
                self._validate_cached_block_records(cached_blocks, per_block)
                retained.update(local_selected)
                misaligned.extend(local_bad)
                self.remote_tasks_used = max(self.remote_tasks_used, after)
                task_record = cached_record
                cache_reuses += 1
            else:
                input_only = present == (True, False, False)
                if any(present) and not input_only:
                    raise RuntimeError(
                        "partial task evidence is not a safe recovery state"
                    )
                if input_only:
                    try:
                        cached_input = np.load(input_path, allow_pickle=False)
                    except (OSError, ValueError) as error:
                        raise RuntimeError(
                            "cached input matrix is unreadable"
                        ) from error
                    if (
                        cached_input.dtype != packed.dtype
                        or _sha256_array(cached_input)
                        != str(plan["packed_matrix_sha256"])
                        or not np.array_equal(cached_input, packed)
                    ):
                        raise RuntimeError(
                            "cached input matrix differs from deterministic replay"
                        )
                    recovery_classification = "input-only-recovery"
                    input_only_recoveries += 1
                else:
                    _atomic_npy(input_path, packed)
                    recovery_classification = "fresh-submission"
                    fresh_submissions += 1
                if self.remote_tasks_used >= self.maximum_remote_tasks:
                    raise RuntimeError(
                        "remote task budget exhausted before submission"
                    )
                ordinal = self.remote_tasks_used
                raw = normalize_spin_result(
                    self.backend.solve(request), packed.shape[0]
                )
                self.remote_tasks_used += 1
                _atomic_npz(raw_path, spins=raw)
                local_selected, per_block, local_bad = self._decode_task(
                    raw=raw,
                    ids=ids,
                    slices=slices,
                    blocks=blocks,
                    block_metadata=block_metadata,
                    task_name=request.task_name,
                )
                retained.update(local_selected)
                misaligned.extend(local_bad)
                backend_record: dict[str, Any] | None = None
                if isinstance(self.backend, KaiwuBackend):
                    if not self.backend.solve_records:
                        raise RuntimeError("Kaiwu backend omitted its solve record")
                    backend_record = dict(self.backend.solve_records[-1])
                task_record = {
                    "step": int(step),
                    "task_index": shard,
                    "task_name": request.task_name,
                    "perturbation_ids": ids.tolist(),
                    "packed_shape": list(packed.shape),
                    "packed_matrix_sha256": str(plan["packed_matrix_sha256"]),
                    "raw_result_sha256": _sha256_array(raw),
                    "returned_shape": list(raw.shape),
                    "blocks": per_block,
                    "backend_record": backend_record,
                    "recovery_classification": recovery_classification,
                    "remote_task_ordinal": ordinal,
                    "remote_tasks_used_after_submission": self.remote_tasks_used,
                }
                _atomic_json(record_path, task_record)
            task_records.append(task_record)

        if misaligned:
            raise RuntimeError(
                "no usable reference-aligned state for perturbations "
                f"{misaligned[:8]}"
            )
        if sorted(retained) != list(range(perturbations)):
            raise RuntimeError(
                "negative phase did not retain states from every perturbation"
            )
        states = np.concatenate(
            [retained[index] for index in range(perturbations)], axis=0
        )
        source_ids = np.concatenate(
            [
                np.full(len(retained[index]), index, dtype=np.int64)
                for index in range(perturbations)
            ]
        )
        if self.candidate_policy == "deduplicated_all_returned":
            # Average the per-perturbation distributions: every perturbation
            # owns mass 1/P, divided uniformly over its unique returned states.
            sample_weights = np.concatenate(
                [
                    np.full(
                        len(retained[index]),
                        1.0 / (perturbations * len(retained[index])),
                        dtype=np.float64,
                    )
                    for index in range(perturbations)
                ]
            )
        else:
            sample_weights = np.full(
                len(states), 1.0 / len(states), dtype=np.float64
            )
        if self.candidate_policy == "blockwise_map" and len(states) != perturbations:
            raise RuntimeError(
                "blockwise_map must retain exactly one state per perturbation"
            )
        nonzero_coefficients = int(
            sum(int(record["nonzero_coefficients"]) for record in block_metadata)
        )
        nonzero_to_zero = int(
            sum(int(record["nonzero_to_zero"]) for record in block_metadata)
        )
        unary_survival = np.asarray(
            [
                record["unary_reference_perturbation_survival_rate"]
                for record in block_metadata
            ],
            dtype=np.float64,
        )
        pair_survival = np.asarray(
            [
                record["pairwise_perturbation_survival_rate"]
                for record in block_metadata
            ],
            dtype=np.float64,
        )
        diagnostics = {
            "evidence": "real-cim",
            "hardware_generated": isinstance(self.backend, KaiwuBackend),
            "candidate_policy": self.candidate_policy,
            "all_returned_samples_used": self.candidate_policy
            in {"all_returned", "deduplicated_all_returned"},
            "duplicates_preserved": self.candidate_policy == "all_returned",
            "duplicates_removed_within_perturbation": (
                self.candidate_policy == "deduplicated_all_returned"
            ),
            "per_perturbation_total_weight": float(1.0 / perturbations),
            "nqueens_oracle_filtering": False,
            "post_cim_gibbs_sweeps": 0,
            "post_cim_local_moves": 0,
            "perturbations": int(perturbations),
            "retained_states": int(len(states)),
            "returned_block_rows": int(
                sum(
                    int(block["returned_rows"])
                    for task in task_records
                    for block in task["blocks"]
                )
            ),
            "reference_aligned_candidates": int(
                sum(
                    int(block.get("reference_aligned_rows", 1))
                    for task in task_records
                    for block in task["blocks"]
                )
            ),
            "reference_misaligned_candidates": int(
                sum(
                    int(block.get("reference_misaligned_rows", 0))
                    for task in task_records
                    for block in task["blocks"]
                )
            ),
            "discarded_aligned_candidates": int(
                sum(
                    int(block.get("discarded_aligned_rows", 0))
                    for task in task_records
                    for block in task["blocks"]
                )
            ),
            "within_perturbation_duplicate_rows": int(
                sum(
                    int(block.get("discarded_aligned_rows", 0))
                    for task in task_records
                    for block in task["blocks"]
                )
            ),
            "within_perturbation_duplicate_rate": float(
                sum(
                    int(block.get("discarded_aligned_rows", 0))
                    for task in task_records
                    for block in task["blocks"]
                )
                / sum(
                    int(block.get("reference_aligned_rows", 1))
                    for task in task_records
                    for block in task["blocks"]
                )
            ),
            "all_zero_retained_count": int(
                np.sum(states.sum(axis=1) == 0)
            ),
            "all_zero_retained_rate": float(
                np.mean(states.sum(axis=1) == 0)
            ),
            "all_zero_distribution_mass": float(
                sample_weights @ (states.sum(axis=1) == 0)
            ),
            "tasks": len(task_records),
            "fresh_submissions": fresh_submissions,
            "complete_cache_reuses": cache_reuses,
            "input_only_recoveries": input_only_recoveries,
            "remote_tasks_used": int(self.remote_tasks_used),
            "maximum_remote_tasks": int(self.maximum_remote_tasks),
            "returned_rows_per_task": [
                int(record["returned_shape"][0]) for record in task_records
            ],
            "logical_spins_per_block": int(logical_spins),
            "reference_spins_per_block": int(self.reference_spins),
            "physical_spins_per_block": int(physical_spins),
            "blocks_per_task": int(blocks_per_task),
            "max_physical_spins": int(self.max_physical_spins),
            "quantization_scale_ceiling": float(
                self.quantization_scale_ceiling
            ),
            "common_quantization_scale": float(
                block_metadata[0]["common_step_scale"]
            ),
            "integer_minimum": int(
                min(int(record["integer_minimum"]) for record in block_metadata)
            ),
            "integer_maximum": int(
                max(int(record["integer_maximum"]) for record in block_metadata)
            ),
            # Totals count the complete symmetric matrix for every independent
            # perturbation, matching ZeroPreservingQuantization's convention.
            "total_nonzero_coefficients": nonzero_coefficients,
            "total_nonzero_to_zero": nonzero_to_zero,
            "total_nonzero_to_zero_rate": (
                nonzero_to_zero / nonzero_coefficients
                if nonzero_coefficients
                else 0.0
            ),
            "exact_zero_to_nonzero": int(
                sum(
                    int(record["exact_zero_to_nonzero"])
                    for record in block_metadata
                )
            ),
            "minimum_unary_perturbation_survival_rate": float(
                unary_survival.min()
            ),
            "mean_unary_perturbation_survival_rate": float(
                unary_survival.mean()
            ),
            "minimum_pairwise_perturbation_survival_rate": float(
                pair_survival.min()
            ),
            "mean_pairwise_perturbation_survival_rate": float(
                pair_survival.mean()
            ),
            "learned_K_nonzero_before_quantization": int(
                block_metadata[0]["learned_K_nonzero_before_quantization"]
            ),
            "learned_K_nonzero_after_quantization": int(
                block_metadata[0]["learned_K_nonzero_after_quantization"]
            ),
            "learned_K_survival_rate": float(
                block_metadata[0]["learned_K_survival_rate"]
            ),
            "unary_scale": float(self.unary_scale),
            "pairwise_scale": float(self.pairwise_scale),
            "pre_registered_schedule_path": str(schedule_path.resolve()),
            "task_records": task_records,
        }
        return BinarySampleBatch(
            states,
            source_ids,
            diagnostics,
            sample_weights=sample_weights,
        )


__all__ = ["BinaryCIMSampler", "BinarySampleBatch"]

"""Real-Kaiwu sampling with synchronized replicated reference spins.

This module intentionally lives beside :mod:`cram9x9_cim.sampling` instead of
changing its historical single-reference implementation.  Every linear Ising
field is split evenly over ``reference_spins`` physical spins, and a complete
ferromagnetic synchronization penalty is added between those references.

Returned rows are accepted only when all reference spins agree *and* every
categorical variable is valid one-hot.  In particular, ``blockwise_map`` never
replaces an invalid integer-MAP row with a higher-energy valid row.
"""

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
    sample_gumbel,
)

from .encoding import (
    categorical_to_qubo,
    compile_multi_reference_encoding,
    decode_multi_reference_spins,
    decode_onehot,
    IsingEnergy,
    matrix_energy,
    maximum_zero_preserving_scale,
    multi_reference_alignment_mask,
    onehot_valid_mask,
    quantize_zero_preserving,
    qubo_to_ising,
    spins_to_binary,
)
from .energy import CategoricalEnergy
from .sampling import HardwareSampleBatch


def _perturb_cross_variable_factors(
    ising: IsingEnergy,
    *,
    n_values: int,
    unary_scale: float,
    pairwise_scale: float,
    rng: np.random.Generator,
) -> IsingEnergy:
    """Perturb unary factors and only cross-variable logical pair factors.

    The one-hot penalty lives on pairs of bits belonging to the same
    categorical variable.  Applying generic bit-pair Gumbels to those edges
    silently makes the constraint strength random.  This masked version keeps
    every same-variable constraint edge exactly equal to the unperturbed base,
    while retaining the usual unary Gumbels and four-state factor Gumbels on
    cross-variable logical-bit edges.
    """

    if n_values < 2 or ising.n_spins % n_values:
        raise ValueError("n_values must evenly partition the logical spins")
    if unary_scale < 0 or pairwise_scale < 0:
        raise ValueError("perturbation scales must be nonnegative")
    bias = ising.bias.copy()
    coupling = ising.coupling.copy()
    plus = sample_gumbel((ising.n_spins,), unary_scale, rng)
    minus = sample_gumbel((ising.n_spins,), unary_scale, rng)
    bias += 0.5 * (plus - minus)

    if ising.n_spins > 1 and pairwise_scale:
        left, right = np.triu_indices(ising.n_spins, 1)
        cross = left // n_values != right // n_values
        left = left[cross]
        right = right[cross]
        edge_scale = pairwise_scale / np.sqrt(ising.n_spins - 1)
        rewards = sample_gumbel((len(left), 4), edge_scale, rng)
        pp, pm, mp, mm = rewards.T
        left_linear = (pp + pm - mp - mm) / 4.0
        right_linear = (pp - pm + mp - mm) / 4.0
        pair = (pp - pm - mp + mm) / 4.0
        np.add.at(bias, left, left_linear)
        np.add.at(bias, right, right_linear)
        coupling[left, right] += pair
        coupling[right, left] += pair
    return IsingEnergy(bias=bias, coupling=coupling, offset=ising.offset)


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
class MultiReferenceCIMFactorSampler:
    """Submit independently perturbed multi-reference Hamiltonians.

    The public ``sample`` contract and evidence keys consumed by
    :func:`cram9x9_cim.training.train_from_zero` match the existing sampler.
    Additional diagnostics make reference synchronization independently
    auditable instead of folding reference defects into one-hot failures.
    """

    backend: CIMBackend
    evidence_dir: str | Path
    task_prefix: str
    reference_spins: int = 8
    synchronization_penalty: float = 8.0
    onehot_penalty: float = 8.0
    unary_scale: float = 0.2
    pairwise_scale: float = 0.9
    quantization_scale: float | None = None
    sample_number: int = 2000
    max_physical_spins: int = 1000
    requested_device_profile: str = "spqc-1000"
    task_mode: str = "sampling"
    canonicalize_gauge: bool = True
    hardware_repeats_per_perturbation: int = 1
    remote_tasks_used: int = 0

    def _validate_configuration(self) -> None:
        if (
            not isinstance(self.reference_spins, (int, np.integer))
            or self.reference_spins < 2
        ):
            raise ValueError("reference_spins must be an integer >= 2")
        if (
            not np.isfinite(self.synchronization_penalty)
            or self.synchronization_penalty <= 0
        ):
            raise ValueError("synchronization_penalty must be finite and positive")
        if self.onehot_penalty <= 0 or not np.isfinite(self.onehot_penalty):
            raise ValueError("onehot_penalty must be finite and positive")
        if self.unary_scale < 0 or self.pairwise_scale < 0:
            raise ValueError("perturbation scales must be nonnegative")
        if self.quantization_scale is not None and (
            not np.isfinite(self.quantization_scale)
            or self.quantization_scale <= 0
        ):
            raise ValueError("quantization_scale must be finite and positive")
        if not 2 <= self.max_physical_spins <= 1000:
            raise ValueError("max_physical_spins must be in [2,1000]")
        if (
            not isinstance(self.hardware_repeats_per_perturbation, (int, np.integer))
            or self.hardware_repeats_per_perturbation < 1
        ):
            raise ValueError("hardware_repeats_per_perturbation must be positive")

    def _compile_blocks(
        self,
        energy: CategoricalEnergy,
        perturbations: int,
        temperature: float,
        rng: np.random.Generator,
    ) -> tuple[list[np.ndarray], list[dict[str, Any]], int]:
        self._validate_configuration()
        if perturbations < 1:
            raise ValueError("perturbations must be positive")
        if temperature <= 0 or not np.isfinite(temperature):
            raise ValueError("temperature must be finite and positive")

        canonical = energy.canonicalized() if self.canonicalize_gauge else energy
        base = qubo_to_ising(categorical_to_qubo(canonical, self.onehot_penalty))
        base_encoding = compile_multi_reference_encoding(
            base,
            reference_spins=int(self.reference_spins),
            synchronization_penalty=self.synchronization_penalty,
        )
        floating_blocks: list[np.ndarray] = []
        floating_offsets: list[float] = []
        for _ in range(perturbations):
            perturbed = _perturb_cross_variable_factors(
                base,
                n_values=energy.n_values,
                unary_scale=self.unary_scale * temperature,
                pairwise_scale=self.pairwise_scale * temperature,
                rng=rng,
            )
            encoded = compile_multi_reference_encoding(
                perturbed,
                reference_spins=int(self.reference_spins),
                synchronization_penalty=self.synchronization_penalty,
            )
            floating_blocks.append(encoded.matrix)
            floating_offsets.append(encoded.offset)

        # Every perturbation in one optimizer step must use one common scale.
        # A configured value is a ceiling rather than an unsafe promise that
        # unbounded Gumbel draws can never exceed int8.  Falling back to the
        # largest safe scale preserves exact zero and uniformly rescales the
        # complete Hamiltonian; it does not clip, saturate, redraw, or select
        # perturbations.
        maximum_safe_scale = maximum_zero_preserving_scale(
            np.stack(floating_blocks)
        )
        common_scale = (
            min(float(self.quantization_scale), maximum_safe_scale)
            if self.quantization_scale is not None
            else maximum_safe_scale
        )
        scale_policy = (
            "adaptive-under-fixed-ceiling"
            if self.quantization_scale is not None
            else "adaptive-per-step"
        )
        base_matrix = base_encoding.matrix
        base_integer = np.rint(base_matrix * common_scale).astype(np.int64)
        logical_spins = base.n_spins
        references = int(self.reference_spins)
        expected_logical_spins = energy.n_variables * energy.n_values
        if logical_spins != expected_logical_spins:
            raise AssertionError(
                "logical spin count does not match categorical variables and values"
            )
        logical_pair_mask = np.triu(
            np.ones((logical_spins, logical_spins), dtype=bool), 1
        )
        logical_variables = np.arange(logical_spins) // energy.n_values
        same_variable_mask = logical_pair_mask & (
            logical_variables[:, None] == logical_variables[None, :]
        )
        cross_variable_mask = logical_pair_mask & (
            logical_variables[:, None] != logical_variables[None, :]
        )
        reference_pair_mask = np.triu(
            np.ones((references, references), dtype=bool), 1
        )

        # Audit learned K independently of the factor perturbation.  The
        # cross-variable part of the *unperturbed* encoded matrix contains
        # only the categorical pair tables K (one-hot penalties are confined
        # to same-variable edges).  Quantizing this base matrix with the exact
        # scale used for submission answers the question needed by the
        # training gate: did learned K itself survive int8 rounding?  Looking
        # only at a submitted perturbed matrix would let Gumbel pair noise
        # mask a completely quantized-away learned model.
        base_logical_float = base_matrix[:logical_spins, :logical_spins]
        base_logical_integer = base_integer[:logical_spins, :logical_spins]
        learned_k_cross_float = base_logical_float[cross_variable_mask]
        learned_k_cross_integer = base_logical_integer[cross_variable_mask]
        learned_k_cross_float_nonzero = int(
            np.count_nonzero(learned_k_cross_float)
        )
        learned_k_cross_integer_nonzero = int(
            np.count_nonzero(learned_k_cross_integer)
        )
        learned_k_cross_nonzero_to_zero = int(
            np.count_nonzero(
                (learned_k_cross_float != 0.0)
                & (learned_k_cross_integer == 0)
            )
        )
        learned_k_cross_survival_rate = (
            learned_k_cross_integer_nonzero / learned_k_cross_float_nonzero
            if learned_k_cross_float_nonzero
            else 1.0
        )

        blocks: list[np.ndarray] = []
        metadata: list[dict[str, Any]] = []
        for block_index, (floating, floating_offset) in enumerate(
            zip(floating_blocks, floating_offsets, strict=True)
        ):
            quantized = quantize_zero_preserving(floating, scale=common_scale)
            blocks.append(quantized.integer)
            float_delta = floating - base_matrix
            integer_delta = quantized.integer.astype(np.int64) - base_integer

            pair_float_changed = float_delta[:logical_spins, :logical_spins][
                logical_pair_mask
            ]
            pair_integer_changed = integer_delta[:logical_spins, :logical_spins][
                logical_pair_mask
            ]
            field_float_changed = float_delta[:logical_spins, logical_spins:]
            field_integer_changed = integer_delta[:logical_spins, logical_spins:]
            synchronization_float = floating[logical_spins:, logical_spins:][
                reference_pair_mask
            ]
            synchronization_integer = quantized.integer[
                logical_spins:, logical_spins:
            ][reference_pair_mask]

            # These inspect the complete submitted logical coupling matrix,
            # not merely ``floating - base_matrix``.  Cross-variable logical
            # edges contain categorical pair tables K *plus* pairwise
            # perturbations.  They remain useful submitted-Hamiltonian
            # diagnostics, but are deliberately not the learned-K gate.
            # Same-variable edges contain the fixed one-hot penalty and are
            # reported separately so they cannot mask lost learned couplings.
            logical_floating = floating[:logical_spins, :logical_spins]
            logical_integer = quantized.integer[:logical_spins, :logical_spins]
            cross_float = logical_floating[cross_variable_mask]
            cross_integer = logical_integer[cross_variable_mask]
            same_float = logical_floating[same_variable_mask]
            same_integer = logical_integer[same_variable_mask]
            same_float_delta = float_delta[:logical_spins, :logical_spins][
                same_variable_mask
            ]
            same_integer_delta = integer_delta[:logical_spins, :logical_spins][
                same_variable_mask
            ]
            synchronization_float_delta = float_delta[
                logical_spins:, logical_spins:
            ][reference_pair_mask]
            synchronization_integer_delta = integer_delta[
                logical_spins:, logical_spins:
            ][reference_pair_mask]

            cross_float_nonzero = int(np.count_nonzero(cross_float))
            cross_integer_nonzero = int(np.count_nonzero(cross_integer))
            cross_nonzero_to_zero = int(
                np.count_nonzero((cross_float != 0.0) & (cross_integer == 0))
            )
            same_float_nonzero = int(np.count_nonzero(same_float))
            same_integer_nonzero = int(np.count_nonzero(same_integer))
            same_nonzero_to_zero = int(
                np.count_nonzero((same_float != 0.0) & (same_integer == 0))
            )

            pair_before = int(np.count_nonzero(pair_float_changed))
            pair_after = int(np.count_nonzero(pair_integer_changed))
            field_before = int(np.count_nonzero(field_float_changed))
            field_after = int(np.count_nonzero(field_integer_changed))
            sync_before = int(np.count_nonzero(synchronization_float))
            sync_after = int(np.count_nonzero(synchronization_integer))
            perturbed_logical_fields = np.any(field_float_changed != 0.0, axis=1)
            field_survives_any = np.any(field_integer_changed != 0, axis=1)
            field_survives_all = np.all(field_integer_changed != 0, axis=1)
            logical_field_before = int(perturbed_logical_fields.sum())
            logical_field_any_after = int(
                np.count_nonzero(perturbed_logical_fields & field_survives_any)
            )
            logical_field_all_after = int(
                np.count_nonzero(perturbed_logical_fields & field_survives_all)
            )

            metadata.append(
                {
                    "block_index": block_index,
                    "float_matrix_sha256": _sha256_array(floating),
                    "integer_matrix_sha256": quantized.sha256,
                    "zero_preserving_scale": quantized.scale,
                    "common_step_scale": common_scale,
                    "quantization_scale_policy": scale_policy,
                    "configured_quantization_scale": self.quantization_scale,
                    "maximum_safe_zero_preserving_scale": maximum_safe_scale,
                    "quantization_scale_limited_by_ceiling": (
                        self.quantization_scale is not None
                        and float(self.quantization_scale) <= maximum_safe_scale
                    ),
                    "expected_onehot_same_variable_integer_edge": int(
                        np.rint(-self.onehot_penalty * common_scale / 4.0)
                    ),
                    "integer_minimum": int(quantized.integer.min()),
                    "integer_maximum": int(quantized.integer.max()),
                    "maximum_absolute_reconstruction_error": (
                        quantized.maximum_absolute_error
                    ),
                    "root_mean_square_reconstruction_error": (
                        quantized.root_mean_square_error
                    ),
                    "nonzero_coefficients": quantized.nonzero_coefficients,
                    "nonzero_to_zero": quantized.nonzero_to_zero,
                    "nonzero_to_zero_rate": (
                        quantized.nonzero_to_zero / quantized.nonzero_coefficients
                        if quantized.nonzero_coefficients
                        else 0.0
                    ),
                    "exact_zero_to_nonzero": 0,
                    "reference_spins": references,
                    "synchronization_penalty": self.synchronization_penalty,
                    "compiled_additive_offset": floating_offset,
                    "logical_pair_perturbations_nonzero_before_quantization": (
                        pair_before
                    ),
                    "logical_pair_perturbations_nonzero_after_quantization": pair_after,
                    "logical_pair_perturbation_survival_rate": (
                        pair_after / pair_before if pair_before else 1.0
                    ),
                    "learned_k_cross_variable_logical_edges_total": int(
                        np.count_nonzero(cross_variable_mask)
                    ),
                    "learned_k_cross_variable_logical_edges_float_nonzero": (
                        learned_k_cross_float_nonzero
                    ),
                    "learned_k_cross_variable_logical_edges_integer_nonzero": (
                        learned_k_cross_integer_nonzero
                    ),
                    "learned_k_cross_variable_logical_edges_nonzero_to_zero": (
                        learned_k_cross_nonzero_to_zero
                    ),
                    "learned_k_cross_variable_logical_edge_survival_rate": (
                        learned_k_cross_survival_rate
                    ),
                    # Explicit names for the complete submitted cross-variable
                    # matrix.  The historical unprefixed keys below are kept
                    # as aliases for old reports/checkpoints.
                    "submitted_cross_variable_logical_edges_total": int(
                        np.count_nonzero(cross_variable_mask)
                    ),
                    "submitted_cross_variable_logical_edges_float_nonzero": (
                        cross_float_nonzero
                    ),
                    "submitted_cross_variable_logical_edges_integer_nonzero": (
                        cross_integer_nonzero
                    ),
                    "submitted_cross_variable_logical_edges_nonzero_to_zero": (
                        cross_nonzero_to_zero
                    ),
                    "submitted_cross_variable_logical_edge_survival_rate": (
                        cross_integer_nonzero / cross_float_nonzero
                        if cross_float_nonzero
                        else 1.0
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
                    "cross_variable_logical_edges_nonzero_to_zero": (
                        cross_nonzero_to_zero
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
                    "same_variable_onehot_edges_integer_nonzero": (
                        same_integer_nonzero
                    ),
                    "same_variable_onehot_edges_nonzero_to_zero": (
                        same_nonzero_to_zero
                    ),
                    "same_variable_onehot_edge_survival_rate": (
                        same_integer_nonzero / same_float_nonzero
                        if same_float_nonzero
                        else 1.0
                    ),
                    "same_variable_onehot_float_delta_nonzero": int(
                        np.count_nonzero(same_float_delta)
                    ),
                    "same_variable_onehot_integer_delta_nonzero": int(
                        np.count_nonzero(same_integer_delta)
                    ),
                    "same_variable_onehot_maximum_absolute_float_delta": float(
                        np.max(np.abs(same_float_delta), initial=0.0)
                    ),
                    "same_variable_onehot_maximum_absolute_integer_delta": int(
                        np.max(np.abs(same_integer_delta), initial=0)
                    ),
                    "reference_field_perturbations_nonzero_before_quantization": (
                        field_before
                    ),
                    "reference_field_perturbations_nonzero_after_quantization": (
                        field_after
                    ),
                    "reference_field_perturbation_survival_rate": (
                        field_after / field_before if field_before else 1.0
                    ),
                    "logical_fields_perturbed_before_quantization": logical_field_before,
                    "logical_fields_surviving_any_reference_after_quantization": (
                        logical_field_any_after
                    ),
                    "logical_fields_surviving_all_references_after_quantization": (
                        logical_field_all_after
                    ),
                    "logical_field_any_reference_survival_rate": (
                        logical_field_any_after / logical_field_before
                        if logical_field_before
                        else 1.0
                    ),
                    "logical_field_all_references_survival_rate": (
                        logical_field_all_after / logical_field_before
                        if logical_field_before
                        else 1.0
                    ),
                    "reference_sync_couplings_nonzero_before_quantization": sync_before,
                    "reference_sync_couplings_nonzero_after_quantization": sync_after,
                    "reference_sync_coupling_survival_rate": (
                        sync_after / sync_before if sync_before else 1.0
                    ),
                    "reference_sync_float_delta_nonzero": int(
                        np.count_nonzero(synchronization_float_delta)
                    ),
                    "reference_sync_integer_delta_nonzero": int(
                        np.count_nonzero(synchronization_integer_delta)
                    ),
                }
            )
        return blocks, metadata, logical_spins

    @staticmethod
    def _decode_returned_block(
        *,
        block_raw: np.ndarray,
        integer_matrix: np.ndarray,
        metadata: dict[str, Any],
        perturbation_id: int,
        repeat_id: int,
        schedule_position: int,
        task_name: str,
        energy: CategoricalEnergy,
        logical_spins: int,
        references: int,
        candidate_policy: str,
    ) -> tuple[np.ndarray, dict[str, Any], dict[str, int]]:
        """Strictly decode one returned block without filtering duplicates."""

        aligned_mask = np.asarray(
            multi_reference_alignment_mask(block_raw, references), dtype=bool
        )
        aligned_indices = np.flatnonzero(aligned_mask)
        valid_given_aligned = np.zeros(0, dtype=bool)
        decoded_valid = np.empty((0, energy.n_variables), dtype=np.int64)
        if len(aligned_indices):
            logical = decode_multi_reference_spins(
                block_raw[aligned_mask], references
            )
            aligned_binary = spins_to_binary(logical)
            valid_given_aligned = onehot_valid_mask(
                aligned_binary, energy.n_variables, energy.n_values
            )
            if valid_given_aligned.any():
                decoded_valid = decode_onehot(
                    aligned_binary[valid_given_aligned],
                    energy.n_variables,
                    energy.n_values,
                )
        accepted_indices = aligned_indices[valid_given_aligned]
        accepted_mask = np.zeros(len(block_raw), dtype=bool)
        accepted_mask[accepted_indices] = True
        integer_energies = np.asarray(
            matrix_energy(block_raw, integer_matrix), dtype=np.float64
        )

        selected_row_index: int | None = None
        selected_integer_energy: float | None = None
        selected_reference_aligned: bool | None = None
        selected_onehot_valid: bool | None = None
        selected_state: list[int] | None = None
        if candidate_policy == "all_returned":
            retained = decoded_valid
        else:
            minimum = integer_energies.min()
            selected_row_index = int(np.flatnonzero(integer_energies == minimum)[0])
            selected_integer_energy = float(integer_energies[selected_row_index])
            selected_reference_aligned = bool(aligned_mask[selected_row_index])
            if selected_reference_aligned:
                selected_onehot_valid = bool(accepted_mask[selected_row_index])
            if accepted_mask[selected_row_index]:
                selected_logical = decode_multi_reference_spins(
                    block_raw[selected_row_index], references
                )
                selected_binary = spins_to_binary(selected_logical)
                selected_decoded = decode_onehot(
                    selected_binary, energy.n_variables, energy.n_values
                )
                retained = selected_decoded[None, :]
                selected_state = selected_decoded.tolist()
            else:
                # Never replace a defective integer-MAP row with a
                # higher-energy aligned/one-hot-valid candidate.
                retained = np.empty((0, energy.n_variables), dtype=np.int64)

        block_aligned = int(aligned_mask.sum())
        block_misaligned = int((~aligned_mask).sum())
        block_valid = int(valid_given_aligned.sum())
        block_onehot_invalid = block_aligned - block_valid
        unique_valid = (
            int(len(np.unique(decoded_valid, axis=0))) if len(decoded_valid) else 0
        )
        reference_plus_counts = np.sum(block_raw[:, -references:] == 1, axis=1)
        reference_minority_counts = np.minimum(
            reference_plus_counts, references - reference_plus_counts
        )
        minority_histogram = np.bincount(
            reference_minority_counts, minlength=references // 2 + 1
        )
        record = {
            **metadata,
            "perturbation_id": perturbation_id,
            "repeat_id": repeat_id,
            "schedule_position_within_repeat": schedule_position,
            "task_name": task_name,
            "returned_rows": int(len(block_raw)),
            "reference_aligned_rows": block_aligned,
            "reference_misaligned_rows": block_misaligned,
            "reference_alignment_rate": float(aligned_mask.mean()),
            "reference_minority_count_mean": float(reference_minority_counts.mean()),
            "reference_minority_count_maximum": int(
                reference_minority_counts.max(initial=0)
            ),
            "reference_minority_count_histogram": minority_histogram.tolist(),
            "onehot_valid_rows": block_valid,
            "onehot_invalid_rows": block_onehot_invalid,
            "strict_rejected_rows": block_misaligned + block_onehot_invalid,
            "onehot_valid_rate": float(block_valid / len(block_raw)),
            "onehot_valid_rate_given_reference_alignment": (
                float(block_valid / block_aligned) if block_aligned else 0.0
            ),
            "unique_valid_states": unique_valid,
            "duplicate_rate_among_valid": (
                float(1.0 - unique_valid / len(decoded_valid))
                if len(decoded_valid)
                else 0.0
            ),
            "integer_energy_minimum": float(integer_energies.min()),
            "integer_energy_mean": float(integer_energies.mean()),
            "returned_batch_minimum_frequency": float(
                np.mean(integer_energies == integer_energies.min())
            ),
            "retained_states": int(len(retained)),
            "selected_row_index": selected_row_index,
            "selected_integer_energy": selected_integer_energy,
            "selected_reference_aligned": selected_reference_aligned,
            "selected_onehot_valid": selected_onehot_valid,
            "selected_categorical_state": selected_state,
        }
        counts = {
            "returned_rows": int(len(block_raw)),
            "reference_aligned_rows": block_aligned,
            "reference_misaligned_rows": block_misaligned,
            "onehot_valid_rows": block_valid,
            "onehot_invalid_rows": block_onehot_invalid,
            "strict_rejected_rows": block_misaligned + block_onehot_invalid,
            "retained_states": int(len(retained)),
        }
        return retained, record, counts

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
        self._validate_configuration()
        if self.task_mode != "sampling":
            raise ValueError("this experiment requires Kaiwu Sampling mode")
        if not 10 <= self.sample_number <= 2000:
            raise ValueError("sample_number must be in [10,2000]")
        if candidate_policy not in {"all_returned", "blockwise_map"}:
            raise ValueError("unknown candidate policy")

        blocks, block_metadata, logical_spins = self._compile_blocks(
            energy, perturbations, temperature, rng
        )
        references = int(self.reference_spins)
        repeats = int(self.hardware_repeats_per_perturbation)
        physical_spins = logical_spins + references
        capacity_blocks_per_task = self.max_physical_spins // physical_spins
        if capacity_blocks_per_task < 1:
            raise ValueError(
                f"one block needs {physical_spins} spins, above "
                f"{self.max_physical_spins}"
            )
        # Repeated training uses one perturbation per request so every matrix
        # has an unambiguous hash across repeats.  The historical one-round
        # inference path may still pack independent replicas efficiently.
        blocks_per_task = 1 if repeats > 1 else capacity_blocks_per_task

        evidence = Path(self.evidence_dir)
        inputs = evidence / "inputs"
        raw_dir = evidence / "raw_tasks"
        record_dir = evidence / "task_records"
        provenance_dir = evidence / "retained_state_provenance"
        schedule_dir = evidence / "submission_schedules"
        for directory in (
            inputs,
            raw_dir,
            record_dir,
            provenance_dir,
            schedule_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        retained_states: list[np.ndarray] = []
        retained_sources: list[int] = []
        task_records: list[dict[str, Any]] = []
        candidate_rows = 0
        reference_aligned_rows = 0
        reference_misaligned_rows = 0
        onehot_valid_rows = 0
        onehot_invalid_rows = 0

        # Pre-register a randomized complete-block schedule.  Every round
        # contains every perturbation exactly once in an RNG-recorded random
        # order.  This spreads each perturbation over wall-clock position and
        # prevents "three adjacent submissions" from being confused with a
        # perturbation effect.
        repeat_schedules = [
            np.asarray(rng.permutation(len(blocks)), dtype=np.int64).tolist()
            for _ in range(repeats)
        ]
        planned_tasks: list[dict[str, Any]] = []
        for repeat_id, permutation in enumerate(repeat_schedules):
            for round_shard, schedule_start in enumerate(
                range(0, len(permutation), blocks_per_task)
            ):
                perturbation_ids = permutation[
                    schedule_start : schedule_start + blocks_per_task
                ]
                packed, _ = pack_blocks(
                    [blocks[index] for index in perturbation_ids],
                    max_spins=self.max_physical_spins,
                )
                packed_hash = _sha256_array(packed)
                planned_tasks.append(
                    {
                        "repeat_id": repeat_id,
                        "round_shard": round_shard,
                        "schedule_start": schedule_start,
                        "perturbation_ids": [
                            int(index) for index in perturbation_ids
                        ],
                        "integer_matrix_sha256": [
                            block_metadata[index]["integer_matrix_sha256"]
                            for index in perturbation_ids
                        ],
                        "packed_matrix_sha256": packed_hash,
                        "task_name": (
                            f"{self.task_prefix}_s{step:04d}_r{repeat_id:03d}_"
                            f"p{round_shard:04d}_{packed_hash[:12]}"
                        ),
                    }
                )
        schedule_path = schedule_dir / f"step_{step:04d}.json"
        _write_json(
            schedule_path,
            {
                "status": "pre_registered_before_any_remote_submission",
                "step": step,
                "perturbations": len(blocks),
                "hardware_repeats_per_perturbation": repeats,
                "randomized_complete_block_rounds": [
                    {
                        "repeat_id": repeat_id,
                        "perturbation_order": [
                            int(index) for index in permutation
                        ],
                    }
                    for repeat_id, permutation in enumerate(repeat_schedules)
                ],
                "planned_tasks": planned_tasks,
            },
        )
        schedule_sha256 = hashlib.sha256(schedule_path.read_bytes()).hexdigest()
        planned_task_by_slot = {
            (
                int(record["repeat_id"]),
                int(record["round_shard"]),
            ): record
            for record in planned_tasks
        }
        cluster_accumulators: list[dict[str, Any]] = [
            {
                **block_metadata[perturbation_id],
                "perturbation_id": perturbation_id,
                "hardware_repeats_planned": repeats,
                "repeat_records": [],
                "returned_rows": 0,
                "reference_aligned_rows": 0,
                "reference_misaligned_rows": 0,
                "onehot_valid_rows": 0,
                "onehot_invalid_rows": 0,
                "strict_rejected_rows": 0,
                "retained_states": 0,
            }
            for perturbation_id in range(len(blocks))
        ]

        task_counter = 0
        for repeat_id, permutation in enumerate(repeat_schedules):
            for round_shard, schedule_start in enumerate(
                range(0, len(permutation), blocks_per_task)
            ):
                perturbation_ids = permutation[
                    schedule_start : schedule_start + blocks_per_task
                ]
                packed, slices = pack_blocks(
                    [blocks[index] for index in perturbation_ids],
                    max_spins=self.max_physical_spins,
                )
                packed_hash = _sha256_array(packed)
                task_name = (
                    f"{self.task_prefix}_s{step:04d}_r{repeat_id:03d}_"
                    f"p{round_shard:04d}_{packed_hash[:12]}"
                )
                planned = planned_task_by_slot[(repeat_id, round_shard)]
                if (
                    planned["perturbation_ids"]
                    != [int(index) for index in perturbation_ids]
                    or planned["packed_matrix_sha256"] != packed_hash
                    or planned["task_name"] != task_name
                ):
                    raise AssertionError("runtime task differs from pre-registered schedule")
                input_path = (
                    inputs
                    / f"step_{step:04d}_repeat_{repeat_id:03d}_task_{round_shard:04d}.npy"
                )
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
                    raw_dir
                    / f"step_{step:04d}_repeat_{repeat_id:03d}_task_{round_shard:04d}.npz",
                    raw=raw,
                    packed_matrix=packed,
                )

                per_block: list[dict[str, Any]] = []
                # Process all but the final packed block through the shared
                # decoder; the final block continues through the historical
                # inline path below.  Training repeats use one block/task, so
                # this branch is exercised only by packed inference.
                for packed_index, packed_location in enumerate(slices[:-1]):
                    packed_perturbation = int(perturbation_ids[packed_index])
                    packed_retained, packed_record, packed_counts = (
                        self._decode_returned_block(
                            block_raw=raw[:, packed_location],
                            integer_matrix=blocks[packed_perturbation],
                            metadata=block_metadata[packed_perturbation],
                            perturbation_id=packed_perturbation,
                            repeat_id=repeat_id,
                            schedule_position=schedule_start + packed_index,
                            task_name=task_name,
                            energy=energy,
                            logical_spins=logical_spins,
                            references=references,
                            candidate_policy=candidate_policy,
                        )
                    )
                    retained_states.extend(packed_retained)
                    retained_sources.extend(
                        [packed_perturbation] * len(packed_retained)
                    )
                    candidate_rows += packed_counts["returned_rows"]
                    reference_aligned_rows += packed_counts[
                        "reference_aligned_rows"
                    ]
                    reference_misaligned_rows += packed_counts[
                        "reference_misaligned_rows"
                    ]
                    onehot_valid_rows += packed_counts["onehot_valid_rows"]
                    onehot_invalid_rows += packed_counts["onehot_invalid_rows"]
                    per_block.append(packed_record)
                    packed_cluster = cluster_accumulators[packed_perturbation]
                    packed_cluster["repeat_records"].append(
                        {
                            "repeat_id": repeat_id,
                            "task_name": task_name,
                            "schedule_position_within_repeat": (
                                schedule_start + packed_index
                            ),
                            "integer_matrix_sha256": packed_record[
                                "integer_matrix_sha256"
                            ],
                            **packed_counts,
                        }
                    )
                    for key, increment in packed_counts.items():
                        packed_cluster[key] += int(increment)

                local_block = len(slices) - 1
                location = slices[-1]
                global_block = int(perturbation_ids[-1])
                block_raw = raw[:, location]
                aligned_mask = np.asarray(
                    multi_reference_alignment_mask(block_raw, references), dtype=bool
                )
                aligned_indices = np.flatnonzero(aligned_mask)
                aligned_binary = np.empty(
                    (0, logical_spins), dtype=np.int8
                )
                valid_given_aligned = np.zeros(0, dtype=bool)
                decoded_valid = np.empty((0, energy.n_variables), dtype=np.int64)
                if len(aligned_indices):
                    logical = decode_multi_reference_spins(
                        block_raw[aligned_mask], references
                    )
                    aligned_binary = spins_to_binary(logical)
                    valid_given_aligned = onehot_valid_mask(
                        aligned_binary, energy.n_variables, energy.n_values
                    )
                    if valid_given_aligned.any():
                        decoded_valid = decode_onehot(
                            aligned_binary[valid_given_aligned],
                            energy.n_variables,
                            energy.n_values,
                        )
                accepted_indices = aligned_indices[valid_given_aligned]
                accepted_mask = np.zeros(len(block_raw), dtype=bool)
                accepted_mask[accepted_indices] = True
                integer_energies = np.asarray(
                    matrix_energy(block_raw, blocks[global_block]), dtype=np.float64
                )

                selected_row_index: int | None = None
                selected_integer_energy: float | None = None
                selected_reference_aligned: bool | None = None
                selected_onehot_valid: bool | None = None
                selected_state: list[int] | None = None
                if candidate_policy == "all_returned":
                    retained = decoded_valid
                else:
                    minimum = integer_energies.min()
                    selected_row_index = int(
                        np.flatnonzero(integer_energies == minimum)[0]
                    )
                    selected_integer_energy = float(
                        integer_energies[selected_row_index]
                    )
                    selected_reference_aligned = bool(
                        aligned_mask[selected_row_index]
                    )
                    if selected_reference_aligned:
                        selected_onehot_valid = bool(
                            accepted_mask[selected_row_index]
                        )
                    if accepted_mask[selected_row_index]:
                        selected_logical = decode_multi_reference_spins(
                            block_raw[selected_row_index], references
                        )
                        selected_binary = spins_to_binary(selected_logical)
                        selected_decoded = decode_onehot(
                            selected_binary, energy.n_variables, energy.n_values
                        )
                        retained = selected_decoded[None, :]
                        selected_state = selected_decoded.tolist()
                    else:
                        # Do not replace a defective integer-MAP row with a
                        # higher-energy aligned/one-hot-valid candidate.
                        retained = np.empty(
                            (0, energy.n_variables), dtype=np.int64
                        )

                retained_states.extend(retained)
                retained_sources.extend([global_block] * len(retained))
                candidate_rows += len(block_raw)
                block_aligned = int(aligned_mask.sum())
                block_misaligned = int((~aligned_mask).sum())
                block_valid = int(valid_given_aligned.sum())
                block_onehot_invalid = block_aligned - block_valid
                reference_aligned_rows += block_aligned
                reference_misaligned_rows += block_misaligned
                onehot_valid_rows += block_valid
                onehot_invalid_rows += block_onehot_invalid
                unique_valid = (
                    int(len(np.unique(decoded_valid, axis=0)))
                    if len(decoded_valid)
                    else 0
                )
                reference_plus_counts = np.sum(
                    block_raw[:, -references:] == 1, axis=1
                )
                reference_minority_counts = np.minimum(
                    reference_plus_counts, references - reference_plus_counts
                )
                minority_histogram = np.bincount(
                    reference_minority_counts, minlength=references // 2 + 1
                )
                repeat_record = {
                        **block_metadata[global_block],
                        "perturbation_id": global_block,
                        "repeat_id": repeat_id,
                        "schedule_position_within_repeat": schedule_start + local_block,
                        "task_name": task_name,
                        "returned_rows": int(len(block_raw)),
                        "reference_aligned_rows": block_aligned,
                        "reference_misaligned_rows": block_misaligned,
                        "reference_alignment_rate": float(aligned_mask.mean()),
                        "reference_minority_count_mean": float(
                            reference_minority_counts.mean()
                        ),
                        "reference_minority_count_maximum": int(
                            reference_minority_counts.max(initial=0)
                        ),
                        "reference_minority_count_histogram": minority_histogram.tolist(),
                        "onehot_valid_rows": block_valid,
                        "onehot_invalid_rows": block_onehot_invalid,
                        "strict_rejected_rows": block_misaligned
                        + block_onehot_invalid,
                        "onehot_valid_rate": float(block_valid / len(block_raw)),
                        "onehot_valid_rate_given_reference_alignment": (
                            float(block_valid / block_aligned)
                            if block_aligned
                            else 0.0
                        ),
                        "unique_valid_states": unique_valid,
                        "duplicate_rate_among_valid": (
                            float(1.0 - unique_valid / len(decoded_valid))
                            if len(decoded_valid)
                            else 0.0
                        ),
                        "integer_energy_minimum": float(integer_energies.min()),
                        "integer_energy_mean": float(integer_energies.mean()),
                        "returned_batch_minimum_frequency": float(
                            np.mean(integer_energies == integer_energies.min())
                        ),
                        "retained_states": int(len(retained)),
                        "selected_row_index": selected_row_index,
                        "selected_integer_energy": selected_integer_energy,
                        "selected_reference_aligned": selected_reference_aligned,
                        "selected_onehot_valid": selected_onehot_valid,
                        "selected_categorical_state": selected_state,
                    }
                per_block.append(repeat_record)
                cluster = cluster_accumulators[global_block]
                cluster["repeat_records"].append(
                    {
                        "repeat_id": repeat_id,
                        "task_name": task_name,
                        "schedule_position_within_repeat": schedule_start + local_block,
                        "integer_matrix_sha256": repeat_record[
                            "integer_matrix_sha256"
                        ],
                        "returned_rows": int(len(block_raw)),
                        "reference_aligned_rows": block_aligned,
                        "reference_misaligned_rows": block_misaligned,
                        "onehot_valid_rows": block_valid,
                        "onehot_invalid_rows": block_onehot_invalid,
                        "retained_states": int(len(retained)),
                    }
                )
                for key, increment in (
                    ("returned_rows", len(block_raw)),
                    ("reference_aligned_rows", block_aligned),
                    ("reference_misaligned_rows", block_misaligned),
                    ("onehot_valid_rows", block_valid),
                    ("onehot_invalid_rows", block_onehot_invalid),
                    (
                        "strict_rejected_rows",
                        block_misaligned + block_onehot_invalid,
                    ),
                    ("retained_states", len(retained)),
                ):
                    cluster[key] += int(increment)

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
                    "task_index": task_counter,
                    "repeat_id": repeat_id,
                    "round_shard": round_shard,
                    "schedule_start": schedule_start,
                    "perturbation_ids": [int(index) for index in perturbation_ids],
                    "task_name": task_name,
                    "packed_shape": list(packed.shape),
                    "packed_matrix_sha256": packed_hash,
                    "raw_result_sha256": result_hash,
                    "returned_shape": list(raw.shape),
                    "blocks": per_block,
                    "backend_record": backend_record,
                }
                _write_json(
                    record_dir
                    / f"step_{step:04d}_repeat_{repeat_id:03d}_task_{round_shard:04d}.json",
                    task_record,
                )
                task_records.append(task_record)
                task_counter += 1

        # In all-returned training mode, preserve an all-invalid hardware batch
        # as auditable evidence.  The caller's evidence gate will reject the
        # complete optimizer step before any update and write a rejection record.
        # MAP/inference retains fail-fast semantics.
        if not retained_states and candidate_policy != "all_returned":
            raise RuntimeError(
                "real CIM returned no row with aligned references and valid one-hot state"
            )
        states = (
            np.asarray(retained_states, dtype=np.int64)
            if retained_states
            else np.empty((0, energy.n_variables), dtype=np.int64)
        )
        source_perturbation_ids = np.asarray(retained_sources, dtype=np.int64)
        if len(source_perturbation_ids) != len(states):
            raise AssertionError("retained-state provenance length mismatch")

        perturbation_clusters: list[dict[str, Any]] = []
        intended_cluster_weight = 1.0 / len(blocks)
        for cluster in cluster_accumulators:
            cluster_id = int(cluster["perturbation_id"])
            cluster_rows = int(cluster["returned_rows"])
            cluster_aligned = int(cluster["reference_aligned_rows"])
            cluster_valid = int(cluster["onehot_valid_rows"])
            cluster_retained = int(cluster["retained_states"])
            source_count = int(np.count_nonzero(source_perturbation_ids == cluster_id))
            if source_count != cluster_retained:
                raise AssertionError("cluster retained count differs from provenance")
            cluster_states = states[source_perturbation_ids == cluster_id]
            unique_cluster_states = (
                int(len(np.unique(cluster_states, axis=0)))
                if cluster_retained
                else 0
            )
            repeat_hashes = [
                record["integer_matrix_sha256"]
                for record in cluster["repeat_records"]
            ]
            cluster.update(
                {
                    "hardware_repeats_completed": len(cluster["repeat_records"]),
                    "repeat_integer_matrix_sha256": repeat_hashes,
                    "repeat_matrix_hash_consistent": bool(
                        len(set(repeat_hashes)) == 1
                        and repeat_hashes[0] == cluster["integer_matrix_sha256"]
                    ),
                    "reference_alignment_rate": (
                        cluster_aligned / cluster_rows if cluster_rows else 0.0
                    ),
                    "onehot_valid_rate": (
                        cluster_valid / cluster_rows if cluster_rows else 0.0
                    ),
                    "onehot_valid_rate_given_reference_alignment": (
                        cluster_valid / cluster_aligned if cluster_aligned else 0.0
                    ),
                    "unique_valid_states": unique_cluster_states,
                    "duplicate_rate_among_valid": (
                        1.0 - unique_cluster_states / cluster_retained
                        if cluster_retained
                        else 0.0
                    ),
                    "intended_negative_phase_total_weight": intended_cluster_weight,
                    "negative_phase_total_weight": (
                        intended_cluster_weight if cluster_retained else 0.0
                    ),
                    "per_retained_row_weight": (
                        intended_cluster_weight / cluster_retained
                        if cluster_retained
                        else None
                    ),
                }
            )
            perturbation_clusters.append(cluster)

        provenance_path = (
            provenance_dir / f"step_{step:04d}_source_perturbation_ids.npy"
        )
        np.save(provenance_path, source_perturbation_ids)
        hardware = type(self.backend) is KaiwuBackend
        diagnostics: dict[str, Any] = {
            "sampler": "real-kaiwu-multi-reference-factor-perturbed-zero-preserving-int8",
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
            "invalid_encoding_policy": (
                "reject-reference-misaligned-then-reject-invalid-onehot"
            ),
            "perturbations": perturbations,
            "hardware_repeats_per_perturbation": repeats,
            "pre_registered_randomized_complete_block_schedule": [
                {
                    "repeat_id": repeat_id,
                    "perturbation_order": [int(index) for index in permutation],
                }
                for repeat_id, permutation in enumerate(repeat_schedules)
            ],
            "pre_registered_schedule_path": str(schedule_path.resolve()),
            "pre_registered_schedule_sha256": schedule_sha256,
            "pre_registered_planned_tasks": planned_tasks,
            "tasks": len(task_records),
            "cumulative_remote_tasks": self.remote_tasks_used,
            "sample_number_requested_per_task": self.sample_number,
            "candidate_rows": candidate_rows,
            "reference_aligned_rows": reference_aligned_rows,
            "reference_misaligned_rows": reference_misaligned_rows,
            "reference_alignment_rate": reference_aligned_rows / candidate_rows,
            "onehot_valid_rows": onehot_valid_rows,
            "onehot_invalid_rows": onehot_invalid_rows,
            "strict_rejected_rows": reference_misaligned_rows + onehot_invalid_rows,
            "onehot_valid_rate": onehot_valid_rows / candidate_rows,
            "onehot_valid_rate_given_reference_alignment": (
                onehot_valid_rows / reference_aligned_rows
                if reference_aligned_rows
                else 0.0
            ),
            "retained_states": int(len(states)),
            "unique_retained_states": int(len(np.unique(states, axis=0))),
            "retained_state_source_semantics": "perturbation_id_parallel_to_states",
            "retained_state_source_path": str(provenance_path.resolve()),
            "retained_state_source_sha256": _sha256_array(
                source_perturbation_ids
            ),
            "negative_phase_weighting_policy": (
                (
                    "equal-perturbation-nested-monte-carlo; all valid repeated rows "
                    "within each perturbation retain empirical multiplicity"
                )
                if candidate_policy == "all_returned"
                else "one-winner-perturb-and-map; equal mass per independent perturbation"
            ),
            "perturbation_clusters": perturbation_clusters,
            "logical_spins_per_block": logical_spins,
            "reference_spins_per_block": references,
            "physical_spins_per_block": physical_spins,
            "blocks_per_task": blocks_per_task,
            "capacity_blocks_per_task": capacity_blocks_per_task,
            "max_physical_spins": self.max_physical_spins,
            "onehot_penalty": self.onehot_penalty,
            "synchronization_penalty": self.synchronization_penalty,
            "unary_scale": self.unary_scale,
            "pairwise_scale": self.pairwise_scale,
            "temperature": temperature,
            "quantization": (
                "one common positive zero-preserving scale across the optimizer "
                "step, bounded by the configured ceiling"
            ),
            "quantization_scale_policy": (
                "adaptive-under-fixed-ceiling"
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


__all__ = ["MultiReferenceCIMFactorSampler"]

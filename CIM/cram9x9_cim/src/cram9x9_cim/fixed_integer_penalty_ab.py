"""Controlled integer-domain one-hot-penalty A/B diagnostics.

The regular multi-reference sampler chooses the largest safe integer scale for
each bank of floating-point matrices.  That is desirable during training, but
it confounds a penalty experiment: increasing the floating one-hot penalty can
simply decrease the adaptive scale and leave the submitted integer matrix
unchanged.

This module builds a deliberately narrower diagnostic.  A single integer
unary-perturbation vector, a single reference synchronization coefficient and
a single fixed float-to-integer scale are shared by every condition.  Only the
coefficients induced by the one-hot penalty are allowed to change.  The matrix
layout and strict decoder are the same synchronized multi-reference encoding
used by the real 9x9 sampler.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Iterable

import numpy as np

from cram4x4_cim.kaiwu_backend import sample_gumbel

from .encoding import (
    IsingEnergy,
    categorical_to_qubo,
    compile_multi_reference_encoding,
    decode_multi_reference_spins,
    matrix_energy,
    multi_reference_alignment_mask,
    onehot_valid_mask,
    quantize_zero_preserving,
    qubo_to_ising,
    spins_to_binary,
)
from .energy import CategoricalEnergy


def sha256_array(array: np.ndarray) -> str:
    """Hash the exact C-order bytes submitted to or returned by the backend."""

    return hashlib.sha256(
        np.ascontiguousarray(array).tobytes(order="C")
    ).hexdigest()


@dataclass(frozen=True)
class FixedPenaltyVariant:
    """One fixed-scale penalty condition and its exact compiled matrices."""

    target_onehot_integer: int
    implied_onehot_penalty: float
    floating_matrix: np.ndarray
    integer_matrix: np.ndarray
    floating_sha256: str
    integer_sha256: str
    compiled_offset: float

    def __post_init__(self) -> None:
        floating = np.array(self.floating_matrix, dtype=np.float64, copy=True)
        integer = np.array(self.integer_matrix, dtype=np.int16, copy=True)
        if floating.shape != integer.shape:
            raise ValueError("floating and integer matrices must have equal shape")
        floating.setflags(write=False)
        integer.setflags(write=False)
        object.__setattr__(self, "floating_matrix", floating)
        object.__setattr__(self, "integer_matrix", integer)


def _validate_zero_energy(energy: CategoricalEnergy) -> None:
    if (
        np.any(energy.pair_costs != 0.0)
        or np.any(energy.unary != 0.0)
        or energy.offset != 0.0
    ):
        raise ValueError(
            "the minimal identification experiment requires K=B=offset=0"
        )


def sample_fixed_integer_unary_perturbation(
    logical_spins: int,
    *,
    amplitude: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw one Gumbel field realization and map it to a bounded integer vector.

    The same returned vector is reused by every penalty condition.  ``amplitude``
    therefore means the maximum absolute *submitted matrix-edge* perturbation,
    not a floating scale that could be re-quantized differently per condition.
    """

    if not isinstance(logical_spins, (int, np.integer)) or logical_spins < 1:
        raise ValueError("logical_spins must be a positive integer")
    if not isinstance(amplitude, (int, np.integer)) or not 0 <= amplitude <= 127:
        raise ValueError("amplitude must be an integer in [0,127]")
    if amplitude == 0:
        return np.zeros(int(logical_spins), dtype=np.int16)
    plus = sample_gumbel((int(logical_spins),), 1.0, rng)
    minus = sample_gumbel((int(logical_spins),), 1.0, rng)
    field = 0.5 * (plus - minus)
    maximum = float(np.max(np.abs(field)))
    if maximum == 0.0:  # Practically impossible, but keep the contract exact.
        raise RuntimeError("degenerate all-zero Gumbel field realization")
    integer = np.rint(field * (int(amplitude) / maximum)).astype(np.int16)
    if int(np.max(np.abs(integer))) != int(amplitude):
        raise AssertionError("integer perturbation did not attain requested amplitude")
    return integer


def _penalty_masks(
    n_variables: int, n_values: int, reference_spins: int
) -> dict[str, np.ndarray]:
    logical = n_variables * n_values
    physical = logical + reference_spins
    diagonal = np.eye(physical, dtype=bool)
    onehot_pairs = np.zeros((physical, physical), dtype=bool)
    for variable in range(n_variables):
        start = variable * n_values
        stop = start + n_values
        onehot_pairs[start:stop, start:stop] = True
    onehot_pairs &= ~diagonal
    logical_reference = np.zeros((physical, physical), dtype=bool)
    logical_reference[:logical, logical:] = True
    logical_reference[logical:, :logical] = True
    reference_pairs = np.zeros((physical, physical), dtype=bool)
    reference_pairs[logical:, logical:] = True
    reference_pairs &= ~diagonal
    # A QUBO one-hot square produces both same-variable pair couplings and a
    # linear Ising field.  In a reference-spin matrix that linear term occupies
    # logical-reference edges, so both masks are part of the penalty support.
    penalty_support = onehot_pairs | logical_reference
    return {
        "diagonal": diagonal,
        "onehot_pairs": onehot_pairs,
        "logical_reference": logical_reference,
        "reference_pairs": reference_pairs,
        "penalty_support": penalty_support,
        "outside_penalty_support": ~(penalty_support | diagonal),
    }


def build_fixed_integer_penalty_bank(
    energy: CategoricalEnergy,
    *,
    target_onehot_integers: Iterable[int] = (-64, -96, -127),
    common_scale: float = 16.0,
    unary_integer_amplitude: int = 8,
    reference_sync_integer: int = 127,
    reference_spins: int = 8,
    perturbation_seed: int = 20261209,
) -> tuple[dict[int, FixedPenaltyVariant], np.ndarray, dict[str, Any]]:
    """Compile an exactly controlled bank of multi-reference int8 matrices.

    ``target_onehot_integers`` names the submitted matrix coefficient between
    two candidate bits of the same categorical variable.  It must be negative:
    under ``E=-s.T@M@s`` a negative edge penalizes equal logical spins and is
    the Ising image of the one-hot square.
    """

    _validate_zero_energy(energy)
    targets = tuple(int(value) for value in target_onehot_integers)
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("target one-hot integers must be nonempty and unique")
    if any(value < -128 or value >= 0 for value in targets):
        raise ValueError("target one-hot integers must lie in [-128,-1]")
    if not np.isfinite(common_scale) or common_scale <= 0:
        raise ValueError("common_scale must be finite and positive")
    if (
        not isinstance(reference_spins, (int, np.integer))
        or reference_spins < 2
    ):
        raise ValueError("reference_spins must be an integer >= 2")
    if (
        not isinstance(reference_sync_integer, (int, np.integer))
        or not 1 <= reference_sync_integer <= 127
    ):
        raise ValueError("reference_sync_integer must be in [1,127]")

    logical = energy.n_variables * energy.n_values
    unary_integer = sample_fixed_integer_unary_perturbation(
        logical,
        amplitude=unary_integer_amplitude,
        rng=np.random.default_rng(perturbation_seed),
    )
    references = int(reference_spins)
    synchronization_penalty = 2.0 * int(reference_sync_integer) / common_scale
    variants: dict[int, FixedPenaltyVariant] = {}

    for target in targets:
        # For one-hot penalty P, the multi-reference CIM same-variable edge is
        # -P/4.  Selecting P=-4*target/scale therefore lands exactly on target.
        penalty = -4.0 * target / common_scale
        base = qubo_to_ising(categorical_to_qubo(energy, penalty))
        # In the compiled matrix one bias unit contributes 1/(2R) to every
        # logical-reference edge.  This makes the already-quantized delta below
        # identical for all R references and all penalty conditions.
        delta_bias = (
            2.0 * references * unary_integer.astype(np.float64) / common_scale
        )
        perturbed = IsingEnergy(
            bias=base.bias + delta_bias,
            coupling=base.coupling,
            offset=base.offset,
        )
        encoded = compile_multi_reference_encoding(
            perturbed,
            reference_spins=references,
            synchronization_penalty=synchronization_penalty,
        )
        quantized = quantize_zero_preserving(encoded.matrix, scale=common_scale)
        variants[target] = FixedPenaltyVariant(
            target_onehot_integer=target,
            implied_onehot_penalty=penalty,
            floating_matrix=encoded.matrix,
            integer_matrix=quantized.integer,
            floating_sha256=sha256_array(encoded.matrix),
            integer_sha256=quantized.sha256,
            compiled_offset=encoded.offset,
        )

    audit = audit_fixed_integer_penalty_bank(
        variants,
        unary_integer_perturbation=unary_integer,
        n_variables=energy.n_variables,
        n_values=energy.n_values,
        reference_spins=references,
        reference_sync_integer=int(reference_sync_integer),
    )
    audit.update(
        {
            "common_scale": float(common_scale),
            "reference_sync_integer": int(reference_sync_integer),
            "reference_spins": references,
            "unary_integer_amplitude_requested": int(unary_integer_amplitude),
            "unary_integer_amplitude_observed": int(
                np.max(np.abs(unary_integer), initial=0)
            ),
            "unary_integer_perturbation_sha256": sha256_array(unary_integer),
            "perturbation_seed": int(perturbation_seed),
        }
    )
    return variants, unary_integer, audit


def audit_fixed_integer_penalty_bank(
    variants: dict[int, FixedPenaltyVariant],
    *,
    unary_integer_perturbation: np.ndarray,
    n_variables: int,
    n_values: int,
    reference_spins: int,
    reference_sync_integer: int,
) -> dict[str, Any]:
    """Prove that every non-penalty integer component is shared exactly."""

    if not variants:
        raise ValueError("variants must not be empty")
    logical = n_variables * n_values
    physical = logical + reference_spins
    unary = np.asarray(unary_integer_perturbation, dtype=np.int16).reshape(-1)
    if unary.shape != (logical,):
        raise ValueError("unary perturbation width does not match logical spins")
    masks = _penalty_masks(n_variables, n_values, reference_spins)
    common_components: list[np.ndarray] = []
    conditions: dict[str, Any] = {}

    for target, variant in variants.items():
        matrix = variant.integer_matrix
        if matrix.shape != (physical, physical):
            raise AssertionError("variant has unexpected matrix shape")
        if not np.array_equal(matrix, matrix.T) or np.any(np.diag(matrix) != 0):
            raise AssertionError("variant matrix symmetry/diagonal invariant failed")
        if int(matrix.min()) < -128 or int(matrix.max()) > 127:
            raise AssertionError("variant matrix exceeds signed int8 range")
        pair_values = matrix[masks["onehot_pairs"]]
        if not np.all(pair_values == target):
            raise AssertionError("one-hot pair edges do not equal their target")
        sync_values = matrix[masks["reference_pairs"]]
        if not np.all(sync_values == reference_sync_integer):
            raise AssertionError("reference synchronization edges changed")

        fields = matrix[:logical, logical:]
        # The one-hot square contributes target*(D-2)/R to each reference edge.
        # Subtract it to expose the fixed integer unary perturbation.
        baseline = int(np.rint(target * (n_values - 2) / reference_spins))
        residual = fields.astype(np.int64) - baseline
        expected = np.repeat(unary[:, None], reference_spins, axis=1)
        if not np.array_equal(residual, expected):
            raise AssertionError(
                "logical-reference residual is not the shared integer unary "
                "perturbation; choose targets that avoid half-integer tie changes"
            )

        penalty_component = np.zeros_like(matrix)
        penalty_component[masks["onehot_pairs"]] = target
        penalty_component[:logical, logical:] = baseline
        penalty_component[logical:, :logical] = baseline
        common = matrix.astype(np.int64) - penalty_component.astype(np.int64)
        common_components.append(common)
        conditions[str(target)] = {
            "target_onehot_integer": int(target),
            "onehot_pair_edges": int(np.count_nonzero(masks["onehot_pairs"])),
            "onehot_reference_baseline_integer": baseline,
            "integer_minimum": int(matrix.min()),
            "integer_maximum": int(matrix.max()),
            "integer_matrix_sha256": variant.integer_sha256,
            "floating_matrix_sha256": variant.floating_sha256,
            "implied_onehot_penalty": variant.implied_onehot_penalty,
        }

    first = common_components[0]
    for common in common_components[1:]:
        if not np.array_equal(common, first):
            raise AssertionError(
                "matrices differ outside the analytically expected one-hot component"
            )
    outside_hash = sha256_array(first)
    return {
        "status": "passed",
        "matrix_shape": [physical, physical],
        "conditions": conditions,
        "penalty_support_definition": (
            "same-variable logical edges plus the one-hot-induced "
            "logical-reference baseline"
        ),
        "non_penalty_integer_component_identical": True,
        "non_penalty_integer_component_sha256": outside_hash,
        "same_integer_unary_perturbation_for_all_conditions": True,
        "same_reference_sync_integer_for_all_conditions": True,
        "same_zero_pattern_outside_penalty_support": True,
    }


def make_randomized_interleaved_schedule(
    targets: Iterable[int], *, repeats: int, seed: int
) -> list[dict[str, int]]:
    """Return a randomized complete-block ordering of condition/repeat jobs.

    Every consecutive block contains each condition exactly once.  This avoids
    accidental long condition runs while randomizing both block order and the
    condition order inside each block, which is a stronger temporal control
    than one unconstrained permutation of all jobs.
    """

    values = tuple(int(value) for value in targets)
    if not values or len(set(values)) != len(values):
        raise ValueError("targets must be nonempty and unique")
    if not isinstance(repeats, (int, np.integer)) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    rng = np.random.default_rng(seed)
    jobs: list[dict[str, int]] = []
    for repeat_raw in rng.permutation(int(repeats)):
        repeat = int(repeat_raw)
        for target_raw in rng.permutation(np.asarray(values, dtype=np.int64)):
            jobs.append(
                {
                    "target_onehot_integer": int(target_raw),
                    "repeat": repeat,
                    "schedule_index": len(jobs),
                }
            )
    return jobs


def analyze_all_returned_rows(
    raw_spins: np.ndarray,
    matrix: np.ndarray,
    *,
    n_variables: int,
    n_values: int,
    reference_spins: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Audit every returned row without MAP selection or energy filtering."""

    raw = np.asarray(raw_spins, dtype=np.int8)
    if raw.ndim != 2 or len(raw) == 0:
        raise ValueError("raw_spins must be a nonempty matrix")
    logical = n_variables * n_values
    if raw.shape[1] != logical + reference_spins:
        raise ValueError("raw spin width does not match the encoding")
    if np.any((raw != -1) & (raw != 1)):
        raise ValueError("raw spins must contain only -1 and +1")
    aligned = np.asarray(
        multi_reference_alignment_mask(raw, reference_spins), dtype=bool
    )
    aligned_indices = np.flatnonzero(aligned)
    strict_valid = np.zeros(len(raw), dtype=bool)
    invalid_cells = np.full(len(raw), -1, dtype=np.int16)
    valid_states = np.empty((0, n_variables), dtype=np.int64)
    valid_row_indices = np.empty(0, dtype=np.int64)
    if len(aligned_indices):
        decoded_logical = decode_multi_reference_spins(raw[aligned], reference_spins)
        binary = spins_to_binary(decoded_logical)
        cell_counts = binary.reshape(len(binary), n_variables, n_values).sum(axis=2)
        aligned_valid = onehot_valid_mask(binary, n_variables, n_values)
        strict_valid[aligned_indices] = aligned_valid
        invalid_cells[aligned_indices] = np.count_nonzero(cell_counts != 1, axis=1)
        valid_row_indices = aligned_indices[aligned_valid]
        if len(valid_row_indices):
            valid_states = (
                binary[aligned_valid]
                .reshape(len(valid_row_indices), n_variables, n_values)
                .argmax(axis=2)
                .astype(np.int64)
            )
    energies = np.asarray(matrix_energy(raw, matrix), dtype=np.float64)
    aligned_count = int(aligned.sum())
    valid_count = int(strict_valid.sum())
    summary: dict[str, Any] = {
        "candidate_policy": "all_returned",
        "all_returned_rows_counted": True,
        "map_rows_selected": 0,
        "returned_rows": int(len(raw)),
        "reference_aligned_rows": aligned_count,
        "reference_misaligned_rows": int(len(raw) - aligned_count),
        "reference_alignment_rate": float(aligned.mean()),
        "strict_onehot_valid_rows": valid_count,
        "strict_onehot_invalid_rows": int(len(raw) - valid_count),
        "strict_onehot_valid_rate": float(strict_valid.mean()),
        "onehot_valid_rate_given_reference_alignment": (
            float(valid_count / aligned_count) if aligned_count else 0.0
        ),
        "integer_energy_minimum": float(energies.min()),
        "integer_energy_mean": float(energies.mean()),
        "result_sha256": sha256_array(raw),
        "unique_strict_valid_states": (
            int(len(np.unique(valid_states, axis=0))) if len(valid_states) else 0
        ),
    }
    arrays = {
        "raw": raw,
        "reference_aligned": aligned,
        "strict_onehot_valid": strict_valid,
        "invalid_cells": invalid_cells,
        "integer_energies": energies,
        "strict_valid_row_indices": valid_row_indices,
        "strict_valid_states": valid_states,
    }
    return summary, arrays


__all__ = [
    "FixedPenaltyVariant",
    "analyze_all_returned_rows",
    "audit_fixed_integer_penalty_bank",
    "build_fixed_integer_penalty_bank",
    "make_randomized_interleaved_schedule",
    "sample_fixed_integer_unary_perturbation",
    "sha256_array",
]

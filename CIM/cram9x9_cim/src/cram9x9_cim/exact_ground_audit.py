"""Exact ground-state audit for factorized multi-reference Hamiltonians.

The zero-model 9x9 pilots use unary perturbations but no cross-cell pairwise
terms.  Conditional on the small reference-spin subsystem, all 81 cells are
therefore independent.  This module exploits that structure to enumerate all
``2**R`` reference configurations and all ``2**D`` bit configurations of each
cell exactly, without attempting an impossible ``2**(81*9+R)`` brute force.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ExactGroundSummary:
    """Exact minima split by strict encoding validity."""

    global_minimum_energy: float | int
    strict_valid_minimum_energy: float | int
    strict_invalid_minimum_energy: float | int
    reference_misaligned_minimum_energy: float | int
    aligned_onehot_invalid_minimum_energy: float | int
    invalid_minus_valid_gap: float | int
    reference_misaligned_minus_valid_gap: float | int
    aligned_onehot_invalid_minus_valid_gap: float | int
    some_global_ground_is_strict_valid: bool
    all_global_grounds_are_strict_valid: bool
    minimizing_reference_minority_count: int

    def to_dict(self) -> dict[str, float | int | bool]:
        return asdict(self)


def spin_configurations(width: int) -> np.ndarray:
    """Return every ``{-1,+1}`` configuration in binary-counting order."""

    if not isinstance(width, (int, np.integer)) or not 1 <= width <= 20:
        raise ValueError("width must be an integer in [1,20]")
    integers = np.arange(1 << int(width), dtype=np.uint64)[:, None]
    shifts = np.arange(int(width), dtype=np.uint64)[None, :]
    return (((integers >> shifts) & 1).astype(np.int8) * 2 - 1)


def _classify_minima(
    strict_valid: float | int,
    strict_invalid: float | int,
    *,
    exact_integer: bool,
) -> tuple[float | int, float | int, bool, bool]:
    gap = strict_invalid - strict_valid
    if exact_integer:
        some_valid = bool(gap >= 0)
        all_valid = bool(gap > 0)
    else:
        scale = max(1.0, abs(float(strict_valid)), abs(float(strict_invalid)))
        tolerance = 64.0 * np.finfo(np.float64).eps * scale
        some_valid = bool(float(gap) >= -tolerance)
        all_valid = bool(float(gap) > tolerance)
    return min(strict_valid, strict_invalid), gap, some_valid, all_valid


def audit_factorized_multi_reference_matrix(
    matrix: np.ndarray,
    *,
    n_variables: int,
    n_values: int,
    reference_spins: int,
) -> ExactGroundSummary:
    """Exactly audit a cell-factorized matrix under ``E=-x.T@M@x``.

    Strict validity means both:

    * every reference spin is aligned; and
    * after gauge decoding by that common reference sign, every cell has
      exactly one ``+1`` logical spin (one active one-hot bit).

    The function refuses matrices with any cross-cell logical coupling.  That
    guard is important: silently applying the factorization to a learned ``K``
    matrix or pairwise-perturbed pilot would no longer be exact.
    """

    values = np.asarray(matrix)
    if not (
        isinstance(n_variables, (int, np.integer))
        and isinstance(n_values, (int, np.integer))
        and isinstance(reference_spins, (int, np.integer))
    ):
        raise ValueError("dimensions must be integers")
    variables = int(n_variables)
    width = int(n_values)
    references = int(reference_spins)
    logical = variables * width
    expected = logical + references
    if variables < 1 or width < 2 or references < 2:
        raise ValueError("invalid variable/value/reference dimensions")
    if values.shape != (expected, expected):
        raise ValueError(f"matrix must have shape ({expected},{expected})")
    if not np.isfinite(values).all() or not np.array_equal(values, values.T):
        raise ValueError("matrix must be finite and exactly symmetric")
    if np.any(np.diag(values) != 0):
        raise ValueError("matrix diagonal must be zero")

    logical_matrix = values[:logical, :logical]
    variable_ids = np.arange(logical) // width
    cross_cell = variable_ids[:, None] != variable_ids[None, :]
    if np.any(logical_matrix[cross_cell] != 0):
        raise ValueError("exact factorized audit requires zero cross-cell couplings")

    exact_integer = np.issubdtype(values.dtype, np.integer)
    arithmetic_dtype = np.int64 if exact_integer else np.float64
    coefficients = values.astype(arithmetic_dtype, copy=False)
    logical_states = spin_configurations(width).astype(arithmetic_dtype)
    reference_states = spin_configurations(references).astype(arithmetic_dtype)
    reference_matrix = coefficients[logical:, logical:]

    within = logical_matrix.reshape(variables, width, variables, width)[
        np.arange(variables), :, np.arange(variables), :
    ]
    to_reference = coefficients[:logical, logical:].reshape(
        variables, width, references
    )
    base_local_energies = -np.einsum(
        "si,vij,sj->vs", logical_states, within, logical_states
    )

    best_any: float | int = np.iinfo(np.int64).max if exact_integer else np.inf
    best_valid: float | int = np.iinfo(np.int64).max if exact_integer else np.inf
    best_invalid: float | int = np.iinfo(np.int64).max if exact_integer else np.inf
    best_reference_misaligned: float | int = (
        np.iinfo(np.int64).max if exact_integer else np.inf
    )
    best_aligned_onehot_invalid: float | int = (
        np.iinfo(np.int64).max if exact_integer else np.inf
    )
    best_any_minority = references

    for reference in reference_states:
        reference_energy = -(reference @ reference_matrix @ reference)
        aligned = bool(np.all(reference == reference[0]))
        local_fields = np.einsum("vdr,r->vd", to_reference, reference)
        local_energies = base_local_energies - 2 * np.einsum(
            "sd,vd->vs", logical_states, local_fields
        )
        cell_any = local_energies.min(axis=1)

        total_any = reference_energy + cell_any.sum()
        plus_count = int(np.count_nonzero(reference == 1))
        minority = min(plus_count, references - plus_count)
        if total_any < best_any:
            best_any = total_any
            best_any_minority = minority

        if not aligned:
            best_invalid = min(best_invalid, total_any)
            best_reference_misaligned = min(best_reference_misaligned, total_any)
            continue

        decoded = logical_states * reference[0]
        onehot = np.sum(decoded == 1, axis=1) == 1
        cell_valid = local_energies[:, onehot].min(axis=1)
        cell_invalid = local_energies[:, ~onehot].min(axis=1)
        total_valid = reference_energy + cell_valid.sum()
        best_valid = min(best_valid, total_valid)
        # At least one invalid cell is required.  Other cells remain free and
        # may themselves take valid or invalid minima.
        forced_invalid = min(
            reference_energy
            + cell_any.sum()
            - cell_any[index]
            + cell_invalid[index]
            for index in range(variables)
        )
        best_invalid = min(best_invalid, forced_invalid)
        best_aligned_onehot_invalid = min(
            best_aligned_onehot_invalid, forced_invalid
        )

    global_minimum, gap, some_valid, all_valid = _classify_minima(
        best_valid, best_invalid, exact_integer=exact_integer
    )
    # The independently computed unrestricted minimum is a useful internal
    # invariant and catches classification mistakes in the exact enumeration.
    if exact_integer:
        if int(best_any) != int(global_minimum):
            raise AssertionError("valid/invalid partition does not cover all states")
    elif not np.isclose(best_any, global_minimum, atol=1e-9, rtol=1e-12):
        raise AssertionError("valid/invalid partition does not cover all states")

    converter = int if exact_integer else float
    return ExactGroundSummary(
        global_minimum_energy=converter(global_minimum),
        strict_valid_minimum_energy=converter(best_valid),
        strict_invalid_minimum_energy=converter(best_invalid),
        reference_misaligned_minimum_energy=converter(best_reference_misaligned),
        aligned_onehot_invalid_minimum_energy=converter(
            best_aligned_onehot_invalid
        ),
        invalid_minus_valid_gap=converter(gap),
        reference_misaligned_minus_valid_gap=converter(
            best_reference_misaligned - best_valid
        ),
        aligned_onehot_invalid_minus_valid_gap=converter(
            best_aligned_onehot_invalid - best_valid
        ),
        some_global_ground_is_strict_valid=some_valid,
        all_global_grounds_are_strict_valid=all_valid,
        minimizing_reference_minority_count=int(best_any_minority),
    )


__all__ = [
    "ExactGroundSummary",
    "audit_factorized_multi_reference_matrix",
    "spin_configurations",
]

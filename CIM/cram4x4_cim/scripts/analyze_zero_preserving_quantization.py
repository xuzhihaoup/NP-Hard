#!/usr/bin/env python3
"""Exact audit of signed-8-bit mappings for CRAM/CIM reference matrices.

This experiment deliberately does not call a CIM backend.  It enumerates every
state in two finite spaces and therefore separates coefficient-quantization
error from hardware-sampling error:

* the 4**8 legal categorical states of one real 4x4 Sudoku conditional model;
* all 2**12 binary states of a three-free-cell reduction, including invalid
  zero-hot and multi-hot states visited by an unconstrained Ising solver.

The recommended mapping is a single positive multiplier followed by rounding.
It preserves zero and all coefficient ratios before rounding.  Two tempting
alternatives are included as controls: independently stretching the positive
and negative halves while keeping zero fixed, and ordinary affine min-max
mapping, which moves zero.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
from typing import Any

import numpy as np
import torch

from cram4x4_cim.encoding import (
    binary_to_spins,
    categorical_to_qubo,
    compile_reference_matrix,
    encode_onehot,
    matrix_energy,
    onehot_valid_mask,
    qubo_to_ising,
)
from cram4x4_cim.energy import CRAM4x4, CategoricalEnergy
from cram4x4_cim.sudoku import is_valid_solution, parse_puzzle


INT8_MIN = -128
INT8_MAX = 127


@dataclass(frozen=True)
class IntegerMapping:
    name: str
    description: str
    integer: np.ndarray
    zero_preserving: bool
    nominal_scale: float | None
    positive_scale: float | None
    negative_scale: float | None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"cannot encode {type(value).__name__}")


def _softmax_negative_energy(energies: np.ndarray, temperature: float) -> np.ndarray:
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    logits = -np.asarray(energies, dtype=np.float64) / float(temperature)
    logits -= logits.max()
    weights = np.exp(logits)
    return weights / weights.sum()


def _log_softmax_negative_energy(
    energies: np.ndarray, temperature: float
) -> np.ndarray:
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    logits = -np.asarray(energies, dtype=np.float64) / float(temperature)
    maximum = float(logits.max())
    log_normalizer = maximum + math.log(float(np.exp(logits - maximum).sum()))
    return logits - log_normalizer


def _distribution_metrics(
    target: np.ndarray,
    candidate: np.ndarray,
    target_energies: np.ndarray,
    states: np.ndarray,
) -> dict[str, float]:
    p = np.asarray(target, dtype=np.float64)
    q = np.asarray(candidate, dtype=np.float64)
    midpoint = 0.5 * (p + q)
    positive_p = p > 0
    positive_q = q > 0
    safe_q = np.maximum(q, np.finfo(np.float64).tiny)
    kl_pq = float(
        np.sum(p[positive_p] * (np.log(p[positive_p]) - np.log(safe_q[positive_p])))
    )
    js = 0.5 * float(
        np.sum(p[positive_p] * np.log(p[positive_p] / midpoint[positive_p]))
    )
    js += 0.5 * float(
        np.sum(q[positive_q] * np.log(q[positive_q] / midpoint[positive_q]))
    )
    n_positions = states.shape[1]
    n_values = int(states.max()) + 1
    p_marginal = np.zeros((n_positions, n_values), dtype=np.float64)
    q_marginal = np.zeros_like(p_marginal)
    for position in range(n_positions):
        np.add.at(p_marginal[position], states[:, position], p)
        np.add.at(q_marginal[position], states[:, position], q)
    return {
        "total_variation": float(0.5 * np.abs(p - q).sum()),
        "jensen_shannon_nats": js,
        "kl_target_to_candidate_nats": kl_pq,
        "maximum_state_probability_error": float(np.max(np.abs(p - q))),
        "marginal_mae": float(np.mean(np.abs(p_marginal - q_marginal))),
        "marginal_maximum_error": float(np.max(np.abs(p_marginal - q_marginal))),
        "target_energy_mean": float(np.dot(p, target_energies)),
        "candidate_energy_mean": float(np.dot(q, target_energies)),
        "target_energy_mean_error": float(
            np.dot(q, target_energies) - np.dot(p, target_energies)
        ),
    }


def _global_scale(matrix: np.ndarray) -> float:
    values = np.asarray(matrix, dtype=np.float64)
    candidates: list[float] = []
    positive = values[values > 0]
    negative = values[values < 0]
    if len(positive):
        candidates.append(INT8_MAX / float(positive.max()))
    if len(negative):
        candidates.append(abs(INT8_MIN) / abs(float(negative.min())))
    if not candidates:
        raise ValueError("cannot scale an all-zero matrix")
    return float(min(candidates))


def _checked_integer(values: np.ndarray) -> np.ndarray:
    rounded = np.rint(values)
    if rounded.min(initial=0) < INT8_MIN or rounded.max(initial=0) > INT8_MAX:
        raise OverflowError("mapping exceeds signed-8-bit coefficient bounds")
    if not np.allclose(rounded, rounded.T, rtol=0.0, atol=0.0):
        raise AssertionError("mapping broke matrix symmetry")
    return rounded.astype(np.int16)


def _make_mappings(matrix: np.ndarray, fixed_scale: float) -> list[IntegerMapping]:
    values = np.asarray(matrix, dtype=np.float64)
    adaptive_scale = _global_scale(values)

    positive = values > 0
    negative = values < 0
    maximum_positive = float(values[positive].max()) if positive.any() else 0.0
    minimum_negative = float(values[negative].min()) if negative.any() else 0.0
    positive_scale = INT8_MAX / maximum_positive if maximum_positive else None
    negative_scale = abs(INT8_MIN) / abs(minimum_negative) if minimum_negative else None
    split = np.zeros_like(values)
    if positive_scale is not None:
        split[positive] = values[positive] * positive_scale
    if negative_scale is not None:
        split[negative] = values[negative] * negative_scale

    minimum = float(values.min())
    maximum = float(values.max())
    affine_scale = (INT8_MAX - INT8_MIN) / (maximum - minimum)
    affine_shift = INT8_MIN - affine_scale * minimum

    mappings: list[IntegerMapping] = []
    try:
        fixed_integer = _checked_integer(values * fixed_scale)
    except OverflowError:
        fixed_integer = None
    if fixed_integer is not None:
        mappings.append(IntegerMapping(
            name="fixed_global_scale_16",
            description="统一比较器：单一倍率 16 后四舍五入",
            integer=fixed_integer,
            zero_preserving=True,
            nominal_scale=float(fixed_scale),
            positive_scale=float(fixed_scale),
            negative_scale=float(fixed_scale),
        ))
    mappings.extend([
        IntegerMapping(
            name="adaptive_global_zero_preserving",
            description="推荐方案：保持零点的单一全局倍率，自动用满先触及的 int8 边界",
            integer=_checked_integer(values * adaptive_scale),
            zero_preserving=True,
            nominal_scale=adaptive_scale,
            positive_scale=adaptive_scale,
            negative_scale=adaptive_scale,
        ),
        IntegerMapping(
            name="split_range_zero_preserving",
            description="反例：零点保留，但正负两侧各自拉满，使用两个不同倍率",
            integer=_checked_integer(split),
            zero_preserving=True,
            nominal_scale=None,
            positive_scale=float(positive_scale) if positive_scale is not None else None,
            negative_scale=float(negative_scale) if negative_scale is not None else None,
        ),
        IntegerMapping(
            name="affine_minmax_zero_moved",
            description="反例：普通 min-max 仿射映射到 [-128,127]，零通常被移走",
            integer=_checked_integer(values * affine_scale + affine_shift),
            zero_preserving=False,
            nominal_scale=None,
            positive_scale=affine_scale,
            negative_scale=affine_scale,
        ),
    ])
    return mappings


def _best_temperature(
    target_probabilities: np.ndarray,
    integer_energies: np.ndarray,
    initial_scale: float,
) -> tuple[float, np.ndarray]:
    """Find the oracle temperature minimizing KL(target || integer Boltzmann)."""

    p = np.asarray(target_probabilities, dtype=np.float64)
    energies = np.asarray(integer_energies, dtype=np.float64)
    center = math.log(max(float(initial_scale), 1e-8))
    left, right = center - 10.0, center + 10.0
    golden = (math.sqrt(5.0) - 1.0) / 2.0

    def objective(log_temperature: float) -> float:
        log_candidate = _log_softmax_negative_energy(
            energies, math.exp(log_temperature)
        )
        positive = p > 0
        return float(
            np.sum(p[positive] * (np.log(p[positive]) - log_candidate[positive]))
        )

    x1 = right - golden * (right - left)
    x2 = left + golden * (right - left)
    f1, f2 = objective(x1), objective(x2)
    for _ in range(160):
        if f1 > f2:
            left = x1
            x1, f1 = x2, f2
            x2 = left + golden * (right - left)
            f2 = objective(x2)
        else:
            right = x2
            x2, f2 = x1, f1
            x1 = right - golden * (right - left)
            f1 = objective(x1)
    temperature = math.exp(0.5 * (left + right))
    return temperature, _softmax_negative_energy(energies, temperature)


def _mapping_audit(
    mapping: IntegerMapping,
    matrix: np.ndarray,
    raw_spins: np.ndarray,
    target_energies: np.ndarray,
    target_probabilities: np.ndarray,
    state_features: np.ndarray,
    *,
    temperature: float,
    onehot_mask: np.ndarray | None,
) -> dict[str, Any]:
    integer_energies = np.asarray(
        matrix_energy(raw_spins, mapping.integer), dtype=np.float64
    )
    centered_target = target_energies - target_energies.mean()
    centered_integer = integer_energies - integer_energies.mean()
    denominator = float(np.dot(centered_target, centered_target))
    slope = float(np.dot(centered_target, centered_integer) / denominator)
    intercept = float(integer_energies.mean() - slope * target_energies.mean())
    residual = integer_energies - (slope * target_energies + intercept)
    total_integer_variance = float(np.dot(centered_integer, centered_integer))
    r_squared = float(
        1.0 - np.dot(residual, residual) / total_integer_variance
        if total_integer_variance > 0
        else 1.0
    )

    initial_temperature = (
        mapping.nominal_scale * temperature
        if mapping.nominal_scale is not None
        else max(slope * temperature, 1e-6)
    )
    best_temperature, best_distribution = _best_temperature(
        target_probabilities, integer_energies, initial_temperature
    )
    best_metrics = _distribution_metrics(
        target_probabilities,
        best_distribution,
        target_energies,
        state_features,
    )

    nominal: dict[str, Any] | None = None
    if mapping.nominal_scale is not None:
        nominal_temperature = mapping.nominal_scale * temperature
        nominal_distribution = _softmax_negative_energy(
            integer_energies, nominal_temperature
        )
        nominal = {
            "integer_temperature": nominal_temperature,
            "metrics": _distribution_metrics(
                target_probabilities,
                nominal_distribution,
                target_energies,
                state_features,
            ),
        }
        if onehot_mask is not None:
            nominal["onehot_probability_mass"] = float(
                nominal_distribution[onehot_mask].sum()
            )
            nominal["conditioned_on_onehot_metrics"] = _distribution_metrics(
                target_probabilities[onehot_mask]
                / target_probabilities[onehot_mask].sum(),
                nominal_distribution[onehot_mask]
                / nominal_distribution[onehot_mask].sum(),
                target_energies[onehot_mask],
                state_features[onehot_mask],
            )

    float_ground = np.isclose(
        target_energies, target_energies.min(), rtol=0.0, atol=1e-12
    )
    integer_ground = integer_energies == integer_energies.min()
    top_count = min(100, len(target_energies))
    target_top = set(np.argsort(target_energies, kind="stable")[:top_count].tolist())
    integer_top = set(np.argsort(integer_energies, kind="stable")[:top_count].tolist())

    original_zero = matrix == 0
    mapped_zero = mapping.integer == 0
    diagonal = np.eye(len(matrix), dtype=bool)
    off_diagonal = ~diagonal
    reconstructed_error: dict[str, float] | None = None
    if mapping.nominal_scale is not None:
        reconstructed = mapping.integer.astype(np.float64) / mapping.nominal_scale
        error = reconstructed - matrix
        reconstructed_error = {
            "maximum_absolute_coefficient_error": float(np.abs(error).max()),
            "coefficient_rmse": float(np.sqrt(np.mean(np.square(error)))),
        }

    result: dict[str, Any] = {
        "name": mapping.name,
        "description": mapping.description,
        "zero_preserving_by_construction": mapping.zero_preserving,
        "nominal_scale": mapping.nominal_scale,
        "positive_scale": mapping.positive_scale,
        "negative_scale": mapping.negative_scale,
        "integer_minimum": int(mapping.integer.min()),
        "integer_maximum": int(mapping.integer.max()),
        "coefficient_audit": {
            "coefficient_count": int(matrix.size),
            "original_zero_count": int(original_zero.sum()),
            "original_zero_mapped_nonzero": int((original_zero & ~mapped_zero).sum()),
            "original_zero_offdiagonal_count": int(
                (original_zero & off_diagonal).sum()
            ),
            "original_zero_offdiagonal_mapped_nonzero": int(
                (original_zero & off_diagonal & ~mapped_zero).sum()
            ),
            "original_zero_diagonal_mapped_nonzero": int(
                (original_zero & diagonal & ~mapped_zero).sum()
            ),
            "original_nonzero_collapsed_to_zero": int((~original_zero & mapped_zero).sum()),
            "original_nonzero_collapsed_fraction": float(
                ((~original_zero & mapped_zero).sum()) / (~original_zero).sum()
            ),
            "nonzero_diagonal_count": int(np.count_nonzero(np.diag(mapping.integer))),
            "unique_integer_coefficients": int(len(np.unique(mapping.integer))),
            "reconstructed_error": reconstructed_error,
        },
        "energy_shape": {
            "integer_vs_float_slope": slope,
            "integer_vs_float_intercept": intercept,
            "r_squared": r_squared,
            "residual_rmse_integer_units": float(np.sqrt(np.mean(np.square(residual)))),
            "residual_maximum_integer_units": float(np.abs(residual).max()),
            "float_ground_state_count": int(float_ground.sum()),
            "integer_ground_state_count": int(integer_ground.sum()),
            "float_ground_states_all_preserved": bool(
                np.all(integer_ground[float_ground])
            ),
            "integer_ground_contains_only_float_ground": bool(
                np.all(float_ground[integer_ground])
            ),
            "top_100_overlap": int(len(target_top & integer_top)),
        },
        "nominal_temperature_distribution": nominal,
        "oracle_temperature_distribution": {
            "temperature_selection_objective": "minimize_kl_target_to_candidate",
            "integer_temperature": best_temperature,
            "metrics": best_metrics,
        },
    }
    if onehot_mask is not None:
        result["target_onehot_probability_mass"] = float(
            target_probabilities[onehot_mask].sum()
        )
        result["oracle_onehot_probability_mass"] = float(
            best_distribution[onehot_mask].sum()
        )
        result["oracle_conditioned_on_onehot_metrics"] = _distribution_metrics(
            target_probabilities[onehot_mask]
            / target_probabilities[onehot_mask].sum(),
            best_distribution[onehot_mask] / best_distribution[onehot_mask].sum(),
            target_energies[onehot_mask],
            state_features[onehot_mask],
        )
    return result


def _enumerate_categorical(n_variables: int, n_values: int) -> np.ndarray:
    return np.asarray(
        list(itertools.product(range(n_values), repeat=n_variables)),
        dtype=np.int8,
    )


def _enumerate_binary(n_bits: int) -> np.ndarray:
    indices = np.arange(1 << n_bits, dtype=np.uint32)[:, None]
    shifts = np.arange(n_bits - 1, -1, -1, dtype=np.uint32)[None, :]
    return ((indices >> shifts) & 1).astype(np.int8)


def _canonical_raw_from_binary(binary: np.ndarray) -> np.ndarray:
    spins = binary_to_spins(binary)
    return np.concatenate(
        (spins, np.ones((len(spins), 1), dtype=np.int8)), axis=1
    )


def _compile(
    energy: CategoricalEnergy, penalty: float
) -> tuple[Any, Any, np.ndarray]:
    canonical = energy.canonicalized()
    qubo = categorical_to_qubo(canonical, penalty)
    ising = qubo_to_ising(qubo)
    matrix = compile_reference_matrix(ising)
    return qubo, ising, matrix


def _make_nine_value_stress_energy() -> CategoricalEnergy:
    """Deterministic 2-variable x 9-value model for a D=9 int8 stress test."""

    value = np.arange(9, dtype=np.int64)
    unary = np.empty((2, 9), dtype=np.float64)
    unary[0] = 0.07 * (((3 * value + 2) % 9) - 4)
    unary[1] = 0.06 * (((5 * value + 1) % 11) - 5)
    left, right = np.indices((9, 9), dtype=np.int64)
    table = 0.08 * (((2 * left + 5 * right + 3) % 11) - 5)
    table += 0.03 * (left == right)
    table -= 0.02 * ((left + right) % 4 == 0)
    return CategoricalEnergy(
        pair_costs=table[None, :, :],
        unary=unary,
        pairs=np.asarray([[0, 1]], dtype=np.int64),
    )


def _aggregate(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "minimum": float(array.min()),
        "mean": float(array.mean()),
        "maximum": float(array.max()),
    }


def _run_sudoku_suite(
    *,
    full_energy: CategoricalEnergy,
    suite_payload: dict[str, Any],
    penalty: float,
    fixed_scale: float,
    temperature: float,
) -> dict[str, Any]:
    results = suite_payload.get("results")
    if not isinstance(results, list) or not results:
        raise ValueError("suite results are missing")
    categorical_states = _enumerate_categorical(8, 4)
    legal_binary = encode_onehot(categorical_states, 4)
    records: list[dict[str, Any]] = []
    for source in results:
        puzzle = np.asarray(source["puzzle_internal"], dtype=np.int64)
        reduced, free_cells = full_energy.reduce_clues(puzzle)
        if reduced.n_variables != 8:
            raise ValueError("suite case does not have exactly eight free cells")
        space = _run_state_space(
            name=f"suite_case_{int(source['case_index'])}",
            energy=reduced,
            states=categorical_states,
            binary=legal_binary,
            state_features=categorical_states,
            penalty=penalty,
            fixed_scale=fixed_scale,
            temperature=temperature,
            onehot_mask=None,
            mapping_names=(
                "fixed_global_scale_16",
                "adaptive_global_zero_preserving",
            ),
        )
        fixed = _mapping_by_name(space, "fixed_global_scale_16")
        adaptive = _mapping_by_name(
            space, "adaptive_global_zero_preserving"
        )

        def compact(mapping: dict[str, Any]) -> dict[str, Any]:
            nominal = mapping["nominal_temperature_distribution"]["metrics"]
            shape = mapping["energy_shape"]
            return {
                "scale": mapping["nominal_scale"],
                "nonzero_collapsed_to_zero": mapping["coefficient_audit"][
                    "original_nonzero_collapsed_to_zero"
                ],
                "nonzero_collapsed_fraction": mapping["coefficient_audit"][
                    "original_nonzero_collapsed_fraction"
                ],
                "total_variation": nominal["total_variation"],
                "jensen_shannon_nats": nominal["jensen_shannon_nats"],
                "kl_target_to_candidate_nats": nominal[
                    "kl_target_to_candidate_nats"
                ],
                "marginal_mae": nominal["marginal_mae"],
                "ground_state_exactly_preserved": bool(
                    shape["float_ground_states_all_preserved"]
                    and shape["integer_ground_contains_only_float_ground"]
                ),
                "top_100_overlap": shape["top_100_overlap"],
                "oracle_temperature": mapping[
                    "oracle_temperature_distribution"
                ]["integer_temperature"],
                "oracle_total_variation": mapping[
                    "oracle_temperature_distribution"
                ]["metrics"]["total_variation"],
            }

        records.append(
            {
                "case_index": int(source["case_index"]),
                "puzzle": source["puzzle"],
                "target": source["target"],
                "free_cells": free_cells.tolist(),
                "historical_cim_solved": bool(source["exact"]),
                "fixed_global_scale_16": compact(fixed),
                "adaptive_global_zero_preserving": compact(adaptive),
            }
        )

    summary: dict[str, Any] = {}
    for method in (
        "fixed_global_scale_16",
        "adaptive_global_zero_preserving",
    ):
        summary[method] = {
            "total_variation": _aggregate(
                [record[method]["total_variation"] for record in records]
            ),
            "jensen_shannon_nats": _aggregate(
                [record[method]["jensen_shannon_nats"] for record in records]
            ),
            "kl_target_to_candidate_nats": _aggregate(
                [
                    record[method]["kl_target_to_candidate_nats"]
                    for record in records
                ]
            ),
            "marginal_mae": _aggregate(
                [record[method]["marginal_mae"] for record in records]
            ),
            "scale": _aggregate([record[method]["scale"] for record in records]),
            "nonzero_collapsed_to_zero": _aggregate(
                [
                    record[method]["nonzero_collapsed_to_zero"]
                    for record in records
                ]
            ),
            "ground_state_exactly_preserved_count": int(
                sum(
                    record[method]["ground_state_exactly_preserved"]
                    for record in records
                )
            ),
            "oracle_total_variation": _aggregate(
                [record[method]["oracle_total_variation"] for record in records]
            ),
        }
    return {
        "case_count": len(records),
        "states_per_case": len(categorical_states),
        "summary": summary,
        "cases": records,
    }


def _load_model(checkpoint: Path) -> CRAM4x4:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "K" not in payload or "B" not in payload:
        raise RuntimeError("checkpoint does not contain K/B")
    model = CRAM4x4()
    with torch.no_grad():
        model.K.copy_(payload["K"])
        model.B.copy_(payload["B"])
    return model


def _validate_result_fixture(
    payload: dict[str, Any],
    *,
    label: str,
    expected_cases: int,
    checkpoint_sha256: str,
) -> list[dict[str, Any]]:
    """Fail closed before using historical result JSON as a puzzle fixture."""

    if payload.get("status") != "complete":
        raise ValueError(f"{label} is not complete")
    configuration = payload.get("configuration")
    if not isinstance(configuration, dict):
        raise ValueError(f"{label} lacks a configuration object")
    if configuration.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError(f"{label} is not bound to the requested checkpoint")
    if configuration.get("puzzles") != expected_cases or configuration.get("clues") != 8:
        raise ValueError(f"{label} has an unexpected case/clue count")
    training_audit = payload.get("training_audit")
    if not isinstance(training_audit, dict) or training_audit.get("passed") is not True:
        raise ValueError(f"{label} lacks a passed training audit")
    results = payload.get("results")
    if not isinstance(results, list) or len(results) != expected_cases:
        raise ValueError(f"{label} has an unexpected result count")
    indices = [result.get("case_index") for result in results]
    if indices != list(range(expected_cases)):
        raise ValueError(f"{label} case indices are not contiguous and ordered")
    compact_puzzles: set[str] = set()
    for result in results:
        if not isinstance(result, dict):
            raise ValueError(f"{label} contains a non-object result")
        puzzle_text = result.get("puzzle")
        target_text = result.get("target")
        if not isinstance(puzzle_text, str) or not isinstance(target_text, str):
            raise ValueError(f"{label} lacks compact puzzle/target strings")
        puzzle = parse_puzzle(puzzle_text)
        target = parse_puzzle(target_text)
        puzzle_internal = np.asarray(result.get("puzzle_internal"), dtype=np.int64)
        target_internal = np.asarray(result.get("target_internal"), dtype=np.int64)
        if not np.array_equal(puzzle_internal, puzzle):
            raise ValueError(f"{label} compact and internal puzzle disagree")
        if not np.array_equal(target_internal, target):
            raise ValueError(f"{label} compact and internal target disagree")
        if int(np.count_nonzero(puzzle < 0)) != 8:
            raise ValueError(f"{label} puzzle does not have eight free cells")
        if not is_valid_solution(target, puzzle):
            raise ValueError(f"{label} target is not a valid clue-preserving solution")
        if result.get("matching_solution_count") != 1:
            raise ValueError(f"{label} puzzle is not recorded as uniquely solvable")
        if puzzle_text in compact_puzzles:
            raise ValueError(f"{label} contains a duplicate puzzle")
        compact_puzzles.add(puzzle_text)
    return results


def _run_state_space(
    *,
    name: str,
    energy: CategoricalEnergy,
    states: np.ndarray,
    binary: np.ndarray,
    state_features: np.ndarray,
    penalty: float,
    fixed_scale: float,
    temperature: float,
    onehot_mask: np.ndarray | None,
    mapping_names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    qubo, ising, matrix = _compile(energy, penalty)
    raw = _canonical_raw_from_binary(binary)
    matrix_values = np.asarray(matrix_energy(raw, matrix), dtype=np.float64)
    qubo_values = np.asarray(qubo.energy(binary), dtype=np.float64)
    identity_error = float(
        np.max(np.abs((matrix_values + ising.offset) - qubo_values))
    )
    if identity_error > 1e-10:
        raise AssertionError(f"QUBO/reference identity failed: {identity_error}")

    target_energies = matrix_values
    target_probabilities = _softmax_negative_energy(target_energies, temperature)
    positive_target = target_probabilities > 0
    nonzero = matrix[matrix != 0]
    mappings = _make_mappings(matrix, fixed_scale)
    if mapping_names is not None:
        requested = set(mapping_names)
        mappings = [mapping for mapping in mappings if mapping.name in requested]
        if {mapping.name for mapping in mappings} != requested:
            raise ValueError("unknown mapping name requested")
    audits = [
        _mapping_audit(
            mapping,
            matrix,
            raw,
            target_energies,
            target_probabilities,
            state_features,
            temperature=temperature,
            onehot_mask=onehot_mask,
        )
        for mapping in mappings
    ]
    return {
        "name": name,
        "state_count": int(len(states)),
        "logical_bits": int(binary.shape[1]),
        "physical_spins_with_reference": int(raw.shape[1]),
        "temperature": float(temperature),
        "onehot_penalty": float(penalty),
        "reference_matrix": {
            "shape": list(matrix.shape),
            "minimum": float(matrix.min()),
            "maximum": float(matrix.max()),
            "smallest_nonzero_absolute": float(np.abs(nonzero).min()),
            "zero_count": int((matrix == 0).sum()),
            "fixed_scale_integer_minimum": int(np.rint(matrix * fixed_scale).min()),
            "fixed_scale_integer_maximum": int(np.rint(matrix * fixed_scale).max()),
            "fixed_scale_overflow": bool(
                np.rint(matrix * fixed_scale).min() < INT8_MIN
                or np.rint(matrix * fixed_scale).max() > INT8_MAX
            ),
            "qubo_reference_identity_maximum_error": identity_error,
        },
        "target_distribution": {
            "entropy_nats": float(
                -np.sum(
                    target_probabilities[positive_target]
                    * np.log(target_probabilities[positive_target])
                )
            ),
            "inverse_simpson_states": float(
                1.0 / np.square(target_probabilities).sum()
            ),
            "ground_state_count": int(
                np.isclose(
                    target_energies,
                    target_energies.min(),
                    rtol=0.0,
                    atol=1e-12,
                ).sum()
            ),
            "onehot_probability_mass": (
                float(target_probabilities[onehot_mask].sum())
                if onehot_mask is not None
                else None
            ),
        },
        "mappings": audits,
    }


def _mapping_by_name(space: dict[str, Any], name: str) -> dict[str, Any]:
    for mapping in space["mappings"]:
        if mapping["name"] == name:
            return mapping
    raise KeyError(name)


def _fmt(value: float | None, digits: int = 6) -> str:
    return "—" if value is None else f"{value:.{digits}g}"


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    legal = payload["experiments"]["actual_sudoku_8_free_legal_onehot"]
    binary = payload["experiments"]["actual_model_3_free_all_binary"]
    suite = payload["experiments"]["actual_sudoku_16_case_suite"]
    nine = payload["experiments"]["two_variable_nine_value_all_binary_stress"]
    recommended_legal = _mapping_by_name(
        legal, "adaptive_global_zero_preserving"
    )
    recommended_binary = _mapping_by_name(
        binary, "adaptive_global_zero_preserving"
    )
    split_binary = _mapping_by_name(binary, "split_range_zero_preserving")
    minmax_binary = _mapping_by_name(binary, "affine_minmax_zero_moved")
    recommended_nine = _mapping_by_name(
        nine, "adaptive_global_zero_preserving"
    )

    lines = [
        "# 零点保持 int8 映射：未扰动单矩阵的精确分布实验",
        "",
        f"> 运行时间：`{payload['run']['date']}`  ",
        f"> 模型：`{payload['run']['checkpoint']}`  ",
        f"> checkpoint SHA-256：`{payload['run']['checkpoint_sha256']}`  ",
        f"> 单题 fixture：`{payload['run']['source_results']}`  ",
        f"> 单题 fixture SHA-256：`{payload['run']['source_results_sha256']}`  ",
        f"> 16-case fixture：`{payload['run']['suite_results']}`  ",
        f"> 16-case fixture SHA-256：`{payload['run']['suite_results_sha256']}`  ",
        f"> 脚本 SHA-256：`{payload['run']['script_sha256']}`  ",
        f"> 环境：Python `{payload['run']['runtime']['python']}` / NumPy `{payload['run']['runtime']['numpy']}` / PyTorch `{payload['run']['runtime']['torch']}`  ",
        f"> 机器可读结果：`{payload['run']['results_json']}`",
        "",
        "## 1. 先给结论",
        "",
        "1. **“零点保持 + 单一全局倍率 + 四舍五入”通过了结构不变量检查。**",
        "   它不会凭空创建耦合，也不会改变正负系数的相对倍率；但 int8 四舍五入仍会",
        "   把一部分很小的非零系数量化成 0。实现使用 NumPy `rint` 的 nearest-even",
        "   舍入，因此分布只能近似保持，不能数学上完全相同。",
        "2. **零点保持是安全的结构约束，但不是分布准确的充分条件。** 正负两侧分别拉满虽然仍满足",
        "   `0→0`，却使用两个倍率，改变了正负项的相对权重；即使允许事后用最优温度",
        "   校准，分布仍明显偏离。",
        "3. **普通 min-max 仿射映射不是安全的 Hamiltonian 量化。** 它给所有矩阵元素",
        "   加统一平移，改变了 full-binary 状态的磁化相关能量。在只看合法 one-hot 状态时，",
        "   该项可能因固定磁化强度退化为常数而暂时被掩盖；zero-hot/multi-hot 地形仍会改变。",
        "4. 本实验精确验证的是“未扰动单个整数矩阵所定义的理想 Boltzmann 分布”。真实 CIM",
        "   返回频率还包含硬件动力学、有效温度和有限样本误差，必须另做真机 A/B；不能",
        "   由本报告直接宣称真机已经精确采样。",
        "5. 历史 16-case clue-mask fixture 的穷举结果显示，自适应保零映射都保持了浮点基态，",
        "   但 TV 仍有明显非零范围；D=9 压力实验进一步说明它解决溢出，却没有解决",
        "   penalty 挤占动态范围后的小系数消失问题。",
        "",
        "推荐映射为：",
        "",
        "\\[",
        "S=\\min\\left(\\frac{127}{\\max(M_{ij},0)},",
        "                 \\frac{128}{|\\min(M_{ij},0)|}\\right),",
        "\\qquad Q_{ij}=\\operatorname{round}(S M_{ij}).",
        "\\]",
        "",
        "它严格满足 `M_ij=0 ⇒ Q_ij=0`，并且所有非零系数在舍入前都乘同一个 `S`。",
        "比较浮点温度 `T` 与整数能量时，整数温度必须同步使用 `T_int=S·T`；否则",
        "即使没有舍入误差，也会把温度改掉。",
        "",
        "## 2. 实验设计",
        "",
        "使用从零开始、真实 CIM 负相训练 20 步得到的同一个 4×4 CRAM checkpoint。",
        "所有矩阵都采用当前生产代码的 `canonicalized()` gauge，均为**未加 Gumbel",
        "扰动的单矩阵**，并且逐矩阵计算自适应倍率。固定 `onehot_penalty=8`、浮点",
        "温度 `T=1`，做四组互补的完全穷举：",
        "",
        f"- **真实数独条件空间**：8 个自由格，共 `4^8={legal['state_count']:,}` 个",
        "  合法 categorical/one-hot 状态，全部精确枚举；这回答理想 Boltzmann 模型下",
        "  合法 completion 分布如何改变，不等于 perturb-and-MAP 加 rerank 的最终输出分布。",
        f"- **真实模型的小型全 binary 空间**：只留下 3 个自由格，枚举全部",
        f"  `2^12={binary['state_count']:,}` 个 binary 状态，包含合法 one-hot、zero-hot",
        "  和 multi-hot；这检查 CIM 实际搜索会经过的完整 Ising 地形。",
        f"- **16 题描述性复核**：对历史 test16 里的 16 个独立生成 clue mask 逐题枚举",
        f"  `{suite['states_per_case']:,}` 个 completion，而不是只展示一题。它们的 target",
        "  来自训练正相使用过的 288 个合法终盘，因此不是新映射的 untouched test。",
        f"- **D=9 压力实验**：使用确定性的 2 变量×9 值小模型，枚举全部",
        f"  `2^18={nine['state_count']:,}` 个 binary 状态，直接观察 9 值 one-hot penalty",
        "  对 int8 动态范围的挤压。它是机制压力实验，不冒充已训练 9×9 模型结果。",
        "",
        "对每种整数映射，从整数矩阵重新计算每一个状态的能量并精确归一化：",
        "",
        "\\[q(x)=\\frac{\\exp[-E_{\\rm int}(x)/T_{\\rm int}]}{",
        "\\sum_{x'}\\exp[-E_{\\rm int}(x')/T_{\\rm int}]}.\\]",
        "",
        "单一倍率方案既报告自然温度 `T_int=S·T`，也报告选择使",
        "`KL(p_float‖q_integer)` 最小的 oracle 温度后的结果。双倍率和 min-max 没有",
        "合法的单一 `S`，因此只给它们 KL 最优温度；若这种情况下仍偏离，说明不是",
        "简单调温可以修复。注意这个温度优化目标是 KL，不是 TV。",
        "",
        "四种方法：",
        "",
        "| 方法 | `0→0` | 系数倍率 | 作用 |",
        "|---|---:|---|---|",
        "| fixed global ×16 | 是 | 单一固定倍率 | 统一比较器；也是单题 source 的历史配置 |",
        "| adaptive global | 是 | **单一自适应倍率** | 推荐方案 |",
        "| split-range | 是 | 正负各用一个倍率 | 验证“只保零但改比例” |",
        "| affine min-max | 否 | 倍率加平移 | 负面对照 |",
        "",
        "## 3. 实验 A：8 个自由格的全部 65,536 个合法棋盘",
        "",
        f"参考矩阵为 `{legal['reference_matrix']['shape'][0]}×{legal['reference_matrix']['shape'][1]}`；",
        f"系数范围 `{legal['reference_matrix']['minimum']:.9f}` 到",
        f"`{legal['reference_matrix']['maximum']:.9f}`。QUBO→Ising→参考矩阵恒等式的",
        f"最大误差为 `{legal['reference_matrix']['qubo_reference_identity_maximum_error']:.3e}`。",
        "",
        "### 3.1 自然温度下的分布误差",
        "",
        "只有单一倍率方法存在无需猜测的自然整数温度：",
        "",
        "| 方法 | S | 非零→0 系数数 | TV | JS (nats) | KL(p‖q) | 边缘 MAE | 基态严格保持 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mapping_name in (
        "fixed_global_scale_16",
        "adaptive_global_zero_preserving",
    ):
        mapping = _mapping_by_name(legal, mapping_name)
        metrics = mapping["nominal_temperature_distribution"]["metrics"]
        audit = mapping["coefficient_audit"]
        shape = mapping["energy_shape"]
        lines.append(
            "| {name} | {scale:.6g} | {collapsed} | {tv:.6g} | {js:.6g} | "
            "{kl:.6g} | {mae:.6g} | {ground} |".format(
                name=mapping_name,
                scale=mapping["nominal_scale"],
                collapsed=audit["original_nonzero_collapsed_to_zero"],
                tv=metrics["total_variation"],
                js=metrics["jensen_shannon_nats"],
                kl=metrics["kl_target_to_candidate_nats"],
                mae=metrics["marginal_mae"],
                ground=(
                    "是"
                    if shape["float_ground_states_all_preserved"]
                    and shape["integer_ground_contains_only_float_ground"]
                    else "否"
                ),
            )
        )
    lines.extend(
        [
            "",
            "自适应方案的倍率更大，通常保留更多小系数；但由于 penalty 主导矩阵动态范围，",
            f"本例仍有 `{recommended_legal['coefficient_audit']['original_nonzero_collapsed_to_zero']}`",
            "个矩阵位置从非零变成 0（对称矩阵的两个方向分别计数）。这就是它仍非完全精确的",
            "原因。",
            "",
            "### 3.2 给所有方法一次 KL 最优温度校准",
            "",
            "| 方法 | KL 最优整数温度 | 该温度下 TV | JS | KL(p‖q) | 能量线性 R² | top-100 重合 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mapping in legal["mappings"]:
        oracle = mapping["oracle_temperature_distribution"]
        metrics = oracle["metrics"]
        shape = mapping["energy_shape"]
        lines.append(
            "| {name} | {temp:.6g} | {tv:.6g} | {js:.6g} | {kl:.6g} | "
            "{r2:.8f} | {overlap}/100 |".format(
                name=mapping["name"],
                temp=oracle["integer_temperature"],
                tv=metrics["total_variation"],
                js=metrics["jensen_shannon_nats"],
                kl=metrics["kl_target_to_candidate_nats"],
                r2=shape["r_squared"],
                overlap=shape["top_100_overlap"],
            )
        )
    lines.extend(
        [
            "",
            "注意：合法 one-hot 状态中，每个格子总有且只有一个 `+1` 自旋，因此总磁化",
            "强度固定。普通 min-max 引入的某些全局平移会在这个受限子空间中退化为近似常数",
            "能量，看起来可能没有预想中严重。这不是 min-max 正确，而是实验 A 的合法状态",
            "约束暂时遮住了错误；实验 B 专门解除这个遮挡。",
            "",
            "## 4. 实验 B：3 个自由格的全部 4,096 个 binary 状态",
            "",
            f"浮点目标分布落在合法 one-hot 状态上的总概率为",
            f"`{binary['target_distribution']['onehot_probability_mass']:.9f}`。这里没有丢弃",
            "非法编码，而是把它们作为 Ising 求解器真实可访问的状态完整纳入。",
            "",
            "| 方法 | 原零→非零 | 非零→0 | KL-opt 温度下 TV | KL(p‖q) | one-hot 质量（目标 / KL-opt） | 能量 R² |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mapping in binary["mappings"]:
        audit = mapping["coefficient_audit"]
        metrics = mapping["oracle_temperature_distribution"]["metrics"]
        lines.append(
            "| {name} | {moved} | {collapsed} | {tv:.6g} | {kl:.6g} | "
            "{target:.6f} / {actual:.6f} | {r2:.8f} |".format(
                name=mapping["name"],
                moved=audit["original_zero_mapped_nonzero"],
                collapsed=audit["original_nonzero_collapsed_to_zero"],
                tv=metrics["total_variation"],
                kl=metrics["kl_target_to_candidate_nats"],
                target=mapping["target_onehot_probability_mass"],
                actual=mapping["oracle_onehot_probability_mass"],
                r2=mapping["energy_shape"]["r_squared"],
            )
        )
    lines.extend(
        [
            "",
            f"推荐方案在这个全 binary 空间的 KL-opt 温度下 TV 为",
            f"`{recommended_binary['oracle_temperature_distribution']['metrics']['total_variation']:.6g}`；",
            f"正负双倍率方案为",
            f"`{split_binary['oracle_temperature_distribution']['metrics']['total_variation']:.6g}`；",
            f"普通 min-max 为",
            f"`{minmax_binary['oracle_temperature_distribution']['metrics']['total_variation']:.6g}`。",
            "后两者已经拿到了 oracle 温度这一额外优势，因此剩余误差来自能量形状被改变，",
            "不是再调一个温度就能消掉。",
            f"推荐方案在自然整数温度 `S·T` 下的全 binary TV 为",
            f"`{recommended_binary['nominal_temperature_distribution']['metrics']['total_variation']:.6f}`，",
            f"one-hot 质量为",
            f"`{recommended_binary['nominal_temperature_distribution']['onehot_probability_mass']:.9f}`；",
            "表中的数是在 KL-opt 温度下计算，不能混用。",
            "",
            f"本实验的原始零元素共有",
            f"`{minmax_binary['coefficient_audit']['original_zero_count']}` 个，其中 off-diagonal",
            f"为 `{minmax_binary['coefficient_audit']['original_zero_offdiagonal_count']}`，",
            "即恰好只是对角线；普通 min-max 把这些对角 0 映成非零，",
            "会被当前 Kaiwu 矩阵校验拒绝。把对角重新置 0 只会去掉自旋能量常数，并不会",
            "修复真正的问题：所有非零 off-diagonal 元素都被加了同一个仿射平移，",
            "从而改变 full-binary 的磁化相关能量。",
            "",
            "## 5. 实验 C：历史 16-case clue-mask fixture 逐题穷举",
            "",
            "下面每道题都使用同一个冻结 checkpoint，但 clue mask 不同。`KL-opt TV` 是",
            "每道题在最小化 KL 后对应的 TV，只用于判断误差是不是单纯温标问题；它不是",
            "直接最小化 TV 得到的数值。该 fixture 已参与本报告的新映射分析，不再是后续",
            "自适应真机实验的 untouched test。历史真机 test16 使用的是 `matrix_scale=24`；",
            "这里的固定 ×16 仅是为了与单题实验使用统一比较器，不是历史 test16 基线复现。",
            "",
            "| case | puzzle | S | 非零→0 | 自然温度 TV | JS | KL | 基态保持 | KL-opt TV |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for record in suite["cases"]:
        adaptive = record["adaptive_global_zero_preserving"]
        lines.append(
            "| {case} | `{puzzle}` | {scale:.5f} | {collapsed} | {tv:.6f} | "
            "{js:.6f} | {kl:.6f} | {ground} | {oracle:.6f} |".format(
                case=record["case_index"],
                puzzle=record["puzzle"],
                scale=adaptive["scale"],
                collapsed=adaptive["nonzero_collapsed_to_zero"],
                tv=adaptive["total_variation"],
                js=adaptive["jensen_shannon_nats"],
                kl=adaptive["kl_target_to_candidate_nats"],
                ground="是" if adaptive["ground_state_exactly_preserved"] else "否",
                oracle=adaptive["oracle_total_variation"],
            )
        )
    lines.extend(
        [
            "",
            "16 题汇总：",
            "",
            "| 方法 | TV 最小 / 均值 / 最大 | JS 均值 | KL 均值 | 基态保持 | KL-opt TV 均值 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for method in (
        "fixed_global_scale_16",
        "adaptive_global_zero_preserving",
    ):
        summary = suite["summary"][method]
        tv = summary["total_variation"]
        lines.append(
            "| {method} | {minimum:.6f} / {mean:.6f} / {maximum:.6f} | "
            "{js:.6f} | {kl:.6f} | {ground}/{count} | {oracle:.6f} |".format(
                method=method,
                minimum=tv["minimum"],
                mean=tv["mean"],
                maximum=tv["maximum"],
                js=summary["jensen_shannon_nats"]["mean"],
                kl=summary["kl_target_to_candidate_nats"]["mean"],
                ground=summary["ground_state_exactly_preserved_count"],
                count=suite["case_count"],
                oracle=summary["oracle_total_variation"]["mean"],
            )
        )
    lines.extend(
        [
            "",
            "结果不是单题偶然现象：自适应单倍率比固定 ×16 明显更好，并在全部题上保持",
            "浮点最低能状态；但逐题 KL-opt 调温后 TV 均值仍没有降到接近 0，说明主要剩余",
            "误差来自舍入导致的相对能隙改变，而不是统一温度选错。",
            "",
            "## 6. 实验 D：D=9、2 个变量、全部 262,144 个 binary 状态",
            "",
            "这是面向 9×9 编码宽度的确定性压力实验，不是训练完成的 9×9 数独模型。",
            "`D=9, P=8` 时，仅 one-hot penalty 就产生参考耦合",
            "`M_(bit,ref)=-(D-2)P/4=-14`，所以单一全局倍率理论上最多约为",
            "`128/14=9.1429`。小的 learned 项可用整数刻度因此非常有限。",
            "",
            f"本实验参考矩阵范围为 `{nine['reference_matrix']['minimum']:.6f}` 到",
            f"`{nine['reference_matrix']['maximum']:.6f}`；浮点分布的 one-hot 合法质量为",
            f"`{nine['target_distribution']['onehot_probability_mass']:.9f}`。",
            f"固定 `×16` 会得到最小整数系数",
            f"`{nine['reference_matrix']['fixed_scale_integer_minimum']}`，超出 `-128`，",
            "所以没有列入可提交方法表；自适应缩放正是先解决这个溢出。",
            "",
            "| 方法 | S（若存在） | 原零→非零 | 非零→0 | 全 binary KL-opt TV | KL-opt one-hot 条件 TV | one-hot 质量（KL-opt） | 基态严格保持 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mapping in nine["mappings"]:
        audit = mapping["coefficient_audit"]
        full_metrics = mapping["oracle_temperature_distribution"]["metrics"]
        conditional = mapping["oracle_conditioned_on_onehot_metrics"]
        shape = mapping["energy_shape"]
        lines.append(
            "| {name} | {scale} | {moved} | {collapsed} | {full:.6f} | "
            "{conditional:.6f} | {mass:.6g} | {ground} |".format(
                name=mapping["name"],
                scale=_fmt(mapping["nominal_scale"]),
                moved=audit["original_zero_mapped_nonzero"],
                collapsed=audit["original_nonzero_collapsed_to_zero"],
                full=full_metrics["total_variation"],
                conditional=conditional["total_variation"],
                mass=mapping["oracle_onehot_probability_mass"],
                ground=(
                    "是"
                    if shape["float_ground_states_all_preserved"]
                    and shape["integer_ground_contains_only_float_ground"]
                    else "否"
                ),
            )
        )
    nine_nominal = recommended_nine["nominal_temperature_distribution"]["metrics"]
    lines.extend(
        [
            "",
            f"推荐映射在 D=9 压力实验中的自然倍率为",
            f"`{recommended_nine['nominal_scale']:.6f}`，自然温度全 binary TV 为",
            f"`{nine_nominal['total_variation']:.6f}`；即使做 KL-opt 调温后也仍为",
            f"`{recommended_nine['oracle_temperature_distribution']['metrics']['total_variation']:.6f}`。",
            "因此保零映射可以让矩阵合法落入 int8，却不能把 8-bit 动态范围变宽。",
            f"自然整数温度下的 one-hot 条件 TV / one-hot 质量分别为",
            f"`{recommended_nine['nominal_temperature_distribution']['conditioned_on_onehot_metrics']['total_variation']:.6f}` /",
            f"`{recommended_nine['nominal_temperature_distribution']['onehot_probability_mass']:.9f}`。",
            f"该压力模型的浮点基态数为",
            f"`{recommended_nine['energy_shape']['float_ground_state_count']}`，量化后最低整数",
            f"能量并列态为 `{recommended_nine['energy_shape']['integer_ground_state_count']}` 个；",
            "“未严格保持”主要表现为新增量化并列态。",
            "",
            "## 7. 对“返回分布是否准确”的严格回答",
            "",
            "### 7.1 可以由本实验确认的部分",
            "",
            "如果把整数矩阵视为一个理想 Boltzmann 模型，那么推荐的单倍率保零映射产生的",
            "分布误差已经由全状态穷举精确计算；这里没有 Monte Carlo 噪声，也没有抽样置信",
            "区间。报告中的 TV、JS、KL 就是该 checkpoint、该题面、该 penalty 和该温度下",
            "的精确值。",
            "",
            "### 7.2 仍不能由本实验确认的部分",
            "",
            "真实 CIM 返回的是硬件动力学产生的经验频率，并不自动等于",
            "`exp(-E_int/T_int)`。以下因素尚未包含：",
            "",
            "- 真机有效温度是否等于设定/拟合温度；",
            "- 模拟退火或光学动力学的混合、冻结和相关性；",
            "- 每个任务返回行之间的相关性；",
            "- factor-Gumbel 扰动本身只是近似 Gibbs 分布；",
            "- 非法 one-hot 状态拒绝会把最终经验分布变成条件分布。",
            "",
            "因此当前结论是：**保零、对称、int8 范围和编码恒等这些结构不变量通过；",
            "概率误差已经被精确量化且明显非零，没有预设阈值支持把它判为“准确”，真机",
            "返回分布也未因这次实验而被证明准确。** 下一步正确的 A/B 是对同一小型可枚举",
            "模型分别提交固定 ×16 和",
            "自适应单倍率保零矩阵，使用相同任务数/返回行数，再同时对比各自的精确整数目标",
            "分布；不能只与浮点目标比较。",
            "",
            "## 8. 对 9×9 的含义",
            "",
            "自适应单倍率确实解决“溢出即无法提交”的问题，但没有凭空增加 8-bit 精度。",
            "9×9 的 one-hot penalty 参考偏置绝对值更大，会压低可用的全局 `S`，从而让更多",
            "小的 learned `K/B` 系数舍入成 0。部署 9×9 前至少需要：",
            "",
            "1. 在每个训练 step 记录 `S`、非零→0 比例、量化后基态和 moment 偏差；",
            "2. 使用同一 step/同一 packed task 的统一 `S`，避免不同 block 有不同有效温度；",
            "3. 搜索满足 one-hot 接受率的最小 penalty，而不是盲目增大 penalty；",
            "4. 加入量化感知训练或 stochastic rounding，检查量化死区以及参数更新是否",
            "   真正反映到提交矩阵；",
            "5. 在 near-complete 9×9（自由格很少、可穷举）上重复本报告的精确分布验证。",
            "",
            "## 9. 复现",
            "",
            "在 `CIM/cram4x4_cim` 目录运行：",
            "",
            "```bash",
            "PYTHONPATH=src python scripts/analyze_zero_preserving_quantization.py",
            "```",
            "",
            "脚本不联网、不提交 Kaiwu 任务，只读取冻结 checkpoint 和既有题面。checkpoint",
            "与两个 fixture 位于被 Git 忽略的 `outputs/`，所以 clean checkout 并不自带这些",
            "输入；只有本机保留了报告顶部 SHA-256 对应的三份 artifact 时，上述命令才可",
            "完整复现。脚本会 fail closed 校验 checkpoint SHA、fixture 状态、case 数、题面/",
            "internal 编码、唯一解和 clue 保持。机器可读完整",
            f"结果写入 `{payload['run']['results_json']}`。",
            "",
            "## 10. 实验边界",
            "",
            "- 这是一个冻结模型、一个主 8-free 案例、另一个历史 16-case clue-mask",
            "  fixture、一个 3-free binary 切片和一个 D=9 合成压力模型；结论可证明映射",
            "  机制是否有结构问题，但不代表所有",
            "  checkpoint、所有 penalty 和所有温度的最坏误差。",
            "- oracle 温度只用于诊断“能量形状是否还能由单一缩放解释”，不是部署时可免费",
            "  获得的参数。",
            "- 本报告没有把真实 CIM 历史 3,000 个 winner 重新解释为该新映射的样本；旧样本",
            "  来自固定 ×16 矩阵，不能冒充自适应映射的真机证据。",
            "- full-binary 结果使用当前生产 `canonicalized()` gauge。同一合法 categorical",
            "  能量可以有其他 gauge，而不同 gauge 对非法 one-hot 状态的延拓并不相同；因此",
            "  非法态地形结论与当前实现相关，不是 categorical 模型的 gauge 不变量。",
            "- 本实验没有加入 factor-Gumbel，也没有把多个扰动 block 用 task-wide 统一倍率",
            "  打包。逐 block 自适应会产生不同有效温度，task-wide 自适应又会被最极端 block",
            "  限制分辨率；这两种训练口径都需要单独实验，不能由本报告外推。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    if (
        args.onehot_penalty != 8.0
        or args.fixed_scale != 16.0
        or args.temperature != 1.0
    ):
        raise ValueError(
            "the frozen report protocol requires penalty=8, scale=16, temperature=1"
        )
    script_path = Path(__file__).resolve()
    checkpoint = args.checkpoint.resolve()
    source_results = args.source_results.resolve()
    suite_results = args.suite_results.resolve()
    output_json = args.output_json.resolve()
    report = args.report.resolve()
    result_payload = json.loads(source_results.read_text(encoding="utf-8"))
    suite_payload = json.loads(suite_results.read_text(encoding="utf-8"))
    checkpoint_sha256 = _sha256(checkpoint)
    source_cases = _validate_result_fixture(
        result_payload,
        label="single-case source",
        expected_cases=1,
        checkpoint_sha256=checkpoint_sha256,
    )
    _validate_result_fixture(
        suite_payload,
        label="16-case suite",
        expected_cases=16,
        checkpoint_sha256=checkpoint_sha256,
    )
    result = source_cases[0]
    puzzle = np.asarray(result["puzzle_internal"], dtype=np.int64)
    target = np.asarray(result["target_internal"], dtype=np.int64)
    model = _load_model(checkpoint)
    full_energy = model.to_categorical()

    reduced_eight, free_eight = full_energy.reduce_clues(puzzle)
    categorical_states = _enumerate_categorical(
        reduced_eight.n_variables, reduced_eight.n_values
    )
    legal_binary = encode_onehot(categorical_states, reduced_eight.n_values)
    legal_space = _run_state_space(
        name="actual_sudoku_8_free_legal_onehot",
        energy=reduced_eight,
        states=categorical_states,
        binary=legal_binary,
        state_features=categorical_states,
        penalty=args.onehot_penalty,
        fixed_scale=args.fixed_scale,
        temperature=args.temperature,
        onehot_mask=None,
    )
    legal_space["free_cells"] = free_eight.tolist()
    legal_space["puzzle"] = result["puzzle"]
    legal_space["target"] = result["target"]

    three_free_cells = np.asarray(args.three_free_cells, dtype=np.int64)
    if len(three_free_cells) != 3 or len(np.unique(three_free_cells)) != 3:
        raise ValueError("three_free_cells must contain three distinct cell indices")
    three_clues = target.copy()
    three_clues[three_free_cells] = -1
    reduced_three, actual_free = full_energy.reduce_clues(three_clues)
    if not np.array_equal(actual_free, np.sort(three_free_cells)):
        raise AssertionError("three-free clue reduction returned unexpected cells")
    all_binary = _enumerate_binary(reduced_three.n_variables * reduced_three.n_values)
    binary_features = all_binary.reshape(
        len(all_binary), reduced_three.n_variables, reduced_three.n_values
    ).reshape(len(all_binary), -1)
    onehot_mask = onehot_valid_mask(
        all_binary, reduced_three.n_variables, reduced_three.n_values
    )
    binary_space = _run_state_space(
        name="actual_model_3_free_all_binary",
        energy=reduced_three,
        states=all_binary,
        binary=all_binary,
        state_features=binary_features,
        penalty=args.onehot_penalty,
        fixed_scale=args.fixed_scale,
        temperature=args.temperature,
        onehot_mask=onehot_mask,
    )
    binary_space["free_cells"] = actual_free.tolist()
    binary_space["onehot_state_count"] = int(onehot_mask.sum())
    binary_space["invalid_binary_state_count"] = int((~onehot_mask).sum())

    sudoku_suite = _run_sudoku_suite(
        full_energy=full_energy,
        suite_payload=suite_payload,
        penalty=args.onehot_penalty,
        fixed_scale=args.fixed_scale,
        temperature=args.temperature,
    )

    nine_energy = _make_nine_value_stress_energy()
    nine_binary = _enumerate_binary(
        nine_energy.n_variables * nine_energy.n_values
    )
    nine_onehot = onehot_valid_mask(
        nine_binary, nine_energy.n_variables, nine_energy.n_values
    )
    nine_space = _run_state_space(
        name="two_variable_nine_value_all_binary_stress",
        energy=nine_energy,
        states=nine_binary,
        binary=nine_binary,
        state_features=nine_binary,
        penalty=args.onehot_penalty,
        fixed_scale=args.fixed_scale,
        temperature=args.temperature,
        onehot_mask=nine_onehot,
    )
    nine_space["onehot_state_count"] = int(nine_onehot.sum())
    nine_space["invalid_binary_state_count"] = int((~nine_onehot).sum())
    nine_space["scope"] = (
        "deterministic D=9 quantization stress test; not a trained 9x9 Sudoku model"
    )

    payload = {
        "status": "complete",
        "protocol": "exact-enumeration-no-hardware-no-monte-carlo",
        "run": {
            "date": args.date,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha256,
            "source_results": str(source_results),
            "source_results_sha256": _sha256(source_results),
            "suite_results": str(suite_results),
            "suite_results_sha256": _sha256(suite_results),
            "results_json": str(output_json),
            "report": str(report),
            "script": str(script_path),
            "script_sha256": _sha256(script_path),
            "onehot_penalty": args.onehot_penalty,
            "temperature": args.temperature,
            "fixed_scale": args.fixed_scale,
            "runtime": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": torch.__version__,
            },
        },
        "experiments": {
            legal_space["name"]: legal_space,
            binary_space["name"]: binary_space,
            "actual_sudoku_16_case_suite": sudoku_suite,
            nine_space["name"]: nine_space,
        },
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    _write_markdown(report, payload)
    return payload


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=root
        / "outputs"
        / "train-cim-allrows-lr030-sweep-20261129a"
        / "model.pt",
    )
    parser.add_argument(
        "--source-results",
        type=Path,
        default=root
        / "outputs"
        / "pure-cim-allrows-pertprob-val1-r3000-20261201a"
        / "results.json",
    )
    parser.add_argument(
        "--suite-results",
        type=Path,
        default=root
        / "outputs"
        / "pure-cim-allrows-test16-20261130a"
        / "results.json",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=root
        / "outputs"
        / "zero-preserving-quantization-exact-20261202a"
        / "exact_quantization_results.json",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=root / "ZERO_PRESERVING_QUANTIZATION_EXPERIMENT_REPORT.md",
    )
    parser.add_argument("--onehot-penalty", type=float, default=8.0)
    parser.add_argument("--fixed-scale", type=float, default=16.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--three-free-cells", type=int, nargs=3, default=(1, 2, 3)
    )
    parser.add_argument("--date", default="2026-12-02")
    args = parser.parse_args()
    if args.onehot_penalty <= 0 or args.fixed_scale <= 0 or args.temperature <= 0:
        parser.error("penalty, scale, and temperature must be positive")
    if (
        args.onehot_penalty != 8.0
        or args.fixed_scale != 16.0
        or args.temperature != 1.0
    ):
        parser.error(
            "this frozen report protocol requires onehot_penalty=8, "
            "fixed_scale=16, and temperature=1"
        )
    return args


if __name__ == "__main__":
    result = run(parse_args())
    legal_result = result["experiments"]["actual_sudoku_8_free_legal_onehot"]
    recommended = _mapping_by_name(
        legal_result, "adaptive_global_zero_preserving"
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "report": result["run"]["report"],
                "results_json": result["run"]["results_json"],
                "recommended_scale": recommended["nominal_scale"],
                "recommended_legal_tvd": recommended[
                    "nominal_temperature_distribution"
                ]["metrics"]["total_variation"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )

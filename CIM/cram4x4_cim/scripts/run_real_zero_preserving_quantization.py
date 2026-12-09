#!/usr/bin/env python3
"""Real Kaiwu-CIM audit of zero-preserving signed-int8 mappings.

The experiment submits six 936-spin mixed tasks.  Every task contains 72
independent 13-spin blocks and every physical block position cycles through
all six conditions across the six tasks.  All returned Sampling rows are kept;
there is no MAP selection, one-hot rejection, de-duplication, Gibbs correction,
or local repair.

Four conditions use one frozen, trained three-free-cell CRAM energy.  Two more
conditions use a sparse sentinel obtained by deleting one categorical pair
factor, so the hardware test directly covers off-diagonal structural zeros.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

import analyze_zero_preserving_quantization as exact_audit
from cram4x4_cim.encoding import (
    categorical_to_qubo,
    compile_reference_matrix,
    decode_reference_spin,
    matrix_energy,
    onehot_valid_mask,
    qubo_to_ising,
    spins_to_binary,
)
from cram4x4_cim.energy import CRAM4x4, CategoricalEnergy
from cram4x4_cim.kaiwu_backend import (
    CIMRequest,
    KaiwuBackend,
    checkpoint_matrix_hashes,
    pack_blocks,
    validate_integer_matrix,
)
from cram4x4_cim.sudoku import is_valid_solution, parse_puzzle


EXPECTED_CHECKPOINT_SHA256 = (
    "a3b401500275522f415877d05c69d2c8a3db101607450809ff1d43ce75eef169"
)
EXPECTED_FIXTURE_SHA256 = (
    "969a1ecb4410ea2f230d8d95de6539624482c1080e0b8d6b42f59e054911fc3d"
)
FREE_CELLS = np.asarray([1, 2, 3], dtype=np.int64)
N_TASKS = 6
BLOCKS_PER_CONDITION = 12
N_CONDITIONS = 6
BLOCKS_PER_TASK = BLOCKS_PER_CONDITION * N_CONDITIONS
PHYSICAL_SPINS_PER_BLOCK = 13
PACKED_SPINS = BLOCKS_PER_TASK * PHYSICAL_SPINS_PER_BLOCK

CONDITION_NAMES = (
    "dense_fixed_global_16",
    "dense_adaptive_global_zero_preserving",
    "dense_split_range_zero_preserving",
    "dense_affine_minmax_zero_moved",
    "sparse_adaptive_global_zero_preserving",
    "sparse_affine_minmax_zero_moved",
)


@dataclass(frozen=True)
class Condition:
    name: str
    family: str
    mapping_name: str
    matrix: np.ndarray
    nominal_scale: float | None
    positive_scale: float | None
    negative_scale: float | None
    affine_shift: float | None
    coefficient_audit: dict[str, Any]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_array(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    return hashlib.sha256(values.tobytes(order="C")).hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        if np.isnan(value):
            raise ValueError("refusing to serialize NaN")
        return "infinity" if value > 0 else "-infinity"
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"cannot JSON-encode {type(value).__name__}")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(payload), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def _git(command: list[str]) -> str:
    try:
        result = subprocess.run(
            ["git", *command],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _load_fixture(checkpoint: Path, fixture: Path) -> tuple[CRAM4x4, np.ndarray, np.ndarray]:
    checkpoint_sha = _sha256_file(checkpoint)
    fixture_sha = _sha256_file(fixture)
    if checkpoint_sha != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError(f"checkpoint SHA mismatch: {checkpoint_sha}")
    if fixture_sha != EXPECTED_FIXTURE_SHA256:
        raise RuntimeError(f"fixture SHA mismatch: {fixture_sha}")
    source = json.loads(fixture.read_text(encoding="utf-8"))
    records = exact_audit._validate_result_fixture(
        source,
        label="real-zero-preserving fixture",
        expected_cases=1,
        checkpoint_sha256=checkpoint_sha,
    )
    puzzle = parse_puzzle(records[0]["puzzle"])
    target = parse_puzzle(records[0]["target"])
    if not is_valid_solution(target, puzzle):
        raise RuntimeError("fixture target is not a valid clue-preserving solution")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = CRAM4x4()
    with torch.no_grad():
        model.K.copy_(payload["K"])
        model.B.copy_(payload["B"])
    return model, puzzle, target


def _compile_reference(energy: CategoricalEnergy, penalty: float) -> np.ndarray:
    canonical = energy.canonicalized()
    qubo = categorical_to_qubo(canonical, penalty)
    return compile_reference_matrix(qubo_to_ising(qubo))


def _sparse_sentinel(dense: CategoricalEnergy) -> CategoricalEnergy:
    """Delete pair (0,2), creating 32 symmetric off-diagonal matrix zeros."""

    target_pair = np.asarray([0, 2], dtype=np.int64)
    remove = np.all(dense.pairs == target_pair[None, :], axis=1)
    if int(remove.sum()) != 1:
        raise RuntimeError("expected exactly one reduced pair (0,2)")
    keep = ~remove
    return CategoricalEnergy(
        pair_costs=dense.pair_costs[keep],
        unary=dense.unary.copy(),
        pairs=dense.pairs[keep],
        offset=dense.offset,
    )


def _mapping_audit(float_matrix: np.ndarray, integer_matrix: np.ndarray) -> dict[str, Any]:
    original_zero = float_matrix == 0
    mapped_zero = integer_matrix == 0
    diagonal = np.eye(len(float_matrix), dtype=bool)
    return {
        "float_minimum": float(float_matrix.min()),
        "float_maximum": float(float_matrix.max()),
        "integer_minimum": int(integer_matrix.min()),
        "integer_maximum": int(integer_matrix.max()),
        "float_zero_count": int(original_zero.sum()),
        "float_offdiagonal_zero_count": int((original_zero & ~diagonal).sum()),
        "original_zero_mapped_nonzero_after_device_diagonal_clear": int(
            (original_zero & ~mapped_zero).sum()
        ),
        "original_offdiagonal_zero_mapped_nonzero": int(
            (original_zero & ~diagonal & ~mapped_zero).sum()
        ),
        "original_nonzero_collapsed_to_zero": int((~original_zero & mapped_zero).sum()),
        "integer_nonzero_count": int(np.count_nonzero(integer_matrix)),
        "integer_unique_count": int(len(np.unique(integer_matrix))),
        "matrix_sha256": _sha256_array(integer_matrix),
    }


def _make_condition(
    *,
    name: str,
    family: str,
    mapping_name: str,
    float_matrix: np.ndarray,
    fixed_scale: float,
) -> Condition:
    mappings = {
        mapping.name: mapping
        for mapping in exact_audit._make_mappings(float_matrix, fixed_scale)
    }
    mapping = mappings[mapping_name]
    integer = mapping.integer.copy()
    diagonal_before = np.diag(integer).copy()
    np.fill_diagonal(integer, 0)
    validate_integer_matrix(integer, max_spins=1000)
    minimum = float(float_matrix.min())
    maximum = float(float_matrix.max())
    affine_shift = None
    if mapping_name == "affine_minmax_zero_moved":
        affine_scale = (127 - (-128)) / (maximum - minimum)
        affine_shift = -128 - affine_scale * minimum
    audit = _mapping_audit(float_matrix, integer)
    audit.update(
        {
            "diagonal_before_device_clear": diagonal_before.tolist(),
            "diagonal_nonzero_before_device_clear": int(np.count_nonzero(diagonal_before)),
            "diagonal_nonzero_after_device_clear": int(np.count_nonzero(np.diag(integer))),
            "device_diagonal_clear_is_state_independent": True,
        }
    )
    return Condition(
        name=name,
        family=family,
        mapping_name=mapping_name,
        matrix=integer,
        nominal_scale=mapping.nominal_scale,
        positive_scale=mapping.positive_scale,
        negative_scale=mapping.negative_scale,
        affine_shift=affine_shift,
        coefficient_audit=audit,
    )


def _build_conditions(
    dense_matrix: np.ndarray,
    sparse_matrix: np.ndarray,
    fixed_scale: float,
) -> list[Condition]:
    specifications = (
        (CONDITION_NAMES[0], "dense", "fixed_global_scale_16", dense_matrix),
        (
            CONDITION_NAMES[1],
            "dense",
            "adaptive_global_zero_preserving",
            dense_matrix,
        ),
        (
            CONDITION_NAMES[2],
            "dense",
            "split_range_zero_preserving",
            dense_matrix,
        ),
        (CONDITION_NAMES[3], "dense", "affine_minmax_zero_moved", dense_matrix),
        (
            CONDITION_NAMES[4],
            "sparse",
            "adaptive_global_zero_preserving",
            sparse_matrix,
        ),
        (CONDITION_NAMES[5], "sparse", "affine_minmax_zero_moved", sparse_matrix),
    )
    return [
        _make_condition(
            name=name,
            family=family,
            mapping_name=mapping,
            float_matrix=matrix,
            fixed_scale=fixed_scale,
        )
        for name, family, mapping, matrix in specifications
    ]


def _task_layout(task_index: int) -> list[str]:
    return [
        CONDITION_NAMES[(slot + task_index) % N_CONDITIONS]
        for slot in range(BLOCKS_PER_TASK)
    ]


def _pack_task(
    task_index: int,
    conditions: dict[str, Condition],
) -> tuple[np.ndarray, list[slice], list[str]]:
    labels = _task_layout(task_index)
    blocks = [conditions[label].matrix for label in labels]
    packed, slices = pack_blocks(blocks, max_spins=1000)
    if packed.shape != (PACKED_SPINS, PACKED_SPINS):
        raise AssertionError("unexpected packed shape")
    for label in CONDITION_NAMES:
        if labels.count(label) != BLOCKS_PER_CONDITION:
            raise AssertionError("task layout is not balanced")
    # Prove that packing did not create cross-block interactions.
    block_mask = np.zeros_like(packed, dtype=bool)
    for location in slices:
        block_mask[location, location] = True
    if np.any(packed[~block_mask] != 0):
        raise AssertionError("packed matrix contains a nonzero off-block coefficient")
    return packed, slices, labels


def _softmax_beta(energies: np.ndarray, beta: float) -> np.ndarray:
    if beta < 0 or not np.isfinite(beta):
        raise ValueError("beta must be finite and nonnegative")
    logits = -beta * np.asarray(energies, dtype=np.float64)
    logits -= logits.max()
    weights = np.exp(logits)
    return weights / weights.sum()


def _fit_temperature(probabilities: np.ndarray, energies: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Maximum-likelihood beta>=0 via exact energy-mean matching."""

    empirical = np.asarray(probabilities, dtype=np.float64)
    empirical = empirical / empirical.sum()
    values = np.asarray(energies, dtype=np.float64)
    target_mean = float(np.dot(empirical, values))
    uniform_mean = float(values.mean())
    if target_mean >= uniform_mean - 1e-12:
        return 0.0, math.inf, np.full(len(values), 1.0 / len(values))
    ground = float(values.min())
    if target_mean <= ground + 1e-12:
        beta = 1e6
        return beta, 1.0 / beta, _softmax_beta(values, beta)

    def model_mean(beta: float) -> float:
        return float(np.dot(_softmax_beta(values, beta), values))

    low, high = 0.0, 1.0
    while model_mean(high) > target_mean and high < 1e6:
        high *= 2.0
    for _ in range(120):
        middle = 0.5 * (low + high)
        if model_mean(middle) > target_mean:
            low = middle
        else:
            high = middle
    beta = 0.5 * (low + high)
    return beta, 1.0 / beta, _softmax_beta(values, beta)


def _metrics(observed: np.ndarray, target: np.ndarray, energies: np.ndarray) -> dict[str, float]:
    p = np.asarray(observed, dtype=np.float64)
    q = np.asarray(target, dtype=np.float64)
    p = p / p.sum()
    q = q / q.sum()
    midpoint = 0.5 * (p + q)
    p_positive = p > 0
    q_positive = q > 0
    kl = float(
        np.sum(p[p_positive] * (np.log(p[p_positive]) - np.log(q[p_positive])))
    )
    js = 0.5 * float(
        np.sum(p[p_positive] * np.log(p[p_positive] / midpoint[p_positive]))
    )
    js += 0.5 * float(
        np.sum(q[q_positive] * np.log(q[q_positive] / midpoint[q_positive]))
    )
    return {
        "total_variation": float(0.5 * np.abs(p - q).sum()),
        "jensen_shannon_nats": js,
        "kl_observed_to_target_nats": kl,
        "maximum_state_probability_error": float(np.abs(p - q).max()),
        "observed_energy_mean": float(np.dot(p, energies)),
        "target_energy_mean": float(np.dot(q, energies)),
        "energy_mean_error": float(np.dot(p - q, energies)),
    }


def _conditioned_metrics(
    observed: np.ndarray,
    target: np.ndarray,
    energies: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    return _metrics(observed[mask], target[mask], energies[mask])


def _quantiles(values: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "minimum": float(array.min()),
        "p2_5": float(np.quantile(array, 0.025)),
        "median": float(np.quantile(array, 0.5)),
        "p97_5": float(np.quantile(array, 0.975)),
        "p99": float(np.quantile(array, 0.99)),
        "maximum": float(array.max()),
    }


def _histogram_tasks(
    raw_files: list[Path],
    condition_index: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    counts = np.zeros((len(raw_files), N_CONDITIONS, 1 << 12), dtype=np.int64)
    totals = np.zeros((len(raw_files), N_CONDITIONS), dtype=np.int64)
    task_audits: list[dict[str, Any]] = []
    powers = (1 << np.arange(11, -1, -1, dtype=np.int64))
    for task_index, path in enumerate(raw_files):
        with np.load(path, allow_pickle=False) as payload:
            raw = payload["raw_spins"]
            labels = payload["condition_ids"].astype(np.int64)
        if raw.ndim != 2 or raw.shape[1] != PACKED_SPINS:
            raise RuntimeError(f"invalid raw shape in {path}: {raw.shape}")
        reference_positive: dict[str, list[float]] = {name: [] for name in CONDITION_NAMES}
        for slot, condition_id in enumerate(labels.tolist()):
            start = slot * PHYSICAL_SPINS_PER_BLOCK
            block = raw[:, start : start + PHYSICAL_SPINS_PER_BLOCK]
            logical = decode_reference_spin(block)
            binary = spins_to_binary(logical).astype(np.int64)
            state_ids = binary @ powers
            counts[task_index, condition_id] += np.bincount(
                state_ids, minlength=1 << 12
            )
            totals[task_index, condition_id] += len(raw)
            name = CONDITION_NAMES[condition_id]
            reference_positive[name].append(float(np.mean(block[:, -1] > 0)))
        task_audits.append(
            {
                "task_index": task_index,
                "raw_file": str(path),
                "raw_file_sha256": _sha256_file(path),
                "returned_rows": int(len(raw)),
                "samples_per_condition": totals[task_index].tolist(),
                "reference_spin_positive_fraction": {
                    name: float(np.mean(values))
                    for name, values in reference_positive.items()
                },
            }
        )
    expected = totals[:, :1]
    if not np.all(totals == expected):
        raise AssertionError("conditions within a task have unequal sample totals")
    if not np.all(counts.sum(axis=2) == totals):
        raise AssertionError("histogram sample conservation failed")
    return counts, totals, task_audits


def _analyze(
    *,
    conditions: list[Condition],
    dense_float: np.ndarray,
    sparse_float: np.ndarray,
    counts: np.ndarray,
    totals: np.ndarray,
    seed: int,
    bootstrap_repetitions: int,
    iid_repetitions: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    binary = exact_audit._enumerate_binary(12)
    raw = exact_audit._canonical_raw_from_binary(binary)
    onehot = onehot_valid_mask(binary, 3, 4)
    hot_counts = binary.reshape(-1, 3, 4).sum(axis=2)
    float_matrices = {"dense": dense_float, "sparse": sparse_float}
    float_energies = {
        family: np.asarray(matrix_energy(raw, matrix), dtype=np.float64)
        for family, matrix in float_matrices.items()
    }
    float_probabilities = {
        family: exact_audit._softmax_negative_energy(energies, 1.0)
        for family, energies in float_energies.items()
    }
    integer_energies = np.stack(
        [np.asarray(matrix_energy(raw, condition.matrix), dtype=np.float64) for condition in conditions]
    )
    task_probabilities = counts / totals[:, :, None]
    pooled = task_probabilities.mean(axis=0)
    rng = np.random.default_rng(seed)
    summaries: dict[str, Any] = {}

    for condition_id, condition in enumerate(conditions):
        empirical = pooled[condition_id]
        e_integer = integer_energies[condition_id]
        p_float = float_probabilities[condition.family]
        e_float = float_energies[condition.family]
        beta, temperature, fitted = _fit_temperature(empirical, e_integer)
        empirical_onehot_mass = float(empirical[onehot].sum())
        if empirical_onehot_mass > 0:
            empirical_onehot = empirical[onehot] / empirical_onehot_mass
            beta_oh, temperature_oh, fitted_oh = _fit_temperature(
                empirical_onehot, e_integer[onehot]
            )
            fitted_oh_metrics: dict[str, float] | None = _metrics(
                empirical_onehot, fitted_oh, e_integer[onehot]
            )
            end_to_end_onehot: dict[str, float] | None = _conditioned_metrics(
                empirical, p_float, e_float, onehot
            )
        else:
            beta_oh = None
            temperature_oh = None
            fitted_oh_metrics = None
            end_to_end_onehot = None

        if condition.nominal_scale is not None:
            natural = exact_audit._softmax_negative_energy(
                e_integer, condition.nominal_scale
            )
            natural_result: dict[str, Any] | None = {
                "integer_temperature": condition.nominal_scale,
                "full_binary": _metrics(p_float, natural, e_float),
                "onehot_probability_mass": float(natural[onehot].sum()),
                "conditioned_onehot": _conditioned_metrics(
                    p_float, natural, e_float, onehot
                ),
            }
        else:
            natural_result = None
        if condition.nominal_scale is not None:
            initial = condition.nominal_scale
        else:
            centered_float = e_float - e_float.mean()
            centered_integer = e_integer - e_integer.mean()
            denominator = float(np.dot(centered_float, centered_float))
            slope = (
                float(np.dot(centered_float, centered_integer) / denominator)
                if denominator > 0
                else 1.0
            )
            initial = max(abs(slope), 1e-6)
        oracle_temperature, oracle = exact_audit._best_temperature(
            p_float, e_integer, initial
        )

        loo_records: list[dict[str, Any]] = []
        iid_tv: list[float] = []
        for held_out in range(len(counts)):
            training = np.delete(task_probabilities[:, condition_id], held_out, axis=0).mean(axis=0)
            _, fold_temperature, fold_target = _fit_temperature(training, e_integer)
            held = task_probabilities[held_out, condition_id]
            fold_metrics = _metrics(held, fold_target, e_integer)
            loo_records.append(
                {
                    "held_out_task": held_out,
                    "training_fitted_temperature": fold_temperature,
                    "full_binary": fold_metrics,
                    "onehot_probability_mass": float(held[onehot].sum()),
                }
            )
            n = int(totals[held_out, condition_id])
            per_fold = max(1, iid_repetitions // len(counts))
            for _ in range(per_fold):
                simulated = rng.multinomial(n, fold_target) / n
                iid_tv.append(_metrics(simulated, fold_target, e_integer)["total_variation"])

        hot_histogram = []
        for variable in range(3):
            hot_histogram.append(
                [float(empirical[hot_counts[:, variable] == k].sum()) for k in range(5)]
            )
        summaries[condition.name] = {
            "family": condition.family,
            "mapping_name": condition.mapping_name,
            "samples": int(totals[:, condition_id].sum()),
            "task_equal_weighted": True,
            "unique_observed_states": int(np.count_nonzero(counts[:, condition_id].sum(axis=0))),
            "empirical_entropy_nats": float(
                -np.sum(empirical[empirical > 0] * np.log(empirical[empirical > 0]))
            ),
            "empirical_inverse_simpson_states": float(1.0 / np.square(empirical).sum()),
            "empirical_onehot_probability_mass": empirical_onehot_mass,
            "float_target_onehot_probability_mass": float(p_float[onehot].sum()),
            "hot_count_probability_by_variable_0_to_4": hot_histogram,
            "quantization_natural_temperature": natural_result,
            "quantization_oracle_temperature": {
                "integer_temperature": oracle_temperature,
                "full_binary": _metrics(p_float, oracle, e_float),
                "onehot_probability_mass": float(oracle[onehot].sum()),
                "conditioned_onehot": _conditioned_metrics(
                    p_float, oracle, e_float, onehot
                ),
            },
            "hardware_pooled_fit": {
                "beta": beta,
                "integer_temperature": temperature,
                "temperature_over_nominal_scale": (
                    temperature / condition.nominal_scale
                    if condition.nominal_scale is not None and np.isfinite(temperature)
                    else None
                ),
                "full_binary_vs_fitted_integer_boltzmann": _metrics(
                    empirical, fitted, e_integer
                ),
                "onehot_conditioned_beta": beta_oh,
                "onehot_conditioned_integer_temperature": temperature_oh,
                "onehot_conditioned_vs_separately_fitted_boltzmann": fitted_oh_metrics,
            },
            "hardware_end_to_end_vs_float_T1": {
                "full_binary": _metrics(empirical, p_float, e_float),
                "conditioned_onehot": end_to_end_onehot,
                "onehot_mass_error": float(empirical[onehot].sum() - p_float[onehot].sum()),
            },
            "leave_one_task_out": {
                "folds": loo_records,
                "full_binary_tv": _quantiles(
                    np.asarray([record["full_binary"]["total_variation"] for record in loo_records])
                ),
                "full_binary_js": _quantiles(
                    np.asarray([record["full_binary"]["jensen_shannon_nats"] for record in loo_records])
                ),
            },
            "iid_multinomial_optimistic_baseline": {
                "description": "Per held-out task, sampled from that fold's fitted exact Boltzmann target",
                "repetitions": len(iid_tv),
                "full_binary_tv": _quantiles(np.asarray(iid_tv)),
            },
        }

    # Paired task-cluster bootstrap.  The same task indices are reused for all
    # conditions, preserving time/queue/physical-position pairing.
    bootstrap_tv = np.empty((bootstrap_repetitions, N_CONDITIONS), dtype=np.float64)
    bootstrap_onehot = np.empty_like(bootstrap_tv)
    for repetition in range(bootstrap_repetitions):
        selected = rng.integers(0, len(counts), size=len(counts))
        sample = task_probabilities[selected].mean(axis=0)
        for condition_id, condition in enumerate(conditions):
            p_float = float_probabilities[condition.family]
            bootstrap_tv[repetition, condition_id] = float(
                0.5 * np.abs(sample[condition_id] - p_float).sum()
            )
            bootstrap_onehot[repetition, condition_id] = float(sample[condition_id, onehot].sum())
    comparisons = {
        "dense_adaptive_minus_fixed_tv": bootstrap_tv[:, 1] - bootstrap_tv[:, 0],
        "dense_adaptive_minus_split_tv": bootstrap_tv[:, 1] - bootstrap_tv[:, 2],
        "dense_adaptive_minus_affine_tv": bootstrap_tv[:, 1] - bootstrap_tv[:, 3],
        "sparse_adaptive_minus_affine_tv": bootstrap_tv[:, 4] - bootstrap_tv[:, 5],
    }
    bootstrap_summary = {
        "repetitions": bootstrap_repetitions,
        "independent_cluster_unit": "remote Kaiwu task",
        "task_count": len(counts),
        "condition_end_to_end_tv": {
            condition.name: _quantiles(bootstrap_tv[:, index])
            for index, condition in enumerate(conditions)
        },
        "condition_onehot_mass": {
            condition.name: _quantiles(bootstrap_onehot[:, index])
            for index, condition in enumerate(conditions)
        },
        "paired_differences": {
            name: _quantiles(values) for name, values in comparisons.items()
        },
    }
    arrays = {
        "binary_states": binary,
        "onehot_mask": onehot,
        "counts": counts,
        "totals": totals,
        "integer_energies": integer_energies,
        "dense_float_energies": float_energies["dense"],
        "sparse_float_energies": float_energies["sparse"],
        "dense_float_probabilities": float_probabilities["dense"],
        "sparse_float_probabilities": float_probabilities["sparse"],
        "bootstrap_end_to_end_tv": bootstrap_tv,
        "bootstrap_onehot_mass": bootstrap_onehot,
    }
    return {
        "state_space": {
            "binary_states": 1 << 12,
            "onehot_states": int(onehot.sum()),
            "invalid_binary_states": int((~onehot).sum()),
        },
        "conditions": summaries,
        "paired_task_cluster_bootstrap": bootstrap_summary,
    }, arrays


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "—"
    if value == "infinity" or (isinstance(value, float) and math.isinf(value)):
        return "∞"
    return f"{float(value):.{digits}g}"


def _write_report(path: Path, payload: dict[str, Any]) -> None:
    analysis = payload["analysis"]
    conditions = analysis["conditions"]
    tasks = payload["hardware_evidence"]["tasks"]
    bootstrap = analysis["paired_task_cluster_bootstrap"]

    dense_adaptive = conditions[CONDITION_NAMES[1]]
    sparse_adaptive = conditions[CONDITION_NAMES[4]]
    dense_loo = dense_adaptive["leave_one_task_out"]["full_binary_tv"]
    dense_iid = dense_adaptive["iid_multinomial_optimistic_baseline"]["full_binary_tv"]
    sparse_delta = bootstrap["paired_differences"]["sparse_adaptive_minus_affine_tv"]
    hardware_not_iid = dense_loo["median"] > dense_iid["p99"]
    sparse_better = sparse_delta["p97_5"] < 0

    lines = [
        "# 零点保持 int8 映射：真实 Kaiwu CIM 分布实验",
        "",
        f"> 状态：`{payload['status']}`  ",
        f"> 完成时间（UTC）：`{payload['completed_utc']}`  ",
        f"> run id：`{payload['configuration']['run_id']}`  ",
        f"> 后端：`KaiwuBackend / kaiwu {payload['runtime']['kaiwu']}`  ",
        f"> 原始任务证据：`{payload['configuration']['output']}/raw_tasks/`  ",
        f"> 机器可读结果：`{payload['configuration']['output']}/results.json`",
        "",
        "## 1. 结论",
        "",
        "这次已经不是软件穷举或模拟器，而是重新提交的 **真实 Kaiwu CIM Sampling 任务**。",
        "所有返回行均原样保存并进入统计，没有挑最低能量、没有丢弃非法 one-hot、没有去重、",
        "没有 Gibbs 修正，也没有局部修复。",
        "",
        (
            "- **真机频率不能视为目标整数 Hamiltonian 的独立同分布精确 Boltzmann 样本。** "
            if hardware_not_iid
            else "- 在当前 6 个任务中，真机偏差未超过 IID 有限样本基线的严格阈值；仍需更多任务确认。 "
        )
        + f"自适应保零条件的 leave-one-task-out TV 中位数为 `{dense_loo['median']:.6f}`，"
        + f"而同样样本数的理想 IID multinomial 99% TV 为 `{dense_iid['p99']:.6f}`。",
        f"- 稠密真实模型中，自适应保零映射共得到 `{dense_adaptive['samples']:,}` 个未筛选 block-row 样本；"
        f"经验 one-hot 合法质量为 `{dense_adaptive['empirical_onehot_probability_mass']:.6f}`，"
        f"浮点 T=1 目标为 `{dense_adaptive['float_target_onehot_probability_mass']:.6f}`。",
        (
            "- **稀疏真机对照支持零点保持。** "
            if sparse_better
            else "- 稀疏真机对照尚未给出显著的保零优势；当前任务数下区间仍重叠。 "
        )
        + "paired task-cluster bootstrap 中 `adaptive - affine` 的端到端 TV 95% 区间为 "
        + f"`[{sparse_delta['p2_5']:.6f}, {sparse_delta['p97_5']:.6f}]`（负值代表 adaptive 更好）。",
        "- **保零不等于分布自动准确。** 单一全局倍率只避免凭空造边和正负两侧不同缩放；"
        "舍入、小系数塌零、CIM 动力学、有效温度、block 内相关性仍会造成分布误差。",
        "",
        "因此，对问题“返回的分布还是不是准确的”的直接回答是：应当把它看成有系统偏差的经验采样分布，"
        "而不是精确 Boltzmann 分布。零点保持映射减少了可避免的量化形变，但不能消除真机采样偏差。",
        "",
        "## 2. 真机协议",
        "",
        f"- 冻结同一个真实训练 checkpoint，固定答案的格子，只留下 `{FREE_CELLS.tolist()}` 三个自由格。",
        "- 每格 4 个 one-hot bit，共 12 个逻辑自旋；加 1 个 reference spin，所以每个 block 是 13 spins。",
        f"- 每个任务装入 `{BLOCKS_PER_TASK}` 个 block，共 `{PACKED_SPINS}` spins；超过 550，"
        "请求审计标签为 `spqc-1000`。该标签是本地请求契约，平台任务 ID 和实际返回结果才是真机证据。",
        f"- 六种条件每任务各 `{BLOCKS_PER_CONDITION}` 个副本；六个任务做循环轮换，"
        "使每一个物理 slot 恰好承载每种条件一次。",
        f"- 每任务请求 `sample_number={payload['configuration']['sample_number']}`、"
        "`TaskMode.SAMPLING`、`sort_solutions=False`、`negtail_flip=False`。",
        "- 稀疏 sentinel 删除自由变量 `(0,2)` 的整张 categorical pair table，"
        "从而在 13×13 reference matrix 中产生真正的非对角结构零。",
        "",
        "六种条件：",
        "",
        "| 条件 | 模型 | 映射 | 单一自然倍率 | 样本数 |",
        "|---|---|---|---:|---:|",
    ]
    for condition in payload["conditions"]:
        result = conditions[condition["name"]]
        lines.append(
            f"| `{condition['name']}` | {condition['family']} | `{condition['mapping_name']}` | "
            f"{_fmt(condition['nominal_scale'])} | {result['samples']:,} |"
        )
    lines.extend(
        [
            "",
            "## 3. 输入矩阵与零点审计",
            "",
            "仿射 min-max 会把矩阵中的 0 移到非零整数。由于设备要求对角为 0，仿射映射完成后只把"
            "对角清零；对 Ising 自旋来说对角项 `s_i²=1` 只是状态无关常数，因此这个操作不改变分布。"
            "非对角伪耦合则全部保留，正是 sparse sentinel 要检验的错误。",
            "",
            "| 条件 | int8 范围 | 原非对角 0 | 0→非零 | 非零→0 | SHA-256 前 12 位 |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for condition in payload["conditions"]:
        audit = condition["coefficient_audit"]
        lines.append(
            f"| `{condition['name']}` | [{audit['integer_minimum']}, {audit['integer_maximum']}] | "
            f"{audit['float_offdiagonal_zero_count']} | "
            f"{audit['original_offdiagonal_zero_mapped_nonzero']} | "
            f"{audit['original_nonzero_collapsed_to_zero']} | "
            f"`{audit['matrix_sha256'][:12]}` |"
        )
    lines.extend(
        [
            "",
            "## 4. 真机原始任务证据",
            "",
            "| task | 返回形状 | 每条件样本 | 用时(s) | packed SHA 前12位 | result SHA 前12位 | checkpoint matrix MD5 |",
            "|---:|---:|---:|---:|---|---|---|",
        ]
    )
    for task in tasks:
        record = task["backend_record"]
        ids = ", ".join(checkpoint_matrix_hashes(record)) or "—"
        lines.append(
            f"| {task['task_index']} | `{record['returned_shape']}` | "
            f"{task['samples_per_condition'][0]:,} | {record['elapsed_seconds']:.2f} | "
            f"`{record['matrix_sha256'][:12]}` | `{record['result_sha256'][:12]}` | `{ids}` |"
        )
    lines.extend(
        [
            "",
            "每个 raw `.npz` 保存完整 packed spin rows；`analysis_arrays.npz` 保存逐任务、逐条件的"
            "4096-state 频数。频数总和与原始行数×副本数逐项守恒。",
            "",
            "## 5. 精确量化误差（不含硬件）",
            "",
            "这里精确枚举全部 `2^12=4096` 个 binary 状态，包括 zero-hot 和 multi-hot。"
            "`natural TV` 只对单一倍率映射有定义；`oracle TV` 允许为每个整数矩阵选一个最优温度，"
            "因此是量化形变在单温度可校准后的下限。",
            "",
            "| 条件 | natural TV | oracle 温度 | oracle TV | oracle one-hot mass |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name in CONDITION_NAMES:
        result = conditions[name]
        natural = result["quantization_natural_temperature"]
        oracle = result["quantization_oracle_temperature"]
        lines.append(
            f"| `{name}` | "
            f"{_fmt(None if natural is None else natural['full_binary']['total_variation'])} | "
            f"{oracle['integer_temperature']:.6g} | "
            f"{oracle['full_binary']['total_variation']:.6f} | "
            f"{oracle['onehot_probability_mass']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## 6. 真机分布结果",
            "",
            "有效温度通过完整 4096 态上的最大似然能量均值匹配得到。`LOO TV` 是用其余五个任务"
            "拟合温度，再评价留出的第六个任务；它避免在同一批数据上既拟合又评分。`IID 99% TV`"
            "是按相同样本数从精确拟合分布 multinomial 重采样得到的乐观有限样本基线。",
            "",
            "| 条件 | one-hot mass | T_eff | T_eff/S | LOO TV 中位 | IID 99% TV | 端到端 TV | 端到端 one-hot TV |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name in CONDITION_NAMES:
        result = conditions[name]
        fit = result["hardware_pooled_fit"]
        end = result["hardware_end_to_end_vs_float_T1"]
        loo = result["leave_one_task_out"]["full_binary_tv"]
        iid = result["iid_multinomial_optimistic_baseline"]["full_binary_tv"]
        lines.append(
            f"| `{name}` | {result['empirical_onehot_probability_mass']:.6f} | "
            f"{_fmt(fit['integer_temperature'])} | {_fmt(fit['temperature_over_nominal_scale'])} | "
            f"{loo['median']:.6f} | {iid['p99']:.6f} | "
            f"{end['full_binary']['total_variation']:.6f} | "
            f"{_fmt(None if end['conditioned_onehot'] is None else end['conditioned_onehot']['total_variation'])} |"
        )
    lines.extend(
        [
            "",
            "### 6.1 配对 task-cluster bootstrap",
            "",
            "差值统一定义为 `adaptive TV - comparator TV`，负数表示自适应单倍率保零更好。"
            "bootstrap 的独立重采样单位是真机远程 task，而不是同一 task 内的数十万 block-row。",
            "",
            "| 配对差值 | 中位数 | 95% CI |",
            "|---|---:|---:|",
        ]
    )
    for name, values in bootstrap["paired_differences"].items():
        lines.append(
            f"| `{name}` | {values['median']:.6f} | "
            f"[{values['p2_5']:.6f}, {values['p97_5']:.6f}] |"
        )
    lines.extend(
        [
            "",
            "## 7. 如何解释",
            "",
            "本报告把误差拆成三层：",
            "",
            "1. `float T=1 → exact integer`：只包含 int8 映射与舍入误差；",
            "2. `exact integer fitted-T → hardware`：真机动力学、相关性和非 Boltzmann 形状误差；",
            "3. `float T=1 → hardware`：最终端到端误差。",
            "",
            "只看拟合后的有效温度是不够的。温度只能整体缩放能量，无法修复正负双倍率、"
            "仿射伪耦合、舍入引起的能量排序变化或硬件动力学造成的状态特异偏差。完整 binary"
            "分布是主判据；one-hot 条件分布只回答“已经合法以后，1～4 的相对频率怎样”。",
            "",
            "## 8. 边界与复现",
            "",
            f"- 只有 `{len(tasks)}` 个独立远程 task；cluster 区间可用于本次 A/B，不能替代更大规模的"
            "跨日期、跨设备复现实验。",
            "- 同一个 packed row 内的 72 个 block 可能相关，故 IID baseline 明确标为乐观下界。",
            "- `requested_device_profile=spqc-1000` 是请求侧标签，不单独证明设备物理实现；本报告以"
            "平台 task ID、checkpoint、936-spin 返回形状和 SHA-256 作为真机调用证据。",
            "- sparse sentinel 是从真实 reduced CRAM 删除一条 pair factor 得到的机制对照，不冒充"
            "另一个训练模型。",
            "- 凭证未写入任何结果文件；代理只在真机子进程中清除。",
            "",
            "复现命令记录在 `results.json` 的 `configuration.command`。所有矩阵、slot→condition 布局、"
            "原始 spins、SDK checkpoint、频数和分析数组均在输出目录中保留。",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _prepare(args: argparse.Namespace) -> tuple[
    list[Condition], np.ndarray, np.ndarray, dict[str, Any], list[dict[str, Any]]
]:
    model, source_puzzle, target = _load_fixture(args.checkpoint, args.fixture)
    clues = target.copy()
    clues[FREE_CELLS] = -1
    dense, free_cells = model.to_categorical().reduce_clues(clues)
    if not np.array_equal(free_cells, FREE_CELLS):
        raise AssertionError("unexpected reduced free-cell order")
    sparse = _sparse_sentinel(dense)
    dense_matrix = _compile_reference(dense, args.onehot_penalty)
    sparse_matrix = _compile_reference(sparse, args.onehot_penalty)
    if dense_matrix.shape != (13, 13) or sparse_matrix.shape != (13, 13):
        raise AssertionError("three-free compilation must produce 13x13 matrices")
    conditions = _build_conditions(dense_matrix, sparse_matrix, args.fixed_scale)
    condition_map = {condition.name: condition for condition in conditions}

    args.output.mkdir(parents=True, exist_ok=True)
    inputs = args.output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    np.save(inputs / "dense_float_reference.npy", dense_matrix)
    np.save(inputs / "sparse_float_reference.npy", sparse_matrix)
    for condition in conditions:
        np.save(inputs / f"{condition.name}.npy", condition.matrix)

    tasks: list[dict[str, Any]] = []
    for task_index in range(args.tasks):
        packed, slices, labels = _pack_task(task_index, condition_map)
        packed_path = inputs / f"packed_task_{task_index:02d}.npy"
        np.save(packed_path, packed)
        matrix_hash = _sha256_array(packed)
        task_name = f"{args.run_id}_t{task_index:02d}_{matrix_hash[:12]}"
        condition_ids = np.asarray(
            [CONDITION_NAMES.index(label) for label in labels], dtype=np.int8
        )
        tasks.append(
            {
                "task_index": task_index,
                "task_name": task_name,
                "packed_path": str(packed_path),
                "packed_shape": list(packed.shape),
                "packed_sha256": matrix_hash,
                "condition_ids": condition_ids.tolist(),
                "slot_layout": [
                    {
                        "slot": slot,
                        "condition": label,
                        "start": location.start,
                        "stop": location.stop,
                    }
                    for slot, (label, location) in enumerate(zip(labels, slices))
                ],
                "off_block_nonzero_count": 0,
            }
        )
    if args.tasks == N_TASKS:
        layouts = np.asarray([task["condition_ids"] for task in tasks])
        for slot in range(BLOCKS_PER_TASK):
            if sorted(layouts[:, slot].tolist()) != list(range(N_CONDITIONS)):
                raise AssertionError("six-task physical-slot rotation is not complete")

    proxy_names = (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    )
    git_status = _git(["status", "--short"])
    manifest = {
        "status": "configured",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "run_id": args.run_id,
            "output": str(args.output),
            "report": str(args.report),
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": _sha256_file(args.checkpoint),
            "fixture": str(args.fixture),
            "fixture_sha256": _sha256_file(args.fixture),
            "source_puzzle": "".join("." if value < 0 else str(value + 1) for value in source_puzzle),
            "target": "".join(str(value + 1) for value in target),
            "free_cells": FREE_CELLS.tolist(),
            "onehot_penalty": args.onehot_penalty,
            "fixed_scale": args.fixed_scale,
            "tasks": args.tasks,
            "sample_number": args.sample_number,
            "blocks_per_task": BLOCKS_PER_TASK,
            "blocks_per_condition_per_task": BLOCKS_PER_CONDITION,
            "physical_spins_per_block": PHYSICAL_SPINS_PER_BLOCK,
            "packed_spins": PACKED_SPINS,
            "max_spins": 1000,
            "requested_device_profile": "spqc-1000",
            "sort_solutions": False,
            "negtail_flip": False,
            "command": " ".join(sys.argv),
            "seed": args.seed,
            "bootstrap_repetitions": args.bootstrap_repetitions,
            "iid_repetitions": args.iid_repetitions,
        },
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "kaiwu": metadata.version("kaiwu") if not args.prepare_only else "not-imported-in-prepare",
            "kaiwu_community": (
                metadata.version("kaiwu-community") if not args.prepare_only else "not-imported-in-prepare"
            ),
            "platform": platform.platform(),
            "hostname_sha256": hashlib.sha256(socket.gethostname().encode()).hexdigest(),
            "script": str(Path(__file__).resolve()),
            "script_sha256": _sha256_file(Path(__file__).resolve()),
            "git_commit": _git(["rev-parse", "HEAD"]),
            "git_status_sha256": hashlib.sha256(git_status.encode()).hexdigest(),
            "git_dirty": bool(git_status),
            "proxy_environment_present": {
                name: bool(os.environ.get(name)) for name in proxy_names
            },
            "KPP_STATS_ENABLED": os.environ.get("KPP_STATS_ENABLED"),
            "credentials_present": bool(
                os.environ.get("LICENSE_USER_ID") and os.environ.get("LICENSE_SDK_CODE")
            ),
            "credentials_values_recorded": False,
        },
        "float_matrices": {
            "dense": {
                "path": str(inputs / "dense_float_reference.npy"),
                "sha256": _sha256_array(dense_matrix),
                "shape": list(dense_matrix.shape),
                "offdiagonal_zero_count": int(
                    ((dense_matrix == 0) & ~np.eye(13, dtype=bool)).sum()
                ),
            },
            "sparse": {
                "path": str(inputs / "sparse_float_reference.npy"),
                "sha256": _sha256_array(sparse_matrix),
                "shape": list(sparse_matrix.shape),
                "offdiagonal_zero_count": int(
                    ((sparse_matrix == 0) & ~np.eye(13, dtype=bool)).sum()
                ),
                "construction": "dense reduced energy with categorical pair (0,2) deleted",
            },
        },
        "conditions": [
            {
                **{key: value for key, value in asdict(condition).items() if key != "matrix"},
                "matrix_path": str(inputs / f"{condition.name}.npy"),
            }
            for condition in conditions
        ],
        "tasks": tasks,
    }
    return conditions, dense_matrix, sparse_matrix, manifest, tasks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-remote", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--run-id", default="zpm_real_20261202a")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/train-cim-allrows-lr030-sweep-20261129a/model.pt"),
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=Path("outputs/pure-cim-allrows-pertprob-val1-r3000-20261201a/results.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/real-zero-preserving-quantization-20261202a"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("REAL_ZERO_PRESERVING_QUANTIZATION_EXPERIMENT_REPORT.md"),
    )
    parser.add_argument("--tasks", type=int, default=N_TASKS)
    parser.add_argument("--sample-number", type=int, default=2000)
    parser.add_argument("--onehot-penalty", type=float, default=8.0)
    parser.add_argument("--fixed-scale", type=float, default=16.0)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--iid-repetitions", type=int, default=1200)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--max-network-attempts", type=int, default=5)
    parser.add_argument("--kaiwu-project-no")
    args = parser.parse_args()
    if args.tasks != N_TASKS:
        parser.error("the audited balanced design requires exactly 6 tasks")
    if args.sample_number != 2000:
        parser.error("the audited real experiment requires sample_number=2000")
    if args.bootstrap_repetitions < 100 or args.iid_repetitions < 100:
        parser.error("analysis repetition counts must each be at least 100")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        parser.error("output already exists; use a fresh path or pass --resume")

    conditions, dense_matrix, sparse_matrix, manifest, tasks = _prepare(args)
    manifest_path = args.output / "run_manifest.json"
    if manifest_path.exists() and args.resume:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        prior = previous.get("configuration", {})
        current = manifest["configuration"]
        for key in (
            "run_id",
            "checkpoint_sha256",
            "fixture_sha256",
            "tasks",
            "sample_number",
            "onehot_penalty",
            "fixed_scale",
            "packed_spins",
        ):
            if prior.get(key) != current.get(key):
                raise RuntimeError(f"resume configuration mismatch for {key}")
    _write_json(manifest_path, manifest)
    if args.prepare_only:
        print(
            json.dumps(
                {
                    "status": "configured",
                    "manifest": str(manifest_path),
                    "tasks": args.tasks,
                    "conditions": list(CONDITION_NAMES),
                    "packed_spins": PACKED_SPINS,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    if not args.confirm_remote:
        parser.error("pass --confirm-remote to submit six real Kaiwu Sampling tasks")
    if not os.environ.get("LICENSE_USER_ID") or not os.environ.get("LICENSE_SDK_CODE"):
        parser.error("LICENSE_USER_ID and LICENSE_SDK_CODE are required in the subprocess environment")
    for proxy in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        if os.environ.get(proxy):
            parser.error(f"proxy variable {proxy} must be unset for the Kaiwu subprocess")

    backend = KaiwuBackend(
        checkpoint_dir=args.output / "kaiwu_checkpoints",
        poll_seconds=args.poll_seconds,
        timeout_seconds=args.timeout_seconds,
        max_attempts=args.max_network_attempts,
        project_no=args.kaiwu_project_no,
    )
    raw_dir = args.output / "raw_tasks"
    record_dir = args.output / "task_records"
    raw_files: list[Path] = []
    task_evidence: list[dict[str, Any]] = []
    for task in tasks:
        task_index = int(task["task_index"])
        raw_path = raw_dir / f"task_{task_index:02d}.npz"
        record_path = record_dir / f"task_{task_index:02d}.json"
        packed = np.load(task["packed_path"], allow_pickle=False)
        if _sha256_array(packed) != task["packed_sha256"]:
            raise RuntimeError("packed task matrix SHA mismatch")
        if raw_path.exists() and record_path.exists():
            with np.load(raw_path, allow_pickle=False) as saved:
                raw = saved["raw_spins"]
                saved_hash = str(saved["matrix_sha256"].item())
                saved_name = str(saved["task_name"].item())
            if saved_hash != task["packed_sha256"] or saved_name != task["task_name"]:
                raise RuntimeError("resume raw task identity mismatch")
            evidence = json.loads(record_path.read_text(encoding="utf-8"))
            backend_record = evidence.get("backend_record", {})
            if evidence.get("raw_path_sha256") != _sha256_file(raw_path):
                raise RuntimeError("resume raw task file SHA mismatch")
            if backend_record.get("task_name") != task["task_name"]:
                raise RuntimeError("resume backend task-name evidence mismatch")
            if backend_record.get("matrix_sha256") != task["packed_sha256"]:
                raise RuntimeError("resume backend matrix evidence mismatch")
            if backend_record.get("returned_shape") != list(raw.shape):
                raise RuntimeError("resume backend returned-shape evidence mismatch")
            if backend_record.get("result_sha256") != _sha256_array(raw):
                raise RuntimeError("resume backend result SHA mismatch")
            print(f"RESUME task={task_index} rows={len(raw)} file={raw_path}", flush=True)
        else:
            if raw_path.exists() != record_path.exists():
                raise RuntimeError("partial task journal found; inspect before resuming")
            print(
                f"SUBMIT task={task_index + 1}/{args.tasks} name={task['task_name']} "
                f"spins={len(packed)} sample_number={args.sample_number}",
                flush=True,
            )
            request = CIMRequest(
                matrix=packed,
                task_name=task["task_name"],
                sample_number=args.sample_number,
                sort_solutions=False,
                max_spins=1000,
                task_mode="sampling",
                requested_device_profile="spqc-1000",
            )
            started_utc = datetime.now(timezone.utc).isoformat()
            started = time.perf_counter()
            raw = backend.solve(request)
            wall_seconds = time.perf_counter() - started
            finished_utc = datetime.now(timezone.utc).isoformat()
            if not backend.solve_records:
                raise RuntimeError("real backend returned no solve record")
            backend_record = backend.solve_records[-1]
            if backend_record["matrix_sha256"] != task["packed_sha256"]:
                raise RuntimeError("backend matrix evidence mismatch")
            condition_ids = np.asarray(task["condition_ids"], dtype=np.int8)
            _save_npz(
                raw_path,
                raw_spins=raw.astype(np.int8, copy=False),
                condition_ids=condition_ids,
                matrix_sha256=np.asarray(task["packed_sha256"]),
                task_name=np.asarray(task["task_name"]),
            )
            evidence = {
                "task_index": task_index,
                "started_utc": started_utc,
                "finished_utc": finished_utc,
                "wall_seconds": wall_seconds,
                "raw_path": str(raw_path),
                "raw_path_sha256": _sha256_file(raw_path),
                "backend_record": backend_record,
            }
            _write_json(record_path, evidence)
            print(
                f"COMPLETE task={task_index + 1}/{args.tasks} rows={len(raw)} "
                f"elapsed={wall_seconds:.1f}s result={backend_record['result_sha256'][:12]}",
                flush=True,
            )
        raw_files.append(raw_path)
        task_evidence.append(evidence)
        _write_json(
            args.output / "progress.json",
            {
                "status": "running",
                "completed_tasks": len(raw_files),
                "total_tasks": args.tasks,
                "task_evidence": task_evidence,
            },
        )

    condition_index = {name: index for index, name in enumerate(CONDITION_NAMES)}
    counts, totals, raw_audits = _histogram_tasks(raw_files, condition_index)
    analysis, arrays = _analyze(
        conditions=conditions,
        dense_float=dense_matrix,
        sparse_float=sparse_matrix,
        counts=counts,
        totals=totals,
        seed=args.seed,
        bootstrap_repetitions=args.bootstrap_repetitions,
        iid_repetitions=args.iid_repetitions,
    )
    arrays_path = args.output / "analysis_arrays.npz"
    _save_npz(arrays_path, **arrays)
    completed = datetime.now(timezone.utc).isoformat()
    condition_payload = [
        {
            **{key: value for key, value in asdict(condition).items() if key != "matrix"},
            "matrix_path": str(args.output / "inputs" / f"{condition.name}.npy"),
        }
        for condition in conditions
    ]
    complete_tasks: list[dict[str, Any]] = []
    for task, raw_audit in zip(task_evidence, raw_audits):
        complete_tasks.append({**task, **raw_audit})
    result = {
        "status": "complete",
        "completed_utc": completed,
        "configuration": manifest["configuration"],
        "runtime": manifest["runtime"],
        "float_matrices": manifest["float_matrices"],
        "conditions": condition_payload,
        "hardware_evidence": {
            "real_cim": True,
            "backend_exact_type": type(backend).__name__,
            "all_raw_rows_retained": True,
            "map_selection": False,
            "onehot_rejection": False,
            "deduplication": False,
            "gibbs_correction": False,
            "local_repair": False,
            "tasks": complete_tasks,
        },
        "analysis_arrays": {
            "path": str(arrays_path),
            "sha256": _sha256_file(arrays_path),
        },
        "analysis": analysis,
    }
    results_path = args.output / "results.json"
    _write_json(results_path, result)
    _write_report(args.report, result)
    _write_json(
        args.output / "progress.json",
        {
            "status": "complete",
            "completed_tasks": args.tasks,
            "total_tasks": args.tasks,
            "results": str(results_path),
            "report": str(args.report),
        },
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "results": str(results_path),
                "report": str(args.report),
                "samples_per_condition": int(totals.sum(axis=0)[0]),
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Offline, fail-closed audit of a completed pure-CIM 4x4 CRAM model.

The script accepts completed ``real-cim-from-zero`` checkpoints from both the
historical blockwise-MAP path and the all-returned Sampling-frequency path.
It validates the complete historical Kaiwu task journal, then computes model
and encoding diagnostics locally.  It deliberately imports no simulator,
Gibbs sampler, focused search, inference backend, or remote SDK integration.
No remote task is submitted by this program.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import torch

from cram4x4_cim.encoding import (
    binary_to_spins,
    categorical_to_qubo,
    compile_reference_matrix,
    encode_onehot,
    matrix_energy,
    qubo_to_ising,
)
from cram4x4_cim.energy import CRAM4x4
from cram4x4_cim.kaiwu_backend import checkpoint_matrix_hashes
from cram4x4_cim.sudoku import N_CELLS, N_VALUES, enumerate_solutions


SCHEMA_VERSION = 2
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
TASK_SUFFIX_PATTERN = re.compile(
    r"_s(?P<step>\d{4,})_p(?P<shard>\d{4,})_n(?P<samples>\d+)_"
    r"(?P<matrix_prefix>[0-9a-f]{12})$"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_arrays(*arrays: np.ndarray) -> str:
    """Hash typed, shaped arrays exactly as the from-scratch trainer does."""

    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _canonical_json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _finite_float(value: Any, name: str, *, nonnegative: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"{name} is not a number") from error
    _require(np.isfinite(result), f"{name} is not finite")
    if nonnegative:
        _require(result >= 0.0, f"{name} is negative")
    return result


def _distribution(values: np.ndarray) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    _require(len(array) > 0 and np.isfinite(array).all(), "cannot summarize empty/non-finite data")
    probabilities = np.asarray([0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    quantiles = np.quantile(array, probabilities)
    return {
        "count": int(len(array)),
        "minimum": float(array.min()),
        "mean": float(array.mean()),
        "standard_deviation": float(array.std()),
        "maximum": float(array.max()),
        "quantiles": {
            "p00": float(quantiles[0]),
            "p01": float(quantiles[1]),
            "p05": float(quantiles[2]),
            "p25": float(quantiles[3]),
            "p50": float(quantiles[4]),
            "p75": float(quantiles[5]),
            "p95": float(quantiles[6]),
            "p99": float(quantiles[7]),
            "p100": float(quantiles[8]),
        },
        "typed_array_sha256": _sha256_arrays(array),
    }


def _load_model(checkpoint: Path) -> tuple[CRAM4x4, dict[str, Any]]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    _require(isinstance(payload, dict), "checkpoint payload is not a mapping")
    _require("K" in payload and "B" in payload, "checkpoint omits K or B")
    K = payload["K"]
    B = payload["B"]
    _require(isinstance(K, torch.Tensor) and isinstance(B, torch.Tensor), "K/B are not tensors")
    _require(tuple(K.shape) == (120, 4, 4), "K does not have shape (120,4,4)")
    _require(tuple(B.shape) == (16, 4), "B does not have shape (16,4)")
    _require(K.dtype == torch.float64 and B.dtype == torch.float64, "K/B must be float64")
    _require(bool(torch.isfinite(K).all()) and bool(torch.isfinite(B).all()), "K/B contain non-finite values")
    model = CRAM4x4(dtype=torch.float64)
    with torch.no_grad():
        model.K.copy_(K)
        model.B.copy_(B)
    return model, payload


def _conditional_nll(
    candidate_costs: np.ndarray, correct_value: int, temperature: float
) -> float:
    """Return ``-log p(correct | context)`` at the training temperature."""

    costs = np.asarray(candidate_costs, dtype=np.float64).reshape(-1)
    _require(
        len(costs) == N_VALUES and np.isfinite(costs).all(),
        "conditional costs must contain four finite values",
    )
    _require(
        0 <= correct_value < N_VALUES,
        "conditional correct value is outside the categorical range",
    )
    _require(
        np.isfinite(temperature) and temperature > 0.0,
        "conditional temperature must be finite and positive",
    )
    logits = -costs / temperature
    maximum_logit = float(logits.max())
    log_partition = maximum_logit + float(
        np.log(np.exp(logits - maximum_logit).sum())
    )
    return float(log_partition - logits[correct_value])


def _exact_structure_equal(left: Any, right: Any) -> bool:
    """Compare checkpoint metadata without Python's bool/int/float coercions."""

    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _exact_structure_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _exact_structure_equal(a, b) for a, b in zip(left, right)
        )
    return bool(left == right)


def _validate_bound_sampler_signature(
    signature: Any,
    model_payload: dict[str, Any],
    *,
    onehot_penalty: float,
) -> dict[str, Any]:
    """Validate the resume-critical sampler settings in the final checkpoint.

    ``save_training_run`` intentionally keeps the compact model small and does
    not duplicate the resumable checkpoint's sampler signature.  We therefore
    bind that signature to independently recorded lineage and task-journal
    fields instead of merely checking that an arbitrary mapping is present.
    """

    _require(
        np.isfinite(onehot_penalty) and onehot_penalty > 0.0,
        "bound sampler one-hot penalty must be finite and positive",
    )
    _require(
        isinstance(signature, dict),
        "final checkpoint sampler_signature is not a mapping",
    )
    metadata = model_payload.get("run_metadata")
    history = model_payload.get("history")
    _require(
        isinstance(metadata, dict),
        "compact model run_metadata is not a mapping",
    )
    _require(
        isinstance(history, list) and bool(history),
        "compact model history is empty",
    )
    candidate_policy = metadata.get("candidate_policy", "blockwise_map")
    _require(
        candidate_policy in {"blockwise_map", "all_returned"},
        "compact model records an unknown candidate policy",
    )

    expected_exact: dict[str, Any] = {
        "type": "KaiwuPerturbAndMapSampler",
        "backend_type": "KaiwuBackend",
        "onehot_penalty": float(onehot_penalty),
        "max_physical_spins": int(metadata.get("cim_max_spins", -1)),
        "requested_device_profile": metadata.get("requested_device_profile"),
        "task_mode": metadata.get("task_mode"),
        "fill_device_capacity": True,
        "canonicalize_gauge": True,
        "task_prefix": f"cram4x4_{metadata.get('run_id')}",
    }
    if candidate_policy == "all_returned":
        expected_exact["candidate_policy"] = "all_returned"
        expected_exact["inner_sample_number"] = int(
            metadata.get("cim_sample_number", -1)
        )
    else:
        _require(
            signature.get("candidate_policy") in (None, "blockwise_map"),
            "historical sampler signature has the wrong candidate policy",
        )

    matrix_scales: set[float] = set()
    requested_rows: set[int] = set()
    project_numbers: set[Any] = set()
    for step_index, metric in enumerate(history):
        _require(isinstance(metric, dict), f"history[{step_index}] is not a mapping")
        sampler = metric.get("sampler")
        _require(
            isinstance(sampler, dict),
            f"history[{step_index}] sampler is not a mapping",
        )
        matrix_scales.add(
            _finite_float(
                sampler.get("matrix_scale"),
                f"history[{step_index}].sampler.matrix_scale",
            )
        )
        records = sampler.get("backend_task_records")
        _require(
            isinstance(records, list) and bool(records),
            f"history[{step_index}] lacks backend task records",
        )
        for record in records:
            _require(isinstance(record, dict), "backend task record is not a mapping")
            match = TASK_SUFFIX_PATTERN.search(str(record.get("task_name", "")))
            _require(match is not None, "backend task name has no Sampling row request")
            requested_rows.add(int(match.group("samples")))
            project_no = record.get("project_no")
            _require(
                project_no is None
                or (
                    isinstance(project_no, (str, int))
                    and not isinstance(project_no, bool)
                ),
                "backend task record has an invalid Kaiwu project number",
            )
            project_numbers.add(project_no)
    _require(len(matrix_scales) == 1, "training history changes matrix_scale")
    _require(len(requested_rows) == 1, "training history changes Sampling row request")
    _require(len(project_numbers) == 1, "training history changes Kaiwu project number")
    expected_exact["matrix_scale"] = next(iter(matrix_scales))
    expected_exact["project_no"] = next(iter(project_numbers))
    if candidate_policy == "blockwise_map":
        expected_exact["inner_sample_number"] = next(iter(requested_rows))

    for name, expected in expected_exact.items():
        _require(
            name in signature
            and _exact_structure_equal(signature[name], expected),
            f"final checkpoint sampler_signature mismatch for {name!r}",
        )
    _require(
        int(signature.get("inner_sample_number", -1)) == next(iter(requested_rows)),
        "sampler signature Sampling row request differs from task names",
    )
    for name in ("unary_scale", "pairwise_scale"):
        raw_value = signature.get(name)
        _require(
            isinstance(raw_value, (int, float, np.integer, np.floating))
            and not isinstance(raw_value, (bool, np.bool_)),
            f"sampler_signature.{name} is not numeric",
        )
        value = _finite_float(raw_value, f"sampler_signature.{name}")
        _require(value >= 0.0, f"sampler_signature.{name} must be nonnegative")
    maximum_submission_factor = signature.get("maximum_submission_factor")
    maximum_quantization_resamples = signature.get("maximum_quantization_resamples")
    _require(
        isinstance(maximum_submission_factor, (int, np.integer))
        and not isinstance(maximum_submission_factor, (bool, np.bool_))
        and maximum_submission_factor >= 1,
        "sampler_signature.maximum_submission_factor must be a positive integer",
    )
    _require(
        isinstance(maximum_quantization_resamples, (int, np.integer))
        and not isinstance(maximum_quantization_resamples, (bool, np.bool_))
        and maximum_quantization_resamples >= 0,
        "sampler_signature.maximum_quantization_resamples must be a nonnegative integer",
    )
    return {
        "passed": True,
        "candidate_policy": candidate_policy,
        "sha256": _canonical_json_sha256(signature),
        "signature": signature,
    }


def _validate_final_training_checkpoint(
    model_checkpoint: Path,
    model_payload: dict[str, Any],
    *,
    expected_steps: int,
    onehot_penalty: float,
) -> dict[str, Any]:
    """Bind the compact ``model.pt`` artifact to the final resumable step.

    The compact model repeats the training journal but omits optimizer/RNG state.
    Requiring exact K/B, config, metadata, and history equality with the final
    step checkpoint prevents an unrelated parameter tensor from being presented
    together with an otherwise valid hardware journal.  The resumable-only
    negative-evidence requirement and sampler signature are validated too.
    """

    _require(expected_steps > 0, "expected_steps must be positive")
    final_step = expected_steps - 1
    step_checkpoint = (
        model_checkpoint.parent
        / "checkpoints"
        / f"step_{final_step:04d}.pt"
    ).resolve()
    _require(
        step_checkpoint.is_file(),
        f"final training checkpoint does not exist: {step_checkpoint}",
    )
    step_payload = torch.load(step_checkpoint, map_location="cpu", weights_only=True)
    _require(isinstance(step_payload, dict), "final step checkpoint is not a mapping")
    recorded_step = _reported_integer(
        step_payload.get("step"), "final step checkpoint step"
    )
    _require(recorded_step == final_step, "final step checkpoint records the wrong step")
    for name in ("K", "B"):
        compact = model_payload.get(name)
        resumable = step_payload.get(name)
        _require(
            isinstance(compact, torch.Tensor) and isinstance(resumable, torch.Tensor),
            f"compact/final checkpoint omits tensor {name}",
        )
        _require(
            compact.dtype == resumable.dtype
            and tuple(compact.shape) == tuple(resumable.shape)
            and torch.equal(compact.cpu(), resumable.cpu()),
            f"compact model tensor {name} differs from the final step checkpoint",
        )
    for name in ("config", "run_metadata", "history"):
        _require(
            _exact_structure_equal(
                model_payload.get(name), step_payload.get(name)
            ),
            f"compact model {name} differs from the final step checkpoint",
        )
    candidate_policy = model_payload["run_metadata"].get(
        "candidate_policy", "blockwise_map"
    )
    expected_negative_evidence = (
        "real-cim-all-returned"
        if candidate_policy == "all_returned"
        else "real-cim"
    )
    _require(
        step_payload.get("required_negative_evidence")
        == expected_negative_evidence,
        "final step checkpoint has the wrong required_negative_evidence",
    )
    sampler_signature = _validate_bound_sampler_signature(
        step_payload.get("sampler_signature"),
        model_payload,
        onehot_penalty=onehot_penalty,
    )
    expected_remote_tasks = sum(
        _reported_integer(
            metric["sampler"].get("tasks"),
            f"history[{index}].sampler.tasks",
        )
        for index, metric in enumerate(model_payload["history"])
    )
    recorded_remote_tasks = _reported_integer(
        step_payload.get("remote_tasks_used"),
        "final step checkpoint remote_tasks_used",
    )
    _require(
        recorded_remote_tasks == expected_remote_tasks,
        "final step checkpoint remote task count differs from the task journal",
    )
    K = np.asarray(model_payload["K"].detach().cpu().numpy())
    B = np.asarray(model_payload["B"].detach().cpu().numpy())
    return {
        "passed": True,
        "final_step": final_step,
        "path": str(step_checkpoint),
        "sha256": _sha256_file(step_checkpoint),
        "K_B_typed_array_sha256": _sha256_arrays(K, B),
        "exact_parameter_match": True,
        "exact_config_match": True,
        "exact_run_metadata_match": True,
        "exact_history_match": True,
        "required_negative_evidence": expected_negative_evidence,
        "exact_required_negative_evidence": True,
        "sampler_signature_validated": sampler_signature["passed"],
        "sampler_signature_sha256": sampler_signature["sha256"],
        "sampler_signature": sampler_signature["signature"],
        "remote_tasks_used": recorded_remote_tasks,
    }


def _integer_like(value: float, name: str, *, tolerance: float = 1e-8) -> int:
    """Return the nearest integer or reject an impossible aggregate statistic."""

    nearest = int(round(value))
    _require(
        math.isclose(value, nearest, abs_tol=tolerance, rel_tol=0.0),
        f"{name} is not compatible with integer observations",
    )
    return nearest


def _reported_integer(value: Any, name: str) -> int:
    """Reject lossy ``int(...)`` coercions in persisted count diagnostics."""

    _require(
        isinstance(value, (int, np.integer)) and not isinstance(value, bool),
        f"{name} is not an integer",
    )
    return int(value)


def _balanced_sum_squares(total: int, parts: int) -> int:
    """Minimum sum of squares of ``parts`` positive integers totalling ``total``."""

    _require(parts >= 0, "sum-square part count is negative")
    if parts == 0:
        _require(total == 0, "zero parts cannot contain a positive total")
        return 0
    _require(total >= parts, "positive integer parts exceed their total")
    quotient, remainder = divmod(total, parts)
    return remainder * (quotient + 1) ** 2 + (parts - remainder) * quotient**2


def _capped_maximum_sum_squares(total: int, parts: int, cap: int) -> int:
    """Maximum sum of squares with positive integer parts bounded by ``cap``."""

    _require(parts >= 0 and cap >= 1, "invalid capped sum-square arguments")
    if parts == 0:
        _require(total == 0, "zero capped parts cannot contain a positive total")
        return 0
    _require(parts <= total <= parts * cap, "capped integer partition is impossible")
    remaining = total - parts
    squares = parts  # Every positive part starts at one.
    for _ in range(parts):
        increment = min(cap - 1, remaining)
        squares += (1 + increment) ** 2 - 1
        remaining -= increment
        if remaining == 0:
            break
    _require(remaining == 0, "capped integer partition left an unassigned total")
    return squares


def _validate_per_block_sampling(
    blocks: Any,
    *,
    returned_rows_per_task: list[int],
    blocks_per_task: list[int],
) -> dict[str, Any]:
    """Validate all per-perturbation Sampling diagnostics and their totals."""

    _require(isinstance(blocks, list), "per_block_sampling is not a list")
    expected_locations = [
        (task_index, block_index)
        for task_index, block_count in enumerate(blocks_per_task)
        for block_index in range(block_count)
    ]
    _require(
        len(blocks) == len(expected_locations),
        "per_block_sampling length differs from submitted perturbation blocks",
    )
    valid_counts: list[int] = []
    invalid_counts: list[int] = []
    returned_counts: list[int] = []
    valid_rates: list[float] = []
    duplicate_rates: list[float] = []
    effective_states: list[float] = []
    maximum_frequencies: list[float] = []
    minimum_energy_hit_rates: list[float] = []
    for position, (block, expected_location) in enumerate(
        zip(blocks, expected_locations)
    ):
        _require(
            isinstance(block, dict),
            f"per_block_sampling[{position}] is not a mapping",
        )
        task_index = _reported_integer(
            block.get("task_index"), f"per_block_sampling[{position}].task_index"
        )
        block_index = _reported_integer(
            block.get("block_in_task"),
            f"per_block_sampling[{position}].block_in_task",
        )
        _require(
            (task_index, block_index) == expected_location,
            f"per_block_sampling[{position}] has the wrong task/block index",
        )
        returned = _reported_integer(
            block.get("returned_rows"),
            f"per_block_sampling[{position}].returned_rows",
        )
        valid = _reported_integer(
            block.get("onehot_valid"),
            f"per_block_sampling[{position}].onehot_valid",
        )
        invalid = _reported_integer(
            block.get("onehot_invalid"),
            f"per_block_sampling[{position}].onehot_invalid",
        )
        _require(
            returned == returned_rows_per_task[task_index] and returned > 0,
            f"per_block_sampling[{position}] returned-row count is inconsistent",
        )
        _require(
            valid >= 0 and invalid >= 0 and valid + invalid == returned,
            f"per_block_sampling[{position}] does not conserve valid/invalid rows",
        )
        valid_rate = _finite_float(
            block.get("onehot_valid_rate"),
            f"per_block_sampling[{position}].onehot_valid_rate",
        )
        _require(
            0.0 <= valid_rate <= 1.0
            and math.isclose(
                valid_rate, valid / returned, abs_tol=1e-12, rel_tol=1e-12
            ),
            f"per_block_sampling[{position}] valid rate disagrees with counts",
        )
        unique_valid = _reported_integer(
            block.get("unique_valid_states"),
            f"per_block_sampling[{position}].unique_valid_states",
        )
        _require(
            (valid == 0 and unique_valid == 0)
            or (valid > 0 and 1 <= unique_valid <= valid),
            f"per_block_sampling[{position}] has an invalid unique-state count",
        )
        duplicate_rate = _finite_float(
            block.get("duplicate_rate"),
            f"per_block_sampling[{position}].duplicate_rate",
        )
        expected_duplicate_rate = 0.0 if valid == 0 else 1.0 - unique_valid / valid
        _require(
            0.0 <= duplicate_rate <= 1.0
            and math.isclose(
                duplicate_rate,
                expected_duplicate_rate,
                abs_tol=1e-12,
                rel_tol=1e-12,
            ),
            f"per_block_sampling[{position}] duplicate rate disagrees with counts",
        )
        maximum_frequency = _finite_float(
            block.get("maximum_state_frequency"),
            f"per_block_sampling[{position}].maximum_state_frequency",
        )
        effective = _finite_float(
            block.get("frequency_effective_states"),
            f"per_block_sampling[{position}].frequency_effective_states",
        )
        if valid == 0:
            _require(
                unique_valid == 0
                and maximum_frequency == 0.0
                and effective == 0.0,
                f"per_block_sampling[{position}] empty-valid statistics are nonzero",
            )
        else:
            _require(
                0.0 < maximum_frequency <= 1.0
                and 1.0 <= effective <= unique_valid,
                f"per_block_sampling[{position}] frequency statistics are out of range",
            )
            maximum_multiplicity = _integer_like(
                maximum_frequency * valid,
                f"per_block_sampling[{position}] maximum state multiplicity",
            )
            minimum_possible_maximum = math.ceil(valid / unique_valid)
            maximum_possible_maximum = valid - unique_valid + 1
            _require(
                minimum_possible_maximum
                <= maximum_multiplicity
                <= maximum_possible_maximum,
                f"per_block_sampling[{position}] maximum frequency is invalid",
            )
            squared_multiplicity_sum = _integer_like(
                valid * valid / effective,
                f"per_block_sampling[{position}] inverse-frequency square sum",
            )
            _require(
                squared_multiplicity_sum % 2 == valid % 2,
                f"per_block_sampling[{position}] effective-state parity is impossible",
            )
            minimum_squares = maximum_multiplicity**2 + _balanced_sum_squares(
                valid - maximum_multiplicity, unique_valid - 1
            )
            maximum_squares = maximum_multiplicity**2 + _capped_maximum_sum_squares(
                valid - maximum_multiplicity,
                unique_valid - 1,
                maximum_multiplicity,
            )
            _require(
                minimum_squares
                <= squared_multiplicity_sum
                <= maximum_squares,
                f"per_block_sampling[{position}] effective-state count is invalid",
            )
        minimum_energy = _finite_float(
            block.get("integer_energy_minimum"),
            f"per_block_sampling[{position}].integer_energy_minimum",
        )
        mean_energy = _finite_float(
            block.get("integer_energy_mean"),
            f"per_block_sampling[{position}].integer_energy_mean",
        )
        standard_deviation = _finite_float(
            block.get("integer_energy_standard_deviation"),
            f"per_block_sampling[{position}].integer_energy_standard_deviation",
            nonnegative=True,
        )
        minimum_energy_integer = _integer_like(
            minimum_energy,
            f"per_block_sampling[{position}] integer energy minimum",
        )
        energy_sum = _integer_like(
            mean_energy * returned,
            f"per_block_sampling[{position}] integer energy sum",
            tolerance=1e-6,
        )
        energy_square_sum = _integer_like(
            (standard_deviation**2 + mean_energy**2) * returned,
            f"per_block_sampling[{position}] integer energy square sum",
            tolerance=1e-4,
        )
        _require(
            energy_square_sum % 2 == energy_sum % 2,
            f"per_block_sampling[{position}] integer energy moments have impossible parity",
        )
        _require(
            mean_energy >= minimum_energy - 1e-12,
            f"per_block_sampling[{position}] mean energy is below its minimum",
        )
        minimum_hit_rate = _finite_float(
            block.get("minimum_energy_hit_rate"),
            f"per_block_sampling[{position}].minimum_energy_hit_rate",
        )
        minimum_hit_count = _integer_like(
            minimum_hit_rate * returned,
            f"per_block_sampling[{position}] minimum-energy hit count",
        )
        unique_energies = _reported_integer(
            block.get("unique_integer_energies"),
            f"per_block_sampling[{position}].unique_integer_energies",
        )
        _require(
            1 <= unique_energies <= returned,
            f"per_block_sampling[{position}] unique-energy count is invalid",
        )
        _require(
            1 <= minimum_hit_count <= returned - unique_energies + 1,
            f"per_block_sampling[{position}] minimum-energy multiplicity is impossible",
        )
        if unique_energies == 1:
            _require(
                minimum_hit_count == returned
                and energy_sum == returned * minimum_energy_integer
                and standard_deviation == 0.0,
                f"per_block_sampling[{position}] one-energy statistics are inconsistent",
            )
        else:
            minimum_possible_sum = (
                returned * minimum_energy_integer
                + (returned - minimum_hit_count)
                + (unique_energies - 1) * (unique_energies - 2) // 2
            )
            _require(
                energy_sum >= minimum_possible_sum and standard_deviation > 0.0,
                f"per_block_sampling[{position}] integer energy statistics are impossible",
            )
        returned_counts.append(returned)
        valid_counts.append(valid)
        invalid_counts.append(invalid)
        valid_rates.append(valid_rate)
        duplicate_rates.append(duplicate_rate)
        effective_states.append(effective)
        maximum_frequencies.append(maximum_frequency)
        minimum_energy_hit_rates.append(minimum_hit_rate)
    return {
        "passed": True,
        "blocks": len(blocks),
        "returned_rows": int(sum(returned_counts)),
        "onehot_valid": int(sum(valid_counts)),
        "onehot_invalid": int(sum(invalid_counts)),
        "onehot_valid_rate_block_unweighted": _distribution(
            np.asarray(valid_rates, dtype=np.float64)
        ),
        "duplicate_rate_block_unweighted": _distribution(
            np.asarray(duplicate_rates, dtype=np.float64)
        ),
        "frequency_effective_states_block_unweighted": _distribution(
            np.asarray(effective_states, dtype=np.float64)
        ),
        "maximum_state_frequency_block_unweighted": _distribution(
            np.asarray(maximum_frequencies, dtype=np.float64)
        ),
        "minimum_energy_hit_rate_block_unweighted": _distribution(
            np.asarray(minimum_energy_hit_rates, dtype=np.float64)
        ),
    }


def _validate_lineage_and_training(
    payload: dict[str, Any], *, expected_steps: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate every lineage field and every recorded hardware task."""

    _require(expected_steps > 0, "expected_steps must be positive")
    metadata = payload.get("run_metadata")
    _require(isinstance(metadata, dict), "checkpoint has no run_metadata lineage")
    required_lineage = {
        "provenance": "real-cim-from-zero",
        "initialization": "all-zero-K-B-and-Adam",
        "positive_dataset": "all-288-valid-4x4-solutions",
        "software_negative_samples": 0,
        "post_cim_gibbs_sweeps": 0,
        "post_cim_local_moves": 0,
        "fallback_backend": None,
        "sudoku_filter_on_negative_states": False,
        "cim_max_spins": 1000,
        "physical_spins_per_block": 65,
        "blocks_per_task": 15,
        "requested_device_profile": "spqc-1000",
        "device_resource_verified_from_platform": False,
        "task_mode": "sampling",
    }
    for key, expected in required_lineage.items():
        _require(
            metadata.get(key) == expected,
            f"lineage mismatch for {key!r}: expected {expected!r}, got {metadata.get(key)!r}",
        )
    negative_phase = metadata.get("negative_phase")
    if negative_phase == "kaiwu-real-cim-factor-perturb-and-map-only":
        candidate_policy = "blockwise_map"
        _require(
            metadata.get("candidate_policy") in (None, "blockwise_map"),
            "historical lineage has inconsistent candidate_policy",
        )
    elif negative_phase == "kaiwu-real-cim-factor-perturbed-all-returned-rows":
        candidate_policy = "all_returned"
        _require(
            metadata.get("candidate_policy") == "all_returned",
            "all-returned lineage lacks candidate_policy",
        )
        cim_sample_number = int(metadata.get("cim_sample_number", -1))
        _require(
            10 <= cim_sample_number <= 2000,
            "all-returned lineage has an invalid cim_sample_number",
        )
    else:
        raise RuntimeError("unknown pure-CIM negative-phase policy")
    run_id = metadata.get("run_id")
    _require(isinstance(run_id, str) and bool(run_id), "lineage has no run_id")

    zero = CRAM4x4(dtype=torch.float64)
    expected_initial_hash = _sha256_arrays(
        zero.K.detach().numpy(), zero.B.detach().numpy()
    )
    _require(
        metadata.get("initial_parameter_sha256") == expected_initial_hash,
        "initial_parameter_sha256 does not identify zero K/B",
    )
    solutions = enumerate_solutions()
    expected_dataset_hash = _sha256_arrays(solutions)
    _require(
        metadata.get("positive_dataset_sha256") == expected_dataset_hash,
        "positive_dataset_sha256 does not identify the enumerated 288-solution corpus",
    )
    _require(
        payload.get("sampler") == "kaiwu-real-cim-only-from-zero",
        "checkpoint sampler is not the pure from-zero real-CIM path",
    )

    config = payload.get("config")
    history = payload.get("history")
    _require(isinstance(config, dict), "checkpoint has no training config")
    _require(isinstance(history, list), "checkpoint history is not a list")
    _require(
        int(config.get("steps", -1)) == expected_steps,
        "training config differs from expected_steps",
    )
    _require(len(history) == expected_steps, "training history is incomplete")
    negative_samples = int(config.get("negative_samples", -1))
    _require(negative_samples > 0, "negative_samples must be positive")
    temperature = _finite_float(config.get("temperature"), "config.temperature")
    learning_rate = _finite_float(
        config.get("learning_rate"), "config.learning_rate"
    )
    l2 = _finite_float(config.get("l2"), "config.l2", nonnegative=True)
    gradient_clip = _finite_float(
        config.get("gradient_clip"), "config.gradient_clip"
    )
    del l2
    _require(temperature > 0.0, "config.temperature must be positive")
    _require(learning_rate > 0.0, "config.learning_rate must be positive")
    _require(gradient_clip > 0.0, "config.gradient_clip must be positive")
    parameter_clip_raw = config.get("parameter_clip")
    if parameter_clip_raw is not None:
        parameter_clip = _finite_float(
            parameter_clip_raw, "config.parameter_clip"
        )
        _require(parameter_clip > 0.0, "config.parameter_clip must be positive")
    training_seconds = _finite_float(payload.get("seconds"), "seconds", nonnegative=True)

    registries: dict[str, set[str]] = {
        "task_names": set(),
        "matrix_hashes": set(),
        "result_hashes": set(),
        "checkpoint_matrix_hashes": set(),
    }
    task_elapsed: list[float] = []
    submitted_spin_dimensions: list[int] = []
    returned_rows: list[int] = []
    matrix_minima: list[int] = []
    matrix_maxima: list[int] = []
    quantization_errors: list[float] = []
    step_tasks: list[int] = []
    step_unique: list[int] = []
    step_valid_rates: list[float] = []
    step_audit: list[dict[str, Any]] = []
    per_block_step_audits: list[dict[str, Any]] = []
    recorded_approximate_boltzmann_flags: list[bool] = []
    submitted_perturbations_total = 0
    candidate_states_total = 0
    onehot_valid_total = 0
    onehot_invalid_total = 0
    negative_samples_used_total = 0
    discarded_valid_total = 0
    cumulative_tasks = 0
    invariant_sampler_config: dict[str, Any] | None = None
    task_journal_for_hash: list[dict[str, Any]] = []
    expected_task_prefix = f"cram4x4_{run_id}_sampling_m1000_"

    for expected_step, metric in enumerate(history):
        _require(isinstance(metric, dict), f"history step {expected_step} is not a mapping")
        _require(int(metric.get("step", -1)) == expected_step, "history steps are missing/reordered")
        for name in (
            "positive_mean_energy",
            "negative_mean_energy",
            "energy_gap_positive_minus_negative",
            "pair_moment_mae",
            "unary_moment_mae",
            "gradient_norm_before_clip",
            "parameter_norm",
            "negative_sudoku_valid_rate",
        ):
            _finite_float(metric.get(name), f"history[{expected_step}].{name}")
        valid_rate = float(metric["negative_sudoku_valid_rate"])
        _require(0.0 <= valid_rate <= 1.0, "negative Sudoku valid rate is outside [0,1]")
        step_valid_rates.append(valid_rate)

        sampler = metric.get("sampler")
        _require(isinstance(sampler, dict), f"step {expected_step} has no sampler evidence")
        sampler_required = {
            "evidence": "real-cim",
            "hardware_generated": True,
            "post_cim_gibbs_sweeps": 0,
            "post_cim_local_moves": 0,
            "invalid_encoding_policy": "reject_and_resubmit",
            "task_mode": "sampling",
            "fill_device_capacity": True,
            "requested_device_profile": "spqc-1000",
            "logical_spins_per_block": 64,
            "physical_spins_per_block": 65,
            "blocks_per_task": 15,
            "gauge_canonicalized": True,
        }
        for key, expected in sampler_required.items():
            _require(
                sampler.get(key) == expected,
                f"step {expected_step} sampler mismatch for {key!r}",
            )
        # These attestations were added with the all-returned producer.  Old
        # blockwise-MAP artifacts predate the fields, while their root lineage
        # still proves the same zero-software / no-Sudoku-filter invariants.
        for key, expected in {
            "software_negative_samples": 0,
            "sudoku_filter_on_negative_states": False,
        }.items():
            if candidate_policy == "all_returned" or key in sampler:
                _require(
                    sampler.get(key) == expected,
                    f"step {expected_step} sampler mismatch for {key!r}",
                )
        approximate_boltzmann_flag = sampler.get("approximate_boltzmann")
        _require(
            isinstance(approximate_boltzmann_flag, bool),
            f"step {expected_step} approximate_boltzmann flag is not boolean",
        )
        # This is preserved only as a producer-side label.  Neither a true flag
        # nor this lineage audit proves a target-temperature Boltzmann law.
        recorded_approximate_boltzmann_flags.append(approximate_boltzmann_flag)
        expected_sampler_name = (
            "kaiwu_factor_perturbed_sampling"
            if candidate_policy == "all_returned"
            else "kaiwu_factor_perturb_and_map"
        )
        _require(
            sampler.get("sampler") == expected_sampler_name,
            f"step {expected_step} sampler name disagrees with lineage policy",
        )
        if "fallback_backend" in sampler:
            _require(
                sampler["fallback_backend"] in (None, "", False),
                f"step {expected_step} records a fallback backend",
            )
        _require(
            int(sampler.get("requested_samples", -1)) == negative_samples,
            f"step {expected_step} requested_samples disagrees with config",
        )
        submitted = int(sampler.get("submitted_perturbations", -1))
        _require(submitted >= 1, "no perturbation block was submitted")
        onehot_rate = _finite_float(
            sampler.get("onehot_valid_rate"),
            f"step {expected_step} onehot_valid_rate",
        )
        _require(0.0 < onehot_rate <= 1.0, "onehot_valid_rate is outside (0,1]")
        current_sampler_config = {
            key: sampler.get(key)
            for key in (
                "matrix_scale",
                "requested_device_profile",
                "task_mode",
                "fill_device_capacity",
                "gauge_canonicalized",
                "physical_spins_per_block",
                "blocks_per_task",
            )
        }
        _finite_float(current_sampler_config["matrix_scale"], "matrix_scale")
        if invariant_sampler_config is None:
            invariant_sampler_config = current_sampler_config
        else:
            _require(
                current_sampler_config == invariant_sampler_config,
                "sampler compilation settings changed between training steps",
            )

        task_names = sampler.get("task_names")
        matrix_hashes = sampler.get("packed_matrix_sha256")
        result_hashes = sampler.get("raw_result_sha256")
        records = sampler.get("backend_task_records")
        block_counts = sampler.get("submitted_blocks_per_task")
        _require(isinstance(task_names, list) and bool(task_names), "step has no task names")
        aligned = (matrix_hashes, result_hashes, records, block_counts)
        _require(
            all(isinstance(value, list) and len(value) == len(task_names) for value in aligned),
            "task journal columns are not aligned",
        )
        _require(int(sampler.get("tasks", -1)) == len(task_names), "step task count disagrees with journal")
        _require(
            int(sampler.get("cumulative_remote_tasks", -1))
            == cumulative_tasks + len(task_names),
            "cumulative remote task count is discontinuous",
        )
        integer_blocks = [int(value) for value in block_counts]
        _require(all(value == 15 for value in integer_blocks), "a 1000-spin training task was not filled with 15 blocks")
        _require(sum(integer_blocks) == submitted, "block counts do not sum to submitted perturbations")

        step_checkpoint_hashes: list[str] = []
        step_returned_rows: list[int] = []
        for shard, (task_name, matrix_hash, result_hash, blocks, record) in enumerate(
            zip(task_names, matrix_hashes, result_hashes, integer_blocks, records)
        ):
            _require(isinstance(task_name, str) and task_name.startswith(expected_task_prefix), "unexpected task namespace")
            match = TASK_SUFFIX_PATTERN.search(task_name)
            _require(match is not None, "task name lacks an auditable step/shard suffix")
            assert match is not None
            _require(int(match.group("step")) == expected_step, "task name records the wrong step")
            _require(int(match.group("shard")) == shard, "task shards are missing/reordered")
            _require(isinstance(matrix_hash, str) and SHA256_PATTERN.fullmatch(matrix_hash) is not None, "invalid matrix SHA-256")
            _require(isinstance(result_hash, str) and SHA256_PATTERN.fullmatch(result_hash) is not None, "invalid result SHA-256")
            _require(match.group("matrix_prefix") == matrix_hash[:12], "task name matrix prefix disagrees with hash")
            _require(isinstance(record, dict), "backend task record is not a mapping")
            record_required = {
                "source": "kaiwu.cim.CIMOptimizer.solve",
                "task_name": task_name,
                "task_mode": "sampling",
                "requested_device_profile": "spqc-1000",
                "max_spins": 1000,
                "submitted_spins": blocks * 65,
                "matrix_sha256": matrix_hash,
                "result_sha256": result_hash,
                "capacity_over_550_verified_by_result": True,
            }
            for key, expected in record_required.items():
                _require(record.get(key) == expected, f"task record mismatch for {key!r}")
            submitted_spins = int(record["submitted_spins"])
            _require(551 <= submitted_spins <= 1000, "task does not verify >550-spin capacity")
            returned_shape = record.get("returned_shape")
            _require(
                isinstance(returned_shape, list)
                and len(returned_shape) == 2
                and int(returned_shape[0]) >= 1
                and int(returned_shape[1]) == submitted_spins,
                "returned result shape disagrees with submitted matrix",
            )
            requested_rows = int(match.group("samples"))
            _require(
                10 <= requested_rows <= 2000,
                "task name records an invalid requested Sampling row count",
            )
            if candidate_policy == "all_returned":
                _require(
                    requested_rows == cim_sample_number,
                    "task-name request differs from lineage cim_sample_number",
                )
            try:
                checkpoint_hashes = checkpoint_matrix_hashes(record)
            except ValueError as error:
                raise RuntimeError("invalid checkpoint matrix-hash evidence") from error
            _require(bool(checkpoint_hashes), "task has no checkpoint matrix hash")
            # The suffix is deterministic in the matrix, so equal matrices may
            # legitimately repeat it across independent task names.
            registries["checkpoint_matrix_hashes"].update(checkpoint_hashes)
            step_checkpoint_hashes.extend(checkpoint_hashes)
            for category, value in (
                ("task_names", task_name),
                ("matrix_hashes", matrix_hash),
                ("result_hashes", result_hash),
            ):
                _require(value not in registries[category], f"duplicate {category}")
                registries[category].add(value)
            elapsed = _finite_float(record.get("elapsed_seconds"), "task elapsed_seconds", nonnegative=True)
            task_elapsed.append(elapsed)
            submitted_spin_dimensions.append(submitted_spins)
            returned_rows.append(int(returned_shape[0]))
            step_returned_rows.append(int(returned_shape[0]))
            matrix_minima.append(int(record.get("matrix_minimum")))
            matrix_maxima.append(int(record.get("matrix_maximum")))
            task_journal_for_hash.append(
                {
                    "step": expected_step,
                    "shard": shard,
                    "task_name": task_name,
                    "matrix_sha256": matrix_hash,
                    "result_sha256": result_hash,
                    "checkpoint_matrix_hashes": list(checkpoint_hashes),
                    "submitted_spins": submitted_spins,
                    "returned_shape": [int(returned_shape[0]), int(returned_shape[1])],
                    "elapsed_seconds": elapsed,
                }
            )

        reported_rows = sampler.get("returned_rows_per_task")
        if reported_rows is not None:
            _require(
                isinstance(reported_rows, list)
                and [int(value) for value in reported_rows] == step_returned_rows,
                "returned_rows_per_task differs from the task journal",
            )

        if candidate_policy == "all_returned":
            _require(
                all(rows > 0 for rows in step_returned_rows),
                "a Kaiwu task returned no Sampling rows",
            )
            _require(
                sampler.get("candidate_policy") == "all_returned",
                "all-returned sampler lacks candidate_policy",
            )
            _require(
                sampler.get("all_returned_samples_used") is True,
                "all-returned sampler lacks complete-retention attestation",
            )
            candidate_count = int(sampler.get("candidate_states_before_onehot", -1))
            expected_candidate_count = sum(
                rows * blocks
                for rows, blocks in zip(step_returned_rows, integer_blocks)
            )
            _require(
                candidate_count == expected_candidate_count,
                "candidate count is not rows * blocks for every returned task",
            )
            valid_count = int(sampler.get("onehot_valid_candidates", -1))
            invalid_count = int(sampler.get("onehot_invalid_candidates", -1))
            samples_used = int(sampler.get("returned_samples", -1))
            discarded_valid = int(sampler.get("discarded_valid_candidates", -1))
            _require(
                valid_count + invalid_count == candidate_count,
                "valid/invalid counts do not conserve returned candidates",
            )
            _require(valid_count >= negative_samples, "insufficient valid returned rows")
            _require(
                samples_used == valid_count,
                "not every valid returned row entered the negative batch",
            )
            _require(discarded_valid == 0, "a valid returned row was discarded")
            _require(
                math.isclose(
                    onehot_rate,
                    valid_count / candidate_count,
                    abs_tol=1e-12,
                    rel_tol=1e-12,
                ),
                "onehot_valid_rate disagrees with candidate counts",
            )
            _require(
                int(metric.get("negative_samples_requested_minimum", -1))
                == negative_samples,
                "metric requested minimum differs from config",
            )
            _require(
                int(metric.get("negative_samples_used", -1)) == samples_used,
                "metric sample count differs from all-returned sampler",
            )
            _require(
                int(sampler.get("independent_factor_perturbations", -1))
                == submitted,
                "independent perturbation count differs from submitted blocks",
            )
            per_block_audit = _validate_per_block_sampling(
                sampler.get("per_block_sampling"),
                returned_rows_per_task=step_returned_rows,
                blocks_per_task=integer_blocks,
            )
            _require(
                per_block_audit["returned_rows"] == candidate_count,
                "per-block returned rows do not sum to the candidate count",
            )
            _require(
                per_block_audit["onehot_valid"] == valid_count,
                "per-block valid rows do not sum to the aggregate valid count",
            )
            _require(
                per_block_audit["onehot_invalid"] == invalid_count,
                "per-block invalid rows do not sum to the aggregate invalid count",
            )
            per_block_audit["step"] = expected_step
            per_block_step_audits.append(per_block_audit)
        else:
            _require(
                sampler.get("candidate_policy") in (None, "blockwise_map"),
                "historical sampler records an incompatible candidate policy",
            )
            _require(
                submitted >= negative_samples,
                "submitted fewer MAP perturbations than requested",
            )
            valid_count_float = onehot_rate * submitted
            valid_count = int(round(valid_count_float))
            _require(
                math.isclose(
                    valid_count_float, valid_count, abs_tol=1e-8, rel_tol=0.0
                ),
                "onehot_valid_rate does not encode an integer MAP count",
            )
            _require(
                valid_count >= negative_samples,
                "insufficient valid one-hot MAP states",
            )
            candidate_count = submitted
            invalid_count = candidate_count - valid_count
            samples_used = int(sampler.get("returned_samples", negative_samples))
            _require(
                samples_used == negative_samples,
                "historical MAP sampler returned an unexpected batch size",
            )
            discarded_valid = valid_count - samples_used

        unique_states = int(metric.get("negative_unique_states", -1))
        _require(
            1 <= unique_states <= samples_used,
            "negative unique-state count is invalid",
        )
        step_unique.append(unique_states)
        if "unique_states" in sampler:
            _require(
                int(sampler["unique_states"]) == unique_states,
                "sampler and metric unique-state counts differ",
            )

        quantization_error = _finite_float(
            sampler.get("maximum_quantization_error"),
            f"step {expected_step} maximum_quantization_error",
            nonnegative=True,
        )
        quantization_errors.append(quantization_error)
        cumulative_tasks += len(task_names)
        step_tasks.append(len(task_names))
        submitted_perturbations_total += submitted
        candidate_states_total += candidate_count
        onehot_valid_total += valid_count
        onehot_invalid_total += invalid_count
        negative_samples_used_total += samples_used
        discarded_valid_total += discarded_valid
        step_audit.append(
            {
                "step": expected_step,
                "tasks": len(task_names),
                "cumulative_tasks": cumulative_tasks,
                "candidate_policy": candidate_policy,
                "requested_negative_states_minimum": negative_samples,
                "submitted_perturbations": submitted,
                "candidate_states_before_onehot": candidate_count,
                "onehot_valid_candidates": valid_count,
                "onehot_invalid_candidates": invalid_count,
                "onehot_valid_rate": onehot_rate,
                "accepted_negative_states": samples_used,
                "discarded_valid_candidates": discarded_valid,
                "all_valid_returned_rows_used": (
                    candidate_policy == "all_returned" and discarded_valid == 0
                ),
                "unique_negative_states": unique_states,
                "negative_sudoku_valid_rate": valid_rate,
                "checkpoint_matrix_hash_count": len(step_checkpoint_hashes),
                # Deprecated compatibility count; no platform IDs were captured.
                "platform_task_count": len(step_checkpoint_hashes),
            }
        )

    _require(cumulative_tasks > 0, "training history contains no CIM task")
    _require(len(registries["task_names"]) == cumulative_tasks, "task registry is incomplete")
    _require(len(registries["matrix_hashes"]) == cumulative_tasks, "matrix registry is incomplete")
    _require(len(registries["result_hashes"]) == cumulative_tasks, "result registry is incomplete")
    _require(all(value == 975 for value in submitted_spin_dimensions), "not every task used 975 spins")
    _require(
        onehot_valid_total >= expected_steps * negative_samples,
        "valid one-hot candidates cannot cover training",
    )
    if candidate_policy == "all_returned":
        _require(
            discarded_valid_total == 0
            and negative_samples_used_total == onehot_valid_total,
            "all-returned run did not use every valid returned row",
        )

    lineage_audit = {
        "passed": True,
        "expected_steps": expected_steps,
        "completed_steps": len(history),
        "provenance": metadata["provenance"],
        "run_id": run_id,
        "initialization": metadata["initialization"],
        "initial_parameter_sha256": expected_initial_hash,
        "positive_dataset": metadata["positive_dataset"],
        "positive_dataset_sha256": expected_dataset_hash,
        "negative_phase": metadata["negative_phase"],
        "candidate_policy": candidate_policy,
        "software_negative_samples": 0,
        "post_cim_gibbs_sweeps": 0,
        "post_cim_local_moves": 0,
        "fallback_backend": None,
        "sudoku_filter_on_negative_states": False,
        "real_cim_task_journal_complete": True,
        "all_task_records_from_kaiwu_cim_optimizer_solve": True,
        "all_submissions_above_550_spins": True,
        "requested_device_profile": metadata["requested_device_profile"],
        "exact_platform_resource_label_verified": metadata[
            "device_resource_verified_from_platform"
        ],
        "all_return_shapes_match_submissions": True,
        "all_valid_returned_rows_used": (
            candidate_policy == "all_returned" and discarded_valid_total == 0
        ),
        "boltzmann_distribution_validated": False,
        "method_qualification": (
            "A producer-side approximate_boltzmann flag is provenance only. "
            "This audit does not prove an exact or target-temperature Boltzmann "
            "distribution. In all_returned mode, many CIM rows share each factor "
            "perturbation and are not independent factor perturbations."
        ),
    }
    task_elapsed_array = np.asarray(task_elapsed, dtype=np.float64)
    training_audit = {
        "config": config,
        "wall_seconds_recorded_by_training": training_seconds,
        "steps": expected_steps,
        "requested_negative_states_minimum": expected_steps * negative_samples,
        "accepted_negative_states": negative_samples_used_total,
        "submitted_perturbations": submitted_perturbations_total,
        "independent_factor_perturbation_blocks": submitted_perturbations_total,
        "candidate_states_before_onehot": candidate_states_total,
        "sampling_rows_across_perturbation_blocks": candidate_states_total,
        "onehot_valid_candidates": onehot_valid_total,
        "onehot_invalid_candidates": onehot_invalid_total,
        "discarded_valid_candidates": discarded_valid_total,
        "all_valid_returned_rows_used": (
            candidate_policy == "all_returned" and discarded_valid_total == 0
        ),
        "recorded_approximate_boltzmann_flags": sorted(
            set(recorded_approximate_boltzmann_flags)
        ),
        "boltzmann_distribution_validated": False,
        "sampling_estimator_qualification": (
            (
                "All one-hot-valid returned rows are pooled with multiplicity. "
                "Rows inside one block share a single factor perturbation; raw "
                "row count is therefore distinct from independent perturbation "
                "count."
            )
            if candidate_policy == "all_returned"
            else (
                "Historical blockwise_map retains one selected candidate per "
                "factor perturbation and is not an all-returned frequency estimator."
            )
        ),
        "aggregate_onehot_valid_rate": float(
            onehot_valid_total / candidate_states_total
        ),
        "real_cim_tasks": cumulative_tasks,
        "task_counts_by_step": step_tasks,
        "task_count_distribution": _distribution(np.asarray(step_tasks, dtype=np.float64)),
        "task_elapsed_seconds": _distribution(task_elapsed_array),
        "task_elapsed_seconds_sum": float(task_elapsed_array.sum()),
        "returned_cim_spin_rows": int(sum(returned_rows)),
        "submitted_spin_dimensions": sorted(set(submitted_spin_dimensions)),
        "matrix_integer_minimum": int(min(matrix_minima)),
        "matrix_integer_maximum": int(max(matrix_maxima)),
        "maximum_quantization_error": float(max(quantization_errors)),
        "negative_unique_states_per_step": _distribution(np.asarray(step_unique, dtype=np.float64)),
        "negative_sudoku_valid_rate_per_step": _distribution(np.asarray(step_valid_rates, dtype=np.float64)),
        "unique_task_names": len(registries["task_names"]),
        "unique_matrix_hashes": len(registries["matrix_hashes"]),
        "unique_result_hashes": len(registries["result_hashes"]),
        "unique_checkpoint_matrix_hashes": len(
            registries["checkpoint_matrix_hashes"]
        ),
        # Deprecated compatibility alias; these values are matrix MD5s.
        "unique_platform_task_ids": len(registries["checkpoint_matrix_hashes"]),
        "task_journal_sha256": _canonical_json_sha256(task_journal_for_hash),
        "first_task_name": task_journal_for_hash[0]["task_name"],
        "last_task_name": task_journal_for_hash[-1]["task_name"],
        "step_audit": step_audit,
        "per_block_sampling_audit_by_step": per_block_step_audits,
    }
    return lineage_audit, training_audit


def _model_diagnostics(
    model: CRAM4x4,
    *,
    random_states: int,
    random_seed: int,
    temperature: float,
    parameter_clip: float | None,
) -> dict[str, Any]:
    _require(random_states == 100_000, "final-model audit requires exactly 100000 random boards")
    _require(
        np.isfinite(temperature) and temperature > 0.0,
        "model-audit temperature must be finite and positive",
    )
    if parameter_clip is not None:
        _require(
            np.isfinite(parameter_clip) and parameter_clip > 0.0,
            "model-audit parameter clip must be finite and positive",
        )
    energy = model.to_categorical()
    solutions = enumerate_solutions()
    _require(solutions.shape == (288, 16), "solution enumeration is not (288,16)")
    legal_energy = np.asarray(energy.evaluate(solutions), dtype=np.float64)

    conditional_margins = np.empty(288 * 16, dtype=np.float64)
    conditional_correct = np.empty(288 * 16, dtype=bool)
    conditional_nll = np.empty(288 * 16, dtype=np.float64)
    corruption_boards = np.empty((288 * 16 * 3, 16), dtype=np.int64)
    corruption_source_energy = np.empty(288 * 16 * 3, dtype=np.float64)
    conditional_index = 0
    corruption_index = 0
    for solution_index, (solution, source_energy) in enumerate(zip(solutions, legal_energy)):
        fields = energy.fields(solution)
        for cell in range(N_CELLS):
            correct_value = int(solution[cell])
            alternatives = np.delete(fields[cell], correct_value)
            conditional_margins[conditional_index] = float(
                alternatives.min() - fields[cell, correct_value]
            )
            conditional_correct[conditional_index] = (
                int(np.argmin(fields[cell])) == correct_value
            )
            conditional_nll[conditional_index] = _conditional_nll(
                fields[cell], correct_value, temperature
            )
            conditional_index += 1
            for value in range(N_VALUES):
                if value == correct_value:
                    continue
                corruption_boards[corruption_index] = solution
                corruption_boards[corruption_index, cell] = value
                corruption_source_energy[corruption_index] = source_energy
                corruption_index += 1
    _require(conditional_index == 4608, "conditional audit did not produce 4608 cases")
    _require(corruption_index == 13824, "corruption audit did not produce 13824 cases")
    corrupted_energy = np.asarray(energy.evaluate(corruption_boards), dtype=np.float64)
    corruption_delta = corrupted_energy - corruption_source_energy

    rng = np.random.default_rng(random_seed)
    random_boards = rng.integers(
        0, N_VALUES, size=(random_states, N_CELLS), dtype=np.int64
    )
    random_energy = np.asarray(energy.evaluate(random_boards), dtype=np.float64)
    grids = random_boards.reshape(-1, 4, 4)
    digits = np.arange(4, dtype=np.int64)
    rows_valid = np.all(np.sort(grids, axis=2) == digits, axis=(1, 2))
    columns_valid = np.all(
        np.sort(np.swapaxes(grids, 1, 2), axis=2) == digits,
        axis=(1, 2),
    )
    boxes = grids.reshape(-1, 2, 2, 2, 2).transpose(0, 1, 3, 2, 4).reshape(-1, 4, 4)
    boxes_valid = np.all(np.sort(boxes, axis=2) == digits, axis=(1, 2))
    random_valid = rows_valid & columns_valid & boxes_valid

    K = model.K.detach().cpu().numpy()
    B = model.B.detach().cpu().numpy()
    parameter_values = np.concatenate((K.reshape(-1), B.reshape(-1)))
    parameter_clip_hits = (
        None
        if parameter_clip is None
        else int(np.count_nonzero(np.abs(parameter_values) >= parameter_clip))
    )
    return {
        "parameters": {
            "count": int(model.parameter_count),
            "K_shape": list(K.shape),
            "B_shape": list(B.shape),
            "dtype": str(K.dtype),
            "l2_norm": float(np.linalg.norm(parameter_values)),
            "minimum": float(parameter_values.min()),
            "maximum": float(parameter_values.max()),
            "configured_clip": parameter_clip,
            "values_at_or_beyond_configured_clip": parameter_clip_hits,
            "K_B_typed_array_sha256": _sha256_arrays(K, B),
        },
        "legal_terminal_boards": {
            "count": 288,
            "solution_corpus_typed_array_sha256": _sha256_arrays(solutions),
            "energy_distribution": _distribution(legal_energy),
            "energies_in_enumeration_order": legal_energy.tolist(),
        },
        "single_cell_conditionals": {
            "count": 4608,
            "argmin_top1_correct": int(conditional_correct.sum()),
            "argmin_top1_incorrect": int((~conditional_correct).sum()),
            "argmin_top1_accuracy": float(conditional_correct.mean()),
            "temperature": temperature,
            "mean_pseudolikelihood_nll": float(conditional_nll.mean()),
            "pseudolikelihood_nll_distribution": _distribution(conditional_nll),
            "correct_is_strict_minimum_count": int(np.count_nonzero(conditional_margins > 0.0)),
            "correct_is_strict_minimum_rate": float(np.mean(conditional_margins > 0.0)),
            "correct_is_a_minimum_count": int(np.count_nonzero(conditional_margins >= 0.0)),
            "correct_is_a_minimum_rate": float(np.mean(conditional_margins >= 0.0)),
            "correct_is_tied_minimum_count": int(np.count_nonzero(conditional_margins == 0.0)),
            "correct_is_tied_minimum_rate": float(np.mean(conditional_margins == 0.0)),
            "argmin_tie_qualification": (
                "argmin_top1 uses NumPy's first-index tie break; strict-minimum "
                "rate is the tie-independent ranking metric"
            ),
            "margin_distribution": _distribution(conditional_margins),
        },
        "single_cell_corruptions": {
            "count": 13824,
            "above_source_count": int(np.count_nonzero(corruption_delta > 0.0)),
            "above_source_rate": float(np.mean(corruption_delta > 0.0)),
            "at_or_above_source_count": int(np.count_nonzero(corruption_delta >= 0.0)),
            "at_or_above_source_rate": float(np.mean(corruption_delta >= 0.0)),
            "source_energy_distribution": _distribution(corruption_source_energy),
            "corrupted_energy_distribution": _distribution(corrupted_energy),
            "energy_delta_corrupt_minus_source": _distribution(corruption_delta),
            "corruption_boards_typed_array_sha256": _sha256_arrays(corruption_boards),
        },
        "random_board_audit": {
            "seed": random_seed,
            "count": random_states,
            "boards_typed_array_sha256": _sha256_arrays(random_boards),
            "energy_distribution": _distribution(random_energy),
            "valid_sudoku_count": int(random_valid.sum()),
            "valid_sudoku_rate": float(random_valid.mean()),
            "at_or_below_minimum_legal_energy_count": int(
                np.count_nonzero(random_energy <= legal_energy.min())
            ),
            "at_or_below_minimum_legal_energy_rate": float(
                np.mean(random_energy <= legal_energy.min())
            ),
            "at_or_below_maximum_legal_energy_count": int(
                np.count_nonzero(random_energy <= legal_energy.max())
            ),
            "at_or_below_maximum_legal_energy_rate": float(
                np.mean(random_energy <= legal_energy.max())
            ),
        },
    }


def _error_metrics(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    difference = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    _require(difference.size > 0 and np.isfinite(difference).all(), "mapping error is empty/non-finite")
    return {
        "maximum_absolute_error": float(np.max(np.abs(difference))),
        "root_mean_square_error": float(np.sqrt(np.mean(difference**2))),
        "mean_signed_error": float(np.mean(difference)),
    }


def _mapping_diagnostics(
    model: CRAM4x4,
    *,
    trials: int,
    seed: int,
    onehot_penalty: float,
) -> dict[str, Any]:
    _require(trials > 0, "mapping trials must be positive")
    _require(np.isfinite(onehot_penalty) and onehot_penalty > 0.0, "onehot penalty must be positive")
    rng = np.random.default_rng(seed)
    categorical = model.to_categorical()
    qubo = categorical_to_qubo(categorical, onehot_penalty=onehot_penalty)
    ising = qubo_to_ising(qubo)
    reference = compile_reference_matrix(ising)

    legal_boards = enumerate_solutions()
    legal_binary = encode_onehot(legal_boards, N_VALUES)
    legal_spins = binary_to_spins(legal_binary)
    legal_raw = np.concatenate(
        (legal_spins, np.ones((len(legal_spins), 1), dtype=np.int8)), axis=1
    )
    legal_categorical = np.asarray(categorical.evaluate(legal_boards), dtype=np.float64)
    legal_qubo = np.asarray(qubo.energy(legal_binary), dtype=np.float64)
    legal_ising = np.asarray(ising.energy(legal_spins), dtype=np.float64)
    legal_reference = np.asarray(matrix_energy(legal_raw, reference), dtype=np.float64) + ising.offset

    random_boards = rng.integers(0, N_VALUES, size=(trials, N_CELLS), dtype=np.int64)
    random_onehot = encode_onehot(random_boards, N_VALUES)
    random_onehot_spins = binary_to_spins(random_onehot)
    random_categorical = np.asarray(categorical.evaluate(random_boards), dtype=np.float64)
    random_qubo = np.asarray(qubo.energy(random_onehot), dtype=np.float64)
    random_ising = np.asarray(ising.energy(random_onehot_spins), dtype=np.float64)

    arbitrary_binary = rng.integers(0, 2, size=(trials, 64), dtype=np.int8)
    arbitrary_spins = binary_to_spins(arbitrary_binary)
    arbitrary_qubo = np.asarray(qubo.energy(arbitrary_binary), dtype=np.float64)
    arbitrary_ising = np.asarray(ising.energy(arbitrary_spins), dtype=np.float64)
    arbitrary_raw = np.concatenate(
        (arbitrary_spins, np.ones((trials, 1), dtype=np.int8)), axis=1
    )
    arbitrary_reference = (
        np.asarray(matrix_energy(arbitrary_raw, reference), dtype=np.float64)
        + ising.offset
    )
    flipped_reference = (
        np.asarray(matrix_energy(-arbitrary_raw, reference), dtype=np.float64)
        + ising.offset
    )
    return {
        "seed": seed,
        "trials": trials,
        "onehot_penalty": onehot_penalty,
        "logical_bits": int(qubo.n_bits),
        "reference_matrix_spins": int(reference.shape[0]),
        "random_boards_typed_array_sha256": _sha256_arrays(random_boards),
        "arbitrary_binary_typed_array_sha256": _sha256_arrays(arbitrary_binary),
        "errors": {
            "categorical_vs_qubo_288_legal_onehot": _error_metrics(legal_categorical, legal_qubo),
            "qubo_vs_ising_288_legal_onehot": _error_metrics(legal_qubo, legal_ising),
            "ising_vs_reference_288_legal_onehot": _error_metrics(legal_ising, legal_reference),
            "categorical_vs_qubo_random_onehot": _error_metrics(random_categorical, random_qubo),
            "qubo_vs_ising_random_onehot": _error_metrics(random_qubo, random_ising),
            "qubo_vs_ising_arbitrary_binary": _error_metrics(arbitrary_qubo, arbitrary_ising),
            "ising_vs_reference_arbitrary_binary": _error_metrics(arbitrary_ising, arbitrary_reference),
            "reference_global_spin_flip": _error_metrics(arbitrary_reference, flipped_reference),
        },
    }


def _write_json(path: Path, payload: dict[str, Any], *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {path}; pass --overwrite explicitly")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="final pure-CIM model.pt")
    parser.add_argument("--output", type=Path, required=True, help="destination audit JSON")
    parser.add_argument("--expected-steps", type=int, default=20)
    parser.add_argument("--random-states", type=int, default=100_000)
    parser.add_argument("--random-seed", type=int, default=9917)
    parser.add_argument("--mapping-trials", type=int, default=2_000)
    parser.add_argument("--mapping-seed", type=int, default=8128)
    parser.add_argument("--onehot-penalty", type=float, default=8.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint}")
    model, payload = _load_model(checkpoint)
    lineage, training = _validate_lineage_and_training(
        payload, expected_steps=args.expected_steps
    )
    final_checkpoint_binding = _validate_final_training_checkpoint(
        checkpoint,
        payload,
        expected_steps=args.expected_steps,
        onehot_penalty=args.onehot_penalty,
    )
    config = payload["config"]
    parameter_clip_raw = config.get("parameter_clip")
    parameter_clip = (
        None if parameter_clip_raw is None else float(parameter_clip_raw)
    )
    diagnostics = _model_diagnostics(
        model,
        random_states=args.random_states,
        random_seed=args.random_seed,
        temperature=float(config["temperature"]),
        parameter_clip=parameter_clip,
    )
    mapping = _mapping_diagnostics(
        model,
        trials=args.mapping_trials,
        seed=args.mapping_seed,
        onehot_penalty=args.onehot_penalty,
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "audit_type": "offline-pure-cim-final-model",
        "offline_only": True,
        "remote_tasks_submitted_by_audit": 0,
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": _sha256_file(checkpoint),
        },
        "final_training_checkpoint_binding": final_checkpoint_binding,
        "lineage_audit": lineage,
        "training_audit": training,
        "model_audit": diagnostics,
        "energy_mapping_audit": mapping,
    }
    _write_json(args.output.resolve(), report, overwrite=args.overwrite)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "checkpoint_sha256": report["checkpoint"]["sha256"],
                "lineage_passed": lineage["passed"],
                "candidate_policy": lineage["candidate_policy"],
                "all_valid_returned_rows_used": lineage[
                    "all_valid_returned_rows_used"
                ],
                "final_training_checkpoint_bound": final_checkpoint_binding[
                    "passed"
                ],
                "steps": lineage["completed_steps"],
                "real_cim_tasks": training["real_cim_tasks"],
                "accepted_negative_states": training["accepted_negative_states"],
                "conditional_top1_accuracy": diagnostics["single_cell_conditionals"]["argmin_top1_accuracy"],
                "corruption_above_source_rate": diagnostics["single_cell_corruptions"]["above_source_rate"],
                "random_at_or_below_max_legal_rate": diagnostics["random_board_audit"]["at_or_below_maximum_legal_energy_rate"],
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
from cram4x4_cim.sudoku import N_CELLS, N_VALUES, enumerate_solutions


SCHEMA_VERSION = 1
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
    for name in (
        "temperature",
        "learning_rate",
        "l2",
        "gradient_clip",
        "parameter_clip",
    ):
        _finite_float(config.get(name), f"config.{name}", nonnegative=True)
    training_seconds = _finite_float(payload.get("seconds"), "seconds", nonnegative=True)

    registries: dict[str, set[str]] = {
        "task_names": set(),
        "matrix_hashes": set(),
        "result_hashes": set(),
        "platform_task_ids": set(),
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
            "approximate_boltzmann": True,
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

        step_platform_ids: list[str] = []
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
            _require(int(returned_shape[0]) == int(match.group("samples")), "returned rows disagree with task-name sample count")
            platform_ids = record.get("platform_task_ids_from_checkpoint")
            _require(isinstance(platform_ids, list) and bool(platform_ids), "task has no platform task ID")
            for platform_id in platform_ids:
                _require(isinstance(platform_id, str) and bool(platform_id.strip()), "platform task ID is empty")
                _require(platform_id not in registries["platform_task_ids"], "duplicate platform task ID")
                registries["platform_task_ids"].add(platform_id)
                step_platform_ids.append(platform_id)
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
                    "platform_task_ids": list(platform_ids),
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
                "platform_task_count": len(step_platform_ids),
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
        "unique_platform_task_ids": len(registries["platform_task_ids"]),
        "task_journal_sha256": _canonical_json_sha256(task_journal_for_hash),
        "first_task_name": task_journal_for_hash[0]["task_name"],
        "last_task_name": task_journal_for_hash[-1]["task_name"],
        "step_audit": step_audit,
    }
    return lineage_audit, training_audit


def _model_diagnostics(
    model: CRAM4x4, *, random_states: int, random_seed: int
) -> dict[str, Any]:
    _require(random_states == 100_000, "final-model audit requires exactly 100000 random boards")
    energy = model.to_categorical()
    solutions = enumerate_solutions()
    _require(solutions.shape == (288, 16), "solution enumeration is not (288,16)")
    legal_energy = np.asarray(energy.evaluate(solutions), dtype=np.float64)

    conditional_margins = np.empty(288 * 16, dtype=np.float64)
    conditional_correct = np.empty(288 * 16, dtype=bool)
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
    return {
        "parameters": {
            "count": int(model.parameter_count),
            "K_shape": list(K.shape),
            "B_shape": list(B.shape),
            "dtype": str(K.dtype),
            "l2_norm": float(np.linalg.norm(parameter_values)),
            "minimum": float(parameter_values.min()),
            "maximum": float(parameter_values.max()),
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
            "correct_is_strict_minimum_count": int(np.count_nonzero(conditional_margins > 0.0)),
            "correct_is_strict_minimum_rate": float(np.mean(conditional_margins > 0.0)),
            "correct_is_a_minimum_count": int(np.count_nonzero(conditional_margins >= 0.0)),
            "correct_is_a_minimum_rate": float(np.mean(conditional_margins >= 0.0)),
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
    diagnostics = _model_diagnostics(
        model,
        random_states=args.random_states,
        random_seed=args.random_seed,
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

#!/usr/bin/env python3
"""Run 4x4 conditional inference using only the real Kaiwu CIM backend.

The learned checkpoint must come from the fail-closed, from-zero real-CIM
training path.  Candidate generation is exclusively Kaiwu factor perturb-and-
MAP: this script imports no Gibbs search, simulator, annealer, local repair, or
fallback backend.  Sudoku rules are used only to construct a fixed unique-
solution suite and to report diagnostics after CIM decoding.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import secrets
import time
from typing import Any

import numpy as np
import torch

from cram4x4_cim.energy import CRAM4x4
from cram4x4_cim.inference import solve_conditionally
from cram4x4_cim.kaiwu_backend import (
    KaiwuBackend,
    KaiwuPerturbAndMapSampler,
    checkpoint_matrix_hashes,
)
from cram4x4_cim.sudoku import (
    N_CELLS,
    N_VALUES,
    enumerate_solutions,
    is_valid_solution,
    solutions_matching,
)


SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
TASK_SUFFIX_PATTERN = re.compile(
    r"_s(?P<step>\d{4,})_p(?P<shard>\d{4,})_n(?P<samples>\d+)_"
    r"(?P<matrix_prefix>[0-9a-f]{12})$"
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _jsonable(value: Any) -> Any:
    """Convert NumPy/path values while rejecting non-finite report numbers."""

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            _jsonable(payload),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compact_board(board: np.ndarray) -> str:
    values = np.asarray(board, dtype=np.int64).reshape(-1)
    if values.shape != (N_CELLS,):
        raise ValueError("board must contain 16 cells")
    return "".join("." if value < 0 else str(int(value) + 1) for value in values)


def _prepare_new_output(output: Path) -> None:
    """Create or reuse an empty directory, but never mix two experiment runs."""

    if output.exists() and not output.is_dir():
        raise ValueError(f"output exists but is not a directory: {output}")
    if output.exists() and any(output.iterdir()):
        raise ValueError(
            f"refusing to mix evidence in nonempty directory {output}; "
            "choose a new --output"
        )
    output.mkdir(parents=True, exist_ok=True)


def _require_resume_output(output: Path) -> None:
    if not output.is_dir():
        raise ValueError(f"--resume requires an existing output directory: {output}")
    if (output / "results.json").exists():
        raise ValueError("the inference run is already complete; refusing --resume")
    for name in ("run_manifest.json", "progress.json"):
        if not (output / name).is_file():
            raise ValueError(f"--resume requires {output / name}")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read valid JSON from {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _new_evidence_registry() -> dict[str, set[str]]:
    return {
        "task_names": set(),
        "matrix_hashes": set(),
        "result_hashes": set(),
        "checkpoint_matrix_hashes": set(),
    }


def _register_unique(
    registry: dict[str, set[str]], category: str, value: str
) -> None:
    if value in registry[category]:
        raise RuntimeError(f"duplicate {category[:-1].replace('_', ' ')}: {value}")
    registry[category].add(value)


def _validate_task_diagnostics(
    diagnostics: dict[str, Any],
    *,
    expected_profile: str,
    expected_max_spins: int,
    expected_step: int,
    expected_requested_samples: int,
    expected_inner_sample_number: int | None,
    expected_physical_spins: int,
    expected_blocks_per_task: int,
    previous_cumulative_tasks: int,
    registry: dict[str, set[str]],
    expected_candidate_policy: str = "blockwise_map",
) -> dict[str, Any]:
    """Fail closed unless every state has aligned real-Kaiwu task evidence."""

    if diagnostics.get("evidence") != "real-cim":
        raise RuntimeError("sampler evidence is not 'real-cim'")
    if diagnostics.get("hardware_generated") is not True:
        raise RuntimeError("sampler output is not marked hardware-generated")
    sampler_name = diagnostics.get("sampler")
    sampler_policy = {
        "kaiwu_factor_perturb_and_map": "blockwise_map",
        "kaiwu_factor_perturbed_sampling": "all_returned",
    }.get(sampler_name)
    if sampler_policy is None:
        raise RuntimeError("unexpected CIM sampler")
    if expected_candidate_policy not in {"blockwise_map", "all_returned"}:
        raise RuntimeError("auditor received an unknown candidate policy")
    if sampler_policy != expected_candidate_policy:
        raise RuntimeError("CIM candidate policy differs from the reviewed configuration")
    if diagnostics.get("task_mode") != "sampling":
        raise RuntimeError("pure-CIM inference requires Kaiwu Sampling mode")
    if diagnostics.get("requested_device_profile") != expected_profile:
        raise RuntimeError("CIM device profile differs from the reviewed configuration")
    if int(diagnostics.get("post_cim_gibbs_sweeps", -1)) != 0:
        raise RuntimeError("post-CIM Gibbs correction is forbidden")
    if int(diagnostics.get("post_cim_local_moves", -1)) != 0:
        raise RuntimeError("post-CIM local search is forbidden")
    # Historical training diagnostics predate a fallback_backend field.  The
    # root training lineage is checked separately; for live inference the exact
    # KaiwuBackend type is enforced by main().  If a field is present here it
    # still must explicitly say that no fallback was used.
    if "fallback_backend" in diagnostics and diagnostics["fallback_backend"] not in (
        None,
        "",
        False,
    ):
        raise RuntimeError("a fallback backend was recorded")
    if diagnostics.get("invalid_encoding_policy") != "reject_and_resubmit":
        raise RuntimeError("unexpected invalid one-hot encoding policy")
    if diagnostics.get("fill_device_capacity") is not True:
        raise RuntimeError("reviewed pure-CIM runs must fill the selected capacity")
    if diagnostics.get("gauge_canonicalized") is not True:
        raise RuntimeError("reviewed pure-CIM runs require canonicalized gauge")
    if diagnostics.get("approximate_boltzmann") is not True:
        raise RuntimeError("factor perturb-and-MAP approximation flag is missing")

    requested_samples = int(diagnostics.get("requested_samples", -1))
    submitted = int(diagnostics.get("submitted_perturbations", -1))
    if requested_samples != expected_requested_samples:
        raise RuntimeError("sampler requested_samples differs from experiment config")
    if submitted < 1:
        raise RuntimeError("no perturbation block was submitted")
    valid_rate = float(diagnostics.get("onehot_valid_rate", float("nan")))
    if not np.isfinite(valid_rate) or not 0.0 < valid_rate <= 1.0:
        raise RuntimeError("onehot_valid_rate must be finite and in (0, 1]")

    physical_spins = int(diagnostics.get("physical_spins_per_block", -1))
    logical_spins = int(diagnostics.get("logical_spins_per_block", -1))
    blocks_per_task = int(diagnostics.get("blocks_per_task", -1))
    if physical_spins != expected_physical_spins or logical_spins != physical_spins - 1:
        raise RuntimeError("logical/physical spins per block differ from compilation")
    if blocks_per_task != expected_blocks_per_task:
        raise RuntimeError("blocks_per_task differs from capacity // physical_spins")
    if blocks_per_task != expected_max_spins // physical_spins:
        raise RuntimeError("blocks_per_task is inconsistent with max_spins")

    task_names = diagnostics.get("task_names")
    matrix_hashes = diagnostics.get("packed_matrix_sha256")
    result_hashes = diagnostics.get("raw_result_sha256")
    records = diagnostics.get("backend_task_records")
    submitted_blocks = diagnostics.get("submitted_blocks_per_task")
    if not isinstance(task_names, list) or not task_names:
        raise RuntimeError("real-CIM diagnostics contain no task names")
    if not isinstance(matrix_hashes, list) or len(matrix_hashes) != len(task_names):
        raise RuntimeError("task names and matrix hashes are not aligned")
    if not isinstance(result_hashes, list) or len(result_hashes) != len(task_names):
        raise RuntimeError("task names and result hashes are not aligned")
    if not isinstance(records, list) or len(records) != len(task_names):
        raise RuntimeError("one Kaiwu SDK task record is required per task")
    if not isinstance(submitted_blocks, list) or len(submitted_blocks) != len(task_names):
        raise RuntimeError("one submitted block count is required per task")
    if int(diagnostics.get("tasks", -1)) != len(task_names):
        raise RuntimeError("diagnostic task count does not match its task journal")
    if int(diagnostics.get("cumulative_remote_tasks", -1)) != (
        previous_cumulative_tasks + len(task_names)
    ):
        raise RuntimeError("cumulative_remote_tasks is not continuous")
    try:
        block_counts = [int(value) for value in submitted_blocks]
    except (TypeError, ValueError) as error:
        raise RuntimeError("submitted block counts must be integers") from error
    if any(value < 1 or value > blocks_per_task for value in block_counts):
        raise RuntimeError("submitted block count exceeds the compiled task capacity")
    if sum(block_counts) != submitted:
        raise RuntimeError("submitted block counts do not sum to submitted_perturbations")

    platform_ids: list[str] = []
    capacity_over_550 = False
    returned_rows: list[int] = []
    for shard, (task_name, matrix_hash, result_hash, block_count, record) in enumerate(
        zip(task_names, matrix_hashes, result_hashes, block_counts, records)
    ):
        if not isinstance(task_name, str) or not task_name:
            raise RuntimeError("Kaiwu task name must be a nonempty string")
        match = TASK_SUFFIX_PATTERN.search(task_name)
        if match is None:
            raise RuntimeError("Kaiwu task name lacks the auditable step/shard suffix")
        if int(match.group("step")) != expected_step:
            raise RuntimeError("Kaiwu task name records the wrong sampler step")
        if int(match.group("shard")) != shard:
            raise RuntimeError("Kaiwu task shards are missing or reordered")
        if not isinstance(matrix_hash, str) or SHA256_PATTERN.fullmatch(matrix_hash) is None:
            raise RuntimeError("matrix SHA-256 must be 64 lowercase hexadecimal characters")
        if not isinstance(result_hash, str) or SHA256_PATTERN.fullmatch(result_hash) is None:
            raise RuntimeError("result SHA-256 must be 64 lowercase hexadecimal characters")
        if match.group("matrix_prefix") != matrix_hash[:12]:
            raise RuntimeError("task-name matrix prefix does not match matrix SHA-256")
        if not isinstance(record, dict):
            raise RuntimeError("Kaiwu task record is not a mapping")
        if record.get("source") != "kaiwu.cim.CIMOptimizer.solve":
            raise RuntimeError("candidate did not originate from the Kaiwu SDK solver")
        if record.get("task_name") != task_name:
            raise RuntimeError("Kaiwu task name does not match the sampler journal")
        if record.get("matrix_sha256") != matrix_hash:
            raise RuntimeError("Kaiwu matrix hash does not match the sampler journal")
        if record.get("result_sha256") != result_hash:
            raise RuntimeError("Kaiwu result hash does not match the sampler journal")
        if record.get("task_mode") != "sampling":
            raise RuntimeError("Kaiwu task was not submitted in Sampling mode")
        if record.get("requested_device_profile") != expected_profile:
            raise RuntimeError("Kaiwu record has an unexpected device profile")
        if int(record.get("max_spins", -1)) != expected_max_spins:
            raise RuntimeError("Kaiwu record has an unexpected spin capacity")
        submitted_spins = int(record.get("submitted_spins", 0))
        shape = record.get("returned_shape")
        if submitted_spins != block_count * physical_spins:
            raise RuntimeError("submitted spins do not equal blocks * physical spins")
        if submitted_spins < 2 or submitted_spins > expected_max_spins:
            raise RuntimeError("Kaiwu record has an invalid submitted matrix size")
        if (
            not isinstance(shape, list)
            or len(shape) != 2
            or int(shape[0]) < 1
            or int(shape[1]) != submitted_spins
        ):
            raise RuntimeError("Kaiwu returned shape does not match submitted spins")
        requested_inner_samples = int(match.group("samples"))
        if not 10 <= requested_inner_samples <= 2000:
            raise RuntimeError("task name records an invalid requested Sampling row count")
        if (
            expected_inner_sample_number is not None
            and requested_inner_samples != expected_inner_sample_number
        ):
            raise RuntimeError(
                "task-name Sampling request differs from the reviewed configuration"
            )
        returned_rows.append(int(shape[0]))
        try:
            hashes = checkpoint_matrix_hashes(record)
        except ValueError as error:
            raise RuntimeError("invalid Kaiwu checkpoint matrix-hash evidence") from error
        if not hashes:
            raise RuntimeError("Kaiwu task record has no checkpoint matrix hash")
        platform_ids.extend(hashes)
        elapsed = float(record.get("elapsed_seconds", float("nan")))
        if not np.isfinite(elapsed) or elapsed < 0:
            raise RuntimeError("Kaiwu task elapsed_seconds must be finite and nonnegative")
        over_550 = submitted_spins > 550
        capacity_flag = record.get("capacity_over_550_verified_by_result")
        if not isinstance(capacity_flag, bool) or capacity_flag != over_550:
            raise RuntimeError("capacity_over_550 flag disagrees with submitted spins")
        capacity_over_550 |= over_550

        _register_unique(registry, "task_names", task_name)
        _register_unique(registry, "matrix_hashes", matrix_hash)
        _register_unique(registry, "result_hashes", result_hash)
        # This is a deterministic matrix hash, so repeated submissions of the
        # same matrix may legitimately repeat it.  Task names and result hashes
        # remain the independent-submission evidence.
        registry["checkpoint_matrix_hashes"].update(hashes)

    reported_rows = diagnostics.get("returned_rows_per_task")
    if reported_rows is not None:
        try:
            normalized_rows = [int(value) for value in reported_rows]
        except (TypeError, ValueError) as error:
            raise RuntimeError("returned_rows_per_task must contain integers") from error
        if normalized_rows != returned_rows:
            raise RuntimeError("returned_rows_per_task differs from the Kaiwu task journal")

    if sampler_policy == "all_returned":
        if diagnostics.get("candidate_policy") != "all_returned":
            raise RuntimeError("all-returned sampler lacks its candidate-policy attestation")
        if diagnostics.get("all_returned_samples_used") is not True:
            raise RuntimeError("all-returned sampler did not attest complete row retention")
        candidate_count = int(diagnostics.get("candidate_states_before_onehot", -1))
        expected_candidates = sum(
            rows * blocks for rows, blocks in zip(returned_rows, block_counts)
        )
        if candidate_count != expected_candidates:
            raise RuntimeError(
                "candidate count is not rows * blocks for every Kaiwu return"
            )
        valid_candidates = int(diagnostics.get("onehot_valid_candidates", -1))
        invalid_candidates = int(diagnostics.get("onehot_invalid_candidates", -1))
        returned_samples = int(diagnostics.get("returned_samples", -1))
        discarded_valid = int(diagnostics.get("discarded_valid_candidates", -1))
        if valid_candidates < requested_samples:
            raise RuntimeError("too few valid returned rows for the requested minimum")
        if valid_candidates + invalid_candidates != candidate_count:
            raise RuntimeError("valid/invalid one-hot counts do not conserve returned rows")
        if returned_samples != valid_candidates:
            raise RuntimeError("not every valid returned row entered the negative batch")
        if discarded_valid != 0:
            raise RuntimeError("a valid returned row was discarded")
        if not math.isclose(
            valid_rate,
            valid_candidates / candidate_count,
            abs_tol=1e-12,
            rel_tol=1e-12,
        ):
            raise RuntimeError("onehot_valid_rate disagrees with candidate counts")
        samples_used = returned_samples
    else:
        if diagnostics.get("candidate_policy") not in (None, "blockwise_map"):
            raise RuntimeError("historical MAP sampler records an incompatible policy")
        if submitted < requested_samples:
            raise RuntimeError("fewer perturbations were submitted than samples requested")
        valid_count_float = valid_rate * submitted
        valid_candidates = int(round(valid_count_float))
        if not math.isclose(valid_count_float, valid_candidates, abs_tol=1e-8):
            raise RuntimeError("onehot_valid_rate does not encode an integer MAP count")
        if valid_candidates < requested_samples:
            raise RuntimeError("task journal cannot account for all accepted MAP samples")
        samples_used = int(diagnostics.get("returned_samples", requested_samples))
        if samples_used != requested_samples:
            raise RuntimeError("blockwise-MAP sampler did not return the requested sample count")
        candidate_count = submitted
        discarded_valid = valid_candidates - samples_used
        task_indices_raw = diagnostics.get("returned_sample_task_indices")
        if not isinstance(task_indices_raw, list) or len(task_indices_raw) != samples_used:
            raise RuntimeError(
                "blockwise-MAP samples lack one aligned remote-task index per winner"
            )
        try:
            task_indices = [int(value) for value in task_indices_raw]
        except (TypeError, ValueError) as error:
            raise RuntimeError("returned sample task indices must be integers") from error
        if any(value < 0 or value >= len(task_names) for value in task_indices):
            raise RuntimeError("returned sample task index is outside the task journal")
        if task_indices != sorted(task_indices):
            raise RuntimeError("returned sample task indices are not in submission order")
        task_sample_counts = np.bincount(
            np.asarray(task_indices, dtype=np.int64), minlength=len(task_names)
        )
        if np.any(task_sample_counts > np.asarray(block_counts, dtype=np.int64)):
            raise RuntimeError("a remote task contributed more winners than perturbation blocks")

    return {
        "tasks": len(task_names),
        "checkpoint_matrix_hashes": platform_ids,
        "platform_task_ids": platform_ids,  # deprecated compatibility alias
        "capacity_over_550": capacity_over_550,
        "submitted_perturbations": submitted,
        "returned_rows_per_task": returned_rows,
        "candidate_policy": sampler_policy,
        "candidate_states_before_onehot": candidate_count,
        "onehot_valid_candidates": valid_candidates,
        "negative_samples_used": samples_used,
        "discarded_valid_candidates": discarded_valid,
        "returned_sample_task_clusters": (
            len(set(task_indices)) if sampler_policy == "blockwise_map" else None
        ),
        "all_valid_returned_rows_used": (
            sampler_policy == "all_returned" and discarded_valid == 0
        ),
    }


def _validate_training_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Verify from-zero CIM lineage and every historical negative-phase step."""

    metadata = payload.get("run_metadata")
    if not isinstance(metadata, dict):
        raise RuntimeError("checkpoint has no training lineage")
    required = {
        "provenance": "real-cim-from-zero",
        "initialization": "all-zero-K-B-and-Adam",
        "positive_dataset": "all-288-valid-4x4-solutions",
        "software_negative_samples": 0,
        "post_cim_gibbs_sweeps": 0,
        "post_cim_local_moves": 0,
        "fallback_backend": None,
        "sudoku_filter_on_negative_states": False,
    }
    for key, expected in required.items():
        if metadata.get(key) != expected:
            raise RuntimeError(
                f"checkpoint lineage mismatch for {key!r}: "
                f"expected {expected!r}, got {metadata.get(key)!r}"
            )
    negative_phase = metadata.get("negative_phase")
    if negative_phase == "kaiwu-real-cim-factor-perturb-and-map-only":
        training_candidate_policy = "blockwise_map"
        training_inner_sample_number: int | None = None
        if metadata.get("candidate_policy") not in (None, "blockwise_map"):
            raise RuntimeError("historical training has inconsistent candidate_policy")
    elif negative_phase == "kaiwu-real-cim-factor-perturbed-all-returned-rows":
        training_candidate_policy = "all_returned"
        if metadata.get("candidate_policy") != "all_returned":
            raise RuntimeError("all-returned training lacks lineage candidate_policy")
        training_inner_sample_number = int(metadata.get("cim_sample_number", -1))
        if not 10 <= training_inner_sample_number <= 2000:
            raise RuntimeError("all-returned lineage has an invalid CIM sample number")
    else:
        raise RuntimeError("checkpoint records an unknown negative-phase policy")
    if payload.get("sampler") != "kaiwu-real-cim-only-from-zero":
        raise RuntimeError("checkpoint sampler is not the pure from-zero CIM path")
    config = payload.get("config")
    if not isinstance(config, dict):
        raise RuntimeError("checkpoint has no training config")
    history = payload.get("history")
    if not isinstance(history, list) or not history:
        raise RuntimeError("checkpoint has no completed training steps")
    if int(config.get("steps", -1)) != len(history):
        raise RuntimeError("training config steps does not match completed history")
    negative_samples = int(config.get("negative_samples", -1))
    if negative_samples < 1:
        raise RuntimeError("training config has an invalid negative sample count")
    temperature = float(config.get("temperature", float("nan")))
    if not np.isfinite(temperature) or temperature <= 0:
        raise RuntimeError("training config has an invalid temperature")

    training_tasks = 0
    training_perturbations = 0
    training_samples_used = 0
    training_candidates = 0
    registry = _new_evidence_registry()
    step_audit: list[dict[str, Any]] = []
    expected_profile = str(metadata.get("requested_device_profile"))
    expected_max_spins = int(metadata.get("cim_max_spins", 0))
    expected_physical_spins = N_CELLS * N_VALUES + 1
    expected_blocks_per_task = expected_max_spins // expected_physical_spins
    if expected_profile != f"spqc-{expected_max_spins}":
        raise RuntimeError("training profile and cim_max_spins disagree")
    if int(metadata.get("physical_spins_per_block", -1)) != expected_physical_spins:
        raise RuntimeError("training metadata has the wrong physical spins per block")
    if int(metadata.get("blocks_per_task", -1)) != expected_blocks_per_task:
        raise RuntimeError("training metadata has the wrong blocks per task")
    if metadata.get("task_mode") != "sampling":
        raise RuntimeError("pure-CIM training history must use Sampling mode")
    capacity_over_550 = False
    invariant_sampler_config: dict[str, Any] | None = None
    for expected_step, metric in enumerate(history):
        if not isinstance(metric, dict) or int(metric.get("step", -1)) != expected_step:
            raise RuntimeError("training history is missing or reorders a step")
        sampler = metric.get("sampler")
        if not isinstance(sampler, dict):
            raise RuntimeError(f"training step {expected_step} has no sampler evidence")
        task_audit = _validate_task_diagnostics(
            sampler,
            expected_profile=expected_profile,
            expected_max_spins=expected_max_spins,
            expected_step=expected_step,
            expected_requested_samples=negative_samples,
            expected_inner_sample_number=training_inner_sample_number,
            expected_physical_spins=expected_physical_spins,
            expected_blocks_per_task=expected_blocks_per_task,
            previous_cumulative_tasks=training_tasks,
            registry=registry,
            expected_candidate_policy=training_candidate_policy,
        )
        training_tasks += task_audit["tasks"]
        training_perturbations += task_audit["submitted_perturbations"]
        capacity_over_550 |= task_audit["capacity_over_550"]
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
        if invariant_sampler_config is None:
            invariant_sampler_config = current_sampler_config
        elif current_sampler_config != invariant_sampler_config:
            raise RuntimeError("training sampler configuration changed between steps")
        samples_used = int(metric.get("negative_samples_used", negative_samples))
        if samples_used != task_audit["negative_samples_used"]:
            raise RuntimeError("training metric and sampler disagree on samples used")
        requested_minimum = int(
            metric.get("negative_samples_requested_minimum", negative_samples)
        )
        if requested_minimum != negative_samples or samples_used < negative_samples:
            raise RuntimeError("training negative-batch size is inconsistent")
        unique_states = int(metric.get("negative_unique_states", -1))
        if not 1 <= unique_states <= samples_used:
            raise RuntimeError("training negative unique-state count is inconsistent")
        training_samples_used += samples_used
        training_candidates += task_audit["candidate_states_before_onehot"]
        step_audit.append(
            {
                "step": expected_step,
                "tasks": task_audit["tasks"],
                "task_names": sampler["task_names"],
                "checkpoint_matrix_hashes": task_audit[
                    "checkpoint_matrix_hashes"
                ],
                "platform_task_ids": task_audit["platform_task_ids"],
                "post_cim_gibbs_sweeps": sampler["post_cim_gibbs_sweeps"],
                "post_cim_local_moves": sampler["post_cim_local_moves"],
                "candidate_policy": task_audit["candidate_policy"],
                "requested_negative_samples_minimum": negative_samples,
                "negative_samples_used": samples_used,
                "candidate_states_before_onehot": task_audit[
                    "candidate_states_before_onehot"
                ],
                "onehot_valid_candidates": task_audit["onehot_valid_candidates"],
                "discarded_valid_candidates": task_audit[
                    "discarded_valid_candidates"
                ],
                "all_valid_returned_rows_used": task_audit[
                    "all_valid_returned_rows_used"
                ],
            }
        )
    if not capacity_over_550:
        raise RuntimeError("training history contains no verified submission above 550 spins")
    return {
        "passed": True,
        "provenance": metadata["provenance"],
        "run_id": metadata.get("run_id"),
        "negative_phase": negative_phase,
        "candidate_policy": training_candidate_policy,
        "steps": len(history),
        "real_cim_tasks": training_tasks,
        "verified_submission_above_550_spins": True,
        "unique_task_names": len(registry["task_names"]),
        "unique_matrix_hashes": len(registry["matrix_hashes"]),
        "unique_result_hashes": len(registry["result_hashes"]),
        "unique_checkpoint_matrix_hashes": len(
            registry["checkpoint_matrix_hashes"]
        ),
        # Deprecated compatibility alias.  These values were never platform IDs.
        "unique_platform_task_ids": len(registry["checkpoint_matrix_hashes"]),
        "evidence_registry": {
            category: sorted(values) for category, values in registry.items()
        },
        "software_negative_samples": 0,
        "post_cim_gibbs_sweeps": 0,
        "post_cim_local_moves": 0,
        "fallback_backend": None,
        "requested_negative_samples_minimum_per_step": negative_samples,
        "independent_factor_perturbation_blocks": training_perturbations,
        "negative_samples_used": training_samples_used,
        "candidate_states_before_onehot": training_candidates,
        "sampling_rows_across_perturbation_blocks": training_candidates,
        "all_valid_returned_rows_used": (
            training_candidate_policy == "all_returned"
            and all(item["all_valid_returned_rows_used"] for item in step_audit)
        ),
        "step_audit": step_audit,
    }


def _build_unique_suite(count: int, clues: int, seed: int) -> list[dict[str, Any]]:
    """Build a deterministic suite whose target is proven unique by enumeration."""

    if count < 1 or not 1 <= clues < N_CELLS:
        raise ValueError("puzzles must be positive and clues must be in [1, 15]")
    solutions = enumerate_solutions()
    rng = np.random.default_rng(seed)
    solution_order = rng.permutation(len(solutions))
    suite: list[dict[str, Any]] = []
    seen_puzzles: set[tuple[int, ...]] = set()
    seen_targets: set[tuple[int, ...]] = set()
    attempts = 0
    maximum_attempts = max(20_000, count * 2_000)
    while len(suite) < count and attempts < maximum_attempts:
        target = solutions[int(solution_order[attempts % len(solution_order)])]
        clue_cells = np.sort(rng.choice(N_CELLS, size=clues, replace=False))
        puzzle = np.full(N_CELLS, -1, dtype=np.int64)
        puzzle[clue_cells] = target[clue_cells]
        attempts += 1
        puzzle_key = tuple(int(value) for value in puzzle)
        target_key = tuple(int(value) for value in target)
        if puzzle_key in seen_puzzles or target_key in seen_targets:
            continue
        matches = solutions_matching(puzzle, limit=2)
        if len(matches) != 1 or not np.array_equal(matches[0], target):
            continue
        seen_puzzles.add(puzzle_key)
        seen_targets.add(target_key)
        suite.append(
            {
                "case_index": len(suite),
                "puzzle": puzzle.copy(),
                "target": target.copy(),
                "clue_cells": clue_cells.tolist(),
                "matching_solution_count": 1,
            }
        )
    if len(suite) != count:
        raise RuntimeError(
            f"constructed only {len(suite)} unique puzzles after {attempts} attempts"
        )
    return suite


def _candidate_audit(
    diagnostics: dict[str, Any],
    *,
    energy: Any,
    target: np.ndarray,
    puzzle: np.ndarray,
    selected_board: np.ndarray,
    selected_energy: float,
    expected_samples: int,
    result_samples: int,
    result_valid_samples: int,
) -> dict[str, Any]:
    """Recompute correctness/legality without changing the energy-only selection."""

    required = ("candidate_boards", "candidate_energies", "candidate_valid_mask")
    missing = [name for name in required if name not in diagnostics]
    if missing:
        raise RuntimeError(f"solve_conditionally omitted candidate evidence: {missing}")
    boards = np.asarray(diagnostics["candidate_boards"], dtype=np.int64)
    energies = np.asarray(diagnostics["candidate_energies"], dtype=np.float64)
    valid_mask = np.asarray(diagnostics["candidate_valid_mask"], dtype=bool)
    if boards.ndim != 2 or boards.shape[1] != N_CELLS or len(boards) == 0:
        raise RuntimeError("candidate_boards has an invalid shape")
    if np.any((boards < 0) | (boards >= N_VALUES)):
        raise RuntimeError("candidate board contains an out-of-range value")
    if energies.shape != (len(boards),) or valid_mask.shape != (len(boards),):
        raise RuntimeError("candidate arrays are not aligned")
    if not np.isfinite(energies).all():
        raise RuntimeError("candidate energies contain a non-finite value")
    if diagnostics.get("selection_policy") != "energy_only":
        raise RuntimeError("conditional selection policy is not energy_only")
    if diagnostics.get("selected_without_sudoku_oracle") is not True:
        raise RuntimeError("energy-only selection lacks its no-oracle attestation")
    if diagnostics.get("solution_oracle_used_for_selection") is not False:
        raise RuntimeError("Sudoku solution oracle influenced candidate selection")
    if int(diagnostics.get("requested_samples", -1)) != expected_samples:
        raise RuntimeError("conditional requested_samples differs from configuration")
    if int(diagnostics.get("returned_samples", -1)) != len(boards):
        raise RuntimeError("conditional returned_samples differs from candidate journal")
    if result_samples != len(boards) or len(boards) != expected_samples:
        raise RuntimeError("result/candidate/requested sample counts are inconsistent")
    free_cells = np.flatnonzero(np.asarray(puzzle, dtype=np.int64) < 0)
    if int(diagnostics.get("free_variables", -1)) != len(free_cells):
        raise RuntimeError("conditional free-variable count differs from puzzle")
    if diagnostics.get("free_cells") != free_cells.tolist():
        raise RuntimeError("conditional free-cell ids differ from puzzle")
    fixed = np.asarray(puzzle, dtype=np.int64) >= 0
    if np.any(boards[:, fixed] != np.asarray(puzzle, dtype=np.int64)[fixed]):
        raise RuntimeError("a CIM candidate changed a fixed clue")
    if np.any(np.asarray(selected_board, dtype=np.int64)[fixed] != puzzle[fixed]):
        raise RuntimeError("selected board changed a fixed clue")
    recomputed_energy = np.asarray(energy.evaluate(boards), dtype=np.float64)
    if not np.allclose(energies, recomputed_energy, rtol=0.0, atol=1e-10):
        raise RuntimeError("candidate energies differ from direct model evaluation")
    recomputed_valid = np.asarray(
        [is_valid_solution(board, puzzle) for board in boards], dtype=bool
    )
    if not np.array_equal(valid_mask, recomputed_valid):
        raise RuntimeError("reported candidate validity differs from recomputation")
    selected = int(diagnostics.get("selected_index", -1))
    if not 0 <= selected < len(boards):
        raise RuntimeError("selected candidate index is out of range")
    if not np.array_equal(boards[selected], selected_board):
        raise RuntimeError("selected board does not match candidate journal")
    if not np.isclose(energies[selected], selected_energy, rtol=0.0, atol=1e-10):
        raise RuntimeError("selected energy differs from the selected candidate")
    direct_selected_energy = float(energy.evaluate(selected_board))
    if not np.isclose(selected_energy, direct_selected_energy, rtol=0.0, atol=1e-10):
        raise RuntimeError("selected energy differs from direct model evaluation")
    if energies[selected] != energies.min():
        raise RuntimeError("energy_only did not select a global minimum-energy candidate")
    if result_valid_samples != int(recomputed_valid.sum()):
        raise RuntimeError("result valid_samples differs from candidate validity mask")
    valid_rate = float(diagnostics.get("valid_solution_rate", float("nan")))
    if not np.isfinite(valid_rate) or not np.isclose(
        valid_rate, recomputed_valid.mean(), rtol=0.0, atol=1e-12
    ):
        raise RuntimeError("conditional valid_solution_rate differs from candidates")
    target_hits = np.all(boards == np.asarray(target, dtype=np.int64), axis=1)
    return {
        "candidate_count": int(len(boards)),
        "unique_candidate_count": int(len(np.unique(boards, axis=0))),
        "valid_candidate_count": int(recomputed_valid.sum()),
        "valid_candidate_rate": float(recomputed_valid.mean()),
        "target_candidate_hit": bool(target_hits.any()),
        "target_candidate_hit_count": int(target_hits.sum()),
        "selected_index": selected,
        "selected_is_minimum_energy": True,
    }


def _suite_manifest(suite: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "case_index": case["case_index"],
            "puzzle": _compact_board(case["puzzle"]),
            "target": _compact_board(case["target"]),
            "clue_cells": case["clue_cells"],
            "matching_solution_count": 1,
        }
        for case in suite
    ]


def _registry_from_training_audit(
    training_audit: dict[str, Any],
) -> dict[str, set[str]]:
    serialized = training_audit.get("evidence_registry")
    expected = set(_new_evidence_registry())
    if not isinstance(serialized, dict) or set(serialized) != expected:
        raise RuntimeError("training audit has no complete evidence registry")
    registry = _new_evidence_registry()
    for category in sorted(expected):
        values = serialized[category]
        if (
            not isinstance(values, list)
            or any(not isinstance(value, str) or not value for value in values)
            or len(values) != len(set(values))
        ):
            raise RuntimeError(f"training audit has an invalid {category} registry")
        registry[category].update(values)
    return registry


def _validate_serialized_result(
    result: dict[str, Any],
    *,
    case: dict[str, Any],
    energy: Any,
    configuration: dict[str, Any],
    previous_cumulative_tasks: int,
    registry: dict[str, set[str]],
) -> dict[str, Any]:
    """Re-audit one progress entry instead of trusting interrupted-run JSON."""

    if not isinstance(result, dict):
        raise RuntimeError("progress result must be an object")
    case_index = int(case["case_index"])
    if int(result.get("case_index", -1)) != case_index:
        raise RuntimeError("progress case indices are missing or reordered")
    puzzle = np.asarray(case["puzzle"], dtype=np.int64)
    target = np.asarray(case["target"], dtype=np.int64)
    if result.get("puzzle") != _compact_board(puzzle):
        raise RuntimeError("progress puzzle differs from deterministic suite")
    if result.get("target") != _compact_board(target):
        raise RuntimeError("progress target differs from deterministic suite")
    if not np.array_equal(
        np.asarray(result.get("puzzle_internal"), dtype=np.int64), puzzle
    ):
        raise RuntimeError("progress internal puzzle differs from deterministic suite")
    if not np.array_equal(
        np.asarray(result.get("target_internal"), dtype=np.int64), target
    ):
        raise RuntimeError("progress internal target differs from deterministic suite")
    output = np.asarray(result.get("output_internal"), dtype=np.int64)
    if output.shape != (N_CELLS,) or result.get("output") != _compact_board(output):
        raise RuntimeError("progress output representations disagree")
    diagnostics = result.get("conditional_diagnostics")
    evidence = result.get("real_cim_evidence")
    if not isinstance(diagnostics, dict) or not isinstance(evidence, dict):
        raise RuntimeError("progress result lacks conditional/Kaiwu evidence")
    if diagnostics.get("sampler") != evidence:
        raise RuntimeError("progress duplicates two different sampler journals")

    task_audit = _validate_task_diagnostics(
        evidence,
        expected_profile=str(configuration["requested_device_profile"]),
        expected_max_spins=int(configuration["cim_max_spins"]),
        expected_step=case_index,
        expected_requested_samples=int(configuration["samples_per_puzzle"]),
        expected_inner_sample_number=int(configuration["cim_sample_number"]),
        expected_physical_spins=int(configuration["physical_spins_per_block"]),
        expected_blocks_per_task=int(configuration["blocks_per_task"]),
        previous_cumulative_tasks=previous_cumulative_tasks,
        registry=registry,
    )
    recomputed_candidate_audit = _candidate_audit(
        diagnostics,
        energy=energy,
        target=target,
        puzzle=puzzle,
        selected_board=output,
        selected_energy=float(result.get("selected_energy", float("nan"))),
        expected_samples=int(configuration["samples_per_puzzle"]),
        result_samples=int(result.get("samples", -1)),
        result_valid_samples=int(result.get("valid_samples", -1)),
    )
    if result.get("candidate_audit") != recomputed_candidate_audit:
        raise RuntimeError("stored candidate audit differs from recomputation")
    exact = bool(np.array_equal(output, target))
    valid = bool(is_valid_solution(output, puzzle))
    if result.get("exact") is not exact or result.get("valid") is not valid:
        raise RuntimeError("stored exact/valid result differs from recomputation")
    if int(result.get("matching_solution_count", -1)) != 1:
        raise RuntimeError("progress result no longer attests a unique target")
    wall_seconds = float(result.get("wall_seconds", float("nan")))
    if not np.isfinite(wall_seconds) or wall_seconds < 0:
        raise RuntimeError("progress wall time must be finite and nonnegative")
    record_seconds = float(
        sum(float(record["elapsed_seconds"]) for record in evidence["backend_task_records"])
    )
    if not np.isclose(
        float(result.get("remote_task_seconds", float("nan"))),
        record_seconds,
        rtol=0.0,
        atol=1e-9,
    ):
        raise RuntimeError("progress remote time differs from its Kaiwu records")
    return task_audit


def _load_resume_state(
    output: Path,
    *,
    configuration: dict[str, Any],
    training_audit: dict[str, Any],
    suite: list[dict[str, Any]],
    energy: Any,
    registry: dict[str, set[str]],
) -> tuple[list[dict[str, Any]], int]:
    """Validate manifest/progress completely and return trusted completed cases."""

    manifest = _read_json(output / "run_manifest.json")
    expected_suite = _suite_manifest(suite)
    if manifest.get("status") != "configured":
        raise ValueError("resume manifest is not in configured state")
    if manifest.get("configuration") != configuration:
        raise ValueError("resume configuration/checkpoint hash does not match manifest")
    if manifest.get("training_audit") != training_audit:
        raise ValueError("resume training audit does not match the current checkpoint")
    if manifest.get("suite") != expected_suite:
        raise ValueError("resume deterministic puzzle suite does not match manifest")

    progress = _read_json(output / "progress.json")
    if progress.get("status") != "running":
        raise ValueError("resume progress is not in running state")
    if progress.get("configuration") != configuration:
        raise ValueError("resume progress configuration differs from manifest")
    results = progress.get("results")
    if not isinstance(results, list):
        raise ValueError("resume progress results must be a list")
    if int(progress.get("completed_cases", -1)) != len(results):
        raise ValueError("resume completed_cases differs from progress result count")
    if len(results) > len(suite):
        raise ValueError("resume progress contains more cases than the suite")

    cumulative_tasks = 0
    for index, result in enumerate(results):
        audit = _validate_serialized_result(
            result,
            case=suite[index],
            energy=energy,
            configuration=configuration,
            previous_cumulative_tasks=cumulative_tasks,
            registry=registry,
        )
        cumulative_tasks += int(audit["tasks"])
    recorded_tasks = int(progress.get("remote_tasks_used", -1))
    if recorded_tasks != cumulative_tasks:
        raise ValueError("resume remote task count differs from audited results")
    elapsed = float(progress.get("completed_case_wall_seconds", float("nan")))
    expected_elapsed = float(sum(float(result["wall_seconds"]) for result in results))
    if not np.isfinite(elapsed) or not np.isclose(
        elapsed, expected_elapsed, rtol=0.0, atol=1e-9
    ):
        raise ValueError("resume accumulated wall time differs from audited results")
    return results, cumulative_tasks


def _write_csv(path: Path, results: list[dict[str, Any]]) -> None:
    fieldnames = [
        "case_index",
        "puzzle",
        "target",
        "output",
        "exact",
        "valid",
        "target_candidate_hit",
        "target_candidate_hit_count",
        "candidate_count",
        "valid_candidate_count",
        "selected_energy",
        "wall_seconds",
        "remote_task_seconds",
        "tasks",
        "task_names",
        "checkpoint_matrix_hashes",
        "platform_task_ids",  # deprecated compatibility column
    ]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            evidence = result["real_cim_evidence"]
            records = evidence["backend_task_records"]
            writer.writerow(
                {
                    "case_index": result["case_index"],
                    "puzzle": result["puzzle"],
                    "target": result["target"],
                    "output": result["output"],
                    "exact": result["exact"],
                    "valid": result["valid"],
                    "target_candidate_hit": result["candidate_audit"][
                        "target_candidate_hit"
                    ],
                    "target_candidate_hit_count": result["candidate_audit"][
                        "target_candidate_hit_count"
                    ],
                    "candidate_count": result["candidate_audit"]["candidate_count"],
                    "valid_candidate_count": result["candidate_audit"][
                        "valid_candidate_count"
                    ],
                    "selected_energy": result["selected_energy"],
                    "wall_seconds": result["wall_seconds"],
                    "remote_task_seconds": result["remote_task_seconds"],
                    "tasks": evidence["tasks"],
                    "task_names": ";".join(evidence["task_names"]),
                    "checkpoint_matrix_hashes": ";".join(
                        matrix_hash
                        for record in records
                        for matrix_hash in checkpoint_matrix_hashes(record)
                    ),
                    "platform_task_ids": ";".join(
                        matrix_hash
                        for record in records
                        for matrix_hash in checkpoint_matrix_hashes(record)
                    ),
                }
            )
    temporary.replace(path)


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    config = report["configuration"]
    summary = report["summary"]
    training = report["training_audit"]
    if training.get("candidate_policy") == "all_returned":
        retention_line = (
            "- 训练负相：`all_returned`；请求下限/实际进入更新："
            f"`{training['requested_negative_samples_minimum_per_step']}` 每步 / "
            f"`{training['negative_samples_used']}` 总计；所有合法返回行保留审计："
            f"`{'PASS' if training.get('all_valid_returned_rows_used') else 'FAIL'}`；"
            "独立扰动 block / block-row 候选："
            f"`{training['independent_factor_perturbation_blocks']}` / "
            f"`{training['sampling_rows_across_perturbation_blocks']}`"
        )
    else:
        retention_line = (
            "- 训练负相：历史 `blockwise_map`；每个扰动 block 只保留一个 MAP 候选"
        )
    lines = [
        "# 4×4 CRAM 纯真实 CIM 推理实验",
        "",
        "本实验只用真实 Kaiwu CIM 产生候选。最终输出严格按学得能量的最低值选择；",
        "Sudoku 合法性和唯一目标解只用于实验后评估，不参与候选修复或结果筛选。",
        "",
        "## 谱系与配置",
        "",
        f"- 训练谱系验证：`PASS`（`{training['provenance']}`）",
        f"- 训练步数 / 训练真机任务：`{training['steps']}` / `{training['real_cim_tasks']}`",
        retention_line,
        "- 软件负相、后处理 Gibbs、局部搜索、fallback：`0 / 0 / 0 / None`",
        f"- 推理后端：`KaiwuBackend`（exact type），模式：`Sampling`",
        f"- max spins / penalty / matrix scale：`{config['cim_max_spins']}` / "
        f"`{config['onehot_penalty']}` / `{config['matrix_scale']}`",
        f"- unary / pairwise perturbation：`{config['unary_scale']}` / "
        f"`{config['pairwise_scale']}`",
        f"- Sampling 返回数 / 温度：`{config['cim_sample_number']}` / "
        f"`{config['temperature']}`",
        f"- 选择策略：`{config['selection_policy']}`",
        "",
        "## 汇总",
        "",
        f"- 唯一解题目数：`{summary['puzzles']}`",
        f"- 最终输出准确率：`{summary['exact_accuracy']:.2%}`",
        f"- 最终输出合法率：`{summary['valid_rate']:.2%}`",
        f"- 候选命中率：`{summary['candidate_hit_rate']:.2%}`",
        f"- 推理真机任务数：`{summary['real_cim_tasks']}`",
        f"- 总墙钟时间：`{summary['total_wall_seconds']:.3f} s`",
        f"- SDK 任务累计时间：`{summary['total_remote_task_seconds']:.3f} s`",
        "",
        "## 逐题结果",
        "",
        "| # | 题面 | 唯一解 | 输出 | 准确 | 合法 | 候选命中 | 合法候选/总候选 | 时间(s) |",
        "|---:|---|---|---|:---:|:---:|:---:|---:|---:|",
    ]
    for result in report["results"]:
        audit = result["candidate_audit"]
        lines.append(
            f"| {result['case_index']} | `{result['puzzle']}` | `{result['target']}` | "
            f"`{result['output']}` | {'✓' if result['exact'] else '✗'} | "
            f"{'✓' if result['valid'] else '✗'} | "
            f"{'✓' if audit['target_candidate_hit'] else '✗'} | "
            f"{audit['valid_candidate_count']}/{audit['candidate_count']} | "
            f"{result['wall_seconds']:.3f} |"
        )
    lines += [
        "",
        "## 证据文件",
        "",
        "`results.json` 保存每道题的候选棋盘、候选能量、合法性 mask、矩阵/结果 SHA-256、",
        "Kaiwu task name、平台 task id、提交/返回形状与逐任务时间；`results.csv` 是扁平摘要。",
        "",
        "> 边界：训练正相包含全部 288 个合法 4×4 终局，因此这里衡量的是条件推理，",
        "> 不是对未见终局的泛化。训练 checkpoint 可能使用全返回行频率；本推理阶段仍按",
        "> factor perturb-and-MAP 生成固定数量候选，并仅按学得能量选择最终输出。一个",
        "> 扰动 block 内的多条 Sampling 行共享同一扰动，不能当作同等数量的独立扰动。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-remote", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume only at a completed-puzzle boundary after full evidence validation",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / Path(
            "outputs/train-cim-real-from-scratch-1000-main-20261128a/model.pt"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs/pure-cim-inference-1000",
    )
    parser.add_argument("--puzzles", type=int, default=4)
    parser.add_argument("--clues", type=int, default=8)
    parser.add_argument("--suite-seed", type=int, default=20261128)
    parser.add_argument("--evaluation-seed", type=int, default=91200)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--cim-max-spins", type=int, choices=(550, 1000), default=1000)
    parser.add_argument("--cim-sample-number", type=int, default=10)
    parser.add_argument("--onehot-penalty", type=float, default=8.0)
    parser.add_argument("--matrix-scale", type=float, default=16.0)
    parser.add_argument("--unary-scale", type=float, default=0.2)
    parser.add_argument("--pairwise-scale", type=float, default=0.9)
    parser.add_argument("--maximum-submission-factor", type=int, default=4)
    parser.add_argument("--max-remote-tasks", type=int, default=16)
    parser.add_argument("--run-id")
    parser.add_argument("--kaiwu-project-no")
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--max-network-attempts", type=int, default=20)
    return parser


def _validate_arguments(args: argparse.Namespace) -> None:
    if not 1 <= args.puzzles <= len(enumerate_solutions()):
        raise ValueError("puzzles must be in [1, 288]")
    if not 4 <= args.clues < N_CELLS:
        raise ValueError("clues must be in [4, 15] for a unique 4x4 suite")
    if args.samples < 1:
        raise ValueError("samples must be positive")
    if args.suite_seed < 0 or args.evaluation_seed < 0:
        raise ValueError("suite/evaluation seeds must be nonnegative")
    strictly_positive = {
        "temperature": args.temperature,
        "onehot_penalty": args.onehot_penalty,
        "matrix_scale": args.matrix_scale,
        "poll_seconds": args.poll_seconds,
        "timeout_seconds": args.timeout_seconds,
    }
    for name, value in strictly_positive.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    nonnegative = {
        "unary_scale": args.unary_scale,
        "pairwise_scale": args.pairwise_scale,
    }
    for name, value in nonnegative.items():
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if not 10 <= args.cim_sample_number <= 2000:
        raise ValueError("cim-sample-number must be in [10, 2000]")
    if (
        args.maximum_submission_factor < 1
        or args.max_remote_tasks < 1
        or args.max_network_attempts < 1
    ):
        raise ValueError("task, submission, and network-attempt budgets must be positive")


def _training_root_for_compact_checkpoint(checkpoint: Path) -> Path:
    """Resolve the training directory for a compact model or saved snapshot.

    Normal compact models live directly under the training directory.  Frozen
    copies used for staged comparisons live one level lower in ``snapshot`` or
    ``snapshots``; both layouts must bind to the original sibling
    ``checkpoints/step_XXXX.pt`` journal.
    """

    resolved = checkpoint.resolve()
    if resolved.parent.name in {"snapshot", "snapshots"}:
        return resolved.parent.parent
    return resolved.parent


def _exact_structure_equal(left: Any, right: Any) -> bool:
    """Compare JSON-like checkpoint metadata without Python's int/float coercion."""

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


def _exact_checkpoint_integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise RuntimeError(f"{name} is not an exact integer")
    return int(value)


def _validate_all_returned_sampler_signature(
    signature: Any,
    *,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Fail closed unless the final resumable checkpoint used the reviewed sampler."""

    if not isinstance(signature, dict):
        raise RuntimeError("final step checkpoint has no sampler signature")
    metadata = payload["run_metadata"]
    history = payload["history"]
    expected = {
        "type": "KaiwuPerturbAndMapSampler",
        "backend_type": "KaiwuBackend",
        "inner_sample_number": int(metadata["cim_sample_number"]),
        "max_physical_spins": int(metadata["cim_max_spins"]),
        "requested_device_profile": metadata["requested_device_profile"],
        "task_mode": "sampling",
        "candidate_policy": "all_returned",
        "fill_device_capacity": True,
        "canonicalize_gauge": True,
        "task_prefix": f"cram4x4_{metadata['run_id']}",
        "matrix_scale": history[0]["sampler"]["matrix_scale"],
    }
    for key, value in expected.items():
        if not _exact_structure_equal(signature.get(key), value):
            raise RuntimeError(
                f"final step sampler signature mismatch for {key!r}: "
                f"expected {value!r}, got {signature.get(key)!r}"
            )
    for key in ("inner_sample_number", "max_physical_spins"):
        _exact_checkpoint_integer(
            signature.get(key), f"final step sampler signature field {key!r}"
        )
    for key in ("onehot_penalty", "matrix_scale"):
        value = signature.get(key)
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise RuntimeError(
                f"final step sampler signature has invalid positive field {key!r}"
            )
    for key in ("unary_scale", "pairwise_scale"):
        value = signature.get(key)
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(float(value))
            or float(value) < 0.0
        ):
            raise RuntimeError(
                f"final step sampler signature has invalid nonnegative field {key!r}"
            )
    submission_factor = signature.get("maximum_submission_factor")
    if (
        isinstance(submission_factor, (bool, np.bool_))
        or not isinstance(submission_factor, (int, np.integer))
        or int(submission_factor) < 1
    ):
        raise RuntimeError(
            "final step sampler signature has invalid maximum_submission_factor"
        )
    quantization_resamples = signature.get("maximum_quantization_resamples")
    if (
        isinstance(quantization_resamples, (bool, np.bool_))
        or not isinstance(quantization_resamples, (int, np.integer))
        or int(quantization_resamples) < 0
    ):
        raise RuntimeError(
            "final step sampler signature has invalid maximum_quantization_resamples"
        )
    return {
        "passed": True,
        "type": signature["type"],
        "backend_type": signature["backend_type"],
        "candidate_policy": signature["candidate_policy"],
        "inner_sample_number": int(signature["inner_sample_number"]),
        "task_prefix": signature["task_prefix"],
    }


def _validate_final_training_checkpoint_binding(
    checkpoint: Path,
    payload: dict[str, Any],
    training_audit: dict[str, Any],
) -> dict[str, Any]:
    """Bind a compact model exactly to its final resumable training checkpoint."""

    steps = int(training_audit.get("steps", -1))
    if steps < 1 or len(payload.get("history", [])) != steps:
        raise RuntimeError("cannot resolve a final step from an incomplete training run")
    final_step = steps - 1
    training_root = _training_root_for_compact_checkpoint(checkpoint)
    step_checkpoint = (
        training_root / "checkpoints" / f"step_{final_step:04d}.pt"
    ).resolve()
    if not step_checkpoint.is_file():
        raise RuntimeError(
            f"final resumable training checkpoint does not exist: {step_checkpoint}"
        )
    step_payload = torch.load(step_checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(step_payload, dict):
        raise RuntimeError("final resumable training checkpoint is not a mapping")
    recorded_step = _exact_checkpoint_integer(
        step_payload.get("step"), "final resumable checkpoint step"
    )
    if recorded_step != final_step:
        raise RuntimeError("final resumable training checkpoint records the wrong step")

    for name in ("K", "B"):
        compact = payload.get(name)
        resumable = step_payload.get(name)
        if not isinstance(compact, torch.Tensor) or not isinstance(
            resumable, torch.Tensor
        ):
            raise RuntimeError(f"compact/final checkpoint omits tensor {name}")
        if not (
            compact.dtype == resumable.dtype
            and tuple(compact.shape) == tuple(resumable.shape)
            and torch.equal(compact.cpu(), resumable.cpu())
        ):
            raise RuntimeError(
                f"compact model tensor {name} differs from the final step checkpoint"
            )
    for name in ("config", "run_metadata", "history"):
        if not _exact_structure_equal(payload.get(name), step_payload.get(name)):
            raise RuntimeError(
                f"compact model {name} differs from the final step checkpoint"
            )
    if step_payload.get("required_negative_evidence") != "real-cim-all-returned":
        raise RuntimeError(
            "final step checkpoint does not require all-returned real-CIM evidence"
        )
    expected_tasks = int(training_audit.get("real_cim_tasks", -1))
    recorded_tasks = _exact_checkpoint_integer(
        step_payload.get("remote_tasks_used"),
        "final resumable checkpoint remote_tasks_used",
    )
    if recorded_tasks != expected_tasks:
        raise RuntimeError(
            "final step checkpoint remote task count differs from its audited history"
        )
    signature_audit = _validate_all_returned_sampler_signature(
        step_payload.get("sampler_signature"),
        payload=payload,
    )
    return {
        "passed": True,
        "compact_checkpoint": str(checkpoint.resolve()),
        "training_root": str(training_root),
        "final_step": final_step,
        "final_step_checkpoint": str(step_checkpoint),
        "final_step_checkpoint_sha256": _sha256_file(step_checkpoint),
        "exact_parameter_match": True,
        "exact_config_match": True,
        "exact_run_metadata_match": True,
        "exact_history_match": True,
        "required_negative_evidence": "real-cim-all-returned",
        "remote_tasks_used": expected_tasks,
        "sampler_signature": signature_audit,
    }


def _load_complete_model(
    checkpoint: Path,
) -> tuple[dict[str, Any], CRAM4x4, dict[str, Any]]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise RuntimeError("checkpoint payload is not a mapping")
    training_audit = _validate_training_payload(payload)
    if training_audit.get("candidate_policy") != "all_returned":
        raise RuntimeError(
            "this inference experiment requires an explicit all_returned "
            "real-CIM training lineage"
        )
    model = CRAM4x4()
    expected_shapes = {"K": tuple(model.K.shape), "B": tuple(model.B.shape)}
    for name, expected_shape in expected_shapes.items():
        value = payload.get(name)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != expected_shape:
            raise RuntimeError(f"checkpoint {name} must have shape {expected_shape}")
        if not value.is_floating_point() or not bool(torch.isfinite(value).all()):
            raise RuntimeError(f"checkpoint {name} must be finite floating point")
    final_binding = _validate_final_training_checkpoint_binding(
        checkpoint,
        payload,
        training_audit,
    )
    training_audit = dict(training_audit)
    training_audit["final_training_checkpoint_binding"] = final_binding
    with torch.no_grad():
        model.K.copy_(payload["K"])
        model.B.copy_(payload["B"])
    return payload, model, training_audit


def _build_configuration(
    args: argparse.Namespace,
    *,
    run_id: str,
    checkpoint: Path,
    checkpoint_sha256: str,
    training_run_id: str,
    physical_per_block: int,
    blocks_per_task: int,
    minimum_tasks: int,
    maximum_tasks: int,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_training_run_id": training_run_id,
        "puzzles": args.puzzles,
        "clues": args.clues,
        "suite_seed": args.suite_seed,
        "evaluation_seed": args.evaluation_seed,
        "samples_per_puzzle": args.samples,
        "temperature": args.temperature,
        "selection_policy": "energy_only",
        "backend_exact_type": "KaiwuBackend",
        "task_mode": "sampling",
        "cim_sample_number": args.cim_sample_number,
        "cim_max_spins": args.cim_max_spins,
        "requested_device_profile": f"spqc-{args.cim_max_spins}",
        "onehot_penalty": args.onehot_penalty,
        "matrix_scale": args.matrix_scale,
        "unary_scale": args.unary_scale,
        "pairwise_scale": args.pairwise_scale,
        "fill_device_capacity": True,
        "maximum_submission_factor": args.maximum_submission_factor,
        "maximum_quantization_resamples": 20,
        "physical_spins_per_block": physical_per_block,
        "blocks_per_task": blocks_per_task,
        "minimum_remote_tasks": minimum_tasks,
        "maximum_remote_tasks_from_submission_budget": maximum_tasks,
        "hard_remote_task_limit": args.max_remote_tasks,
        "kaiwu_project_no": args.kaiwu_project_no,
        "poll_seconds": args.poll_seconds,
        "timeout_seconds": args.timeout_seconds,
        "max_network_attempts": args.max_network_attempts,
        "software_negative_samples": 0,
        "post_cim_gibbs_sweeps": 0,
        "post_cim_local_moves": 0,
        "fallback_backend": None,
        "sudoku_filter_on_candidates": False,
        "resume_boundary": "completed-puzzle-only",
    }


def _validate_run_id(run_id: str, training_run_id: str) -> None:
    if re.fullmatch(r"[A-Za-z0-9_-]{1,48}", run_id) is None:
        raise ValueError("run-id must contain 1..48 ASCII letters, digits, '_' or '-'")
    if run_id == training_run_id:
        raise ValueError("inference run-id must differ from the training run-id")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not args.confirm_remote:
        parser.error("pass --confirm-remote after reviewing the explicit task budget")
    try:
        _validate_arguments(args)
    except ValueError as error:
        parser.error(str(error))

    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {checkpoint}")
    output = args.output.resolve()
    if args.resume:
        _require_resume_output(output)
    else:
        _prepare_new_output(output)
    payload, model, training_audit = _load_complete_model(checkpoint)
    energy = model.to_categorical()
    suite = _build_unique_suite(args.puzzles, args.clues, args.suite_seed)

    free_cells = N_CELLS - args.clues
    physical_per_block = free_cells * N_VALUES + 1
    blocks_per_task = args.cim_max_spins // physical_per_block
    minimum_tasks_per_case = math.ceil(args.samples / blocks_per_task)
    maximum_tasks_per_case = math.ceil(
        args.samples * args.maximum_submission_factor / blocks_per_task
    )
    minimum_tasks = args.puzzles * minimum_tasks_per_case
    maximum_tasks = args.puzzles * maximum_tasks_per_case
    if maximum_tasks > args.max_remote_tasks:
        parser.error(
            f"the reviewed worst-case task budget is {maximum_tasks}, above "
            f"--max-remote-tasks={args.max_remote_tasks}; raise the explicit limit"
        )
    maximum_first_submission_spins = (
        min(blocks_per_task, args.samples * args.maximum_submission_factor)
        * physical_per_block
    )
    if args.cim_max_spins > 550 and maximum_first_submission_spins <= 550:
        parser.error(
            "1000-spin evidence requires at least one possible submission above 550 spins; "
            "increase --samples or --maximum-submission-factor"
        )

    if args.resume:
        preliminary_manifest = _read_json(output / "run_manifest.json")
        saved_config = preliminary_manifest.get("configuration")
        if not isinstance(saved_config, dict):
            raise ValueError("resume manifest has no configuration")
        saved_run_id = saved_config.get("run_id")
        if not isinstance(saved_run_id, str) or not saved_run_id:
            raise ValueError("resume manifest has no run-id")
        if args.run_id is not None and args.run_id != saved_run_id:
            parser.error("--run-id differs from the resume manifest")
        run_id = saved_run_id
    else:
        run_id = args.run_id or (
            f"pureinfer{args.cim_max_spins}_"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")
            + secrets.token_hex(3)
        )
    training_run_id = payload["run_metadata"].get("run_id")
    if not isinstance(training_run_id, str) or not training_run_id:
        raise RuntimeError("checkpoint training lineage has no run-id")
    try:
        _validate_run_id(run_id, training_run_id)
    except ValueError as error:
        parser.error(str(error))

    configuration = _build_configuration(
        args,
        run_id=run_id,
        checkpoint=checkpoint,
        checkpoint_sha256=_sha256_file(checkpoint),
        training_run_id=training_run_id,
        physical_per_block=physical_per_block,
        blocks_per_task=blocks_per_task,
        minimum_tasks=minimum_tasks,
        maximum_tasks=maximum_tasks,
    )
    registry = _registry_from_training_audit(training_audit)
    if args.resume:
        results, prior_remote_tasks = _load_resume_state(
            output,
            configuration=configuration,
            training_audit=training_audit,
            suite=suite,
            energy=energy,
            registry=registry,
        )
    else:
        manifest = {
            "status": "configured",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "configuration": configuration,
            "training_audit": training_audit,
            "suite": _suite_manifest(suite),
        }
        _write_json(output / "run_manifest.json", manifest)
        results = []
        prior_remote_tasks = 0
        _write_json(
            output / "progress.json",
            {
                "status": "running",
                "completed_cases": 0,
                "completed_case_wall_seconds": 0.0,
                "remote_tasks_used": 0,
                "configuration": configuration,
                "results": [],
            },
        )
        print(
            json.dumps(_jsonable(manifest), indent=2, ensure_ascii=False, allow_nan=False)
        )

    backend = KaiwuBackend(
        checkpoint_dir=output / "kaiwu_checkpoints",
        poll_seconds=args.poll_seconds,
        timeout_seconds=args.timeout_seconds,
        max_attempts=args.max_network_attempts,
        project_no=args.kaiwu_project_no,
    )
    if type(backend) is not KaiwuBackend:
        raise RuntimeError("pure-CIM inference requires the exact real KaiwuBackend")
    sampler = KaiwuPerturbAndMapSampler(
        backend=backend,
        onehot_penalty=args.onehot_penalty,
        matrix_scale=args.matrix_scale,
        unary_scale=args.unary_scale,
        pairwise_scale=args.pairwise_scale,
        inner_sample_number=args.cim_sample_number,
        max_physical_spins=args.cim_max_spins,
        requested_device_profile=f"spqc-{args.cim_max_spins}",
        task_mode="sampling",
        fill_device_capacity=True,
        maximum_submission_factor=args.maximum_submission_factor,
        maximum_remote_tasks=args.max_remote_tasks,
        maximum_quantization_resamples=20,
        canonicalize_gauge=True,
        task_prefix=f"cram4x4_{run_id}",
    )
    if type(sampler.backend) is not KaiwuBackend:
        raise RuntimeError("a wrapper, fake, simulator, or fallback backend is forbidden")
    sampler.remote_tasks_used = prior_remote_tasks

    for case in suite[len(results) :]:
        case_index = int(case["case_index"])
        previous_cumulative_tasks = int(sampler.remote_tasks_used)
        before_records = len(backend.solve_records)
        started = time.perf_counter()
        solved = solve_conditionally(
            energy,
            case["puzzle"],
            sampler,
            n_samples=args.samples,
            temperature=args.temperature,
            seed=args.evaluation_seed + case_index,
            selection_policy="energy_only",
            sampler_step=case_index,
        )
        wall_seconds = time.perf_counter() - started
        diagnostics = dict(solved.diagnostics)
        sampler_diagnostics = diagnostics.get("sampler")
        if not isinstance(sampler_diagnostics, dict):
            raise RuntimeError("conditional solver returned no sampler diagnostics")
        task_audit = _validate_task_diagnostics(
            sampler_diagnostics,
            expected_profile=f"spqc-{args.cim_max_spins}",
            expected_max_spins=args.cim_max_spins,
            expected_step=case_index,
            expected_requested_samples=args.samples,
            expected_inner_sample_number=args.cim_sample_number,
            expected_physical_spins=physical_per_block,
            expected_blocks_per_task=blocks_per_task,
            previous_cumulative_tasks=previous_cumulative_tasks,
            registry=registry,
        )
        new_records = backend.solve_records[before_records:]
        if len(new_records) != task_audit["tasks"]:
            raise RuntimeError("backend record count differs from conditional diagnostics")
        if _jsonable(new_records) != _jsonable(
            sampler_diagnostics["backend_task_records"]
        ):
            raise RuntimeError("backend records differ from the sampler evidence journal")
        candidate_audit = _candidate_audit(
            diagnostics,
            energy=energy,
            target=case["target"],
            puzzle=case["puzzle"],
            selected_board=solved.board,
            selected_energy=float(solved.energy),
            expected_samples=args.samples,
            result_samples=int(solved.samples),
            result_valid_samples=int(solved.valid_samples),
        )
        exact = bool(np.array_equal(solved.board, case["target"]))
        valid = bool(is_valid_solution(solved.board, case["puzzle"]))
        if solved.valid != valid:
            raise RuntimeError("conditional result validity differs from recomputation")
        result = {
            "case_index": case_index,
            "puzzle": _compact_board(case["puzzle"]),
            "puzzle_internal": case["puzzle"].tolist(),
            "target": _compact_board(case["target"]),
            "target_internal": case["target"].tolist(),
            "output": _compact_board(solved.board),
            "output_internal": solved.board.tolist(),
            "matching_solution_count": 1,
            "exact": exact,
            "valid": valid,
            "selected_energy": float(solved.energy),
            "samples": int(solved.samples),
            "valid_samples": int(solved.valid_samples),
            "wall_seconds": wall_seconds,
            "remote_task_seconds": float(
                sum(float(record["elapsed_seconds"]) for record in new_records)
            ),
            "candidate_audit": candidate_audit,
            "conditional_diagnostics": diagnostics,
            "real_cim_evidence": sampler_diagnostics,
        }
        results.append(result)
        _write_json(
            output / "progress.json",
            {
                "status": "running",
                "completed_cases": len(results),
                "completed_case_wall_seconds": float(
                    sum(float(item["wall_seconds"]) for item in results)
                ),
                "remote_tasks_used": int(sampler.remote_tasks_used),
                "configuration": configuration,
                "results": results,
            },
        )
        print(
            json.dumps(
                {
                    "case": case_index,
                    "exact": exact,
                    "valid": valid,
                    "candidate_hit": candidate_audit["target_candidate_hit"],
                    "tasks": task_audit["tasks"],
                    "wall_seconds": wall_seconds,
                },
                ensure_ascii=False,
                allow_nan=False,
            )
        )

    if args.cim_max_spins > 550 and not any(
        int(record["submitted_spins"]) > 550
        for result in results
        for record in result["real_cim_evidence"]["backend_task_records"]
    ):
        raise RuntimeError("inference produced no verified submission above 550 spins")
    total_wall = float(sum(float(result["wall_seconds"]) for result in results))
    summary = {
        "puzzles": len(results),
        "exact_count": int(sum(result["exact"] for result in results)),
        "exact_accuracy": float(np.mean([result["exact"] for result in results])),
        "valid_count": int(sum(result["valid"] for result in results)),
        "valid_rate": float(np.mean([result["valid"] for result in results])),
        "candidate_hit_count": int(
            sum(result["candidate_audit"]["target_candidate_hit"] for result in results)
        ),
        "candidate_hit_rate": float(
            np.mean(
                [
                    result["candidate_audit"]["target_candidate_hit"]
                    for result in results
                ]
            )
        ),
        "real_cim_tasks": int(sampler.remote_tasks_used),
        "total_wall_seconds": total_wall,
        "total_remote_task_seconds": float(
            sum(result["remote_task_seconds"] for result in results)
        ),
    }
    report = {
        "status": "complete",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": configuration,
        "training_audit": training_audit,
        "summary": summary,
        "results": results,
    }
    _write_json(output / "results.json", report)
    _write_csv(output / "results.csv", results)
    _write_markdown(output / "REPORT.md", report)
    (output / "progress.json").unlink(missing_ok=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

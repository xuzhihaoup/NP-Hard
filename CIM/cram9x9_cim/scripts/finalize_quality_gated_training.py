#!/usr/bin/env python3
"""Finalize a terminal quality-gated training run without claiming completion.

The training loop deliberately stops *before* updating parameters when a quality
gate fails.  This utility turns the last accepted checkpoint into immutable,
downstream-consumable artifacts while preserving that distinction:

* ``model.pt`` contains the last accepted state plus explicit early-stop metadata;
* ``metrics.json`` has status ``quality_gated_early_stop`` (never ``complete``);
* ``finalization.json`` binds the source evidence and output artifacts by SHA-256;
* ``finalization.sha256`` binds the finalization document itself.

It is intentionally read-only until every checkpoint, schedule, task record,
matrix/result array, source hash, and quantization invariant has passed.  Output
files are created with exclusive-create semantics and are never overwritten.
No backend is imported or called by this module.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np
import torch


STATUS = "quality_gated_early_stop"
SCHEMA_VERSION = 1
OUTPUT_NAMES = (
    "model.pt",
    "metrics.json",
    "finalization.json",
    "finalization.sha256",
)
TASK_RECORD_RE = re.compile(
    r"^step_(?P<step>\d{4})_repeat_(?P<repeat>\d{3})_task_(?P<task>\d{4})\.json$"
)


class FinalizationError(RuntimeError):
    """Raised when frozen evidence does not prove a safe finalization."""


@dataclass(frozen=True)
class ExpectedRun:
    """Pre-registered terminal state expected by the finalizer."""

    planned_steps: int = 30
    accepted_steps: int = 14
    rejected_step: int = 14
    observed_remote_tasks: int = 360
    quantization_scale: float = 48.0
    onehot_integer_level: int = -96
    candidate_policy: str | None = None


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise FinalizationError(message)


def _load_json(path: Path) -> dict[str, Any]:
    _require(path.is_file(), f"missing required JSON: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FinalizationError(f"cannot read valid JSON {path}: {exc}") from exc
    _require(isinstance(value, dict), f"JSON root must be an object: {path}")
    return value


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_array_bytes(array: np.ndarray) -> str:
    """Hash convention used by the real-CIM sampler task records."""

    return hashlib.sha256(
        np.ascontiguousarray(array).tobytes(order="C")
    ).hexdigest()


def _sha256_model_parameters(payload: Mapping[str, Any]) -> str:
    """Reproduce the training loop's named-parameter hash for K then B."""

    digest = hashlib.sha256()
    for name in ("K", "B"):
        value = payload.get(name)
        _require(torch.is_tensor(value), f"checkpoint {name} is not a tensor")
        array = np.ascontiguousarray(value.detach().cpu().numpy())
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _semantic_equal(left: Any, right: Any) -> bool:
    """Exact recursive equality suitable for two trusted torch checkpoints."""

    if torch.is_tensor(left) or torch.is_tensor(right):
        return bool(
            torch.is_tensor(left)
            and torch.is_tensor(right)
            and left.dtype == right.dtype
            and tuple(left.shape) == tuple(right.shape)
            and torch.equal(left.cpu(), right.cpu())
        )
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return bool(
            isinstance(left, np.ndarray)
            and isinstance(right, np.ndarray)
            and left.dtype == right.dtype
            and left.shape == right.shape
            and np.array_equal(left, right)
        )
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        return bool(
            isinstance(left, Mapping)
            and isinstance(right, Mapping)
            and set(left) == set(right)
            and all(_semantic_equal(left[key], right[key]) for key in left)
        )
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        return bool(
            type(left) is type(right)
            and len(left) == len(right)
            and all(_semantic_equal(a, b) for a, b in zip(left, right))
        )
    return bool(left == right)


def _load_checkpoint(path: Path) -> dict[str, Any]:
    _require(path.is_file(), f"missing checkpoint: {path}")
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # torch exposes several serialization exceptions
        raise FinalizationError(f"cannot safely load checkpoint {path}: {exc}") from exc
    _require(isinstance(value, dict), f"checkpoint root must be a dict: {path}")
    return value


def _validate_regularization_manifest(
    manifest: dict[str, Any], initialization: dict[str, Any] | None
) -> dict[str, Any] | None:
    training = manifest.get("training_config")
    _require(isinstance(training, dict), "manifest training_config is missing")
    regularization = manifest.get("regularization")
    requires_record = (
        initialization is not None
        or "nonpeer_l1" in training
        or "nonpeer_l1_mode" in training
    )
    if regularization is None and not requires_record:
        return None  # Legacy finalized runs predate explicit regularization evidence.
    _require(
        isinstance(regularization, dict),
        "manifest regularization provenance is missing",
    )
    nonpeer_l1 = training.get("nonpeer_l1")
    nonpeer_mode = training.get("nonpeer_l1_mode")
    _require(
        regularization.get("nonpeer_l1") == nonpeer_l1,
        "manifest nonpeer_l1 regularization/config mismatch",
    )
    _require(
        regularization.get("nonpeer_l1_mode") == nonpeer_mode,
        "manifest nonpeer_l1_mode regularization/config mismatch",
    )
    _require(
        nonpeer_mode in {"elementwise", "table-group"},
        "manifest has unsupported nonpeer_l1_mode",
    )
    try:
        strength = float(nonpeer_l1)
        learning_rate = float(training["learning_rate"])
    except (KeyError, TypeError, ValueError) as exc:
        raise FinalizationError(
            "manifest has invalid nonpeer regularization hyperparameters"
        ) from exc
    _require(
        np.isfinite(strength) and strength >= 0,
        "manifest nonpeer_l1 must be finite and nonnegative",
    )
    threshold = regularization.get(
        "nonpeer_l1_soft_threshold_per_accepted_update"
    )
    _require(
        isinstance(threshold, (int, float))
        and np.isclose(
            float(threshold), strength * learning_rate, rtol=0.0, atol=1e-15
        ),
        "manifest nonpeer threshold differs from lr*nonpeer_l1",
    )
    _require(
        regularization.get("smooth_l2_on_K_and_B") == training.get("l2"),
        "manifest smooth L2 regularization/config mismatch",
    )
    if initialization is not None and initialization.get("mode") == (
        "finalized-parent-K-B-only"
    ):
        _require(
            regularization.get("warm_start_initial_nonpeer_soft_threshold")
            == initialization.get("initial_nonpeer_soft_threshold"),
            "warm-start initial threshold provenance mismatch",
        )
        _require(
            regularization.get("warm_start_initial_nonpeer_proximal_mode")
            == initialization.get("initial_nonpeer_proximal_mode"),
            "warm-start initial proximal-mode provenance mismatch",
        )
    return regularization


def _validate_requested_onehot_level(
    record: Mapping[str, Any],
    *,
    requested_key: str,
    label: str,
    expected: ExpectedRun,
) -> dict[str, Any]:
    """Resolve an explicit integer target or derive it from ``P`` and ``S``.

    Older runs explicitly requested an integer one-hot edge (for example
    ``-96``). Newer runs may instead request a floating one-hot penalty and
    leave the integer-level field ``None``. Both representations are accepted
    only when they resolve to the independently supplied expected level.
    """

    requested = record.get(requested_key)
    if requested is not None:
        _require(
            isinstance(requested, int) and not isinstance(requested, bool),
            f"{label} requested one-hot integer level is not an integer",
        )
        _require(
            requested == expected.onehot_integer_level,
            f"{label} one-hot integer level mismatch",
        )

    penalty_raw = record.get("onehot_penalty")
    penalty: float | None = None
    derived: int | None = None
    if penalty_raw is not None:
        try:
            penalty = float(penalty_raw)
        except (TypeError, ValueError) as exc:
            raise FinalizationError(f"{label} one-hot penalty is invalid") from exc
        _require(
            np.isfinite(penalty) and penalty > 0,
            f"{label} one-hot penalty is not finite and positive",
        )
        derived = int(
            np.rint(-penalty * float(expected.quantization_scale) / 4.0)
        )
        _require(
            derived == expected.onehot_integer_level,
            f"{label} penalty/scale-derived one-hot integer level mismatch",
        )

    _require(
        requested is not None or derived is not None,
        f"{label} omits both requested integer level and one-hot penalty",
    )
    return {
        "requested_onehot_integer_level": requested,
        "onehot_penalty": penalty,
        "derived_onehot_integer_level": derived,
        "resolution": "explicit" if requested is not None else "penalty-and-scale",
    }


def _validate_initialization_manifest(
    run_dir: Path, manifest: dict[str, Any]
) -> dict[str, Any] | None:
    """Audit the child initialization and, for continuation, its parent chain."""

    initialization = manifest.get("initialization")
    if initialization is None:
        return None  # Legacy manifests are preserved but never relabeled here.
    _require(isinstance(initialization, dict), "manifest initialization is invalid")
    initial_path = run_dir / "checkpoints" / "initial.pt"
    initial = _load_checkpoint(initial_path)
    _require(
        initial.get("initialization") == initialization,
        "initial checkpoint/manifest initialization mismatch",
    )
    _require(
        int(initial.get("step", -2)) == -1
        and initial.get("history") == []
        and int(initial.get("remote_tasks_used", -1)) == 0,
        "initial checkpoint is not a fresh child state",
    )
    optimizer = initial.get("optimizer")
    _require(
        isinstance(optimizer, dict) and optimizer.get("state") == {},
        "initial checkpoint optimizer was not reset",
    )
    mode = initialization.get("mode")
    if mode == "exact-zero":
        _require(
            initialization.get("optimizer_reset") is True,
            "exact-zero initialization does not reset optimizer",
        )
        _require(
            bool(torch.count_nonzero(initial["K"])) is False
            and bool(torch.count_nonzero(initial["B"])) is False,
            "run labeled exact-zero has nonzero initial K/B",
        )
        _require(
            manifest.get("model", {}).get("initialization")
            == "exactly zero K and B",
            "exact-zero model initialization description is mislabeled",
        )
        return initialization
    _require(
        mode == "finalized-parent-K-B-only",
        f"unsupported manifest initialization mode: {mode!r}",
    )
    _require(
        manifest.get("model", {}).get("initialization")
        == "K/B-only from finalized parent; fresh optimizer and child state",
        "warm-start model initialization description is mislabeled",
    )
    required_flags = {
        "loaded_tensors": ["K", "B"],
        "optimizer_state_loaded": False,
        "optimizer_reset": True,
        "rng_reset_to_child_seed": True,
        "history_reset": True,
        "step_reset_to": -1,
        "remote_tasks_reset_to": 0,
    }
    for key, expected in required_flags.items():
        _require(
            initialization.get(key) == expected,
            f"warm-start initialization mismatch for {key}",
        )
    child_sha = _sha256_model_parameters(initial)
    _require(
        initialization.get("child_initial_model_parameter_sha256") == child_sha,
        "warm-start child initial parameter hash mismatch",
    )

    path_fields = (
        "parent_checkpoint_path",
        "parent_manifest_path",
        "parent_finalization_path",
    )
    paths: dict[str, Path] = {}
    for field in path_fields:
        raw = initialization.get(field)
        _require(
            isinstance(raw, str) and bool(raw),
            f"warm-start initialization omits {field}",
        )
        paths[field] = Path(raw).resolve()
        _require(paths[field].is_file(), f"warm-start artifact is missing: {paths[field]}")
    parent_checkpoint = paths["parent_checkpoint_path"]
    parent_manifest_path = paths["parent_manifest_path"]
    parent_finalization_path = paths["parent_finalization_path"]
    parent_root = parent_checkpoint.parent
    _require(
        parent_manifest_path.parent == parent_root
        and parent_finalization_path.parent == parent_root
        and parent_root != run_dir.resolve(),
        "warm-start parent artifacts do not share a distinct run root",
    )
    for path, field in (
        (parent_checkpoint, "parent_checkpoint_sha256"),
        (parent_manifest_path, "parent_manifest_sha256"),
        (parent_finalization_path, "parent_finalization_sha256"),
    ):
        _require(
            _sha256_file(path) == initialization.get(field),
            f"warm-start parent hash mismatch for {field}",
        )
    sidecar = parent_finalization_path.with_name("finalization.sha256")
    _require(sidecar.is_file(), "warm-start parent finalization sidecar is missing")
    _require(
        _sha256_file(sidecar)
        == initialization.get("parent_finalization_sidecar_sha256"),
        "warm-start parent finalization sidecar hash mismatch",
    )
    finalization_sha = _sha256_file(parent_finalization_path)
    _require(
        sidecar.read_text(encoding="utf-8").strip().split()
        == [finalization_sha, "finalization.json"],
        "warm-start parent finalization sidecar is invalid",
    )

    parent_checkpoint_payload = _load_checkpoint(parent_checkpoint)
    parent_parameter_sha = _sha256_model_parameters(parent_checkpoint_payload)
    _require(
        parent_parameter_sha == initialization.get("parent_model_parameter_sha256"),
        "warm-start parent parameter hash mismatch",
    )
    parent_manifest = _load_json(parent_manifest_path)
    parent_finalization = _load_json(parent_finalization_path)
    parent_run_id = initialization.get("parent_run_id")
    _require(
        parent_manifest.get("run_id") == parent_run_id
        and parent_finalization.get("run_id") == parent_run_id
        and parent_checkpoint_payload.get("metadata", {}).get("run_id")
        == parent_run_id,
        "warm-start parent run identity mismatch",
    )
    _require(
        parent_finalization.get("status") == initialization.get("parent_status"),
        "warm-start parent terminal status mismatch",
    )
    _require(
        parent_finalization.get("accepted_steps")
        == initialization.get("parent_accepted_steps")
        and parent_finalization.get("last_accepted_step")
        == initialization.get("parent_last_accepted_step"),
        "warm-start parent accepted-step provenance mismatch",
    )
    _require(
        parent_finalization.get("evidence_statement_sha256")
        == initialization.get("parent_evidence_statement_sha256"),
        "warm-start parent evidence-statement hash mismatch",
    )
    _require(
        parent_finalization.get("artifacts", {}).get("model.pt", {}).get(
            "sha256"
        )
        == initialization.get("parent_checkpoint_sha256"),
        "warm-start parent finalization does not bind model.pt",
    )
    source_hashes = parent_finalization.get("source_evidence_sha256", {})
    _require(
        source_hashes.get("run_manifest.json")
        == initialization.get("parent_manifest_sha256")
        and source_hashes.get("accepted_model_parameter_sha256")
        == initialization.get("parent_model_parameter_sha256"),
        "warm-start parent finalization source chain mismatch",
    )
    return initialization


def _validate_manifest(
    run_dir: Path, manifest: dict[str, Any], expected: ExpectedRun
) -> dict[str, Any]:
    run_id = manifest.get("run_id")
    _require(isinstance(run_id, str) and run_id, "manifest has no run_id")
    training = manifest.get("training_config")
    hardware = manifest.get("hardware")
    negative = manifest.get("negative_phase")
    sampler = manifest.get("sampler")
    _require(isinstance(training, dict), "manifest training_config is missing")
    _require(isinstance(hardware, dict), "manifest hardware is missing")
    _require(isinstance(negative, dict), "manifest negative_phase is missing")
    _require(isinstance(sampler, dict), "manifest sampler is missing")
    initialization = _validate_initialization_manifest(run_dir, manifest)
    regularization = _validate_regularization_manifest(manifest, initialization)

    candidate_policy = str(
        training.get(
            "candidate_policy",
            sampler.get("candidate_policy", "all_returned"),
        )
    )
    _require(
        candidate_policy in {"all_returned", "blockwise_map"},
        "manifest has unsupported candidate policy",
    )
    for label, document in (("sampler", sampler), ("negative phase", negative)):
        recorded = document.get("candidate_policy")
        if recorded is not None:
            _require(
                recorded == candidate_policy,
                f"manifest {label} candidate policy mismatch",
            )
    if expected.candidate_policy is not None:
        _require(
            candidate_policy == expected.candidate_policy,
            "manifest candidate policy differs from the expected run",
        )

    _require(int(training.get("steps", -1)) == expected.planned_steps, "planned step count mismatch")
    _require(
        float(training.get("quantization_scale", float("nan")))
        == expected.quantization_scale,
        "training quantization scale mismatch",
    )
    _require(
        float(negative.get("quantization_scale", float("nan")))
        == expected.quantization_scale,
        "negative-phase quantization scale mismatch",
    )
    _require(
        float(sampler.get("quantization_scale", float("nan")))
        == expected.quantization_scale,
        "sampler quantization scale mismatch",
    )
    training_onehot = _validate_requested_onehot_level(
        training,
        requested_key="onehot_integer_level",
        label="training",
        expected=expected,
    )
    _require(
        int(negative.get("expected_onehot_same_variable_integer_edge", 10**9))
        == expected.onehot_integer_level,
        "negative-phase one-hot integer level mismatch",
    )
    sampler_onehot = _validate_requested_onehot_level(
        sampler,
        requested_key="requested_onehot_integer_level",
        label="sampler",
        expected=expected,
    )
    if (
        training_onehot["onehot_penalty"] is not None
        and sampler_onehot["onehot_penalty"] is not None
    ):
        _require(
            training_onehot["onehot_penalty"]
            == sampler_onehot["onehot_penalty"],
            "training/sampler one-hot penalties differ",
        )
    _require(
        str(negative.get("quantization", "")).startswith(
            "one fixed positive zero-preserving"
        ),
        "manifest does not declare fixed zero-preserving quantization",
    )
    _require(
        negative.get("quality_retry_policy")
        == (
            "execute every pre-registered repeat regardless of row quality, then "
            "reject the entire optimizer step before update if any perturbation "
            "cluster fails; never resubmit or selectively discard a repeat"
        ),
        "manifest quality/no-retry policy mismatch",
    )

    perturbations = int(training.get("perturbations_per_step", -1))
    repeats = int(training.get("hardware_repeats_per_perturbation", -1))
    tasks_per_step = perturbations * repeats
    _require(perturbations > 0 and repeats > 0, "invalid perturbation/repeat counts")
    if candidate_policy == "blockwise_map":
        _require(
            repeats == 1,
            "blockwise-MAP manifest must submit each perturbation exactly once",
        )
        _require(
            negative.get("one_integer_map_winner_per_perturbation") is True,
            "blockwise-MAP manifest omits one-winner semantics",
        )
        _require(
            negative.get("all_onehot_valid_rows_retained_with_multiplicity")
            is False,
            "blockwise-MAP manifest claims all returned rows were retained",
        )
    _require(
        int(hardware.get("remote_tasks_per_step", -1)) == tasks_per_step,
        "manifest tasks-per-step mismatch",
    )
    _require(
        int(hardware.get("planned_remote_tasks", -1))
        == expected.planned_steps * tasks_per_step,
        "manifest planned remote-task count mismatch",
    )
    sample_number = int(hardware.get("sample_number_per_task", -1))
    physical_spins = int(hardware.get("physical_spins_per_full_block", -1))
    _require(sample_number > 0 and physical_spins > 0, "invalid hardware dimensions")
    model = manifest.get("model")
    _require(isinstance(model, dict), "manifest model description is missing")
    has_logical_spins = "logical_spins_per_full_block" in hardware
    has_reference_spins = "reference_spins_per_full_block" in hardware
    _require(
        has_logical_spins == has_reference_spins,
        "manifest provides an incomplete logical/reference spin layout",
    )
    explicit_categorical_layout = has_logical_spins and has_reference_spins
    if explicit_categorical_layout:
        logical_spins = int(hardware["logical_spins_per_full_block"])
        reference_spins = int(hardware["reference_spins_per_full_block"])
        values = int(model.get("values", -1))
        _require(
            logical_spins > 0
            and reference_spins > 0
            and logical_spins + reference_spins == physical_spins,
            "manifest logical/reference spin dimensions are invalid",
        )
        _require(
            values > 1 and logical_spins % values == 0,
            "manifest categorical value count is invalid",
        )
    else:
        # Historical evidence manifests predate the explicit categorical layout
        # fields.  Preserve their original structural/hash audit, but do not
        # guess which matrix entries are one-hot couplings.  Current training
        # manifests always provide both dimensions and therefore take the
        # strict, position-level matrix audit above and below.
        logical_spins = physical_spins
        reference_spins = 0
        values = int(model.get("values", 1))

    source_hashes = manifest.get("source_sha256")
    _require(isinstance(source_hashes, dict) and source_hashes, "manifest source hashes are missing")
    verified_sources: dict[str, str] = {}
    for raw_path, recorded_hash in sorted(source_hashes.items()):
        path = Path(raw_path)
        if not path.is_absolute():
            path = (run_dir / path).resolve()
        _require(path.is_file(), f"manifest source file is missing: {path}")
        actual = _sha256_file(path)
        _require(actual == recorded_hash, f"manifest source hash mismatch: {path}")
        verified_sources[str(path)] = actual

    return {
        "run_id": run_id,
        "perturbations": perturbations,
        "repeats": repeats,
        "tasks_per_step": tasks_per_step,
        "sample_number": sample_number,
        "physical_spins": physical_spins,
        "logical_spins": logical_spins,
        "reference_spins": reference_spins,
        "categorical_values": values,
        "explicit_categorical_layout": explicit_categorical_layout,
        "candidate_policy": candidate_policy,
        "training_onehot": training_onehot,
        "sampler_onehot": sampler_onehot,
        "initialization": initialization,
        "regularization": regularization,
        "verified_source_sha256": verified_sources,
    }


def _validate_terminal_state(
    run_dir: Path,
    progress: dict[str, Any],
    rejection: dict[str, Any],
    expected: ExpectedRun,
) -> None:
    _require(progress.get("status") == "quality_rejected_before_update", "progress is not a terminal quality rejection")
    _require(int(progress.get("configured_steps", -1)) == expected.planned_steps, "progress planned-step mismatch")
    _require(int(progress.get("completed_steps", -1)) == expected.accepted_steps, "progress accepted-step mismatch")
    _require(int(progress.get("rejected_step", -1)) == expected.rejected_step, "progress rejected-step mismatch")
    _require(progress.get("parameters_updated") is False, "progress does not prove parameters_updated=false")
    _require(
        int(progress.get("remote_tasks_used_observed", -1))
        == expected.observed_remote_tasks,
        "progress observed remote-task count mismatch",
    )
    rejection_path = Path(str(progress.get("rejection_record", "")))
    _require(rejection_path.resolve() == (run_dir / "rejected_steps" / f"step_{expected.rejected_step:04d}.json").resolve(), "progress rejection-record path mismatch")

    _require(rejection.get("status") == "quality_rejected_before_update", "rejection status mismatch")
    _require(int(rejection.get("step", -1)) == expected.rejected_step, "rejection step mismatch")
    _require(rejection.get("parameters_updated") is False, "rejection parameters_updated is not false")
    _require(rejection.get("optimizer_updated") is False, "rejection optimizer_updated is not false")
    _require(rejection.get("latest_checkpoint_advanced") is False, "rejection latest checkpoint advanced")
    _require(rejection.get("quality_retry_allowed") is False, "quality retry is not explicitly forbidden")
    _require(int(rejection.get("checkpoint_step", -1)) == expected.rejected_step - 1, "rejection checkpoint step mismatch")
    _require(
        int(rejection.get("remote_tasks_used_observed", -1))
        == expected.observed_remote_tasks,
        "rejection observed remote-task count mismatch",
    )
    if expected.candidate_policy is not None:
        _require(
            rejection.get("candidate_policy") == expected.candidate_policy,
            "rejection candidate policy differs from the expected run",
        )
        _require(
            rejection.get("all_returned_samples_used")
            is (expected.candidate_policy == "all_returned"),
            "rejection row-retention semantics mismatch",
        )
    _require(isinstance(rejection.get("reason"), str) and rejection["reason"], "rejection reason is missing")


def _validate_checkpoints(
    run_dir: Path,
    rejection: dict[str, Any],
    expected: ExpectedRun,
    *,
    accepted_remote_tasks: int,
    manifest_info: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    latest_path = run_dir / "checkpoints" / "latest.pt"
    accepted_path = run_dir / "checkpoints" / f"step_{expected.rejected_step - 1:04d}.pt"
    latest_sha = _sha256_file(latest_path)
    accepted_sha = _sha256_file(accepted_path)
    _require(
        latest_sha == rejection.get("latest_checkpoint_sha256"),
        "latest checkpoint hash differs from rejection evidence",
    )
    latest = _load_checkpoint(latest_path)
    accepted = _load_checkpoint(accepted_path)
    _require(_semantic_equal(latest, accepted), "latest checkpoint is not semantically identical to last accepted checkpoint")
    _require(int(latest.get("step", -1)) == expected.rejected_step - 1, "latest checkpoint step mismatch")
    history = latest.get("history")
    _require(isinstance(history, list), "checkpoint history is missing")
    _require(len(history) == expected.accepted_steps, "checkpoint history length mismatch")
    _require(
        [int(row.get("step", -1)) for row in history]
        == list(range(expected.accepted_steps)),
        "checkpoint history is not exactly 0..last accepted step",
    )
    config = latest.get("config")
    _require(isinstance(config, dict), "checkpoint config is missing")
    _require(int(config.get("steps", -1)) == expected.planned_steps, "checkpoint planned-step mismatch")
    _require(float(config.get("required_quantization_scale", float("nan"))) == expected.quantization_scale, "checkpoint quantization scale mismatch")
    metadata = latest.get("metadata")
    _require(isinstance(metadata, dict), "checkpoint metadata is missing")
    initialization = manifest_info.get("initialization")
    regularization = manifest_info.get("regularization")
    if initialization is not None:
        _require(
            latest.get("initialization") == initialization,
            "checkpoint/manifest initialization mismatch",
        )
        _require(
            metadata.get("initialization") == initialization,
            "checkpoint metadata/manifest initialization mismatch",
        )
        if initialization.get("mode") == "exact-zero":
            _require(
                metadata.get("provenance") == "real-Kaiwu-CIM-only-from-zero",
                "exact-zero run metadata provenance is mislabeled",
            )
        else:
            _require(
                metadata.get("provenance")
                == "real-Kaiwu-CIM-warm-start-finalized-parent-K-B-only",
                "warm-start run metadata provenance is mislabeled as from-zero",
            )
    if regularization is not None:
        _require(
            metadata.get("regularization") == regularization,
            "checkpoint metadata/manifest regularization mismatch",
        )
        _require(
            config.get("nonpeer_l1") == regularization.get("nonpeer_l1"),
            "checkpoint nonpeer_l1 differs from manifest",
        )
        _require(
            config.get("nonpeer_l1_mode")
            == regularization.get("nonpeer_l1_mode"),
            "checkpoint nonpeer_l1_mode differs from manifest",
        )
    _require(
        int(latest.get("remote_tasks_used", -1)) == accepted_remote_tasks,
        "checkpoint accepted remote-task count mismatch",
    )
    parameter_sha = _sha256_model_parameters(latest)
    _require(parameter_sha == rejection.get("model_parameter_sha256"), "accepted model parameter hash mismatch")
    return latest, {
        "latest_checkpoint_sha256": latest_sha,
        "last_accepted_checkpoint_sha256": accepted_sha,
        "accepted_model_parameter_sha256": parameter_sha,
    }


def _validate_task_evidence(
    run_dir: Path,
    manifest_info: dict[str, Any],
    rejection: dict[str, Any],
    expected: ExpectedRun,
) -> dict[str, Any]:
    tasks_per_step = int(manifest_info["tasks_per_step"])
    repeats = int(manifest_info["repeats"])
    perturbations = int(manifest_info["perturbations"])
    sample_number = int(manifest_info["sample_number"])
    physical_spins = int(manifest_info["physical_spins"])
    logical_spins = int(manifest_info["logical_spins"])
    categorical_values = int(manifest_info["categorical_values"])
    explicit_categorical_layout = bool(
        manifest_info["explicit_categorical_layout"]
    )
    candidate_policy = str(manifest_info["candidate_policy"])
    same_variable_upper: np.ndarray | None = None
    if explicit_categorical_layout:
        logical_variables = np.arange(logical_spins) // categorical_values
        same_variable_upper = np.triu(
            np.ones((logical_spins, logical_spins), dtype=bool), 1
        ) & (logical_variables[:, None] == logical_variables[None, :])
        _require(
            bool(same_variable_upper.any()),
            "manifest describes no same-variable one-hot edges",
        )
    accepted_count = expected.accepted_steps * tasks_per_step
    rejected_count = tasks_per_step
    _require(accepted_count + rejected_count == expected.observed_remote_tasks, "expected remote-task arithmetic mismatch")

    record_dir = run_dir / "task_records"
    raw_dir = run_dir / "raw_tasks"
    input_dir = run_dir / "inputs"
    schedule_dir = run_dir / "submission_schedules"
    record_paths = sorted(record_dir.glob("*.json"))
    raw_paths = sorted(raw_dir.glob("*.npz"))
    input_paths = sorted(input_dir.glob("*.npy"))
    schedule_paths = sorted(schedule_dir.glob("*.json"))
    _require(len(record_paths) == expected.observed_remote_tasks, "task-record count mismatch")
    _require(len(raw_paths) == expected.observed_remote_tasks, "raw-task count mismatch")
    _require(len(input_paths) == expected.observed_remote_tasks, "input-matrix count mismatch")
    _require(len(schedule_paths) == expected.accepted_steps + 1, "submission-schedule count mismatch")

    actual_names = {path.name for path in record_paths}
    expected_names: set[str] = set()
    record_names_by_step: dict[int, list[str]] = {}
    evidence_digest = hashlib.sha256()
    map_winners = 0
    map_invalid_minima = 0

    for step in range(expected.accepted_steps + 1):
        schedule_path = schedule_dir / f"step_{step:04d}.json"
        schedule = _load_json(schedule_path)
        _require(schedule.get("status") == "pre_registered_before_any_remote_submission", f"step {step} schedule status mismatch")
        _require(int(schedule.get("step", -1)) == step, f"step {step} schedule step mismatch")
        _require(int(schedule.get("perturbations", -1)) == perturbations, f"step {step} perturbation count mismatch")
        _require(int(schedule.get("hardware_repeats_per_perturbation", -1)) == repeats, f"step {step} repeat count mismatch")
        rounds = schedule.get("randomized_complete_block_rounds")
        _require(isinstance(rounds, list) and len(rounds) == repeats, f"step {step} complete-block rounds mismatch")
        for repeat_id, row in enumerate(rounds):
            _require(int(row.get("repeat_id", -1)) == repeat_id, f"step {step} round repeat mismatch")
            _require(sorted(int(x) for x in row.get("perturbation_order", [])) == list(range(perturbations)), f"step {step} round is not a perturbation permutation")

        planned = schedule.get("planned_tasks")
        _require(isinstance(planned, list) and len(planned) == tasks_per_step, f"step {step} planned task count mismatch")
        planned_by_slot: dict[tuple[int, int], dict[str, Any]] = {}
        perturbation_hashes: dict[int, set[str]] = {
            index: set() for index in range(perturbations)
        }
        for item in planned:
            slot = (int(item.get("repeat_id", -1)), int(item.get("round_shard", -1)))
            _require(slot not in planned_by_slot, f"step {step} duplicate planned slot {slot}")
            planned_by_slot[slot] = item
            ids = item.get("perturbation_ids")
            _require(isinstance(ids, list) and len(ids) == 1, f"step {step} task must contain one perturbation")
            perturbation_id = int(ids[0])
            _require(0 <= perturbation_id < perturbations, f"step {step} invalid perturbation id")
            hashes = item.get("integer_matrix_sha256")
            _require(isinstance(hashes, list) and hashes == [item.get("packed_matrix_sha256")], f"step {step} planned matrix hashes disagree")
            perturbation_hashes[perturbation_id].add(str(item["packed_matrix_sha256"]))
        _require(
            set(planned_by_slot)
            == {(repeat_id, shard) for repeat_id in range(repeats) for shard in range(perturbations)},
            f"step {step} planned slots are incomplete",
        )
        _require(all(len(hashes) == 1 for hashes in perturbation_hashes.values()), f"step {step} repeats do not share one matrix per perturbation")

        step_task_names: list[str] = []
        for repeat_id in range(repeats):
            for shard in range(perturbations):
                stem = f"step_{step:04d}_repeat_{repeat_id:03d}_task_{shard:04d}"
                record_path = record_dir / f"{stem}.json"
                raw_path = raw_dir / f"{stem}.npz"
                input_path = input_dir / f"{stem}.npy"
                expected_names.add(record_path.name)
                record = _load_json(record_path)
                match = TASK_RECORD_RE.match(record_path.name)
                _require(match is not None, f"invalid task-record filename: {record_path.name}")
                planned_item = planned_by_slot[(repeat_id, shard)]
                task_index = repeat_id * perturbations + shard
                _require(int(record.get("step", -1)) == step, f"{stem} record step mismatch")
                _require(int(record.get("task_index", -1)) == task_index, f"{stem} task index mismatch")
                _require(int(record.get("repeat_id", -1)) == repeat_id, f"{stem} repeat mismatch")
                _require(int(record.get("round_shard", -1)) == shard, f"{stem} shard mismatch")
                for key in ("perturbation_ids", "task_name", "packed_matrix_sha256"):
                    _require(record.get(key) == planned_item.get(key), f"{stem} differs from pre-registered {key}")
                _require(record.get("packed_shape") == [physical_spins, physical_spins], f"{stem} packed shape mismatch")
                _require(record.get("returned_shape") == [sample_number, physical_spins], f"{stem} returned shape mismatch")
                blocks = record.get("blocks")
                _require(isinstance(blocks, list) and len(blocks) == 1, f"{stem} block count mismatch")
                block = blocks[0]
                _require(float(block.get("zero_preserving_scale", float("nan"))) == expected.quantization_scale, f"{stem} zero-preserving scale mismatch")
                _require(float(block.get("common_step_scale", float("nan"))) == expected.quantization_scale, f"{stem} common scale mismatch")
                _require(float(block.get("configured_quantization_scale", float("nan"))) == expected.quantization_scale, f"{stem} configured scale mismatch")
                _require(block.get("quantization_scale_policy") == "fixed-across-training", f"{stem} scale policy mismatch")
                _require(int(block.get("expected_onehot_same_variable_integer_edge", 10**9)) == expected.onehot_integer_level, f"{stem} one-hot integer edge mismatch")
                _require(int(block.get("exact_zero_to_nonzero", -1)) == 0, f"{stem} has zero-to-nonzero leakage")
                _require(float(block.get("same_variable_onehot_edge_survival_rate", float("nan"))) == 1.0, f"{stem} one-hot edge survival mismatch")
                _require(float(block.get("reference_sync_coupling_survival_rate", float("nan"))) == 1.0, f"{stem} reference-sync survival mismatch")
                _require(int(block.get("returned_rows", -1)) == sample_number, f"{stem} returned-row count mismatch")
                _require(block.get("task_name") == record.get("task_name"), f"{stem} block task name mismatch")
                _require(block.get("integer_matrix_sha256") == record.get("packed_matrix_sha256"), f"{stem} block matrix hash mismatch")

                backend = record.get("backend_record")
                _require(isinstance(backend, dict), f"{stem} backend evidence is missing")
                _require(backend.get("source") == "kaiwu.cim.CIMOptimizer.solve", f"{stem} is not real-CIM evidence")
                _require(backend.get("task_mode") == "sampling", f"{stem} backend mode mismatch")
                _require(backend.get("task_name") == record.get("task_name"), f"{stem} backend task name mismatch")
                _require(backend.get("matrix_sha256") == record.get("packed_matrix_sha256"), f"{stem} backend matrix hash mismatch")
                _require(backend.get("result_sha256") == record.get("raw_result_sha256"), f"{stem} backend result hash mismatch")
                _require(backend.get("returned_shape") == [sample_number, physical_spins], f"{stem} backend returned shape mismatch")

                _require(input_path.is_file(), f"missing input matrix: {input_path}")
                matrix = np.load(input_path, allow_pickle=False)
                _require(matrix.shape == (physical_spins, physical_spins), f"{stem} input shape mismatch")
                _require(_sha256_array_bytes(matrix) == record.get("packed_matrix_sha256"), f"{stem} input matrix hash mismatch")
                if explicit_categorical_layout:
                    _require(
                        same_variable_upper is not None,
                        "internal one-hot layout audit state is missing",
                    )
                    observed_onehot = matrix[:logical_spins, :logical_spins][
                        same_variable_upper
                    ]
                    _require(
                        bool(
                            np.all(
                                observed_onehot == expected.onehot_integer_level
                            )
                        ),
                        f"{stem} actual one-hot integer edge mismatch",
                    )
                _require(raw_path.is_file(), f"missing raw result: {raw_path}")
                with np.load(raw_path, allow_pickle=False) as archive:
                    _require(set(archive.files) == {"raw", "packed_matrix"}, f"{stem} raw archive keys mismatch")
                    raw = archive["raw"]
                    raw_matrix = archive["packed_matrix"]
                _require(raw.shape == (sample_number, physical_spins), f"{stem} raw result shape mismatch")
                _require(_sha256_array_bytes(raw) == record.get("raw_result_sha256"), f"{stem} raw result hash mismatch")
                _require(np.array_equal(raw_matrix, matrix), f"{stem} archived/input matrices differ")
                if candidate_policy == "blockwise_map":
                    energies = -np.einsum(
                        "bi,ij,bj->b",
                        raw.astype(np.int64, copy=False),
                        matrix.astype(np.int64, copy=False),
                        raw.astype(np.int64, copy=False),
                    )
                    minimum = int(energies.min())
                    first_minimum = int(np.flatnonzero(energies == minimum)[0])
                    _require(
                        int(block.get("selected_row_index", -1)) == first_minimum,
                        f"{stem} blockwise-MAP did not select the first exact minimum",
                    )
                    _require(
                        float(block.get("selected_integer_energy", float("nan")))
                        == float(minimum)
                        and float(block.get("integer_energy_minimum", float("nan")))
                        == float(minimum),
                        f"{stem} blockwise-MAP minimum-energy evidence mismatch",
                    )
                    selected = raw[first_minimum]
                    references = int(manifest_info["reference_spins"])
                    aligned = bool(
                        references > 0
                        and np.all(selected[-references:] == selected[-1])
                    )
                    onehot_valid = False
                    decoded: list[int] | None = None
                    if aligned and explicit_categorical_layout:
                        logical = selected[:logical_spins] * selected[-1]
                        binary = ((logical + 1) // 2).reshape(
                            -1, categorical_values
                        )
                        onehot_valid = bool(np.all(binary.sum(axis=1) == 1))
                        if onehot_valid:
                            decoded = binary.argmax(axis=1).astype(int).tolist()
                    retained = int(block.get("retained_states", -1))
                    _require(
                        block.get("selected_reference_aligned") is aligned
                        and block.get("selected_onehot_valid") is onehot_valid,
                        f"{stem} blockwise-MAP validity evidence mismatch",
                    )
                    _require(
                        retained == int(aligned and onehot_valid),
                        f"{stem} blockwise-MAP retained-state count mismatch",
                    )
                    _require(
                        block.get("selected_categorical_state") == decoded,
                        f"{stem} blockwise-MAP decoded state mismatch",
                    )
                    if retained:
                        map_winners += 1
                    else:
                        map_invalid_minima += 1
                step_task_names.append(str(record["task_name"]))
                evidence_digest.update(_canonical_json_bytes(record))
                evidence_digest.update(_sha256_file(input_path).encode("ascii"))
                evidence_digest.update(_sha256_file(raw_path).encode("ascii"))
        record_names_by_step[step] = step_task_names
        evidence_digest.update(_canonical_json_bytes(schedule))

    _require(actual_names == expected_names, "task-record file set contains missing or unexpected files")
    rejected_task_names = rejection.get("task_names")
    _require(
        rejected_task_names == record_names_by_step[expected.rejected_step],
        "rejection task-name list does not match rejected-step records",
    )
    return {
        "accepted_task_records": accepted_count,
        "rejected_step_task_records": rejected_count,
        "observed_remote_tasks": len(record_paths),
        "accepted_steps": expected.accepted_steps,
        "rejected_step": expected.rejected_step,
        "first_unattempted_step": expected.rejected_step + 1,
        "last_planned_step": expected.planned_steps - 1,
        "zero_to_nonzero_leak_count": 0,
        "candidate_policy": candidate_policy,
        "map_winners": map_winners,
        "map_invalid_minima": map_invalid_minima,
        "task_evidence_sha256": evidence_digest.hexdigest(),
    }


def audit_run(run_dir: Path, expected: ExpectedRun = ExpectedRun()) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fail-closed audit; return the accepted checkpoint and finalization facts."""

    run_dir = run_dir.resolve()
    _require(run_dir.is_dir(), f"run directory does not exist: {run_dir}")
    manifest_path = run_dir / "run_manifest.json"
    progress_path = run_dir / "progress.json"
    rejection_path = run_dir / "rejected_steps" / f"step_{expected.rejected_step:04d}.json"
    manifest = _load_json(manifest_path)
    progress = _load_json(progress_path)
    rejection = _load_json(rejection_path)
    manifest_info = _validate_manifest(run_dir, manifest, expected)
    _validate_terminal_state(run_dir, progress, rejection, expected)
    checkpoint, checkpoint_hashes = _validate_checkpoints(
        run_dir,
        rejection,
        expected,
        accepted_remote_tasks=(
            expected.accepted_steps * int(manifest_info["tasks_per_step"])
        ),
        manifest_info=manifest_info,
    )
    _require(
        checkpoint.get("metadata", {}).get("run_id") == manifest_info["run_id"],
        "checkpoint/manifest run_id mismatch",
    )
    task_evidence = _validate_task_evidence(
        run_dir, manifest_info, rejection, expected
    )

    source_evidence_sha256 = {
        "run_manifest.json": _sha256_file(manifest_path),
        "progress.json": _sha256_file(progress_path),
        f"rejected_steps/step_{expected.rejected_step:04d}.json": _sha256_file(rejection_path),
        **checkpoint_hashes,
    }
    facts: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": STATUS,
        "run_id": manifest_info["run_id"],
        "terminal_semantics": "last accepted parameters preserved after rejected pre-update step",
        "planned_steps": expected.planned_steps,
        "accepted_steps": expected.accepted_steps,
        "last_accepted_step": expected.rejected_step - 1,
        "rejected_step": expected.rejected_step,
        "parameters_updated_on_rejected_step": False,
        "optimizer_updated_on_rejected_step": False,
        "latest_checkpoint_advanced_on_rejected_step": False,
        "quality_retry_allowed": False,
        "rejection_reason_type": rejection.get("reason_type"),
        "rejection_reason": rejection.get("reason"),
        "tasks": task_evidence,
        "quantization": {
            "policy": "fixed-across-training-zero-preserving-int8",
            "scale": expected.quantization_scale,
            "onehot_integer_level": expected.onehot_integer_level,
            "training_onehot": manifest_info["training_onehot"],
            "sampler_onehot": manifest_info["sampler_onehot"],
            "exact_zero_to_nonzero": 0,
        },
        "initialization": manifest_info["initialization"],
        "regularization": manifest_info["regularization"],
        "source_evidence_sha256": source_evidence_sha256,
        "verified_source_sha256": manifest_info["verified_source_sha256"],
    }
    facts["evidence_statement_sha256"] = _sha256_bytes(
        _canonical_json_bytes(facts)
    )
    return checkpoint, facts


def _exclusive_write(path: Path, content: bytes) -> None:
    """Create a file atomically with respect to overwrite attempts."""

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        descriptor = os.open(path, flags, 0o644)
    except FileExistsError as exc:
        raise FinalizationError(f"refusing to overwrite existing artifact: {path}") from exc
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        raise


def finalize_run(
    run_dir: Path,
    *,
    expected: ExpectedRun = ExpectedRun(),
    dry_run: bool = False,
) -> dict[str, Any]:
    """Audit and optionally write non-overwriting early-stop artifacts."""

    run_dir = run_dir.resolve()
    checkpoint, facts = audit_run(run_dir, expected)
    summary = {
        **facts,
        "dry_run": bool(dry_run),
        "would_write": [str(run_dir / name) for name in OUTPUT_NAMES],
    }
    if dry_run:
        return summary

    for name in OUTPUT_NAMES:
        _require(
            not (run_dir / name).exists(),
            f"refusing to overwrite existing artifact: {run_dir / name}",
        )

    artifact_metadata = {
        "status": STATUS,
        "evidence_statement_sha256": facts["evidence_statement_sha256"],
        "planned_steps": facts["planned_steps"],
        "accepted_steps": facts["accepted_steps"],
        "last_accepted_step": facts["last_accepted_step"],
        "rejected_step": facts["rejected_step"],
        "parameters_updated_on_rejected_step": False,
        "quality_retry_allowed": False,
        "source_evidence_sha256": facts["source_evidence_sha256"],
        "initialization": facts["initialization"],
        "regularization": facts["regularization"],
    }
    model_payload = dict(checkpoint)
    model_payload.update(
        {
            "status": STATUS,
            "finalization": artifact_metadata,
            "remote_tasks_used_observed": facts["tasks"]["observed_remote_tasks"],
            "accepted_remote_tasks": facts["tasks"]["accepted_task_records"],
            "rejected_step_remote_tasks": facts["tasks"]["rejected_step_task_records"],
        }
    )
    model_buffer = io.BytesIO()
    torch.save(model_payload, model_buffer)
    model_bytes = model_buffer.getvalue()

    metrics = {
        "schema_version": SCHEMA_VERSION,
        "status": STATUS,
        "run_id": facts["run_id"],
        "config": checkpoint["config"],
        "metadata": checkpoint["metadata"],
        "seconds_through_last_accepted_step": checkpoint["seconds"],
        "remote_tasks_used": facts["tasks"]["observed_remote_tasks"],
        "accepted_remote_tasks": facts["tasks"]["accepted_task_records"],
        "rejected_step_remote_tasks": facts["tasks"]["rejected_step_task_records"],
        "planned_steps": facts["planned_steps"],
        "accepted_steps": facts["accepted_steps"],
        "last_accepted_step": facts["last_accepted_step"],
        "rejected_step": facts["rejected_step"],
        "parameters_updated_on_rejected_step": False,
        "optimizer_updated_on_rejected_step": False,
        "latest_checkpoint_advanced_on_rejected_step": False,
        "quality_retry_allowed": False,
        "rejection_reason_type": facts["rejection_reason_type"],
        "rejection_reason": facts["rejection_reason"],
        "history": checkpoint["history"],
        "quantization": facts["quantization"],
        "initialization": facts["initialization"],
        "regularization": facts["regularization"],
        "finalization": artifact_metadata,
    }
    metrics_bytes = _pretty_json_bytes(metrics)
    model_sha = _sha256_bytes(model_bytes)
    metrics_sha = _sha256_bytes(metrics_bytes)
    finalization = {
        **facts,
        "artifacts": {
            "model.pt": {
                "sha256": model_sha,
                "role": "last accepted parameter state; not all planned steps completed",
            },
            "metrics.json": {
                "sha256": metrics_sha,
                "role": "quality-gated early-stop metrics; status is not complete",
            },
        },
    }
    finalization_bytes = _pretty_json_bytes(finalization)
    finalization_sha = _sha256_bytes(finalization_bytes)
    sidecar_bytes = f"{finalization_sha}  finalization.json\n".encode("ascii")

    # Evidence has already passed and all targets are absent.  Exclusive create
    # still prevents races and, critically, never replaces an existing artifact.
    _exclusive_write(run_dir / "model.pt", model_bytes)
    _exclusive_write(run_dir / "metrics.json", metrics_bytes)
    _exclusive_write(run_dir / "finalization.json", finalization_bytes)
    _exclusive_write(run_dir / "finalization.sha256", sidecar_bytes)

    summary.update(
        {
            "dry_run": False,
            "artifacts": finalization["artifacts"],
            "finalization_json_sha256": finalization_sha,
        }
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--expected-planned-steps", type=int, default=30)
    parser.add_argument("--expected-accepted-steps", type=int, default=14)
    parser.add_argument("--expected-rejected-step", type=int, default=14)
    parser.add_argument("--expected-observed-remote-tasks", type=int, default=360)
    parser.add_argument("--expected-quantization-scale", type=float, default=48.0)
    parser.add_argument("--expected-onehot-integer-level", type=int, default=-96)
    parser.add_argument(
        "--expected-candidate-policy",
        choices=("all_returned", "blockwise_map"),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    expected = ExpectedRun(
        planned_steps=args.expected_planned_steps,
        accepted_steps=args.expected_accepted_steps,
        rejected_step=args.expected_rejected_step,
        observed_remote_tasks=args.expected_observed_remote_tasks,
        quantization_scale=args.expected_quantization_scale,
        onehot_integer_level=args.expected_onehot_integer_level,
        candidate_policy=args.expected_candidate_policy,
    )
    try:
        result = finalize_run(args.run_dir, expected=expected, dry_run=args.dry_run)
    except FinalizationError as exc:
        print(json.dumps({"status": "finalization_refused", "error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

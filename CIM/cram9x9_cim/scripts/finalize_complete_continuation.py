#!/usr/bin/env python3
"""Audit and freeze a completed ten-step 9x9 continuation experiment.

This finalizer is deliberately separate from the quality-rejection finalizer.
The training loop has already written ``model.pt`` and ``metrics.json`` after
ten accepted updates, while its last ``progress.json`` record still says
``running`` because that file is written immediately after step 9.  That
historical record is audited and preserved, never rewritten.

After every frozen training artifact and all 240 real-CIM tasks pass a
fail-closed audit, the script evaluates ``initial.pt`` and ``step_0000.pt``
through ``step_0009.pt`` on the pre-registered 1,000-row development split.
It creates a separate ``selected_model.pt`` and cryptographic sidecars without
overwriting any training artifact.  No CIM backend is imported or called.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch

try:
    from scripts.evaluate_continuation_checkpoints import (
        evaluate_parameters,
        frozen_validation_indices,
    )
    from scripts.finalize_quality_gated_training import (
        ExpectedRun as _EarlyStopExpectedRun,
        FinalizationError,
        _canonical_json_bytes,
        _load_checkpoint,
        _load_json,
        _pretty_json_bytes,
        _require,
        _semantic_equal,
        _sha256_array_bytes,
        _sha256_bytes,
        _sha256_file,
        _sha256_model_parameters,
        _validate_manifest,
    )
except ModuleNotFoundError:  # Direct execution from scripts/.
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from evaluate_continuation_checkpoints import (  # type: ignore[no-redef]
        evaluate_parameters,
        frozen_validation_indices,
    )
    from finalize_quality_gated_training import (  # type: ignore[no-redef]
        ExpectedRun as _EarlyStopExpectedRun,
        FinalizationError,
        _canonical_json_bytes,
        _load_checkpoint,
        _load_json,
        _pretty_json_bytes,
        _require,
        _semantic_equal,
        _sha256_array_bytes,
        _sha256_bytes,
        _sha256_file,
        _sha256_model_parameters,
        _validate_manifest,
    )

from cram9x9_cim.sudoku import load_official_npz


STATUS = "complete_with_frozen_development_selection"
SCHEMA_VERSION = 1
OUTPUT_NAMES = (
    "selected_model.pt",
    "selected_model.sha256",
    "continuation_selection.json",
    "continuation_selection.sha256",
    "continuation_finalization.json",
    "continuation_finalization.sha256",
)
RECOVERY_STEM_RE = re.compile(
    r"^step_(?P<step>\d{4})_repeat_\d{3}_task_\d{4}$"
)


@dataclass(frozen=True)
class ExpectedCompleteRun:
    """Pre-registered facts for the formal continuation experiment."""

    planned_steps: int = 10
    tasks_per_step: int = 24
    observed_remote_tasks: int = 240
    quantization_scale: float = 48.0
    onehot_integer_level: int = -96
    candidate_policy: str | None = None
    validation_rows: int = 1000
    validation_seed: int = 20261205
    excluded_indices: tuple[int, ...] = (3522, 5921, 6133, 8014, 9750)
    validation_data_sha256: str = (
        "a2a215547ed74ff013db09841392c55472a113713f1484235af3e14a4ed45a35"
    )
    validation_indices_sha256: str = (
        "03ac4f7be3e6ae9752167825bf49acbd38a80ceb49d707aee3d6586a29c97ad7"
    )
    validation_spec_sha256: str = (
        "752dd7ae30f50cfd4bf3367e1791b4db992620a05009b401b73a462e4f6260ff"
    )
    minimum_accuracy: float = 0.50
    minimum_mean_margin: float = 0.0
    local_checkpoint_takeover_slots: tuple[str, ...] = ()
    remote_completed_retrieval_slots: tuple[str, ...] = ()
    recovery_attestation_sha256: str | None = None


def _sha256_index_array(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


def _sha256_bound_array(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


def _quantization_manifest_policy(
    manifest: Mapping[str, Any], expected: ExpectedCompleteRun
) -> str:
    """Validate and classify the run's zero-preserving scale semantics."""

    negative = manifest.get("negative_phase")
    sampler = manifest.get("sampler")
    training = manifest.get("training_config")
    _require(
        isinstance(negative, dict)
        and isinstance(sampler, dict)
        and isinstance(training, dict),
        "manifest quantization sections are missing",
    )
    policy = str(
        negative.get("quantization_scale_policy", "fixed-across-training")
    )
    if policy == "fixed-across-training":
        return policy
    _require(
        policy == "adaptive-under-fixed-ceiling",
        "manifest has an unsupported quantization-scale policy",
    )
    _require(
        float(negative.get("quantization_scale_ceiling", float("nan")))
        == expected.quantization_scale
        and sampler.get("quantization_scale_semantics")
        == "adaptive-under-fixed-ceiling"
        and training.get("quantization_scale_semantics")
        == "adaptive-under-fixed-ceiling",
        "manifest scale-ceiling semantics are inconsistent",
    )
    _require(
        str(negative.get("quantization", "")).startswith(
            "one common zero-preserving int8 scale per optimizer step"
        ),
        "manifest does not declare common per-step zero-preserving scaling",
    )
    return policy


def _validate_authorized_overflow_recoveries(
    run_dir: Path,
    manifest: Mapping[str, Any],
    expected: ExpectedCompleteRun,
) -> list[dict[str, Any]]:
    """Audit compile-only overflow records retained by a completed run."""

    rejected_dir = run_dir / "rejected_steps"
    rejected_paths = (
        sorted(rejected_dir.glob("step_*.json")) if rejected_dir.is_dir() else []
    )
    if not rejected_paths:
        return []
    _require(
        _quantization_manifest_policy(manifest, expected)
        == "adaptive-under-fixed-ceiling",
        "rejected-step records require the audited scale-ceiling migration",
    )
    migration_rows = manifest.get("policy_migrations")
    _require(
        isinstance(migration_rows, list),
        "manifest omits overflow policy-migration evidence",
    )
    records: list[dict[str, Any]] = []
    for rejected_path in rejected_paths:
        match = re.fullmatch(r"step_(\d{4})\.json", rejected_path.name)
        _require(match is not None, "rejected-step filename is invalid")
        step = int(match.group(1))
        _require(
            0 < step < expected.planned_steps,
            "overflow-recovery step is outside the accepted run",
        )
        authorization_path = (
            run_dir / "overflow_recovery" / f"authorize_step_{step:04d}.json"
        )
        _require(
            authorization_path.is_file(),
            "overflow rejection lacks its recovery authorization",
        )
        rejected = _load_json(rejected_path)
        authorization = _load_json(authorization_path)
        rejected_sha256 = _sha256_file(rejected_path)
        authorization_sha256 = _sha256_file(authorization_path)
        _require(
            rejected.get("status") == "quality_rejected_before_update"
            and int(rejected.get("step", -1)) == step
            and rejected.get("reason_type") == "OverflowError"
            and rejected.get("parameters_updated") is False
            and rejected.get("optimizer_updated") is False
            and rejected.get("latest_checkpoint_advanced") is False
            and rejected.get("quality_retry_allowed") is False
            and int(rejected.get("checkpoint_step", -999)) == step - 1
            and rejected.get("task_names") == []
            and rejected.get("blocks") == [],
            "overflow rejection is not a submission-free no-update failure",
        )
        _require(
            authorization.get("status")
            == "authorized-pre-submit-overflow-replay"
            and int(authorization.get("step", -1)) == step
            and authorization.get("quantization_scale_policy")
            == "adaptive-under-fixed-ceiling"
            and authorization.get("rejected_step_sha256")
            == rejected_sha256
            and float(
                authorization.get(
                    "configured_quantization_scale_ceiling", float("nan")
                )
            )
            == expected.quantization_scale
            and 0.0
            < float(authorization.get("verified_effective_scale", float("nan")))
            <= expected.quantization_scale
            and int(authorization.get("verified_integer_minimum", -129)) >= -128
            and int(authorization.get("verified_integer_maximum", 128)) <= 127
            and int(authorization.get("verified_exact_zero_to_nonzero", -1))
            == 0
            and int(authorization.get("remote_tasks_added_by_failed_attempt", -1))
            == 0
            and authorization.get("parameters_updated_by_failed_attempt") is False
            and authorization.get("optimizer_updated_by_failed_attempt") is False,
            "overflow-recovery authorization is invalid",
        )
        frozen_checkpoint = Path(
            str(authorization.get("frozen_checkpoint_copy_path", ""))
        ).resolve()
        _require(
            frozen_checkpoint
            == (
                run_dir
                / "overflow_recovery"
                / f"original_latest_step_{step - 1:04d}.pt"
            ).resolve()
            and frozen_checkpoint.is_file()
            and authorization.get("frozen_checkpoint_copy_sha256")
            == authorization.get("latest_checkpoint_sha256")
            == rejected.get("latest_checkpoint_sha256")
            == _sha256_file(frozen_checkpoint),
            "overflow recovery does not bind the frozen pre-failure checkpoint",
        )
        frozen_payload = _load_checkpoint(frozen_checkpoint)
        _require(
            int(frozen_payload.get("step", -999)) == step - 1
            and len(frozen_payload.get("history", [])) == step,
            "frozen overflow checkpoint has the wrong accepted-step state",
        )
        original_rejection = Path(
            str(authorization.get("original_rejection_copy_path", ""))
        ).resolve()
        _require(
            original_rejection
            == (
                run_dir
                / "overflow_recovery"
                / f"original_step_{step:04d}_rejection.json"
            ).resolve()
            and original_rejection.is_file()
            and authorization.get("original_rejection_copy_sha256")
            == _sha256_file(original_rejection)
            == rejected_sha256,
            "overflow recovery does not preserve the original rejection",
        )
        matching_migrations = [
            item
            for item in migration_rows
            if isinstance(item, dict)
            and item.get("type")
            == "pre-submit-overflow-to-zero-preserving-ceiling"
            and int(item.get("step", -1)) == step
        ]
        _require(
            len(matching_migrations) == 1
            and Path(
                str(matching_migrations[0].get("authorization_path", ""))
            ).resolve()
            == authorization_path.resolve()
            and matching_migrations[0].get("authorization_sha256")
            == authorization_sha256,
            "manifest does not bind the overflow-recovery authorization",
        )
        records.append(
            {
                "step": step,
                "rejection_path": str(rejected_path.resolve()),
                "rejection_sha256": rejected_sha256,
                "authorization_path": str(authorization_path.resolve()),
                "authorization_sha256": authorization_sha256,
                "frozen_checkpoint_path": str(frozen_checkpoint),
                "frozen_checkpoint_sha256": _sha256_file(frozen_checkpoint),
                "verified_effective_scale": float(
                    authorization["verified_effective_scale"]
                ),
            }
        )
    return records


def _exclusive_write(path: Path, content: bytes) -> None:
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


def _validate_history_gates(
    history: list[dict[str, Any]], config: Mapping[str, Any]
) -> None:
    """Re-check every pre-update quality gate recorded for accepted steps."""

    candidate_policy = str(config.get("candidate_policy", "all_returned"))
    _require(
        candidate_policy in {"all_returned", "blockwise_map"},
        "checkpoint has unsupported candidate policy",
    )
    if candidate_policy == "blockwise_map":
        _require(
            int(config["hardware_repeats_per_perturbation"]) == 1,
            "blockwise-MAP history used repeated hardware submissions",
        )
    history_policies = {
        str(row.get("quantization_scale_policy", "fixed-across-training"))
        for row in history
    }
    _require(
        history_policies
        <= {"fixed-across-training", "adaptive-under-fixed-ceiling"},
        "history has an unsupported quantization policy",
    )
    migrated_history = "adaptive-under-fixed-ceiling" in history_policies
    for step, row in enumerate(history):
        _require(int(row.get("step", -1)) == step, "history steps are not contiguous")
        sampler = row.get("sampler")
        _require(isinstance(sampler, dict), f"step {step} omits sampler evidence")
        required_sampler = {
            "evidence": "real-cim",
            "hardware_generated": True,
            "candidate_policy": candidate_policy,
            "all_returned_samples_used": candidate_policy == "all_returned",
            "post_cim_gibbs_sweeps": 0,
            "post_cim_local_moves": 0,
            "sudoku_oracle_filtering": False,
        }
        for key, expected in required_sampler.items():
            _require(
                sampler.get(key) == expected,
                f"step {step} sampler evidence mismatch for {key}",
            )
        _require(
            int(sampler.get("tasks", -1))
            == int(config["perturbations_per_step"])
            * int(config["hardware_repeats_per_perturbation"]),
            f"step {step} task count mismatch",
        )
        _require(
            int(sampler.get("cumulative_remote_tasks", -1))
            == (step + 1) * int(sampler["tasks"]),
            f"step {step} cumulative task count mismatch",
        )
        _require(
            int(row.get("negative_samples", -1))
            >= int(config["minimum_negative_samples"]),
            f"step {step} failed the negative-sample gate",
        )
        if candidate_policy == "blockwise_map":
            perturbations = int(config["perturbations_per_step"])
            _require(
                int(row.get("negative_samples", -1)) == perturbations,
                f"step {step} did not retain one MAP winner per perturbation",
            )
            clusters = sampler.get("perturbation_clusters")
            _require(
                isinstance(clusters, list)
                and len(clusters) == perturbations
                and all(int(item.get("retained_states", -1)) == 1 for item in clusters),
                f"step {step} MAP-winner cluster evidence is incomplete",
            )
            estimator = sampler.get("negative_phase_estimator")
            _require(
                isinstance(estimator, dict)
                and estimator.get("policy") == "one-winner-perturb-and-map"
                and estimator.get("one_integer_map_winner_per_perturbation") is True,
                f"step {step} MAP estimator evidence mismatch",
            )
        _require(
            float(sampler.get("onehot_valid_rate", -1.0))
            >= float(config["minimum_onehot_valid_rate"]),
            f"step {step} failed the whole-step one-hot gate",
        )
        _require(
            float(row.get("whole_step_reference_alignment_rate", -1.0))
            >= float(config["minimum_reference_alignment_rate"]),
            f"step {step} failed the reference-alignment gate",
        )
        _require(
            float(row.get("minimum_block_reference_alignment_rate", -1.0))
            >= float(config["minimum_block_reference_alignment_rate"]),
            f"step {step} failed a block reference-alignment gate",
        )
        _require(
            float(row.get("mean_logical_pair_perturbation_survival_rate", -1.0))
            >= float(config["minimum_pair_perturbation_survival_rate"]),
            f"step {step} failed the pair-perturbation survival gate",
        )
        _require(
            float(row.get("mean_reference_field_perturbation_survival_rate", -1.0))
            >= float(config["minimum_reference_perturbation_survival_rate"]),
            f"step {step} failed the reference-perturbation survival gate",
        )
        _require(
            float(row.get("maximum_nonzero_to_zero_rate", 2.0))
            <= float(config["maximum_nonzero_to_zero_rate"]),
            f"step {step} failed the quantization-loss gate",
        )
        _require(
            float(
                row.get(
                    "minimum_learned_k_cross_variable_logical_edge_survival_rate",
                    -1.0,
                )
            )
            >= float(row["active_minimum_learned_k_cross_variable_edge_survival_gate"]),
            f"step {step} failed the learned-K survival gate",
        )
        _require(
            float(row.get("minimum_same_variable_onehot_edge_survival_rate", -1.0))
            >= float(config["minimum_same_variable_onehot_edge_survival_rate"]),
            f"step {step} failed the one-hot-edge survival gate",
        )
        _require(
            float(row.get("minimum_reference_sync_coupling_survival_rate", -1.0))
            >= float(config["minimum_reference_sync_coupling_survival_rate"]),
            f"step {step} failed the reference-sync survival gate",
        )
        effective_scale = float(
            row.get("common_quantization_scale", float("nan"))
        )
        ceiling = float(config["required_quantization_scale"])
        policy = str(
            row.get("quantization_scale_policy", "fixed-across-training")
        )
        _require(
            np.isfinite(effective_scale) and 0.0 < effective_scale <= ceiling,
            f"step {step} quantization scale is outside its ceiling",
        )
        if policy == "fixed-across-training":
            _require(
                effective_scale == ceiling
                and (not migrated_history or step == 0),
                f"step {step} has invalid legacy fixed-scale evidence",
            )
        else:
            _require(
                policy == "adaptive-under-fixed-ceiling",
                f"step {step} quantization policy is invalid",
            )
        sampler_policy = str(
            sampler.get("quantization_scale_policy", policy)
        )
        _require(
            sampler_policy == policy
            and float(
                sampler.get("configured_quantization_scale", ceiling)
            )
            == ceiling,
            f"step {step} sampler scale evidence is inconsistent",
        )
        clusters = sampler.get("perturbation_clusters")
        _require(
            isinstance(clusters, list)
            and len(clusters) == int(config["perturbations_per_step"]),
            f"step {step} perturbation-cluster evidence is incomplete",
        )
        for cluster in clusters:
            _require(
                int(cluster.get("retained_states", -1))
                >= int(config["minimum_valid_samples_per_perturbation_cluster"]),
                f"step {step} failed a cluster retained-row gate",
            )
            _require(
                float(cluster.get("onehot_valid_rate", -1.0))
                >= float(config["minimum_block_onehot_valid_rate"]),
                f"step {step} failed a cluster one-hot gate",
            )
        proximal = row.get("nonpeer_l1_proximal_after_optimizer")
        _require(isinstance(proximal, dict), f"step {step} omits proximal-L1 evidence")
        _require(
            proximal.get("mode") == config["nonpeer_l1_mode"]
            and float(proximal.get("strength", float("nan")))
            == float(config["nonpeer_l1"])
            and np.isclose(
                float(proximal.get("soft_threshold", float("nan"))),
                float(config["learning_rate"]) * float(config["nonpeer_l1"]),
                rtol=0.0,
                atol=1e-15,
            ),
            f"step {step} proximal-L1 evidence differs from configuration",
        )


def _validate_complete_checkpoints(
    run_dir: Path,
    manifest_info: dict[str, Any],
    expected: ExpectedCompleteRun,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    checkpoint_dir = run_dir / "checkpoints"
    expected_names = {"initial.pt", "latest.pt"} | {
        f"step_{step:04d}.pt" for step in range(expected.planned_steps)
    }
    actual_names = {path.name for path in checkpoint_dir.glob("*.pt")}
    _require(actual_names == expected_names, "checkpoint file set is incomplete or unexpected")

    step_paths = [
        checkpoint_dir / f"step_{step:04d}.pt"
        for step in range(expected.planned_steps)
    ]
    step_payloads = [_load_checkpoint(path) for path in step_paths]
    final_checkpoint = step_payloads[-1]
    latest_path = checkpoint_dir / "latest.pt"
    latest = _load_checkpoint(latest_path)
    _require(
        _semantic_equal(latest, final_checkpoint),
        "latest.pt is not semantically identical to the final step checkpoint",
    )
    history = final_checkpoint.get("history")
    _require(isinstance(history, list), "final checkpoint history is missing")
    _require(
        len(history) == expected.planned_steps
        and [int(row.get("step", -1)) for row in history]
        == list(range(expected.planned_steps)),
        "final checkpoint history does not cover every planned step",
    )
    config = final_checkpoint.get("config")
    metadata = final_checkpoint.get("metadata")
    _require(isinstance(config, dict), "final checkpoint config is missing")
    _require(isinstance(metadata, dict), "final checkpoint metadata is missing")
    _require(
        metadata.get("run_id") == manifest_info["run_id"],
        "checkpoint/manifest run_id mismatch",
    )
    _require(
        int(final_checkpoint.get("step", -1)) == expected.planned_steps - 1,
        "final checkpoint step mismatch",
    )
    _require(
        int(final_checkpoint.get("remote_tasks_used", -1))
        == expected.observed_remote_tasks,
        "final checkpoint remote-task count mismatch",
    )
    _validate_history_gates(history, config)

    for step, payload in enumerate(step_payloads):
        _require(int(payload.get("step", -1)) == step, f"step {step} checkpoint label mismatch")
        _require(
            payload.get("config") == config
            and payload.get("metadata") == metadata
            and payload.get("initialization") == manifest_info["initialization"],
            f"step {step} checkpoint provenance changed",
        )
        _require(
            payload.get("history") == history[: step + 1],
            f"step {step} history is not the final-history prefix",
        )
        _require(
            int(payload.get("remote_tasks_used", -1))
            == (step + 1) * expected.tasks_per_step,
            f"step {step} remote-task count mismatch",
        )
        for name in ("K", "B"):
            tensor = payload.get(name)
            _require(torch.is_tensor(tensor), f"step {step} omits tensor {name}")
            _require(bool(torch.isfinite(tensor).all()), f"step {step} tensor {name} is non-finite")

    model_path = run_dir / "model.pt"
    metrics_path = run_dir / "metrics.json"
    progress_path = run_dir / "progress.json"
    model = _load_checkpoint(model_path)
    metrics = _load_json(metrics_path)
    progress = _load_json(progress_path)
    _require(metrics.get("status") == "complete", "metrics.json is not complete")
    for key in ("config", "metadata", "history", "initialization"):
        _require(model.get(key) == final_checkpoint.get(key), f"model/final checkpoint differ for {key}")
        _require(metrics.get(key) == model.get(key), f"metrics/model differ for {key}")
    _require(
        torch.equal(model["K"], final_checkpoint["K"])
        and torch.equal(model["B"], final_checkpoint["B"]),
        "model.pt parameters differ from the final step checkpoint",
    )
    _require(
        int(model.get("remote_tasks_used", -1)) == expected.observed_remote_tasks
        and int(metrics.get("remote_tasks_used", -1)) == expected.observed_remote_tasks,
        "complete model/metrics task count mismatch",
    )
    _require(
        float(model.get("seconds", -1.0)) == float(metrics.get("seconds", -2.0)),
        "complete model/metrics elapsed time mismatch",
    )
    _require(
        progress.get("status") == "running"
        and int(progress.get("completed_steps", -1)) == expected.planned_steps
        and int(progress.get("configured_steps", -1)) == expected.planned_steps
        and int(progress.get("remote_tasks_used", -1)) == expected.observed_remote_tasks,
        "progress.json is not the expected post-step-9 running record",
    )
    _require(
        progress.get("latest_metric") == history[-1],
        "progress latest metric differs from final history",
    )
    _require(
        0.0 <= float(progress.get("seconds", -1.0)) <= float(model["seconds"]),
        "progress elapsed time is inconsistent with final model",
    )
    return final_checkpoint, model, metrics, progress


def _validate_complete_task_evidence(
    run_dir: Path,
    manifest_info: dict[str, Any],
    expected: ExpectedCompleteRun,
    recovery_attestation: Path | None,
) -> dict[str, Any]:
    _require(
        int(manifest_info["tasks_per_step"]) == expected.tasks_per_step,
        "manifest tasks-per-step differs from pre-registration",
    )
    perturbations = int(manifest_info["perturbations"])
    repeats = int(manifest_info["repeats"])
    sample_number = int(manifest_info["sample_number"])
    physical_spins = int(manifest_info["physical_spins"])
    logical_spins = int(manifest_info["logical_spins"])
    reference_spins = int(manifest_info["reference_spins"])
    categorical_values = int(manifest_info["categorical_values"])
    explicit_layout = bool(manifest_info["explicit_categorical_layout"])
    candidate_policy = str(manifest_info["candidate_policy"])
    _require(
        perturbations * repeats == expected.tasks_per_step,
        "perturbation/repeat arithmetic mismatch",
    )
    record_dir = run_dir / "task_records"
    raw_dir = run_dir / "raw_tasks"
    input_dir = run_dir / "inputs"
    schedule_dir = run_dir / "submission_schedules"
    records = sorted(record_dir.glob("*.json"))
    raws = sorted(raw_dir.glob("*.npz"))
    inputs = sorted(input_dir.glob("*.npy"))
    schedules = sorted(schedule_dir.glob("*.json"))
    _require(len(records) == expected.observed_remote_tasks, "task-record count mismatch")
    _require(len(raws) == expected.observed_remote_tasks, "raw-task count mismatch")
    _require(len(inputs) == expected.observed_remote_tasks, "input-matrix count mismatch")
    _require(len(schedules) == expected.planned_steps, "submission-schedule count mismatch")
    manifest = _load_json(run_dir / "run_manifest.json")
    overflow_recoveries = _validate_authorized_overflow_recoveries(
        run_dir, manifest, expected
    )
    quantization_policy = _quantization_manifest_policy(manifest, expected)

    local_takeovers = set(expected.local_checkpoint_takeover_slots)
    remote_retrievals = set(expected.remote_completed_retrieval_slots)
    _require(
        len(local_takeovers) == len(expected.local_checkpoint_takeover_slots)
        and len(remote_retrievals) == len(expected.remote_completed_retrieval_slots)
        and not (local_takeovers & remote_retrievals),
        "recovery slot allowlists contain duplicates or overlap",
    )
    allowed_recoveries = local_takeovers | remote_retrievals
    recovery_matches = {
        stem: RECOVERY_STEM_RE.fullmatch(stem) for stem in allowed_recoveries
    }
    _require(
        all(match is not None for match in recovery_matches.values()),
        "a recovery allowlist slot has an invalid task-file stem",
    )
    attestation: dict[str, Any] | None = None
    attested_by_slot: dict[str, dict[str, Any]] = {}
    if allowed_recoveries:
        _require(
            recovery_attestation is not None,
            "explicit recovery slots require an incident attestation",
        )
        recovery_attestation = recovery_attestation.resolve()
        _require(
            recovery_attestation.is_file(),
            "recovery incident attestation file is missing",
        )
        _require(
            expected.recovery_attestation_sha256 is not None
            and _sha256_file(recovery_attestation)
            == expected.recovery_attestation_sha256,
            "recovery incident attestation hash mismatch",
        )
        attestation = _load_json(recovery_attestation)
        _require(
            attestation.get("schema_version") == 1
            and attestation.get("run_id") == manifest_info["run_id"]
            and attestation.get("incident_type") == "sdk-result-delivery-stall",
            "recovery incident attestation identity/type mismatch",
        )
        _require(
            isinstance(attestation.get("incident_id"), str)
            and bool(attestation["incident_id"])
            and isinstance(attestation.get("observed_utc"), str)
            and bool(attestation["observed_utc"])
            and isinstance(attestation.get("description"), str)
            and bool(attestation["description"]),
            "recovery incident attestation lacks incident metadata",
        )
        durable = attestation.get("last_durable_checkpoint")
        _require(isinstance(durable, dict), "recovery attestation lacks durable checkpoint")
        durable_step = int(durable.get("step", -2))
        durable_path = (
            run_dir / "checkpoints" / "initial.pt"
            if durable_step == -1
            else run_dir / "checkpoints" / f"step_{durable_step:04d}.pt"
        )
        recovery_steps = [
            int(recovery_matches[stem].group("step"))  # type: ignore[union-attr]
            for stem in allowed_recoveries
        ]
        _require(
            durable_step >= -1
            and durable_step < min(recovery_steps)
            and durable_path.is_file()
            and durable.get("sha256") == _sha256_file(durable_path),
            "recovery attestation durable-checkpoint binding mismatch",
        )
        affected = attestation.get("affected_slots")
        _require(isinstance(affected, list), "recovery attestation affected_slots is missing")
        for item in affected:
            _require(isinstance(item, dict), "recovery attestation slot must be an object")
            stem = str(item.get("stem", ""))
            _require(stem and stem not in attested_by_slot, "duplicate/empty attested recovery slot")
            attested_by_slot[stem] = item
        _require(
            set(attested_by_slot) == allowed_recoveries,
            "recovery attestation slots differ from the explicit allowlists",
        )
    else:
        _require(
            recovery_attestation is None and expected.recovery_attestation_sha256 is None,
            "a recovery attestation was supplied without explicit recovery slots",
        )

    expected_record_names: set[str] = set()
    evidence_digest = hashlib.sha256()
    all_task_names: set[str] = set()
    checkpoint_file_hashes: dict[str, str] = {}
    reconstructed_pre_restart_records: dict[str, dict[str, Any]] = {}
    final_history = _load_checkpoint(
        run_dir
        / "checkpoints"
        / f"step_{expected.planned_steps - 1:04d}.pt"
    )["history"]
    map_winners = 0
    map_invalid_minima = 0
    for step in range(expected.planned_steps):
        schedule_path = schedule_dir / f"step_{step:04d}.json"
        schedule = _load_json(schedule_path)
        _require(
            schedule.get("status") == "pre_registered_before_any_remote_submission"
            and int(schedule.get("step", -1)) == step,
            f"step {step} schedule identity/status mismatch",
        )
        _require(
            int(schedule.get("perturbations", -1)) == perturbations
            and int(schedule.get("hardware_repeats_per_perturbation", -1)) == repeats,
            f"step {step} schedule dimensions mismatch",
        )
        rounds = schedule.get("randomized_complete_block_rounds")
        _require(isinstance(rounds, list) and len(rounds) == repeats, f"step {step} rounds missing")
        for repeat_id, round_row in enumerate(rounds):
            _require(
                int(round_row.get("repeat_id", -1)) == repeat_id
                and sorted(int(value) for value in round_row.get("perturbation_order", []))
                == list(range(perturbations)),
                f"step {step} repeat {repeat_id} is not a complete randomized block",
            )
        planned = schedule.get("planned_tasks")
        _require(
            isinstance(planned, list) and len(planned) == expected.tasks_per_step,
            f"step {step} planned-task count mismatch",
        )
        planned_by_slot = {
            (int(item["repeat_id"]), int(item["round_shard"])): item
            for item in planned
        }
        _require(
            len(planned_by_slot) == expected.tasks_per_step,
            f"step {step} has duplicate planned slots",
        )
        final_history_sampler = final_history[step]["sampler"]
        _require(
            Path(str(final_history_sampler.get("pre_registered_schedule_path", ""))).resolve()
            == schedule_path.resolve()
            and final_history_sampler.get("pre_registered_schedule_sha256")
            == _sha256_file(schedule_path)
            and final_history_sampler.get("pre_registered_planned_tasks") == planned,
            f"step {step} checkpoint history does not bind its pre-registered schedule",
        )
        perturbation_hashes = {index: set() for index in range(perturbations)}
        for item in planned:
            ids = item.get("perturbation_ids")
            _require(isinstance(ids, list) and len(ids) == 1, "each task must contain one perturbation")
            perturbation_hashes[int(ids[0])].add(str(item.get("packed_matrix_sha256")))
        _require(
            all(len(values) == 1 for values in perturbation_hashes.values()),
            f"step {step} repeats do not reuse one matrix per perturbation",
        )
        for repeat_id in range(repeats):
            for shard in range(perturbations):
                stem = f"step_{step:04d}_repeat_{repeat_id:03d}_task_{shard:04d}"
                record_path = record_dir / f"{stem}.json"
                raw_path = raw_dir / f"{stem}.npz"
                input_path = input_dir / f"{stem}.npy"
                expected_record_names.add(record_path.name)
                record = _load_json(record_path)
                planned_item = planned_by_slot.get((repeat_id, shard))
                _require(isinstance(planned_item, dict), f"{stem} has no planned slot")
                required_record = {
                    "step": step,
                    "task_index": repeat_id * perturbations + shard,
                    "repeat_id": repeat_id,
                    "round_shard": shard,
                    "perturbation_ids": planned_item.get("perturbation_ids"),
                    "task_name": planned_item.get("task_name"),
                    "packed_matrix_sha256": planned_item.get("packed_matrix_sha256"),
                    "packed_shape": [physical_spins, physical_spins],
                    "returned_shape": [sample_number, physical_spins],
                }
                for key, value in required_record.items():
                    _require(record.get(key) == value, f"{stem} record mismatch for {key}")
                task_name = str(record["task_name"])
                _require(task_name not in all_task_names, f"duplicate remote task name: {task_name}")
                all_task_names.add(task_name)
                blocks = record.get("blocks")
                _require(isinstance(blocks, list) and len(blocks) == 1, f"{stem} block count mismatch")
                block = blocks[0]
                effective_scale = float(
                    block.get("common_step_scale", float("nan"))
                )
                block_policy = str(
                    block.get(
                        "quantization_scale_policy", "fixed-across-training"
                    )
                )
                _require(
                    np.isfinite(effective_scale)
                    and 0.0 < effective_scale <= expected.quantization_scale,
                    f"{stem} effective scale is outside its ceiling",
                )
                if quantization_policy == "fixed-across-training":
                    _require(
                        block_policy == "fixed-across-training"
                        and effective_scale == expected.quantization_scale,
                        f"{stem} fixed-scale evidence mismatch",
                    )
                elif block_policy == "fixed-across-training":
                    _require(
                        step == 0
                        and effective_scale == expected.quantization_scale,
                        f"{stem} legacy fixed-scale evidence is not confined to step 0",
                    )
                else:
                    _require(
                        block_policy == "adaptive-under-fixed-ceiling",
                        f"{stem} scale-ceiling policy mismatch",
                    )
                    maximum_safe = float(
                        block.get(
                            "maximum_safe_zero_preserving_scale",
                            float("nan"),
                        )
                    )
                    _require(
                        np.isfinite(maximum_safe)
                        and maximum_safe > 0
                        and effective_scale
                        == min(expected.quantization_scale, maximum_safe),
                        f"{stem} effective scale is not its recorded safe ceiling",
                    )
                effective_onehot = int(
                    np.rint(
                        expected.onehot_integer_level
                        * effective_scale
                        / expected.quantization_scale
                    )
                )
                required_block = {
                    "integer_matrix_sha256": record["packed_matrix_sha256"],
                    "task_name": task_name,
                    "returned_rows": sample_number,
                    "exact_zero_to_nonzero": 0,
                    "same_variable_onehot_edge_survival_rate": 1.0,
                    "reference_sync_coupling_survival_rate": 1.0,
                    "expected_onehot_same_variable_integer_edge": effective_onehot,
                    "quantization_scale_policy": block_policy,
                }
                for key, value in required_block.items():
                    _require(block.get(key) == value, f"{stem} block mismatch for {key}")
                for key in ("zero_preserving_scale", "common_step_scale"):
                    _require(float(block.get(key, float("nan"))) == effective_scale, f"{stem} scale mismatch for {key}")
                _require(
                    float(
                        block.get(
                            "configured_quantization_scale", float("nan")
                        )
                    )
                    == expected.quantization_scale,
                    f"{stem} configured scale ceiling mismatch",
                )
                backend = record.get("backend_record")
                _require(isinstance(backend, dict), f"{stem} backend evidence missing")
                required_backend = {
                    "source": "kaiwu.cim.CIMOptimizer.solve",
                    "task_mode": "sampling",
                    "task_name": task_name,
                    "matrix_sha256": record["packed_matrix_sha256"],
                    "result_sha256": record.get("raw_result_sha256"),
                    "returned_shape": [sample_number, physical_spins],
                }
                for key, value in required_backend.items():
                    _require(backend.get(key) == value, f"{stem} backend mismatch for {key}")
                expected_preexisting = stem in local_takeovers
                _require(
                    backend.get("checkpoint_preexisting") is expected_preexisting,
                    f"{stem} checkpoint_preexisting differs from its recovery classification",
                )
                if stem in allowed_recoveries:
                    expected_class = (
                        "local-checkpoint-takeover"
                        if stem in local_takeovers
                        else "remote-completed-result-retrieval"
                    )
                    attested = attested_by_slot[stem]
                    _require(
                        attested.get("classification") == expected_class
                        and attested.get("task_name") == task_name
                        and attested.get("matrix_sha256")
                        == record["packed_matrix_sha256"]
                        and attested.get("result_sha256")
                        == record["raw_result_sha256"],
                        f"{stem} recovery attestation differs from task evidence",
                    )
                checkpoint_files = backend.get("checkpoint_result_files")
                checkpoint_hashes = backend.get("checkpoint_matrix_hashes")
                _require(
                    isinstance(checkpoint_files, list)
                    and bool(checkpoint_files)
                    and isinstance(checkpoint_hashes, list)
                    and bool(checkpoint_hashes),
                    f"{stem} omits SDK checkpoint proof",
                )
                prefix = f"{task_name}_"
                suffix = "_results.pkl"
                parsed_hashes: list[str] = []
                for filename in checkpoint_files:
                    _require(
                        isinstance(filename, str)
                        and Path(filename).name == filename
                        and filename.startswith(prefix)
                        and filename.endswith(suffix),
                        f"{stem} has an unsafe or mismatched SDK checkpoint filename",
                    )
                    parsed_hashes.append(filename[len(prefix) : -len(suffix)])
                    checkpoint_path = run_dir / "kaiwu_checkpoints" / filename
                    _require(checkpoint_path.is_file(), f"{stem} SDK checkpoint file is missing")
                    checkpoint_file_hashes[str(checkpoint_path.resolve())] = _sha256_file(
                        checkpoint_path
                    )
                    evidence_digest.update(
                        checkpoint_file_hashes[str(checkpoint_path.resolve())].encode("ascii")
                    )
                _require(
                    parsed_hashes == checkpoint_hashes
                    and backend.get("platform_task_ids_from_checkpoint")
                    == checkpoint_hashes
                    and backend.get("platform_task_ids_from_checkpoint_deprecated")
                    is True
                    and backend.get("checkpoint_suffix_semantics")
                    == "SDK MD5 of submitted matrix CSV; not a platform task ID",
                    f"{stem} SDK checkpoint filename/hash semantics mismatch",
                )
                if stem in allowed_recoveries:
                    attested = attested_by_slot[stem]
                    attested_file_hashes = attested.get("checkpoint_file_sha256")
                    _require(
                        attested.get("checkpoint_result_files") == checkpoint_files
                        and attested.get("checkpoint_matrix_hashes") == checkpoint_hashes
                        and isinstance(attested_file_hashes, dict)
                        and attested_file_hashes
                        == {
                            filename: checkpoint_file_hashes[
                                str(
                                    (
                                        run_dir
                                        / "kaiwu_checkpoints"
                                        / filename
                                    ).resolve()
                                )
                            ]
                            for filename in checkpoint_files
                        },
                        f"{stem} recovery attestation omits exact SDK checkpoint proof",
                    )
                matrix = np.load(input_path, allow_pickle=False)
                _require(matrix.shape == (physical_spins, physical_spins), f"{stem} input shape mismatch")
                _require(
                    _sha256_array_bytes(matrix) == record["packed_matrix_sha256"],
                    f"{stem} input hash mismatch",
                )
                with np.load(raw_path, allow_pickle=False) as archive:
                    _require(set(archive.files) == {"raw", "packed_matrix"}, f"{stem} raw keys mismatch")
                    raw = archive["raw"]
                    archived_matrix = archive["packed_matrix"]
                _require(raw.shape == (sample_number, physical_spins), f"{stem} raw shape mismatch")
                _require(_sha256_array_bytes(raw) == record["raw_result_sha256"], f"{stem} raw hash mismatch")
                _require(np.array_equal(archived_matrix, matrix), f"{stem} archived matrix mismatch")
                if explicit_layout:
                    logical_variables = (
                        np.arange(logical_spins) // categorical_values
                    )
                    logical_upper = np.triu(
                        np.ones(
                            (logical_spins, logical_spins), dtype=bool
                        ),
                        1,
                    )
                    same_variable = logical_upper & (
                        logical_variables[:, None]
                        == logical_variables[None, :]
                    )
                    _require(
                        np.all(
                            matrix[:logical_spins, :logical_spins][
                                same_variable
                            ]
                            == effective_onehot
                        ),
                        f"{stem} actual one-hot matrix edges mismatch",
                    )
                    reference_upper = np.triu(
                        np.ones(
                            (reference_spins, reference_spins), dtype=bool
                        ),
                        1,
                    )
                    effective_sync = int(
                        np.rint(
                            127.0
                            * effective_scale
                            / expected.quantization_scale
                        )
                    )
                    _require(
                        np.all(
                            matrix[logical_spins:, logical_spins:][
                                reference_upper
                            ]
                            == effective_sync
                        ),
                        f"{stem} actual reference-sync matrix edges mismatch",
                    )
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
                        f"{stem} blockwise-MAP energy evidence mismatch",
                    )
                    selected = raw[first_minimum]
                    aligned = bool(
                        reference_spins > 0
                        and np.all(selected[-reference_spins:] == selected[-1])
                    )
                    onehot_valid = False
                    decoded: list[int] | None = None
                    if aligned and explicit_layout:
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
                        and block.get("selected_onehot_valid") is onehot_valid
                        and block.get("selected_categorical_state") == decoded,
                        f"{stem} blockwise-MAP decoded evidence mismatch",
                    )
                    _require(
                        retained == int(aligned and onehot_valid),
                        f"{stem} blockwise-MAP retained-state mismatch",
                    )
                    if retained:
                        map_winners += 1
                    else:
                        map_invalid_minima += 1
                    _require(
                        retained == 1,
                        f"{stem} completed step contains an invalid MAP minimum",
                    )
                if stem in allowed_recoveries:
                    pre_restart = attested_by_slot[stem].get("pre_restart_evidence")
                    _require(
                        isinstance(pre_restart, dict)
                        and isinstance(pre_restart.get("observed_utc"), str)
                        and bool(pre_restart["observed_utc"])
                        and pre_restart.get("input_file_sha256")
                        == _sha256_file(input_path)
                        and pre_restart.get("schedule_file_sha256")
                        == _sha256_file(schedule_path),
                        f"{stem} pre-restart input/schedule evidence mismatch",
                    )
                    if stem in local_takeovers:
                        _require(
                            pre_restart.get("task_record_existed") is True
                            and pre_restart.get("raw_file_existed") is True
                            and pre_restart.get("sdk_checkpoint_existed") is True
                            and pre_restart.get("raw_file_sha256")
                            == _sha256_file(raw_path),
                            f"{stem} local-takeover pre-restart file evidence mismatch",
                        )
                        reconstructed_path = Path(
                            str(pre_restart.get("reconstructed_original_record_path", ""))
                        ).resolve()
                        _require(
                            reconstructed_path.is_file()
                            and pre_restart.get("original_task_record_sha256")
                            == pre_restart.get("reconstructed_original_record_sha256")
                            == _sha256_file(reconstructed_path),
                            f"{stem} reconstructed pre-restart task record hash mismatch",
                        )
                        reconstructed = _load_json(reconstructed_path)
                        current_normalized = json.loads(
                            json.dumps(record, ensure_ascii=False, allow_nan=False)
                        )
                        original_backend = reconstructed.get("backend_record")
                        _require(
                            isinstance(original_backend, dict)
                            and original_backend.get("checkpoint_preexisting") is False,
                            f"{stem} reconstructed original is not a first-pass record",
                        )
                        current_normalized["backend_record"][
                            "checkpoint_preexisting"
                        ] = False
                        if "elapsed_seconds" in original_backend:
                            current_normalized["backend_record"][
                                "elapsed_seconds"
                            ] = original_backend["elapsed_seconds"]
                        else:
                            current_normalized["backend_record"].pop(
                                "elapsed_seconds", None
                            )
                        _require(
                            current_normalized == reconstructed,
                            f"{stem} recovered record differs from reconstructed original",
                        )
                        reconstructed_pre_restart_records[stem] = {
                            "sha256": _sha256_file(reconstructed_path),
                            "record": reconstructed,
                        }
                    else:
                        _require(
                            pre_restart.get("task_record_existed") is False
                            and pre_restart.get("raw_file_existed") is False
                            and pre_restart.get("sdk_checkpoint_existed") is False
                            and pre_restart.get("remote_status") == "completed"
                            and isinstance(
                                pre_restart.get("remote_completed_observed_utc"), str
                            )
                            and bool(pre_restart["remote_completed_observed_utc"]),
                            f"{stem} remote-retrieval pre-restart incident evidence mismatch",
                        )
                evidence_digest.update(_canonical_json_bytes(record))
                evidence_digest.update(_sha256_file(input_path).encode("ascii"))
                evidence_digest.update(_sha256_file(raw_path).encode("ascii"))
        evidence_digest.update(_canonical_json_bytes(schedule))
    _require(
        {path.name for path in records} == expected_record_names,
        "task-record file set contains missing or unexpected files",
    )
    return {
        "accepted_steps": expected.planned_steps,
        "tasks_per_step": expected.tasks_per_step,
        "observed_remote_tasks": len(records),
        "submission_schedules": len(schedules),
        "unique_task_names": len(all_task_names),
        "quality_retries": 0,
        "authorized_pre_submit_overflow_replays": overflow_recoveries,
        "sdk_checkpoint_recovery_count": len(allowed_recoveries),
        "local_checkpoint_takeover_slots": sorted(local_takeovers),
        "remote_completed_retrieval_slots": sorted(remote_retrievals),
        "recovery_incident_attestation": (
            None
            if recovery_attestation is None
            else {
                "path": str(recovery_attestation.resolve()),
                "sha256": expected.recovery_attestation_sha256,
                "incident_id": attestation["incident_id"],
                "record": attestation,
            }
        ),
        "reconstructed_pre_restart_records": reconstructed_pre_restart_records,
        "sdk_checkpoint_files": len(checkpoint_file_hashes),
        "sdk_checkpoint_tree_sha256": _sha256_bytes(
            _canonical_json_bytes(checkpoint_file_hashes)
        ),
        "zero_to_nonzero_leak_count": 0,
        "candidate_policy": candidate_policy,
        "map_winners": map_winners,
        "map_invalid_minima": map_invalid_minima,
        "task_evidence_sha256": evidence_digest.hexdigest(),
    }


def audit_complete_run(
    run_dir: Path,
    expected: ExpectedCompleteRun = ExpectedCompleteRun(),
    *,
    recovery_attestation: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Audit a complete run without evaluating or writing development artifacts."""

    run_dir = run_dir.resolve()
    _require(run_dir.is_dir(), f"run directory does not exist: {run_dir}")
    manifest_path = run_dir / "run_manifest.json"
    manifest = _load_json(manifest_path)
    early_shape = _EarlyStopExpectedRun(
        planned_steps=expected.planned_steps,
        accepted_steps=expected.planned_steps,
        rejected_step=expected.planned_steps,
        observed_remote_tasks=expected.observed_remote_tasks,
        quantization_scale=expected.quantization_scale,
        onehot_integer_level=expected.onehot_integer_level,
        candidate_policy=expected.candidate_policy,
    )
    manifest_policy = _quantization_manifest_policy(manifest, expected)
    manifest_for_shared_validation = manifest
    if manifest_policy == "adaptive-under-fixed-ceiling":
        # The shared legacy validator still checks the original fixed-scale
        # declaration.  Feed it an in-memory compatibility view only after the
        # stricter ceiling-policy checks above; the on-disk manifest and its
        # hashes remain untouched and are audited everywhere else.
        manifest_for_shared_validation = json.loads(
            json.dumps(manifest, ensure_ascii=False, allow_nan=False)
        )
        manifest_for_shared_validation["negative_phase"]["quantization"] = (
            "one fixed positive zero-preserving compatibility view"
        )
    manifest_info = _validate_manifest(
        run_dir, manifest_for_shared_validation, early_shape
    )
    manifest_info["quantization_scale_policy"] = manifest_policy
    data_path = Path(str(manifest.get("data_path", ""))).resolve()
    _require(data_path.is_file(), "manifest-bound training data is unavailable")
    _require(
        _sha256_file(data_path) == manifest.get("data_file_sha256"),
        "manifest-bound training data hash mismatch",
    )
    subset_path = run_dir / "positive_subset.npz"
    _require(subset_path.is_file(), "positive_subset.npz is missing")
    try:
        with np.load(subset_path, allow_pickle=False) as archive:
            _require(
                "solutions" in archive and "indices" in archive,
                "positive subset omits solutions or indices",
            )
            subset_solutions = np.asarray(archive["solutions"], dtype=np.int64)
            subset_indices = np.asarray(archive["indices"])
    except (OSError, ValueError) as exc:
        raise FinalizationError("positive subset cannot be loaded safely") from exc
    _require(
        len(subset_solutions) == int(manifest.get("training_rows", -1)),
        "positive subset row count differs from manifest",
    )
    _require(
        _sha256_bound_array(subset_solutions)
        == manifest.get("positive_solutions_sha256"),
        "positive subset solution hash differs from manifest",
    )
    _require(
        _sha256_bound_array(subset_indices) == manifest.get("subset_indices_sha256"),
        "positive subset index hash differs from manifest",
    )
    final_checkpoint, model, metrics, progress = _validate_complete_checkpoints(
        run_dir, manifest_info, expected
    )
    task_facts = _validate_complete_task_evidence(
        run_dir, manifest_info, expected, recovery_attestation
    )
    source_hashes = {
        "run_manifest.json": _sha256_file(manifest_path),
        "progress.json": _sha256_file(run_dir / "progress.json"),
        "metrics.json": _sha256_file(run_dir / "metrics.json"),
        "model.pt": _sha256_file(run_dir / "model.pt"),
        "checkpoints/initial.pt": _sha256_file(run_dir / "checkpoints" / "initial.pt"),
        "checkpoints/latest.pt": _sha256_file(run_dir / "checkpoints" / "latest.pt"),
        f"checkpoints/step_{expected.planned_steps - 1:04d}.pt": _sha256_file(
            run_dir
            / "checkpoints"
            / f"step_{expected.planned_steps - 1:04d}.pt"
        ),
        "positive_subset.npz": _sha256_file(subset_path),
        "training_data": _sha256_file(data_path),
        "final_model_parameter_sha256": _sha256_model_parameters(model),
    }
    _require(
        source_hashes["final_model_parameter_sha256"]
        == _sha256_model_parameters(final_checkpoint),
        "final model and step-9 parameter hashes differ",
    )
    facts: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": STATUS,
        "run_id": manifest_info["run_id"],
        "terminal_semantics": (
            f"all {expected.planned_steps} planned optimizer steps accepted and preserved"
        ),
        "planned_steps": expected.planned_steps,
        "accepted_steps": expected.planned_steps,
        "last_accepted_step": expected.planned_steps - 1,
        "remote_tasks_used": expected.observed_remote_tasks,
        "progress_record_preserved": {
            "status": progress["status"],
            "interpretation": (
                "training writes progress immediately after the final step and does not rewrite "
                "it after emitting complete model.pt/metrics.json"
            ),
            "completed_steps": progress["completed_steps"],
            "configured_steps": progress["configured_steps"],
        },
        "tasks": task_facts,
        "initialization": manifest_info["initialization"],
        "regularization": manifest_info["regularization"],
        "source_evidence_sha256": source_hashes,
        "verified_source_sha256": manifest_info["verified_source_sha256"],
        "downstream_audit_source_sha256": {
            str(Path(__file__).resolve()): _sha256_file(Path(__file__).resolve()),
            str(
                (Path(__file__).resolve().parent / "evaluate_continuation_checkpoints.py")
            ): _sha256_file(
                Path(__file__).resolve().parent
                / "evaluate_continuation_checkpoints.py"
            ),
        },
        "final_history_last_metric": metrics["history"][-1],
    }
    facts["evidence_statement_sha256"] = _sha256_bytes(
        _canonical_json_bytes(facts)
    )
    return final_checkpoint, facts


def _validate_development_spec(
    validation_data: Path,
    validation_spec: Path,
    expected: ExpectedCompleteRun,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    _require(validation_data.is_file(), f"validation data is missing: {validation_data}")
    _require(validation_spec.is_file(), f"validation spec is missing: {validation_spec}")
    _require(
        _sha256_file(validation_data) == expected.validation_data_sha256,
        "development data hash differs from pre-registration",
    )
    _require(
        _sha256_file(validation_spec) == expected.validation_spec_sha256,
        "development split specification hash differs from pre-registration",
    )
    spec = _load_json(validation_spec)
    _require(spec.get("selection_seed") == expected.validation_seed, "development seed mismatch")
    _require(spec.get("validation_rows") == expected.validation_rows, "development row count mismatch")
    _require(
        spec.get("excluded_indices") == sorted(expected.excluded_indices),
        "development excluded-index set mismatch",
    )
    _require(
        spec.get("data_sha256") == expected.validation_data_sha256
        and spec.get("validation_indices_sha256")
        == expected.validation_indices_sha256,
        "development spec hash facts mismatch",
    )
    solutions, _ = load_official_npz(validation_data)
    indices = frozen_validation_indices(
        len(solutions),
        expected.validation_rows,
        expected.validation_seed,
        set(expected.excluded_indices),
    )
    _require(
        indices.tolist() == spec.get("validation_indices"),
        "recomputed development indices differ from the frozen specification",
    )
    _require(
        _sha256_index_array(indices) == expected.validation_indices_sha256,
        "recomputed development-index hash mismatch",
    )
    return solutions, indices, spec


def _rank_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        records,
        key=lambda record: (
            -float(record["conditional_top1_accuracy"]),
            float(record["conditional_nll"]),
            -float(record["mean_true_vs_best_alternative_logit_margin"]),
            int(record["step"]),
        ),
    )


def _selection_records(
    run_dir: Path,
    solutions: np.ndarray,
    indices: np.ndarray,
) -> list[dict[str, Any]]:
    paths = [run_dir / "checkpoints" / "initial.pt"] + [
        run_dir / "checkpoints" / f"step_{step:04d}.pt" for step in range(10)
    ]
    records: list[dict[str, Any]] = []
    for path in paths:
        payload = _load_checkpoint(path)
        records.append(
            {
                "path": str(path.resolve()),
                "sha256": _sha256_file(path),
                "parameter_sha256": _sha256_model_parameters(payload),
                "step": int(payload.get("step", -1)),
                **evaluate_parameters(payload["K"], payload["B"], solutions[indices]),
            }
        )
    _require(
        [int(record["step"]) for record in records] == list(range(-1, 10)),
        "development candidates are not initial plus steps 0..9",
    )
    return records


def finalize_complete_run(
    run_dir: Path,
    *,
    validation_data: Path,
    validation_spec: Path,
    expected: ExpectedCompleteRun = ExpectedCompleteRun(),
    recovery_attestation: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Audit, select on frozen development data, and exclusively create outputs."""

    run_dir = run_dir.resolve()
    source_checkpoint, audit = audit_complete_run(
        run_dir, expected, recovery_attestation=recovery_attestation
    )
    solutions, indices, _ = _validate_development_spec(
        validation_data.resolve(), validation_spec.resolve(), expected
    )
    records = _selection_records(run_dir, solutions, indices)
    ranked = _rank_records(records)
    selected = ranked[0]
    readiness = (
        float(selected["conditional_top1_accuracy"]) >= expected.minimum_accuracy
        and float(selected["mean_true_vs_best_alternative_logit_margin"])
        >= expected.minimum_mean_margin
    )
    _require(readiness, "best development checkpoint failed the inference-readiness gate")
    selected_source_path = Path(str(selected["path"]))
    selected_source = _load_checkpoint(selected_source_path)
    selection_metadata = {
        "status": STATUS,
        "run_id": audit["run_id"],
        "source_run_complete": True,
        "source_run_accepted_steps": expected.planned_steps,
        "selected_source_checkpoint": str(selected_source_path.resolve()),
        "selected_source_checkpoint_sha256": selected["sha256"],
        "selected_source_parameter_sha256": selected["parameter_sha256"],
        "selected_step": selected["step"],
        "selection_policy": (
            "maximum held-out conditional top-1 accuracy; then minimum NLL; "
            "then maximum mean true-vs-best-alternative margin; then earliest step"
        ),
        "development_data_sha256": expected.validation_data_sha256,
        "development_indices_sha256": expected.validation_indices_sha256,
        "development_spec_sha256": expected.validation_spec_sha256,
        "minimum_accuracy": expected.minimum_accuracy,
        "minimum_mean_margin": expected.minimum_mean_margin,
        "readiness_gate_passed": True,
        "training_evidence_statement_sha256": audit["evidence_statement_sha256"],
    }
    selected_payload = dict(selected_source)
    selected_payload.update(
        {
            "status": STATUS,
            "selection": selection_metadata,
        }
    )
    selected_buffer = io.BytesIO()
    torch.save(selected_payload, selected_buffer)
    selected_bytes = selected_buffer.getvalue()
    selected_sha = _sha256_bytes(selected_bytes)
    selected_sidecar_bytes = f"{selected_sha}  selected_model.pt\n".encode("ascii")

    selection = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        **selection_metadata,
        "development_data": str(validation_data.resolve()),
        "development_rows": expected.validation_rows,
        "development_seed": expected.validation_seed,
        "excluded_indices": sorted(expected.excluded_indices),
        "development_indices": indices.tolist(),
        "inference_readiness_gate": {
            "minimum_accuracy": expected.minimum_accuracy,
            "minimum_mean_margin": expected.minimum_mean_margin,
            "passed": True,
        },
        "selected_checkpoint": selected,
        "candidate_checkpoints": records,
        "selected_model": {
            "path": str((run_dir / "selected_model.pt").resolve()),
            "sha256": selected_sha,
            "parameter_sha256": _sha256_model_parameters(selected_payload),
        },
    }
    selection_bytes = _pretty_json_bytes(selection)
    selection_sha = _sha256_bytes(selection_bytes)
    selection_sidecar_bytes = (
        f"{selection_sha}  continuation_selection.json\n".encode("ascii")
    )
    finalization = {
        **audit,
        "development_selection": {
            "selected_step": selected["step"],
            "readiness_gate_passed": True,
            "validation_data_sha256": expected.validation_data_sha256,
            "validation_indices_sha256": expected.validation_indices_sha256,
            "validation_spec_sha256": expected.validation_spec_sha256,
            "selection_sha256": selection_sha,
        },
        "artifacts": {
            "selected_model.pt": {
                "sha256": selected_sha,
                "parameter_sha256": _sha256_model_parameters(selected_payload),
                "role": "development-selected checkpoint from a complete ten-step run",
            },
            "continuation_selection.json": {
                "sha256": selection_sha,
                "role": "frozen development evaluation and checkpoint ranking",
            },
            "model.pt": {
                "sha256": _sha256_file(run_dir / "model.pt"),
                "role": "unmodified final step-9 training model",
            },
            "metrics.json": {
                "sha256": _sha256_file(run_dir / "metrics.json"),
                "role": "unmodified complete training metrics",
            },
        },
    }
    finalization_bytes = _pretty_json_bytes(finalization)
    finalization_sha = _sha256_bytes(finalization_bytes)
    finalization_sidecar_bytes = (
        f"{finalization_sha}  continuation_finalization.json\n".encode("ascii")
    )

    summary = {
        "status": STATUS,
        "dry_run": bool(dry_run),
        "run_id": audit["run_id"],
        "selected_step": selected["step"],
        "selected_checkpoint": selected,
        "selected_model_sha256": selected_sha,
        "selection_sha256": selection_sha,
        "finalization_sha256": finalization_sha,
        "would_write": [str(run_dir / name) for name in OUTPUT_NAMES],
    }
    if dry_run:
        return summary
    for name in OUTPUT_NAMES:
        _require(
            not (run_dir / name).exists(),
            f"refusing to overwrite existing artifact: {run_dir / name}",
        )
    _exclusive_write(run_dir / "selected_model.pt", selected_bytes)
    _exclusive_write(run_dir / "selected_model.sha256", selected_sidecar_bytes)
    _exclusive_write(run_dir / "continuation_selection.json", selection_bytes)
    _exclusive_write(
        run_dir / "continuation_selection.sha256", selection_sidecar_bytes
    )
    _exclusive_write(run_dir / "continuation_finalization.json", finalization_bytes)
    _exclusive_write(
        run_dir / "continuation_finalization.sha256", finalization_sidecar_bytes
    )
    summary["dry_run"] = False
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--validation-data", type=Path)
    parser.add_argument(
        "--validation-spec",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "CONTINUATION_BASELINE_VALIDATION.json",
    )
    parser.add_argument(
        "--recovery-attestation",
        type=Path,
        help="incident JSON required when any exact-resume recovery slot is allowed",
    )
    parser.add_argument(
        "--expected-recovery-attestation-sha256",
        help="exact SHA-256 of --recovery-attestation",
    )
    parser.add_argument(
        "--allow-local-checkpoint-takeover-slot",
        action="append",
        default=[],
        metavar="STEM",
        help="explicit task-file stem whose SDK checkpoint existed before exact resume",
    )
    parser.add_argument(
        "--allow-remote-completed-retrieval-slot",
        action="append",
        default=[],
        metavar="STEM",
        help="explicit task-file stem retrieved after a remote-completed delivery stall",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="audit a completed training run without development selection or writes",
    )
    parser.add_argument(
        "--audit-output",
        type=Path,
        help="optional exclusive-create JSON destination for --audit-only",
    )
    parser.add_argument("--expected-planned-steps", type=int, default=10)
    parser.add_argument("--expected-tasks-per-step", type=int, default=24)
    parser.add_argument("--expected-observed-remote-tasks", type=int, default=240)
    parser.add_argument("--expected-quantization-scale", type=float, default=48.0)
    parser.add_argument("--expected-onehot-integer-level", type=int, default=-96)
    parser.add_argument(
        "--expected-candidate-policy",
        choices=("all_returned", "blockwise_map"),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    expected = ExpectedCompleteRun(
        planned_steps=args.expected_planned_steps,
        tasks_per_step=args.expected_tasks_per_step,
        observed_remote_tasks=args.expected_observed_remote_tasks,
        quantization_scale=args.expected_quantization_scale,
        onehot_integer_level=args.expected_onehot_integer_level,
        candidate_policy=args.expected_candidate_policy,
        local_checkpoint_takeover_slots=tuple(
            args.allow_local_checkpoint_takeover_slot
        ),
        remote_completed_retrieval_slots=tuple(
            args.allow_remote_completed_retrieval_slot
        ),
        recovery_attestation_sha256=args.expected_recovery_attestation_sha256,
    )
    try:
        if args.audit_only:
            _, audit = audit_complete_run(
                args.run_dir,
                expected,
                recovery_attestation=args.recovery_attestation,
            )
            result = {**audit, "audit_only": True, "artifacts_written": False}
            if args.audit_output is not None:
                output = args.audit_output.resolve()
                _require(
                    not output.exists(),
                    f"refusing to overwrite existing artifact: {output}",
                )
                output.parent.mkdir(parents=True, exist_ok=True)
                _exclusive_write(output, _pretty_json_bytes(result))
                result["audit_output"] = str(output)
        else:
            _require(
                args.validation_data is not None,
                "--validation-data is required unless --audit-only is used",
            )
            result = finalize_complete_run(
                args.run_dir,
                validation_data=args.validation_data,
                validation_spec=args.validation_spec,
                expected=expected,
                recovery_attestation=args.recovery_attestation,
                dry_run=args.dry_run,
            )
    except FinalizationError as exc:
        print(json.dumps({"status": "finalization_refused", "error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

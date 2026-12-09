#!/usr/bin/env python3
"""Train 9x9 CRAM from zero with a real-Kaiwu empirical mixture negative phase."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import secrets

import numpy as np
import torch

from cram4x4_cim.kaiwu_backend import KaiwuBackend
from cram9x9_cim.energy import CRAM9x9
from cram9x9_cim.multi_reference_sampling import MultiReferenceCIMFactorSampler
from cram9x9_cim.sampling import RealCIMFactorSampler
from cram9x9_cim.sudoku import load_official_npz
from cram9x9_cim.training import (
    TrainingConfig,
    _augment_digits,
    _sha256_model_parameters,
    _validate_quantization_evidence,
    proximal_nonpeer_l1_,
    train_from_zero,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    PROJECT_ROOT / "scripts" / "run_real_cim_training.py",
    PROJECT_ROOT / "src" / "cram9x9_cim" / "energy.py",
    PROJECT_ROOT / "src" / "cram9x9_cim" / "encoding.py",
    PROJECT_ROOT / "src" / "cram9x9_cim" / "multi_reference_sampling.py",
    PROJECT_ROOT / "src" / "cram9x9_cim" / "sampling.py",
    PROJECT_ROOT / "src" / "cram9x9_cim" / "sudoku.py",
    PROJECT_ROOT / "src" / "cram9x9_cim" / "training.py",
    PROJECT_ROOT.parent / "cram4x4_cim" / "src" / "cram4x4_cim" / "energy.py",
    PROJECT_ROOT.parent / "cram4x4_cim" / "src" / "cram4x4_cim" / "encoding.py",
    PROJECT_ROOT.parent / "cram4x4_cim" / "src" / "cram4x4_cim" / "kaiwu_backend.py",
    PROJECT_ROOT.parent / "cram4x4_cim" / "src" / "cram4x4_cim" / "sampling.py",
    PROJECT_ROOT.parent / "cram4x4_cim" / "src" / "cram4x4_cim" / "sudoku.py",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_array(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _load_finalized_warm_start(
    model: CRAM9x9, checkpoint: Path
) -> dict[str, object]:
    """Verify a finalized parent artifact and copy only its K/B tensors.

    The sibling ``finalization.json`` and its sidecar bind the parent model,
    manifest, accepted step, and parameter digest.  No optimizer, RNG, history,
    step counter, or remote-task counter is returned to the child run.
    """

    checkpoint = checkpoint.expanduser().resolve()
    if checkpoint.name != "model.pt" or not checkpoint.is_file():
        raise RuntimeError(
            "warm-start-checkpoint must be an existing finalized model.pt"
        )
    parent_dir = checkpoint.parent
    finalization_path = parent_dir / "finalization.json"
    sidecar_path = parent_dir / "finalization.sha256"
    manifest_path = parent_dir / "run_manifest.json"
    for required in (finalization_path, sidecar_path, manifest_path):
        if not required.is_file():
            raise RuntimeError(f"finalized parent is missing {required.name}")

    finalization_sha256 = _sha256_file(finalization_path)
    sidecar_parts = sidecar_path.read_text(encoding="utf-8").strip().split()
    if sidecar_parts != [finalization_sha256, "finalization.json"]:
        raise RuntimeError("parent finalization.sha256 does not bind finalization.json")
    try:
        finalization = json.loads(finalization_path.read_text(encoding="utf-8"))
        parent_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise RuntimeError("parent finalization or manifest is not valid JSON") from error
    if not isinstance(finalization, dict) or not isinstance(parent_manifest, dict):
        raise RuntimeError("parent finalization and manifest must be JSON objects")
    if finalization.get("status") not in {"quality_gated_early_stop", "complete"}:
        raise RuntimeError("parent model is not a finalized terminal training artifact")
    parent_run_id = finalization.get("run_id")
    if not isinstance(parent_run_id, str) or parent_manifest.get("run_id") != parent_run_id:
        raise RuntimeError("parent finalization and manifest run IDs differ")

    checkpoint_sha256 = _sha256_file(checkpoint)
    artifacts = finalization.get("artifacts")
    if not isinstance(artifacts, dict) or not isinstance(
        artifacts.get("model.pt"), dict
    ):
        raise RuntimeError("parent finalization omits the model.pt artifact")
    if artifacts["model.pt"].get("sha256") != checkpoint_sha256:
        raise RuntimeError("parent model.pt hash differs from finalization.json")
    source_hashes = finalization.get("source_evidence_sha256")
    if not isinstance(source_hashes, dict):
        raise RuntimeError("parent finalization omits source-evidence hashes")
    manifest_sha256 = _sha256_file(manifest_path)
    if source_hashes.get("run_manifest.json") != manifest_sha256:
        raise RuntimeError("parent run_manifest.json hash differs from finalization.json")
    expected_parameter_sha256 = source_hashes.get(
        "accepted_model_parameter_sha256"
    )
    if not isinstance(expected_parameter_sha256, str):
        raise RuntimeError("parent finalization omits the accepted parameter hash")

    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception as error:
        raise RuntimeError("parent model.pt cannot be loaded safely") from error
    if not isinstance(payload, dict):
        raise RuntimeError("parent model.pt payload must be a mapping")
    for name, target in (("K", model.K), ("B", model.B)):
        value = payload.get(name)
        if not isinstance(value, torch.Tensor):
            raise RuntimeError(f"parent model.pt omits tensor {name}")
        if value.shape != target.shape:
            raise RuntimeError(f"parent {name} tensor has the wrong shape")
        if value.dtype != target.dtype:
            raise RuntimeError(f"parent {name} tensor has the wrong dtype")
        if not bool(torch.isfinite(value).all()):
            raise RuntimeError(f"parent {name} tensor contains a non-finite value")
    if payload.get("status") != finalization.get("status"):
        raise RuntimeError("parent model status differs from finalization.json")
    embedded = payload.get("finalization")
    if not isinstance(embedded, dict):
        raise RuntimeError("parent model.pt omits embedded finalization evidence")
    for key in (
        "status",
        "planned_steps",
        "accepted_steps",
        "last_accepted_step",
        "rejected_step",
        "source_evidence_sha256",
    ):
        if embedded.get(key) != finalization.get(key):
            raise RuntimeError(f"parent embedded finalization differs for {key}")
    if int(payload.get("step", -2)) != int(finalization.get("last_accepted_step", -1)):
        raise RuntimeError("parent checkpoint step is not the finalized accepted step")

    with torch.no_grad():
        model.K.copy_(payload["K"])
        model.B.copy_(payload["B"])
    parameter_sha256 = _sha256_model_parameters(model)
    if parameter_sha256 != expected_parameter_sha256:
        raise RuntimeError("parent K/B parameter hash differs from finalization.json")

    return {
        "mode": "finalized-parent-K-B-only",
        "parent_run_id": parent_run_id,
        "parent_status": finalization["status"],
        "parent_checkpoint_path": str(checkpoint),
        "parent_checkpoint_sha256": checkpoint_sha256,
        "parent_model_parameter_sha256": parameter_sha256,
        "parent_manifest_path": str(manifest_path.resolve()),
        "parent_manifest_sha256": manifest_sha256,
        "parent_finalization_path": str(finalization_path.resolve()),
        "parent_finalization_sha256": finalization_sha256,
        "parent_finalization_sidecar_sha256": _sha256_file(sidecar_path),
        "parent_evidence_statement_sha256": finalization.get(
            "evidence_statement_sha256"
        ),
        "parent_accepted_steps": int(finalization.get("accepted_steps", 0)),
        "parent_last_accepted_step": int(
            finalization.get("last_accepted_step", -1)
        ),
        "loaded_tensors": ["K", "B"],
        "optimizer_state_loaded": False,
        "optimizer_reset": True,
        "rng_reset_to_child_seed": True,
        "history_reset": True,
        "step_reset_to": -1,
        "remote_tasks_reset_to": 0,
    }


def _apply_warm_start_initial_nonpeer_threshold(
    model: CRAM9x9,
    provenance: dict[str, object],
    threshold: float,
    mode: str = "elementwise",
) -> dict[str, object]:
    """Apply a one-time, auditable nonpeer transform before child step 0.

    This is intentionally distinct from the per-update ``nonpeer_l1``
    regularizer: it changes the child initialization before preflight and the
    first hardware negative phase, and is never re-applied on child resume.
    """

    threshold = float(threshold)
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError(
            "warm-start nonpeer threshold must be finite and nonnegative"
        )
    record = dict(provenance)
    if record.get("loaded_tensors") != ["K", "B"]:
        raise ValueError("initial threshold requires verified warm-start provenance")
    raw_parent_hash = _sha256_model_parameters(model)
    if record.get("parent_model_parameter_sha256") != raw_parent_hash:
        raise ValueError("model no longer equals the verified raw parent K/B")
    diagnostics = proximal_nonpeer_l1_(
        model,
        strength=threshold,
        step_size=1.0,
        mode=mode,
    )
    record.update(
        {
            "initial_nonpeer_soft_threshold": threshold,
            "initial_nonpeer_proximal_mode": mode,
            "initial_nonpeer_transform_timing": (
                "once after verified parent K/B load and before child initial "
                "checkpoint, preflight, and first hardware sample"
            ),
            "initial_nonpeer_transform_scope": (
                "nonpeer K tables only; peer K and B unchanged"
            ),
            "initial_nonpeer_transform_diagnostics": diagnostics,
            "child_initial_model_parameter_sha256": (
                _sha256_model_parameters(model)
            ),
        }
    )
    return record


def _resolved_onehot_penalty(args: argparse.Namespace) -> float:
    """Resolve P directly or from a requested submitted integer edge level."""

    target = args.onehot_integer_level
    if target is not None:
        if not -128 <= target <= -1:
            raise ValueError("onehot-integer-level must lie in [-128,-1]")
        if args.quantization_scale is None:
            raise ValueError(
                "onehot-integer-level requires a fixed --quantization-scale"
            )
        return -4.0 * int(target) / float(args.quantization_scale)
    return 8.0 if args.onehot_penalty is None else float(args.onehot_penalty)


def _sampler_configuration(args: argparse.Namespace) -> dict[str, object]:
    """Return the immutable sampler settings recorded in the manifest."""

    return {
        "implementation": (
            "single-reference"
            if args.reference_spins == 1
            else "synchronized-multi-reference"
        ),
        "onehot_penalty": _resolved_onehot_penalty(args),
        "requested_onehot_integer_level": args.onehot_integer_level,
        "unary_scale": float(args.unary_scale),
        "pairwise_scale": float(args.pairwise_scale),
        "quantization_scale": (
            None
            if args.quantization_scale is None
            else float(args.quantization_scale)
        ),
        "quantization_scale_semantics": (
            "adaptive-per-step"
            if args.quantization_scale is None
            else "adaptive-under-fixed-ceiling"
        ),
        "sample_number": int(args.sample_number),
        "hardware_repeats_per_perturbation": int(
            args.hardware_repeats_per_perturbation
        ),
        "candidate_policy": str(args.candidate_policy),
        "reference_spins": int(args.reference_spins),
        "synchronization_penalty": (
            None
            if args.reference_spins == 1
            else float(args.synchronization_penalty)
        ),
        "max_physical_spins": 1000,
        "requested_device_profile": "spqc-1000",
        "task_mode": "sampling",
        "canonicalize_gauge": True,
        "kaiwu_project_no": args.kaiwu_project_no,
    }


def _validate_resume_sampler_configuration(
    manifest: dict, args: argparse.Namespace
) -> None:
    saved = manifest.get("sampler")
    if not isinstance(saved, dict):
        raise RuntimeError("saved manifest omits the sampler configuration")
    requested = _sampler_configuration(args)
    for key, value in requested.items():
        if key not in saved:
            raise RuntimeError(f"saved manifest omits sampler parameter {key}")
        if saved[key] != value:
            raise RuntimeError(
                f"resume sampler mismatch for {key}: saved={saved[key]!r}, "
                f"requested={value!r}"
            )


def _build_sampler(
    args: argparse.Namespace, backend: KaiwuBackend, run_id: str
) -> RealCIMFactorSampler | MultiReferenceCIMFactorSampler:
    common = {
        "backend": backend,
        "evidence_dir": args.output,
        "task_prefix": run_id,
        "onehot_penalty": _resolved_onehot_penalty(args),
        "unary_scale": args.unary_scale,
        "pairwise_scale": args.pairwise_scale,
        "quantization_scale": args.quantization_scale,
        "sample_number": args.sample_number,
        "max_physical_spins": 1000,
        "requested_device_profile": "spqc-1000",
    }
    if args.reference_spins == 1:
        return RealCIMFactorSampler(**common)
    return MultiReferenceCIMFactorSampler(
        **common,
        reference_spins=args.reference_spins,
        synchronization_penalty=args.synchronization_penalty,
        hardware_repeats_per_perturbation=(
            args.hardware_repeats_per_perturbation
        ),
    )


def _build_training_config(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        steps=args.steps,
        perturbations_per_step=args.perturbations_per_step,
        hardware_repeats_per_perturbation=(
            args.hardware_repeats_per_perturbation
        ),
        candidate_policy=args.candidate_policy,
        temperature=args.temperature,
        learning_rate=args.learning_rate,
        l2=args.l2,
        nonpeer_l1=args.nonpeer_l1,
        nonpeer_l1_mode=args.nonpeer_l1_mode,
        gradient_clip=args.gradient_clip,
        parameter_clip=args.parameter_clip,
        seed=args.seed,
        digit_permutation_augmentation=args.digit_permutation_augmentation,
        minimum_onehot_valid_rate=args.minimum_onehot_valid_rate,
        minimum_block_onehot_valid_rate=args.minimum_block_onehot_valid_rate,
        minimum_pair_perturbation_survival_rate=args.minimum_pair_survival_rate,
        minimum_reference_perturbation_survival_rate=(
            args.minimum_reference_survival_rate
        ),
        minimum_reference_alignment_rate=args.minimum_reference_alignment_rate,
        minimum_block_reference_alignment_rate=(
            args.minimum_block_reference_alignment_rate
        ),
        minimum_negative_samples=args.minimum_negative_samples,
        minimum_valid_samples_per_perturbation_cluster=(
            args.minimum_valid_samples_per_perturbation_cluster
        ),
        maximum_nonzero_to_zero_rate=args.maximum_nonzero_to_zero_rate,
        minimum_cross_variable_logical_edge_survival_rate=(
            args.minimum_cross_variable_edge_survival_rate
        ),
        minimum_cross_variable_logical_edge_survival_rate_warmup=(
            args.minimum_cross_variable_edge_survival_rate_warmup
        ),
        quantization_warmup_steps=args.quantization_warmup_steps,
        minimum_same_variable_onehot_edge_survival_rate=(
            args.minimum_onehot_edge_survival_rate
        ),
        minimum_reference_sync_coupling_survival_rate=(
            args.minimum_reference_sync_survival_rate
        ),
        required_quantization_scale=args.quantization_scale,
    )


def _quantization_summary(blocks: list[dict[str, object]]) -> dict[str, object]:
    def values(key: str) -> list[float]:
        return [float(block[key]) for block in blocks]

    summary: dict[str, object] = {
        "blocks": len(blocks),
        "common_step_scale": values("common_step_scale")[0],
        "integer_minimum": min(int(block["integer_minimum"]) for block in blocks),
        "integer_maximum": max(int(block["integer_maximum"]) for block in blocks),
        "maximum_nonzero_to_zero_rate": max(values("nonzero_to_zero_rate")),
        "minimum_pair_perturbation_survival_rate": min(
            values("logical_pair_perturbation_survival_rate")
        ),
        "mean_pair_perturbation_survival_rate": float(
            np.mean(values("logical_pair_perturbation_survival_rate"))
        ),
        "minimum_reference_field_perturbation_survival_rate": min(
            values("reference_field_perturbation_survival_rate")
        ),
        "mean_reference_field_perturbation_survival_rate": float(
            np.mean(values("reference_field_perturbation_survival_rate"))
        ),
        "minimum_cross_variable_logical_edge_survival_rate": min(
            values("cross_variable_logical_edge_survival_rate")
        ),
        "minimum_submitted_cross_variable_logical_edge_survival_rate": min(
            values("submitted_cross_variable_logical_edge_survival_rate")
        ) if all(
            "submitted_cross_variable_logical_edge_survival_rate" in block
            for block in blocks
        ) else min(values("cross_variable_logical_edge_survival_rate")),
        "minimum_same_variable_onehot_edge_survival_rate": min(
            values("same_variable_onehot_edge_survival_rate")
        ),
        "same_variable_onehot_float_delta_nonzero": sum(
            int(block.get("same_variable_onehot_float_delta_nonzero", 0))
            for block in blocks
        ),
        "same_variable_onehot_integer_delta_nonzero": sum(
            int(block.get("same_variable_onehot_integer_delta_nonzero", 0))
            for block in blocks
        ),
        "exact_zero_to_nonzero": sum(
            int(block["exact_zero_to_nonzero"]) for block in blocks
        ),
    }
    if all("reference_sync_coupling_survival_rate" in block for block in blocks):
        summary["minimum_reference_sync_coupling_survival_rate"] = min(
            values("reference_sync_coupling_survival_rate")
        )
        summary["reference_sync_float_delta_nonzero"] = sum(
            int(block.get("reference_sync_float_delta_nonzero", 0))
            for block in blocks
        )
        summary["reference_sync_integer_delta_nonzero"] = sum(
            int(block.get("reference_sync_integer_delta_nonzero", 0))
            for block in blocks
        )
    if all(
        "learned_k_cross_variable_logical_edge_survival_rate" in block
        for block in blocks
    ):
        summary.update(
            {
                "minimum_learned_k_cross_variable_logical_edge_survival_rate": min(
                    values(
                        "learned_k_cross_variable_logical_edge_survival_rate"
                    )
                ),
                "learned_k_cross_variable_logical_edges_float_nonzero": sum(
                    int(
                        block[
                            "learned_k_cross_variable_logical_edges_float_nonzero"
                        ]
                    )
                    for block in blocks
                ),
                "learned_k_cross_variable_logical_edges_integer_nonzero": sum(
                    int(
                        block[
                            "learned_k_cross_variable_logical_edges_integer_nonzero"
                        ]
                    )
                    for block in blocks
                ),
            }
        )
    return summary


def _active_cross_edge_gate(config: TrainingConfig, step: int) -> float:
    if (
        step < config.quantization_warmup_steps
        and config.minimum_cross_variable_logical_edge_survival_rate_warmup
        is not None
    ):
        return config.minimum_cross_variable_logical_edge_survival_rate_warmup
    return config.minimum_cross_variable_logical_edge_survival_rate


def _run_preflight(
    args: argparse.Namespace,
    *,
    model: CRAM9x9,
    positives: np.ndarray,
    run_id: str,
    config: TrainingConfig,
    warm_start_provenance: dict[str, object] | None = None,
) -> int:
    """Compile and gate the exact next-step matrices without a remote call."""

    if args.preflight_output is None:
        raise SystemExit("--preflight-only requires --preflight-output")
    preflight_output = args.preflight_output.resolve()
    if preflight_output == args.output.resolve():
        raise SystemExit("preflight-output must differ from the training output")
    if preflight_output.exists() and any(preflight_output.iterdir()):
        raise SystemExit(f"refusing to mix preflight evidence in {preflight_output}")
    preflight_output.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(config.seed)
    next_step = 0
    checkpoint_sha256: str | None = None
    if args.resume:
        checkpoint = args.output / "checkpoints" / "latest.pt"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        saved_config = dict(saved["config"])
        for key, value in vars(config).items():
            if key != "steps" and saved_config.get(key) != value:
                raise RuntimeError(f"resume config mismatch for {key}")
        with torch.no_grad():
            model.K.copy_(saved["K"])
            model.B.copy_(saved["B"])
        rng.bit_generator.state = saved["rng_state"]
        next_step = int(saved["step"]) + 1
        checkpoint_sha256 = _sha256_file(checkpoint)
    if next_step >= config.steps:
        raise SystemExit("training checkpoint already reached configured steps")

    # train_from_zero consumes these augmentation draws before compiling the
    # negative phase.  Replaying them makes this preflight byte-identical to the
    # next formal invocation while leaving the training checkpoint untouched.
    if config.digit_permutation_augmentation:
        _augment_digits(positives, rng)
    sampler = _build_sampler(args, None, run_id)  # backend is never used here
    status = "passed"
    reason: str | None = None
    integer_blocks: list[np.ndarray] = []
    block_metadata: list[dict[str, object]] = []
    repeat_schedule: list[dict[str, object]] = []
    logical_spins = 81 * 9
    try:
        integer_blocks, block_metadata, logical_spins = sampler._compile_blocks(
            model.to_categorical(),
            config.perturbations_per_step,
            config.temperature,
            rng,
        )
        _validate_quantization_evidence(
            block_metadata,
            config,
            multi_reference=args.reference_spins >= 2,
            step=next_step,
        )
        repeat_schedule = [
            {
                "repeat_id": repeat_id,
                "perturbation_order": np.asarray(
                    rng.permutation(config.perturbations_per_step), dtype=np.int64
                ).tolist(),
            }
            for repeat_id in range(config.hardware_repeats_per_perturbation)
        ]
    except (RuntimeError, OverflowError, ValueError) as error:
        status = "failed"
        reason = str(error)

    matrix_path: Path | None = None
    matrix_hash: str | None = None
    if integer_blocks:
        matrix_stack = np.stack(integer_blocks)
        matrix_path = preflight_output / "integer_blocks.npz"
        np.savez_compressed(matrix_path, integer_blocks=matrix_stack)
        matrix_hash = _sha256_array(matrix_stack)
    payload = {
        "status": f"quantization-preflight-{status}-no-remote-submission",
        "reason": reason,
        "remote_tasks_submitted": 0,
        "run_id_to_reuse": run_id,
        "training_output": str(args.output.resolve()),
        "resume": bool(args.resume),
        "next_step": next_step,
        "checkpoint_sha256": checkpoint_sha256,
        "initialization": (
            {"mode": "resume-child-checkpoint"}
            if args.resume
            else (
                {"mode": "exact-zero", "optimizer_reset": True}
                if warm_start_provenance is None
                else warm_start_provenance
            )
        ),
        "regularization": {
            "nonpeer_l1": config.nonpeer_l1,
            "nonpeer_l1_mode": config.nonpeer_l1_mode,
            "proximal_step_size": config.learning_rate,
            "soft_threshold_per_accepted_update": (
                config.nonpeer_l1 * config.learning_rate
            ),
            "scope": "nonpeer K tables only; peer K and B excluded",
        },
        "model_parameter_norm": float(
            torch.sqrt(
                sum(torch.sum(parameter.detach() ** 2) for parameter in model.parameters())
            )
        ),
        "logical_spins": logical_spins,
        "reference_spins": args.reference_spins,
        "physical_spins": logical_spins + args.reference_spins,
        "candidate_policy_for_formal_run": args.candidate_policy,
        "hardware_repeats_per_perturbation": (
            config.hardware_repeats_per_perturbation
        ),
        "sample_number_per_task": int(args.sample_number),
        "planned_raw_rows_per_perturbation_cluster": int(
            config.hardware_repeats_per_perturbation * args.sample_number
        ),
        "planned_retained_negative_states_per_step": (
            int(config.perturbations_per_step)
            if args.candidate_policy == "blockwise_map"
            else None
        ),
        "minimum_valid_samples_per_perturbation_cluster": int(
            config.minimum_valid_samples_per_perturbation_cluster
        ),
        "planned_remote_tasks_per_step": int(
            config.perturbations_per_step
            * config.hardware_repeats_per_perturbation
        ),
        "pre_registered_randomized_complete_block_schedule": repeat_schedule,
        "formal_negative_phase_weighting": (
            "equal-perturbation-nested-monte-carlo"
            if args.candidate_policy == "all_returned"
            else "one-winner-perturb-and-map"
        ),
        "formal_row_quality_gates_assessed": False,
        "quantization_gates_assessed": True,
        "active_cross_variable_edge_survival_gate": _active_cross_edge_gate(
            config, next_step
        ),
        "active_learned_k_cross_variable_edge_survival_gate": (
            _active_cross_edge_gate(config, next_step)
        ),
        "quantization_warmup_steps": config.quantization_warmup_steps,
        "quantization_summary": (
            _quantization_summary(block_metadata) if block_metadata else None
        ),
        "block_metadata": block_metadata,
        "integer_blocks_path": (
            str(matrix_path.resolve()) if matrix_path is not None else None
        ),
        "integer_blocks_sha256": matrix_hash,
        "source_sha256": {
            str(path.resolve()): _sha256_file(path) for path in SOURCE_FILES
        },
    }
    _write_json(preflight_output / "preflight.json", payload)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "reason": reason,
                "remote_tasks_submitted": 0,
                "next_step": next_step,
                "run_id_to_reuse": run_id,
                "preflight_report": str(
                    (preflight_output / "preflight.json").resolve()
                ),
                "quantization_summary": payload["quantization_summary"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if status != "passed":
        raise SystemExit("quantization preflight failed; no remote task was submitted")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-remote", action="store_true")
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="compile/gate the exact next-step matrices without credentials or submission",
    )
    parser.add_argument("--preflight-output", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--subset-seed", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--perturbations-per-step", type=int, default=4)
    parser.add_argument(
        "--hardware-repeats-per-perturbation",
        type=int,
        default=1,
        help=(
            "pre-registered independent hardware submissions of each fixed "
            "perturbation matrix (formal repeated runs should set 3)"
        ),
    )
    parser.add_argument(
        "--candidate-policy",
        choices=("all_returned", "blockwise_map"),
        default="all_returned",
        help=(
            "all_returned keeps every encoding-valid hardware row; "
            "blockwise_map keeps only the first returned minimum-energy row "
            "of each independently perturbed integer Hamiltonian"
        ),
    )
    parser.add_argument("--sample-number", type=int, default=2000)
    penalty = parser.add_mutually_exclusive_group()
    penalty.add_argument(
        "--onehot-penalty",
        type=float,
        help="floating one-hot penalty P (default: 8)",
    )
    penalty.add_argument(
        "--onehot-integer-level",
        type=int,
        help=(
            "target submitted same-cell edge in [-128,-1]; with fixed scale S, "
            "the runner derives P=-4*level/S"
        ),
    )
    parser.add_argument("--unary-scale", type=float, default=1.0)
    parser.add_argument("--pairwise-scale", type=float, default=0.0)
    parser.add_argument(
        "--quantization-scale",
        type=float,
        help=(
            "maximum float-to-int8 scale; each step shares one zero-preserving "
            "effective scale min(configured ceiling, largest safe scale)"
        ),
    )
    parser.add_argument(
        "--reference-spins",
        type=int,
        default=1,
        help="1 keeps the historical encoding; >=2 uses synchronized references",
    )
    parser.add_argument("--synchronization-penalty", type=float, default=2.5)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=0.10)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument(
        "--nonpeer-l1",
        type=float,
        default=0.0,
        help=(
            "post-Adam Euclidean proximal L1 strength for K tables whose cell "
            "pair is not a Sudoku row/column/box peer"
        ),
    )
    parser.add_argument(
        "--nonpeer-l1-mode",
        choices=("elementwise", "table-group"),
        default="elementwise",
        help=(
            "elementwise L1 or one Frobenius group per complete nonpeer 9x9 K table"
        ),
    )
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--parameter-clip", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument(
        "--digit-permutation-augmentation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "independently relabel digits 0..8 for every positive board at every "
            "optimizer step; use --no-digit-permutation-augmentation for an exact "
            "finite-set memorization diagnostic"
        ),
    )
    parser.add_argument("--minimum-onehot-valid-rate", type=float, default=0.10)
    parser.add_argument(
        "--minimum-block-onehot-valid-rate",
        type=float,
        default=0.05,
        help=(
            "minimum validity rate after pooling every registered repeat of one "
            "perturbation; individual repeat tasks are never quality-selected"
        ),
    )
    parser.add_argument("--minimum-pair-survival-rate", type=float, default=0.10)
    parser.add_argument("--minimum-reference-survival-rate", type=float, default=0.80)
    parser.add_argument("--minimum-reference-alignment-rate", type=float, default=0.90)
    parser.add_argument(
        "--minimum-block-reference-alignment-rate",
        type=float,
        default=0.0,
        help="minimum alignment after pooling all repeats of a perturbation",
    )
    parser.add_argument("--minimum-negative-samples", type=int, default=512)
    parser.add_argument(
        "--minimum-valid-samples-per-perturbation-cluster",
        type=int,
        default=1,
        help=(
            "absolute retained-row gate after pooling all pre-registered "
            "repeats of one perturbation"
        ),
    )
    parser.add_argument("--maximum-nonzero-to-zero-rate", type=float, default=1.0)
    parser.add_argument(
        "--minimum-cross-variable-edge-survival-rate",
        type=float,
        default=0.0,
        help=(
            "minimum per-block survival of nonzero learned-K cross-variable "
            "edges in the unperturbed base matrix; excludes pair perturbations"
        ),
    )
    parser.add_argument(
        "--minimum-cross-variable-edge-survival-rate-warmup",
        type=float,
        help=(
            "temporary early-step threshold for the same learned-K-only "
            "cross-variable survival metric"
        ),
    )
    parser.add_argument("--quantization-warmup-steps", type=int, default=0)
    parser.add_argument(
        "--minimum-onehot-edge-survival-rate", type=float, default=1.0
    )
    parser.add_argument(
        "--minimum-reference-sync-survival-rate", type=float, default=1.0
    )
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--resume", action="store_true")
    initialization.add_argument(
        "--warm-start-checkpoint",
        type=Path,
        help=(
            "start a new run by loading only K/B from a finalized parent "
            "model.pt; optimizer/RNG/history/task counters are reset"
        ),
    )
    parser.add_argument(
        "--warm-start-nonpeer-threshold",
        type=float,
        default=0.0,
        help=(
            "one-time soft threshold for nonpeer K immediately after parent "
            "K/B load and before child preflight/step 0; valid only with "
            "--warm-start-checkpoint and never re-applied on resume"
        ),
    )
    parser.add_argument(
        "--warm-start-nonpeer-prox-type",
        choices=("elementwise", "table-group"),
        default="elementwise",
        help="proximal map used by the one-time warm-start threshold",
    )
    parser.add_argument(
        "--steps-this-invocation",
        type=int,
        default=1,
        help="checkpoint after this many new steps; use repeated --resume invocations",
    )
    parser.add_argument("--kaiwu-project-no")
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--max-network-attempts", type=int, default=20)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        args.onehot_penalty = _resolved_onehot_penalty(args)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if not args.preflight_only and not args.confirm_remote:
        raise SystemExit("pass --confirm-remote after reviewing the task budget")
    if args.resume and (args.output / "finalization.json").exists():
        raise SystemExit(
            "a finalized/terminal run is immutable and cannot be resumed; "
            "use --warm-start-checkpoint with a new output directory"
        )
    if not args.preflight_only and (
        not os.environ.get("LICENSE_USER_ID")
        or not os.environ.get("LICENSE_SDK_CODE")
    ):
        raise SystemExit("LICENSE_USER_ID and LICENSE_SDK_CODE are required")
    if (
        not args.preflight_only
        and not args.resume
        and args.output.exists()
        and any(args.output.iterdir())
    ):
        raise SystemExit(f"refusing to mix evidence in nonempty {args.output}")
    if args.resume and not (args.output / "checkpoints" / "latest.pt").is_file():
        raise SystemExit("--resume requires output/checkpoints/latest.pt")
    if args.warm_start_checkpoint is not None:
        parent_dir = args.warm_start_checkpoint.expanduser().resolve().parent
        if args.output.expanduser().resolve().is_relative_to(parent_dir):
            raise SystemExit(
                "warm-start output must not be inside the immutable parent run"
            )
        if args.preflight_output is not None and (
            args.preflight_output.expanduser().resolve().is_relative_to(parent_dir)
        ):
            raise SystemExit(
                "preflight output must not be inside the immutable parent run"
            )
    if not np.isfinite(args.warm_start_nonpeer_threshold) or (
        args.warm_start_nonpeer_threshold < 0
    ):
        raise SystemExit(
            "warm-start-nonpeer-threshold must be finite and nonnegative"
        )
    if (
        args.warm_start_nonpeer_threshold > 0
        and args.warm_start_checkpoint is None
    ):
        raise SystemExit(
            "a positive warm-start-nonpeer-threshold requires "
            "--warm-start-checkpoint on a new run"
        )
    if (
        args.n_train < 1
        or args.steps < 1
        or args.perturbations_per_step < 1
        or args.hardware_repeats_per_perturbation < 1
    ):
        raise SystemExit(
            "n-train, steps, perturbations, and hardware repeats must be positive"
        )
    if args.onehot_penalty <= 0 or args.unary_scale < 0 or args.pairwise_scale < 0:
        raise SystemExit("onehot penalty must be positive and perturbation scales nonnegative")
    if not np.isfinite(args.nonpeer_l1) or args.nonpeer_l1 < 0:
        raise SystemExit("nonpeer-l1 must be finite and nonnegative")
    if args.quantization_scale is not None and (
        not np.isfinite(args.quantization_scale) or args.quantization_scale <= 0
    ):
        raise SystemExit("quantization-scale must be finite and positive")
    if args.reference_spins < 1:
        raise SystemExit("reference-spins must be 1 or an integer >=2")
    if args.reference_spins == 1 and args.hardware_repeats_per_perturbation != 1:
        raise SystemExit(
            "hardware repeats greater than one require the multi-reference sampler"
        )
    if (
        args.candidate_policy == "blockwise_map"
        and args.hardware_repeats_per_perturbation != 1
    ):
        raise SystemExit(
            "blockwise_map requires exactly one hardware submission per perturbation"
        )
    if args.synchronization_penalty <= 0 or not np.isfinite(
        args.synchronization_penalty
    ):
        raise SystemExit("synchronization-penalty must be finite and positive")
    if 81 * 9 + args.reference_spins > 1000:
        raise SystemExit("the full-board encoding exceeds the 1000-spin limit")
    if not 0 <= args.minimum_reference_alignment_rate <= 1:
        raise SystemExit("minimum-reference-alignment-rate must be in [0,1]")
    if not 0 <= args.minimum_block_reference_alignment_rate <= 1:
        raise SystemExit("minimum-block-reference-alignment-rate must be in [0,1]")
    probability_gate_values = {
        "minimum-onehot-valid-rate": args.minimum_onehot_valid_rate,
        "minimum-block-onehot-valid-rate": args.minimum_block_onehot_valid_rate,
        "minimum-pair-survival-rate": args.minimum_pair_survival_rate,
        "minimum-reference-survival-rate": args.minimum_reference_survival_rate,
        "maximum-nonzero-to-zero-rate": args.maximum_nonzero_to_zero_rate,
        "minimum-cross-variable-edge-survival-rate": (
            args.minimum_cross_variable_edge_survival_rate
        ),
        "minimum-onehot-edge-survival-rate": (
            args.minimum_onehot_edge_survival_rate
        ),
        "minimum-reference-sync-survival-rate": (
            args.minimum_reference_sync_survival_rate
        ),
    }
    for name, value in probability_gate_values.items():
        if not 0 <= value <= 1:
            raise SystemExit(f"{name} must be in [0,1]")
    if args.minimum_cross_variable_edge_survival_rate_warmup is not None and not (
        0 <= args.minimum_cross_variable_edge_survival_rate_warmup <= 1
    ):
        raise SystemExit(
            "minimum-cross-variable-edge-survival-rate-warmup must be in [0,1]"
        )
    if args.quantization_warmup_steps < 0:
        raise SystemExit("quantization-warmup-steps must be nonnegative")
    if not 10 <= args.sample_number <= 2000:
        raise SystemExit("sample-number must be in [10,2000]")
    if args.minimum_valid_samples_per_perturbation_cluster < 1:
        raise SystemExit(
            "minimum-valid-samples-per-perturbation-cluster must be positive"
        )
    if (
        args.candidate_policy == "blockwise_map"
        and args.minimum_negative_samples > args.perturbations_per_step
    ):
        raise SystemExit(
            "blockwise_map minimum-negative-samples cannot exceed the number of perturbations"
        )
    run_id = args.run_id or (
        "cram9x9_"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")
        + secrets.token_hex(4)
    )
    if re.fullmatch(r"[A-Za-z0-9_-]{1,48}", run_id) is None:
        raise SystemExit("run-id must contain 1..48 letters, digits, '_' or '-'")

    solutions, _ = load_official_npz(args.data)
    if args.n_train > len(solutions):
        raise SystemExit("n-train exceeds dataset size")
    expected_indices = np.random.default_rng(args.subset_seed).permutation(len(solutions))[
        : args.n_train
    ]
    existing_manifest: dict | None = None
    if args.resume:
        with np.load(args.output / "positive_subset.npz") as subset:
            positives = np.asarray(subset["solutions"], dtype=np.int64)
            indices = np.asarray(subset["indices"], dtype=np.int64)
        if not np.array_equal(indices, expected_indices):
            raise RuntimeError("resume positive-subset indices mismatch")
        existing_manifest = json.loads(
            (args.output / "run_manifest.json").read_text(encoding="utf-8")
        )
        _validate_resume_sampler_configuration(existing_manifest, args)
        if existing_manifest.get("data_file_sha256") != _sha256_file(args.data):
            raise RuntimeError("resume dataset file hash mismatch")
        if int(existing_manifest.get("dataset_rows", -1)) != len(solutions):
            raise RuntimeError("resume dataset row count mismatch")
        if int(existing_manifest.get("training_rows", -1)) != len(positives):
            raise RuntimeError("resume positive-subset row count mismatch")
        if existing_manifest.get("subset_indices_sha256") != _sha256_array(
            indices.astype(np.int64)
        ):
            raise RuntimeError("resume positive-subset index hash mismatch")
        if existing_manifest.get("positive_solutions_sha256") != _sha256_array(
            positives
        ):
            raise RuntimeError("resume positive-subset solution hash mismatch")
        saved_run_id = existing_manifest["run_id"]
        if args.run_id is not None and args.run_id != saved_run_id:
            raise RuntimeError("--run-id differs from the saved manifest")
        run_id = saved_run_id
        current_source_hashes = {
            str(path.resolve()): _sha256_file(path) for path in SOURCE_FILES
        }
        if existing_manifest.get("source_sha256") != current_source_hashes:
            raise RuntimeError("source files changed since the training run began")
    else:
        indices = expected_indices
        positives = solutions[indices].copy()

    # Verify and transform the immutable parent entirely in memory before the
    # child output directory or positive-subset artifact is created.
    model = CRAM9x9()
    warm_start_provenance: dict[str, object] | None = None
    if args.warm_start_checkpoint is not None:
        try:
            warm_start_provenance = _load_finalized_warm_start(
                model, args.warm_start_checkpoint
            )
            warm_start_provenance = (
                _apply_warm_start_initial_nonpeer_threshold(
                    model,
                    warm_start_provenance,
                    args.warm_start_nonpeer_threshold,
                    mode=args.warm_start_nonpeer_prox_type,
                )
            )
        except (RuntimeError, ValueError) as error:
            raise SystemExit(f"warm-start verification failed: {error}") from error
    if not args.preflight_only:
        args.output.mkdir(parents=True, exist_ok=True)
    if not args.resume and not args.preflight_only:
        np.savez_compressed(
            args.output / "positive_subset.npz", solutions=positives, indices=indices
        )

    config = _build_training_config(args)
    if args.preflight_only:
        return _run_preflight(
            args,
            model=model,
            positives=positives,
            run_id=run_id,
            config=config,
            warm_start_provenance=warm_start_provenance,
        )
    backend = KaiwuBackend(
        checkpoint_dir=args.output / "kaiwu_checkpoints",
        poll_seconds=args.poll_seconds,
        timeout_seconds=args.timeout_seconds,
        max_attempts=args.max_network_attempts,
        project_no=args.kaiwu_project_no,
    )
    if type(backend) is not KaiwuBackend:
        raise RuntimeError("real training requires the exact KaiwuBackend")
    sampler = _build_sampler(args, backend, run_id)
    physical_spins = 81 * 9 + args.reference_spins
    capacity_blocks_per_task = 1000 // physical_spins
    blocks_per_task = 1 if args.reference_spins >= 2 else capacity_blocks_per_task
    tasks_per_repeat = math.ceil(args.perturbations_per_step / blocks_per_task)
    tasks_per_step = tasks_per_repeat * args.hardware_repeats_per_perturbation
    sampler_configuration = _sampler_configuration(args)
    manifest = {
        "experiment": (
            "9x9 dense categorical CRAM real-CIM empirical-mixture "
            + (
                "single-reference training"
                if args.reference_spins == 1
                else "synchronized-multi-reference training"
            )
        ),
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_path": str(args.data.resolve()),
        "data_file_sha256": _sha256_file(args.data),
        "dataset_rows": int(len(solutions)),
        "training_rows": int(len(positives)),
        "subset_seed": args.subset_seed,
        "subset_indices_sha256": _sha256_array(indices.astype(np.int64)),
        "positive_solutions_sha256": _sha256_array(positives),
        "model": {
            "cells": 81,
            "values": 9,
            "pairs": 3240,
            "parameters": model.parameter_count,
            "initialization": (
                "exactly zero K and B"
                if warm_start_provenance is None
                else "K/B-only from finalized parent; fresh optimizer and child state"
            ),
        },
        "initialization": (
            {"mode": "exact-zero", "optimizer_reset": True}
            if warm_start_provenance is None
            else warm_start_provenance
        ),
        "regularization": {
            "smooth_l2_on_K_and_B": args.l2,
            "nonpeer_l1": args.nonpeer_l1,
            "nonpeer_l1_mode": args.nonpeer_l1_mode,
            "nonpeer_l1_implementation": (
                "post-Adam Euclidean proximal "
                + (
                    "elementwise soft-threshold"
                    if args.nonpeer_l1_mode == "elementwise"
                    else "group soft-threshold by complete 9x9 K-table Frobenius norm"
                )
            ),
            "nonpeer_l1_soft_threshold_per_accepted_update": (
                args.learning_rate * args.nonpeer_l1
            ),
            "nonpeer_l1_scope": (
                "all 9x9 K entries for non-row/non-column/non-box cell pairs; "
                "peer K tables and B are excluded"
            ),
            "structural_prior": True,
            "warm_start_initial_nonpeer_soft_threshold": (
                args.warm_start_nonpeer_threshold
                if warm_start_provenance is not None
                else None
            ),
            "warm_start_initial_nonpeer_proximal_mode": (
                args.warm_start_nonpeer_prox_type
                if warm_start_provenance is not None
                else None
            ),
        },
        "hardware": {
            "logical_spins_per_full_block": 729,
            "reference_spins_per_full_block": args.reference_spins,
            "physical_spins_per_full_block": physical_spins,
            "max_spins": 1000,
            "blocks_per_task": blocks_per_task,
            "capacity_blocks_per_task": capacity_blocks_per_task,
            "independent_tasks_per_step": args.perturbations_per_step,
            "hardware_repeats_per_perturbation": (
                args.hardware_repeats_per_perturbation
            ),
            "randomized_complete_block_rounds_per_step": (
                args.hardware_repeats_per_perturbation
            ),
            "tasks_per_repeat_round": tasks_per_repeat,
            "remote_tasks_per_step": tasks_per_step,
            "planned_remote_tasks": args.steps * tasks_per_step,
            "sample_number_per_task": args.sample_number,
            "task_mode": "sampling",
            "sort_solutions": False,
        },
        "negative_phase": {
            "candidate_policy": args.candidate_policy,
            "all_onehot_valid_rows_retained_with_multiplicity": (
                args.candidate_policy == "all_returned"
            ),
            "one_integer_map_winner_per_perturbation": (
                args.candidate_policy == "blockwise_map"
            ),
            "invalid_onehot_rows_rejected": True,
            "reference_policy": (
                "single-reference-gauge-decoding"
                if args.reference_spins == 1
                else "strictly-reject-misaligned-references-before-onehot-decoding"
            ),
            "reference_misaligned_rows_rejected": args.reference_spins >= 2,
            "sudoku_oracle_filtering": False,
            "gibbs_correction": False,
            "local_repair": False,
            "factor_gumbel": True,
            "pairwise_gumbel_scope": (
                "cross-variable-logical-bit-edges-only; same-variable one-hot "
                "constraint edges and reference-sync edges are fixed"
                if args.reference_spins >= 2
                else "historical-all-logical-pairs"
            ),
            "hardware_repeat_schedule": (
                "pre-registered randomized complete block: each repeat round "
                "contains every perturbation exactly once"
            ),
            "estimator_semantics": (
                (
                    "equal-perturbation nested Monte Carlo: within each fixed "
                    "perturbation, all encoding-valid rows from every pre-registered "
                    "hardware repeat retain multiplicity and are normalized; every "
                    "perturbation then receives total mass 1/B; multi-reference rows "
                    "additionally require unanimous references; not pooled-row weighting "
                    "and not one-winner Perturb-and-MAP"
                )
                if args.candidate_policy == "all_returned"
                else (
                    "one-winner Perturb-and-MAP: every independent Gumbel-perturbed "
                    "integer Hamiltonian is submitted exactly once; among all returned "
                    "rows, the first exact integer-energy minimum is selected without "
                    "Sudoku-oracle replacement; the optimizer step is rejected if that "
                    "minimum is reference-misaligned or not one-hot valid"
                )
            ),
            "quantization": (
                "one common zero-preserving int8 scale per optimizer step, "
                "bounded above by the configured ceiling"
                if args.quantization_scale is not None
                else "one adaptive positive zero-preserving int8 scale per optimizer step"
            ),
            "quantization_scale": args.quantization_scale,
            "quantization_scale_policy": (
                "adaptive-under-fixed-ceiling"
                if args.quantization_scale is not None
                else "adaptive-per-step"
            ),
            "expected_onehot_same_variable_integer_edge": (
                int(np.rint(-args.onehot_penalty * args.quantization_scale / 4.0))
                if args.quantization_scale is not None
                else None
            ),
            "quality_retry_policy": (
                "execute every pre-registered repeat regardless of row quality, then "
                "reject the entire optimizer step before update if any perturbation "
                "cluster fails; never resubmit or selectively discard a repeat"
            ),
            "minimum_valid_samples_per_perturbation_cluster": (
                args.minimum_valid_samples_per_perturbation_cluster
            ),
            "cross_variable_edge_gate_semantics": (
                "unperturbed learned-K-only base cross-variable edges; factor "
                "pair perturbations are excluded"
            ),
            "pair_survival_gate_semantics": (
                "factor pair-perturbation delta survival after int8 quantization"
            ),
        },
        "positive_phase": {
            "uses_complete_solutions": True,
            "uses_clue_masks": False,
            "digit_permutation_augmentation": (
                args.digit_permutation_augmentation
            ),
            "finite_training_set_memorization_diagnostic": (
                len(positives) == 10
                and not args.digit_permutation_augmentation
            ),
        },
        "sampler": sampler_configuration,
        "training_config": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in vars(args).items()
            if key not in {"confirm_remote"}
        },
        "versions": {
            "python_torch": torch.__version__,
            "numpy": np.__version__,
            "kaiwu": metadata.version("kaiwu"),
            "kaiwu_community": metadata.version("kaiwu-community"),
        },
        "source_sha256": {
            str(path.resolve()): _sha256_file(path) for path in SOURCE_FILES
        },
    }
    manifest["training_config"]["data"] = str(args.data)
    manifest["training_config"]["output"] = str(args.output)
    if not args.resume:
        _write_json(args.output / "run_manifest.json", manifest)
    else:
        if existing_manifest is None:
            raise RuntimeError("internal error: resume manifest was not loaded")
        manifest = existing_manifest
    print(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), flush=True)

    if args.resume:
        saved_for_metadata = torch.load(
            args.output / "checkpoints" / "latest.pt",
            map_location="cpu",
            weights_only=True,
        )
        run_metadata = dict(saved_for_metadata.get("metadata", {}))
    else:
        run_metadata = {
            "run_id": run_id,
            "manifest": str((args.output / "run_manifest.json").resolve()),
            "provenance": (
                "real-Kaiwu-CIM-only-from-zero"
                if warm_start_provenance is None
                else "real-Kaiwu-CIM-warm-start-finalized-parent-K-B-only"
            ),
            "sampler": sampler_configuration,
            "initialization": manifest["initialization"],
            "regularization": manifest["regularization"],
        }
    history = train_from_zero(
        model,
        positives,
        sampler,
        args.output,
        config,
        run_metadata=run_metadata,
        resume=args.resume,
        max_steps_this_invocation=args.steps_this_invocation,
        warm_start_provenance=warm_start_provenance,
    )
    print(
        json.dumps(
            {
                "status": "complete" if len(history) == args.steps else "checkpointed",
                "output": str(args.output),
                "steps": len(history),
                "remote_tasks": sampler.remote_tasks_used,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

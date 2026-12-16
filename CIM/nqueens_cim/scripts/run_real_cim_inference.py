#!/usr/bin/env python3
"""Preflight or run oracle-free N=8 inference on the real 1000-spin CIM."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

import numpy as np

from cram4x4_cim.kaiwu_backend import KaiwuBackend
from nqueens_cim.inference import (
    compile_zero_perturbation_contract,
    load_trained_model,
    model_parameter_sha256,
    run_zero_perturbation_inference,
    select_first_float_minimum,
    sha256_file,
    validate_sampler_against_contract,
)
from nqueens_cim.problem import conflict_counts, enumerate_solutions, is_valid_board
from nqueens_cim.sampling import BinaryCIMSampler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    PROJECT_ROOT / "scripts" / "run_real_cim_inference.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "problem.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "energy.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "encoding.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "sampling.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "inference.py",
    PROJECT_ROOT.parent
    / "cram4x4_cim"
    / "src"
    / "cram4x4_cim"
    / "kaiwu_backend.py",
    PROJECT_ROOT.parent
    / "cram4x4_cim"
    / "src"
    / "cram4x4_cim"
    / "encoding.py",
    PROJECT_ROOT.parent
    / "cram9x9_cim"
    / "src"
    / "cram9x9_cim"
    / "encoding.py",
)
FROZEN_TRAIN_RUN_ID = "nq8_1000_map104x20_20261209"
FROZEN_INFERENCE_RUN_ID = "nq8_zero104_20261209"
FROZEN_TRAINING = {
    "steps": 20,
    "perturbations_per_step": 104,
    "temperature": 1.0,
    "learning_rate": 0.03,
    "l2": 0.0,
    "gradient_clip": 5.0,
    "parameter_clip": 4.0,
    "seed": 20261209,
}
FROZEN_TRAINING_SAMPLER = {
    "reference_spins": 4,
    "synchronization_penalty": 1.984375,
    "unary_scale": 0.2,
    "pairwise_scale": 1.2,
    "quantization_scale_ceiling": 128.0,
    "quantization_scale_policy": "adaptive-under-fixed-ceiling",
    "sample_number": 1000,
    "max_physical_spins": 1000,
    "requested_device_profile": "spqc-1000",
    "candidate_policy": "blockwise_map",
    "maximum_remote_tasks": 160,
}
DEFAULT_TRAINING_PROTOCOL = "blockwise-map104x20"
TRAINING_PROTOCOLS: dict[str, dict[str, Any]] = {
    DEFAULT_TRAINING_PROTOCOL: {
        "training_kind": "real-cim",
        "training_run_id": FROZEN_TRAIN_RUN_ID,
        "inference_run_id": FROZEN_INFERENCE_RUN_ID,
        "inference_seed": 20261209,
        "inference_sample_number": 1000,
        "training": FROZEN_TRAINING,
        "sampler": FROZEN_TRAINING_SAMPLER,
        "budget": {
            "logical_spins_per_block": 64,
            "physical_spins_per_block": 68,
            "blocks_per_task": 14,
            "tasks_per_step": 8,
            "planned_tasks": 160,
            "returned_rows_per_task": 1000,
        },
        "remote_tasks": 160,
    },
    "all-returned15x20": {
        "training_kind": "real-cim",
        "training_run_id": "nq8_allrows_p15r100x20_20261210",
        "inference_run_id": "nq8_allrows_zero104_20261211",
        "inference_seed": 20261211,
        "inference_sample_number": 1000,
        "training": {
            "steps": 20,
            "perturbations_per_step": 15,
            "temperature": 1.0,
            "learning_rate": 0.03,
            "l2": 0.0,
            "gradient_clip": 5.0,
            "parameter_clip": 4.0,
            "seed": 20261210,
        },
        "sampler": {
            "reference_spins": 4,
            "synchronization_penalty": 1.984375,
            "unary_scale": 0.2,
            "pairwise_scale": 1.2,
            "quantization_scale_ceiling": 128.0,
            "quantization_scale_policy": "adaptive-under-fixed-ceiling",
            "sample_number": 100,
            "max_physical_spins": 1000,
            "requested_device_profile": "spqc-1000",
            "candidate_policy": "all_returned",
            "maximum_remote_tasks": 40,
        },
        "budget": {
            "logical_spins_per_block": 64,
            "physical_spins_per_block": 68,
            "blocks_per_task": 14,
            "tasks_per_step": 2,
            "planned_tasks": 40,
            "returned_rows_per_task": 100,
        },
        "remote_tasks": 40,
    },
    "local-gibbs15x2000x20": {
        "training_kind": "local-gibbs",
        "training_run_id": "nq8_gibbs_pcd15r2000x20_20261211",
        "inference_run_id": "nq8_gibbs_zero104r2000_20261211",
        "inference_seed": 20261212,
        "inference_sample_number": 2000,
        "training": {
            "steps": 20,
            "temperature": 1.0,
            "learning_rate": 0.03,
            "l2": 0.0,
            "gradient_clip": 5.0,
            "parameter_clip": 4.0,
            "seed": 20261212,
        },
        "checkpoint_training": {
            "steps": 20,
            "perturbations_per_step": 15,
            "temperature": 1.0,
            "learning_rate": 0.03,
            "l2": 0.0,
            "gradient_clip": 5.0,
            "parameter_clip": 4.0,
            "seed": 20261212,
        },
        "sampler": {
            "type": "persistent-single-site-gibbs",
            "chains": 15,
            "initial_burn_in_sweeps": 1000,
            "adaptation_sweeps": 100,
            "samples_per_chain": 2000,
            "thinning_sweeps": 1,
            "random_scan": True,
            "samples_per_step": 30000,
            "gumbel_perturbation": False,
            "integer_quantization": False,
            "nqueens_oracle_filtering": False,
        },
        "remote_tasks": 0,
    },
}


def _sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(array).tobytes(order="C")
    ).hexdigest()


def _typed_array_sha256(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def _clear_proxy_environment_for_kaiwu() -> None:
    """Run Kaiwu license and task traffic without the local HTTP proxy."""

    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        os.environ.pop(name, None)


def _source_hashes() -> dict[str, str]:
    return {str(path.resolve()): sha256_file(path) for path in SOURCE_FILES}


def _training_protocol(name: str) -> dict[str, Any]:
    try:
        return TRAINING_PROTOCOLS[name]
    except KeyError as error:  # pragma: no cover - argparse restricts values.
        raise ValueError(f"unknown training protocol: {name}") from error


def _training_manifest(checkpoint: Path, requested: Path | None) -> Path:
    if checkpoint.name != "model.pt":
        raise ValueError(
            "stage-E inference requires the completed training root model.pt, "
            "not an intermediate/latest checkpoint"
        )
    path = (
        requested.expanduser().resolve()
        if requested is not None
        else checkpoint.parent / "run_manifest.json"
    )
    if not path.is_file():
        raise ValueError("training run_manifest.json is required")
    return path


def _read_json_object(path: Path, description: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{description} must contain one JSON object")
    return payload


def _validate_training_provenance(
    checkpoint: Path,
    checkpoint_payload: dict[str, Any],
    manifest_path: Path,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """Require the completed, reviewed 20-round N=8 training run."""

    manifest = _read_json_object(manifest_path, "training manifest")
    if protocol.get("training_kind") == "local-gibbs":
        return _validate_local_gibbs_training_provenance(
            checkpoint,
            checkpoint_payload,
            manifest_path,
            manifest,
            protocol,
        )
    configuration = manifest.get("configuration")
    if (
        manifest.get("schema") != "nqueens-real-cim-training-v2"
        or not isinstance(configuration, dict)
        or configuration.get("n") != 8
    ):
        raise ValueError("model is not from the reviewed N=8 training schema")
    training = configuration.get("training", {})
    sampler = configuration.get("sampler", {})
    budget = configuration.get("budget", {})
    if not all(isinstance(item, dict) for item in (training, sampler, budget)):
        raise ValueError("training manifest configuration is malformed")
    if manifest.get("run_id") != protocol["training_run_id"]:
        raise ValueError("training manifest is not the frozen formal run")
    required_training = protocol["training"]
    required_sampler = protocol["sampler"]
    required_budget = protocol["budget"]
    for key, value in required_training.items():
        if training.get(key) != value:
            raise ValueError(f"training manifest mismatch for training.{key}")
    for key, value in required_sampler.items():
        if sampler.get(key) != value:
            raise ValueError(f"training manifest mismatch for sampler.{key}")
    for key, value in required_budget.items():
        if budget.get(key) != value:
            raise ValueError(f"training manifest mismatch for budget.{key}")
    negative = manifest.get("negative_phase", {})
    if not isinstance(negative, dict):
        raise ValueError("training negative-phase evidence is malformed")
    if required_sampler["candidate_policy"] == "blockwise_map":
        required_negative = {
            "one_winner_per_independent_perturbation": True,
            "nqueens_oracle_filtering": False,
            "gibbs_correction": False,
            "local_repair": False,
            "integer_map_selection": "first-absolute-minimum-returned-row",
        }
        for key, value in required_negative.items():
            if negative.get(key) != value:
                raise ValueError(
                    f"training manifest mismatch for negative_phase.{key}"
                )
        manifest_metadata_correction = None
    else:
        protocol_negative = protocol.get("negative_phase")
        if protocol_negative is not None:
            if negative != protocol_negative:
                raise ValueError(
                    "training all-returned negative-phase evidence is malformed"
                )
            manifest_metadata_correction = None
        else:
            manifest_metadata_correction = _validate_legacy_all_returned_negative(
                negative
            )

    saved_config = checkpoint_payload.get("config", {})
    if not isinstance(saved_config, dict):
        raise ValueError("model.pt training config is malformed")
    final_step = int(required_training["steps"]) - 1
    if any(
        saved_config.get(key) != value
        for key, value in required_training.items()
    ) or int(checkpoint_payload.get("step", -1)) != final_step:
        raise ValueError("model.pt is not the final reviewed training checkpoint")
    history = checkpoint_payload.get("history")
    expected_steps = int(required_training["steps"])
    if (
        not isinstance(history, list)
        or len(history) != expected_steps
        or not all(isinstance(item, dict) for item in history)
        or [item.get("step") for item in history] != list(range(expected_steps))
    ):
        raise ValueError(
            "model.pt history does not contain the reviewed training rounds"
        )
    metadata = checkpoint_payload.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("model.pt metadata is malformed")
    recorded_manifest = Path(str(metadata.get("manifest", ""))).expanduser()
    if recorded_manifest.resolve() != manifest_path:
        raise ValueError("model.pt metadata points to another training manifest")
    reviewed_training_plan = manifest.get("reviewed_preflight", {})
    if not isinstance(reviewed_training_plan, dict):
        raise ValueError("training preflight binding is malformed")
    if (
        metadata.get("run_id") != manifest.get("run_id")
        or metadata.get("data_sha256") != manifest.get("data_sha256")
        or metadata.get("reviewed_preflight_sha256")
        != reviewed_training_plan.get("preflight_sha256")
    ):
        raise ValueError("model.pt metadata differs from its training manifest")
    data_path = Path(str(manifest.get("data", ""))).expanduser()
    if (
        not data_path.is_file()
        or manifest.get("data_sha256") != sha256_file(data_path)
        or manifest.get("positive_solutions") != 92
    ):
        raise ValueError("training dataset evidence is missing or changed")
    with np.load(data_path, allow_pickle=False) as archive:
        if set(archive.files) != {"n", "solutions"}:
            raise ValueError("training dataset archive has unexpected arrays")
        dataset_n = int(np.asarray(archive["n"]).item())
        solutions = np.asarray(archive["solutions"], dtype=np.int8)
    expected_solutions = enumerate_solutions(8)
    if (
        dataset_n != 8
        or not np.array_equal(solutions, expected_solutions)
        or manifest.get("positive_solutions_sha256")
        != _typed_array_sha256(solutions)
    ):
        raise ValueError("training dataset is not the complete labelled N=8 set")

    progress_path = checkpoint.parent / "progress.json"
    metrics_path = checkpoint.parent / "metrics.json"
    progress = _read_json_object(progress_path, "training progress")
    metrics = _read_json_object(metrics_path, "training metrics")
    required_progress = {
        "status": "complete",
        "completed_steps": expected_steps,
        "configured_steps": expected_steps,
        "remote_tasks_used": protocol["remote_tasks"],
    }
    if any(progress.get(key) != value for key, value in required_progress.items()):
        raise ValueError("training progress does not match the reviewed protocol")
    if (
        metrics.get("status") != "complete"
        or metrics.get("n") != 8
        or metrics.get("steps") != expected_steps
        or metrics.get("remote_tasks_used") != protocol["remote_tasks"]
        or metrics.get("history") != history
    ):
        raise ValueError("training metrics do not match the final model")
    if required_sampler["candidate_policy"] == "all_returned":
        expected_perturbations = int(required_training["perturbations_per_step"])
        tasks_per_step = int(required_budget["tasks_per_step"])
        for step, metric in enumerate(history):
            diagnostics = metric.get("sampler", {})
            if (
                not isinstance(diagnostics, dict)
                or diagnostics.get("candidate_policy") != "all_returned"
                or diagnostics.get("all_returned_samples_used") is not True
                or diagnostics.get("perturbations") != expected_perturbations
                or diagnostics.get("tasks") != tasks_per_step
                or diagnostics.get("discarded_aligned_candidates") != 0
                or diagnostics.get("retained_states")
                != metric.get("negative_samples")
                or int(metric.get("negative_samples", 0))
                <= expected_perturbations
                or metric.get("remote_tasks_used")
                != (step + 1) * tasks_per_step
            ):
                raise ValueError(
                    f"training history step {step} is not all-returned evidence"
                )
    return {
        "manifest": manifest,
        "progress_path": str(progress_path.resolve()),
        "progress_sha256": sha256_file(progress_path),
        "metrics_path": str(metrics_path.resolve()),
        "metrics_sha256": sha256_file(metrics_path),
        "manifest_metadata_correction": manifest_metadata_correction,
    }


def _validate_legacy_all_returned_negative(
    negative: dict[str, Any],
) -> dict[str, Any] | None:
    """Accept the two immutable manifest shapes used by older experiments."""

    corrected_negative = {
        "estimator": "factor-perturbed-all-returned-frequency",
        "one_winner_per_independent_perturbation": False,
        "all_reference_aligned_rows_retained": True,
        "duplicates_preserved": True,
        "reference_misaligned_rows_rejected": True,
        "nqueens_oracle_filtering": False,
        "gibbs_correction": False,
        "local_repair": False,
        "integer_map_selection": None,
    }
    stale_negative = {
        "estimator": "one-winner-perturb-and-map",
        "one_winner_per_independent_perturbation": True,
        "nqueens_oracle_filtering": False,
        "gibbs_correction": False,
        "local_repair": False,
        "integer_map_selection": "first-absolute-minimum-returned-row",
    }
    if negative == corrected_negative:
        manifest_metadata_correction = None
    elif negative == stale_negative:
        manifest_metadata_correction = {
            "field": "negative_phase",
            "recorded": stale_negative,
            "corrected_from_configuration_and_round_evidence": (
                corrected_negative
            ),
            "reason": (
                "the completed all-returned run predates the conditional "
                "manifest writer; immutable round evidence is authoritative"
            ),
        }
    else:
        raise ValueError(
            "training all-returned negative-phase evidence is malformed"
        )
    return manifest_metadata_correction


def _validate_local_gibbs_training_provenance(
    checkpoint: Path,
    checkpoint_payload: dict[str, Any],
    manifest_path: Path,
    manifest: dict[str, Any],
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """Bind inference to the completed 20-round local Gibbs baseline."""

    configuration = manifest.get("configuration")
    if (
        manifest.get("schema") != "nqueens-local-persistent-gibbs-training-v1"
        or manifest.get("run_id") != protocol["training_run_id"]
        or not isinstance(configuration, dict)
        or configuration.get("n") != 8
    ):
        raise ValueError("model is not from the frozen local Gibbs training schema")
    training = configuration.get("training")
    sampler = configuration.get("sampler")
    if not isinstance(training, dict) or not isinstance(sampler, dict):
        raise ValueError("local Gibbs training configuration is malformed")
    for key, value in protocol["training"].items():
        if training.get(key) != value:
            raise ValueError(f"local Gibbs manifest mismatch for training.{key}")
    for key, value in protocol["sampler"].items():
        if sampler.get(key) != value:
            raise ValueError(f"local Gibbs manifest mismatch for sampler.{key}")
    required_negative = {
        "estimator": "persistent-single-site-gibbs",
        "all_samples_retained": True,
        "duplicates_preserved": True,
        "gumbel_perturbation": False,
        "integer_quantization": False,
        "nqueens_oracle_filtering": False,
        "local_repair": False,
    }
    if manifest.get("negative_phase") != required_negative:
        raise ValueError("local Gibbs negative-phase evidence is malformed")

    saved_config = checkpoint_payload.get("config")
    if (
        not isinstance(saved_config, dict)
        or any(
            saved_config.get(key) != value
            for key, value in protocol["checkpoint_training"].items()
        )
        or int(checkpoint_payload.get("step", -1)) != 19
    ):
        raise ValueError("model.pt is not the final local Gibbs checkpoint")
    history = checkpoint_payload.get("history")
    if (
        not isinstance(history, list)
        or len(history) != 20
        or not all(isinstance(item, dict) for item in history)
        or [item.get("step") for item in history] != list(range(20))
    ):
        raise ValueError("local Gibbs model history does not contain 20 rounds")
    metadata = checkpoint_payload.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("local Gibbs model metadata is malformed")
    recorded_manifest = Path(str(metadata.get("manifest", ""))).expanduser()
    if (
        recorded_manifest.resolve() != manifest_path
        or metadata.get("run_id") != manifest.get("run_id")
        or metadata.get("data_sha256") != manifest.get("data_sha256")
    ):
        raise ValueError("local Gibbs model metadata differs from its manifest")

    data_path = Path(str(manifest.get("data", ""))).expanduser()
    if (
        not data_path.is_file()
        or manifest.get("data_sha256") != sha256_file(data_path)
        or manifest.get("positive_solutions") != 92
    ):
        raise ValueError("local Gibbs training dataset evidence is missing or changed")
    with np.load(data_path, allow_pickle=False) as archive:
        if set(archive.files) != {"n", "solutions"}:
            raise ValueError("local Gibbs dataset archive has unexpected arrays")
        dataset_n = int(np.asarray(archive["n"]).item())
        solutions = np.asarray(archive["solutions"], dtype=np.int8)
    if dataset_n != 8 or not np.array_equal(solutions, enumerate_solutions(8)):
        raise ValueError("local Gibbs dataset is not the complete labelled N=8 set")

    progress_path = checkpoint.parent / "progress.json"
    metrics_path = checkpoint.parent / "metrics.json"
    progress = _read_json_object(progress_path, "local Gibbs progress")
    metrics = _read_json_object(metrics_path, "local Gibbs metrics")
    required_progress = {
        "status": "complete",
        "completed_steps": 20,
        "configured_steps": 20,
        "remote_tasks_used": 0,
    }
    if any(progress.get(key) != value for key, value in required_progress.items()):
        raise ValueError("local Gibbs progress does not describe a complete run")
    if (
        metrics.get("status") != "complete"
        or metrics.get("n") != 8
        or metrics.get("steps") != 20
        or metrics.get("remote_tasks_used") != 0
        or metrics.get("history") != history
    ):
        raise ValueError("local Gibbs metrics do not match the final model")
    for step, metric in enumerate(history):
        diagnostics = metric.get("sampler")
        expected_warmup = 1000 if step == 0 else 100
        if (
            not isinstance(diagnostics, dict)
            or diagnostics.get("evidence") != "local-float-gibbs"
            or diagnostics.get("hardware_generated") is not False
            or diagnostics.get("candidate_policy") != "all_gibbs_samples"
            or diagnostics.get("all_returned_samples_used") is not True
            or diagnostics.get("nqueens_oracle_filtering") is not False
            or diagnostics.get("chains") != 15
            or diagnostics.get("samples_per_chain") != 2000
            or diagnostics.get("retained_states") != 30000
            or diagnostics.get("warmup_sweeps_executed") != expected_warmup
            or metric.get("negative_samples") != 30000
            or metric.get("remote_tasks_used") != 0
        ):
            raise ValueError(
                f"training history step {step} is not local Gibbs evidence"
            )
    return {
        "manifest": manifest,
        "progress_path": str(progress_path.resolve()),
        "progress_sha256": sha256_file(progress_path),
        "metrics_path": str(metrics_path.resolve()),
        "metrics_sha256": sha256_file(metrics_path),
        "manifest_metadata_correction": None,
    }


def _sampler(args: argparse.Namespace, backend: object) -> BinaryCIMSampler:
    return BinaryCIMSampler(
        backend=backend,  # type: ignore[arg-type]
        evidence_dir=args.output,
        task_prefix=args.run_id,
        reference_spins=4,
        synchronization_penalty=1.984375,
        unary_scale=0.0,
        pairwise_scale=0.0,
        quantization_scale_ceiling=128.0,
        sample_number=args.sample_number,
        max_physical_spins=1000,
        requested_device_profile="spqc-1000",
        task_mode="sampling",
        candidate_policy="blockwise_map",
        maximum_remote_tasks=args.maximum_remote_tasks,
    )


def _reviewed_contract(
    args: argparse.Namespace,
    *,
    checkpoint: Path,
    training_manifest: Path,
) -> tuple[dict[str, Any], np.ndarray, Any]:
    protocol = _training_protocol(args.training_protocol)
    if (
        args.replicas != 104
        or args.sample_number != protocol["inference_sample_number"]
        or args.maximum_remote_tasks != 8
        or args.seed != protocol["inference_seed"]
        or args.run_id != protocol["inference_run_id"]
    ):
        raise ValueError("stage-E contract parameters are not the frozen values")
    model, payload = load_trained_model(checkpoint, require_complete=True)
    if model.n != 8:
        raise ValueError("formal stage-E inference requires an N=8 model")
    training_evidence = _validate_training_provenance(
        checkpoint,
        payload,
        training_manifest,
        protocol,
    )
    sampler = _sampler(args, backend=object())
    compiler, blocks = compile_zero_perturbation_contract(
        model.to_binary_energy(),
        sampler,
        replicas=args.replicas,
        seed=args.seed,
        step=0,
    )
    required_compiler = {
        "replicas": 104,
        "unary_scale": 0.0,
        "pairwise_scale": 0.0,
        "logical_spins_per_block": 64,
        "reference_spins_per_block": 4,
        "physical_spins_per_block": 68,
        "max_physical_spins": 1000,
        "requested_device_profile": "spqc-1000",
        "blocks_per_task": 14,
        "planned_remote_tasks": 8,
        "sample_number": protocol["inference_sample_number"],
        "exact_zero_to_nonzero": 0,
    }
    for key, value in required_compiler.items():
        if compiler.get(key) != value:
            raise ValueError(f"compiled stage-E contract mismatch for {key}")
    if len(compiler.get("unique_integer_matrix_sha256", [])) != 1:
        raise ValueError("zero-perturbation replicas did not compile identically")
    contract = {
        "schema": "nqueens-n8-stage-e-reviewed-contract-v1",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "model_parameter_sha256": model_parameter_sha256(model),
        "checkpoint_step": int(payload["step"]),
        "training_manifest": str(training_manifest),
        "training_manifest_sha256": sha256_file(training_manifest),
        "training_progress": training_evidence["progress_path"],
        "training_progress_sha256": training_evidence["progress_sha256"],
        "training_metrics": training_evidence["metrics_path"],
        "training_metrics_sha256": training_evidence["metrics_sha256"],
        "training_protocol": args.training_protocol,
        "training_manifest_metadata_correction": training_evidence[
            "manifest_metadata_correction"
        ],
        "run_id": args.run_id,
        "source_sha256": _source_hashes(),
        "compiler": compiler,
    }
    return contract, blocks, model


def _write_preflight(
    args: argparse.Namespace,
    *,
    checkpoint: Path,
    training_manifest: Path,
) -> int:
    destination = args.preflight_output.expanduser().resolve()
    if destination.exists() and any(destination.iterdir()):
        raise SystemExit("refusing to overwrite a nonempty preflight directory")
    destination.mkdir(parents=True, exist_ok=True)
    contract, blocks, _ = _reviewed_contract(
        args,
        checkpoint=checkpoint,
        training_manifest=training_manifest,
    )
    planned = int(contract["compiler"]["planned_remote_tasks"])
    if planned != args.maximum_remote_tasks:
        raise SystemExit(
            "maximum-remote-tasks must equal the reviewed inference task count"
        )
    matrix_path = destination / "integer_blocks.npz"
    _atomic_npz(matrix_path, integer_blocks=blocks)
    payload = {
        "schema": "nqueens-n8-zero-perturbation-preflight-v1",
        "status": "passed-no-remote-submission",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "remote_tasks_submitted": 0,
        "contract": contract,
        "artifacts": {
            "integer_blocks": {
                "path": str(matrix_path),
                "sha256": sha256_file(matrix_path),
                "array_sha256": _sha256_array(blocks),
            }
        },
    }
    _atomic_json(destination / "preflight.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _load_and_verify_preflight(
    path: Path,
    current_contract: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    plan_path = path.expanduser().resolve()
    if not plan_path.is_file():
        raise ValueError("formal inference requires a reviewed preflight.json")
    payload = _read_json_object(plan_path, "reviewed inference preflight")
    if (
        payload.get("status") != "passed-no-remote-submission"
        or payload.get("remote_tasks_submitted") != 0
        or payload.get("contract") != current_contract
    ):
        raise ValueError("reviewed preflight differs from current compilation")
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("reviewed preflight artifacts are malformed")
    artifact = artifacts.get("integer_blocks")
    if not isinstance(artifact, dict):
        raise ValueError("reviewed preflight omits its integer-block artifact")
    matrix_path = Path(str(artifact.get("path", "")))
    if (
        not matrix_path.is_file()
        or artifact.get("sha256") != sha256_file(matrix_path)
    ):
        raise ValueError("reviewed integer-block artifact is missing or changed")
    with np.load(matrix_path, allow_pickle=False) as archive:
        if set(archive.files) != {"integer_blocks"}:
            raise ValueError("reviewed integer-block archive has unexpected arrays")
        blocks = np.asarray(archive["integer_blocks"])
    compiler = current_contract["compiler"]
    expected_shape = (
        int(compiler["replicas"]),
        int(compiler["physical_spins_per_block"]),
        int(compiler["physical_spins_per_block"]),
    )
    if blocks.shape != expected_shape or not np.issubdtype(
        blocks.dtype, np.integer
    ):
        raise ValueError("reviewed integer-block archive has the wrong layout")
    if artifact.get("array_sha256") != _sha256_array(blocks):
        raise ValueError("reviewed integer-block array hash changed")
    if artifact.get("array_sha256") != compiler["integer_blocks_sha256"]:
        raise ValueError("reviewed blocks differ from current compiler output")
    return payload, sha256_file(plan_path)


def _sampler_evidence_hashes(output: Path) -> dict[str, str]:
    """Hash every deterministic sampler artifact needed for a local audit."""

    hashes: dict[str, str] = {}
    for directory in (
        "inputs",
        "raw_tasks",
        "task_records",
        "submission_schedules",
        "kaiwu_checkpoints",
    ):
        root = output / directory
        for path in sorted(root.glob("*")):
            if path.is_file():
                hashes[str(path.relative_to(output))] = sha256_file(path)
    return hashes


def _verify_sampler_evidence_hashes(
    output: Path,
    expected: dict[str, str],
) -> None:
    current = _sampler_evidence_hashes(output)
    if not expected or current != expected:
        raise ValueError("completed sampler evidence is missing or changed")


def _verify_sdk_checkpoint_artifacts(
    diagnostics: dict[str, Any],
    evidence_hashes: dict[str, str],
) -> None:
    expected: set[str] = set()
    for task in diagnostics.get("task_records", []):
        backend = task.get("backend_record", {})
        for filename in backend.get("checkpoint_result_files", []):
            expected.add(f"kaiwu_checkpoints/{filename}")
    if not expected or not expected <= set(evidence_hashes):
        raise ValueError("SDK checkpoint files are missing from inference evidence")


def _validate_completed_results(
    results_path: Path,
    *,
    checkpoint: Path,
    preflight_sha256: str,
    energy: Any,
    contract: dict[str, Any],
) -> dict[str, Any]:
    payload = _read_json_object(results_path, "completed inference results")
    evidence = payload.get("evidence", {})
    if not isinstance(evidence, dict):
        raise ValueError("completed inference evidence is malformed")
    if (
        payload.get("status") != "complete"
        or evidence.get("checkpoint_sha256") != sha256_file(checkpoint)
        or evidence.get("preflight_sha256") != preflight_sha256
    ):
        raise ValueError("completed results provenance differs from this invocation")
    candidates_path = Path(str(evidence.get("candidates_path", "")))
    diagnostics_path = Path(str(evidence.get("sampler_diagnostics_path", "")))
    if (
        candidates_path.resolve() != results_path.parent / "candidates.npz"
        or diagnostics_path.resolve()
        != results_path.parent / "sampler_diagnostics.json"
        or not candidates_path.is_file()
        or evidence.get("candidates_sha256") != sha256_file(candidates_path)
        or not diagnostics_path.is_file()
        or evidence.get("sampler_diagnostics_sha256")
        != sha256_file(diagnostics_path)
    ):
        raise ValueError("completed inference artifacts are missing or changed")
    sampler_hashes = evidence.get("sampler_evidence_sha256")
    if not isinstance(sampler_hashes, dict):
        raise ValueError("completed results omit sampler evidence hashes")
    _verify_sampler_evidence_hashes(results_path.parent, sampler_hashes)
    with np.load(candidates_path, allow_pickle=False) as archive:
        expected_arrays = {
            "states",
            "source_perturbation_ids",
            "float_energies",
            "valid_reporting_only",
        }
        if set(archive.files) != expected_arrays:
            raise ValueError("completed candidate archive has unexpected arrays")
        raw_states = np.asarray(archive["states"])
        raw_source_ids = np.asarray(archive["source_perturbation_ids"])
        states = raw_states.astype(np.int8, copy=False)
        source_ids = raw_source_ids.astype(np.int64, copy=False)
        recorded_energies = np.asarray(archive["float_energies"], dtype=np.float64)
        recorded_valid = np.asarray(archive["valid_reporting_only"], dtype=bool)
    replicas = int(contract["replicas"])
    if (
        states.shape != (replicas, energy.n_bits)
        or not np.array_equal(raw_states, states)
        or not np.array_equal(raw_source_ids, source_ids)
        or np.any((states != 0) & (states != 1))
        or not np.array_equal(source_ids, np.arange(replicas))
    ):
        raise ValueError("completed candidates have invalid shape or provenance")
    diagnostics = _read_json_object(
        diagnostics_path,
        "sampler diagnostics",
    )
    validate_sampler_against_contract(
        diagnostics,
        contract,
        require_hardware=True,
    )
    _verify_sdk_checkpoint_artifacts(diagnostics, sampler_hashes)
    selected, energies = select_first_float_minimum(energy, states)
    n = int(round(np.sqrt(energy.n_bits)))
    valid = np.asarray([is_valid_board(state, n) for state in states], dtype=bool)
    selection = payload.get("selection", {})
    if not isinstance(selection, dict):
        raise ValueError("completed selection record is malformed")
    required_selection = {
        "selected_index",
        "selected_float_energy",
        "selected_state",
        "selected_valid_reporting_only",
        "selected_conflicts_reporting_only",
        "nqueens_oracle_used",
        "rule",
    }
    if not required_selection <= set(selection):
        raise ValueError("completed selection record is incomplete")
    selected_state = states[selected]
    selection_rule = "first minimum under the trained original float binary energy"
    if (
        selected != int(selection["selected_index"])
        or not np.array_equal(energies, recorded_energies)
        or not np.array_equal(valid, recorded_valid)
        or float(energies[selected])
        != float(selection["selected_float_energy"])
        or selection.get("selected_state") != selected_state.astype(int).tolist()
        or selection.get("selected_valid_reporting_only")
        is not bool(valid[selected])
        or selection.get("selected_conflicts_reporting_only")
        != conflict_counts(selected_state, n)
        or selection.get("nqueens_oracle_used") is not False
        or selection.get("rule") != selection_rule
    ):
        raise ValueError("completed selection differs after float-energy recomputation")
    unique = len(np.unique(states, axis=0))
    known_solutions = enumerate_solutions(n)
    solution_lookup = {
        np.ascontiguousarray(board).tobytes(): index
        for index, board in enumerate(known_solutions)
    }
    covered_modes = {
        solution_lookup[np.ascontiguousarray(state).tobytes()]
        for state, is_valid in zip(states, valid, strict=True)
        if is_valid
    }
    summary = payload.get("summary", {})
    if not isinstance(summary, dict):
        raise ValueError("completed summary is malformed")
    summary_checks = {
        "selection_rule": selection_rule,
        "nqueens_oracle_used_for_selection": False,
        "replicas": replicas,
        "candidate_count": replicas,
        "unique_candidate_count": unique,
        "duplicate_rate": float(1.0 - unique / replicas),
        "valid_candidate_count_reporting_only": int(valid.sum()),
        "valid_candidate_rate_reporting_only": float(valid.mean()),
        "covered_labelled_solution_modes_reporting_only": len(covered_modes),
        "available_labelled_solution_modes": len(known_solutions),
        "selected_index": selected,
        "selected_float_energy": float(energies[selected]),
        "selected_valid_reporting_only": bool(valid[selected]),
        "selected_conflicts_reporting_only": conflict_counts(selected_state, n),
    }
    for key, value in summary_checks.items():
        if summary.get(key) != value:
            raise ValueError(f"completed summary differs for {key}")
    if payload.get("remote_tasks_used") != int(contract["planned_remote_tasks"]):
        raise ValueError("completed result reports the wrong remote task count")
    return payload


def _run_formal(
    args: argparse.Namespace,
    *,
    checkpoint: Path,
    training_manifest: Path,
) -> int:
    contract, _, model = _reviewed_contract(
        args,
        checkpoint=checkpoint,
        training_manifest=training_manifest,
    )
    plan, preflight_sha256 = _load_and_verify_preflight(
        args.preflight_plan,
        contract,
    )
    planned_tasks = int(contract["compiler"]["planned_remote_tasks"])
    if args.maximum_remote_tasks != planned_tasks or planned_tasks > 8:
        raise SystemExit(
            "formal inference must use exactly its reviewed budget, at most 8 tasks"
        )
    output = args.output.expanduser().resolve()
    results_path = output / "results.json"
    if args.resume:
        if not output.is_dir():
            raise SystemExit("--resume requires an existing output directory")
        if results_path.is_file():
            completed = _validate_completed_results(
                results_path,
                checkpoint=checkpoint,
                preflight_sha256=preflight_sha256,
                energy=model.to_binary_energy(),
                contract=contract["compiler"],
            )
            print(json.dumps(completed, indent=2, ensure_ascii=False))
            return 0
    elif output.exists() and any(output.iterdir()):
        raise SystemExit("output directory must be empty unless --resume is used")
    output.mkdir(parents=True, exist_ok=True)
    if (
        not os.environ.get("LICENSE_USER_ID")
        or not os.environ.get("LICENSE_SDK_CODE")
    ):
        raise SystemExit(
            "LICENSE_USER_ID and LICENSE_SDK_CODE are required before submission"
        )

    _clear_proxy_environment_for_kaiwu()
    backend = KaiwuBackend(
        checkpoint_dir=output / "kaiwu_checkpoints",
        poll_seconds=args.poll_seconds,
        timeout_seconds=args.timeout_seconds,
        max_attempts=args.max_network_attempts,
        project_no=args.kaiwu_project_no,
    )
    sampler = _sampler(args, backend)
    run = run_zero_perturbation_inference(
        model.to_binary_energy(),
        sampler,
        contract["compiler"],
        seed=args.seed,
        require_hardware=True,
    )
    candidates_path = output / "candidates.npz"
    diagnostics_path = output / "sampler_diagnostics.json"
    _atomic_npz(
        candidates_path,
        states=run.candidates,
        source_perturbation_ids=run.source_perturbation_ids,
        float_energies=run.float_energies,
        valid_reporting_only=run.valid_reporting_only,
    )
    _atomic_json(diagnostics_path, run.sampler_diagnostics)
    sampler_evidence_hashes = _sampler_evidence_hashes(output)
    _verify_sdk_checkpoint_artifacts(
        run.sampler_diagnostics,
        sampler_evidence_hashes,
    )
    results = {
        "schema": "nqueens-n8-zero-perturbation-real-cim-inference-v1",
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": args.run_id,
        "remote_tasks_used": int(sampler.remote_tasks_used),
        "selection": {
            "rule": (
                "first minimum under the trained original float binary energy"
            ),
            "nqueens_oracle_used": False,
            "selected_index": int(run.selected_index),
            "selected_state": run.selected_state.astype(int).tolist(),
            "selected_float_energy": float(run.selected_energy),
            "selected_valid_reporting_only": bool(
                run.selected_valid_reporting_only
            ),
            "selected_conflicts_reporting_only": (
                run.selected_conflicts_reporting_only
            ),
        },
        "summary": run.summary,
        "evidence": {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "model_parameter_sha256": model_parameter_sha256(model),
            "training_manifest": str(training_manifest),
            "training_manifest_sha256": sha256_file(training_manifest),
            "preflight": str(args.preflight_plan.expanduser().resolve()),
            "preflight_sha256": preflight_sha256,
            "preflight_contract": plan["contract"],
            "candidates_path": str(candidates_path),
            "candidates_sha256": sha256_file(candidates_path),
            "sampler_diagnostics_path": str(diagnostics_path),
            "sampler_diagnostics_sha256": sha256_file(diagnostics_path),
            "sampler_evidence_sha256": sampler_evidence_hashes,
            "source_sha256": _source_hashes(),
        },
    }
    _atomic_json(results_path, results)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--training-protocol",
        choices=tuple(TRAINING_PROTOCOLS),
        default=DEFAULT_TRAINING_PROTOCOL,
        help="frozen completed training protocol to bind into inference",
    )
    parser.add_argument("--replicas", type=int, default=104)
    parser.add_argument("--sample-number", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--maximum-remote-tasks", type=int, default=8)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--preflight-output", type=Path)
    parser.add_argument("--preflight-plan", type=Path)
    parser.add_argument("--confirm-remote", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=3.0)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--max-network-attempts", type=int, default=20)
    parser.add_argument("--kaiwu-project-no")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    protocol = _training_protocol(args.training_protocol)
    if re.fullmatch(r"[A-Za-z0-9_-]{1,48}", args.run_id) is None:
        raise SystemExit("run-id must contain 1..48 letters, digits, '_' or '-'")
    if args.replicas < 1 or not 10 <= args.sample_number <= 2000:
        raise SystemExit("replicas must be positive and sample-number in [10,2000]")
    if not 1 <= args.maximum_remote_tasks <= 8:
        raise SystemExit("maximum-remote-tasks must lie in [1,8]")
    if (
        args.replicas != 104
        or args.sample_number != protocol["inference_sample_number"]
        or args.maximum_remote_tasks != 8
        or args.seed != protocol["inference_seed"]
        or args.run_id != protocol["inference_run_id"]
    ):
        raise SystemExit(
            "reviewed stage-E inference is frozen to 104 replicas, the "
            "selected protocol's row count, 8 remote tasks, and its "
            f"seed/run id ({protocol['inference_seed']}, "
            f"{protocol['inference_run_id']})"
        )
    if args.preflight_only != (args.preflight_output is not None):
        raise SystemExit(
            "--preflight-only and --preflight-output must be used together"
        )
    if args.preflight_only and (
        args.confirm_remote or args.resume or args.preflight_plan is not None
    ):
        raise SystemExit("preflight cannot confirm, resume, or consume another plan")
    if not args.preflight_only and (
        not args.confirm_remote or args.preflight_plan is None
    ):
        raise SystemExit(
            "formal inference requires --confirm-remote and --preflight-plan"
        )
    checkpoint = args.checkpoint.expanduser().resolve()
    try:
        manifest = _training_manifest(checkpoint, args.training_manifest)
        if args.preflight_only:
            return _write_preflight(
                args,
                checkpoint=checkpoint,
                training_manifest=manifest,
            )
        return _run_formal(
            args,
            checkpoint=checkpoint,
            training_manifest=manifest,
        )
    except (
        RuntimeError,
        ValueError,
        OSError,
        UnicodeError,
        json.JSONDecodeError,
    ) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    raise SystemExit(main())

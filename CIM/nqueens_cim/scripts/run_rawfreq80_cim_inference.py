#!/usr/bin/env python3
"""Bind the completed 80-round raw-frequency continuation to CIM inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

import run_real_cim_inference as base


PROTOCOL_NAME = "raw-frequency50x2000x80-continuation"
TRAINING_RUN_ID = "nq8_rawfreq_p50r2000x80_20261215"
INFERENCE_RUN_ID = "nq8_rawfreq_x80_zero104r2000_20261215"
PARENT_BINDING = {
    "output": "/home/aaa/EBM/NP/CIM/nqueens_cim/outputs/n8-rawfreq-p50-r2000-x60-1000-real-20261214",
    "model_sha256": "3b274312ad9e15d199d241e22ccd8f5ed4235a124f4d188d95e7d39fe12faec2",
    "latest_checkpoint_sha256": "86ea16c5528a011cd31c517c46da9596da61b566f29bfc4ef3cdf1bd293c9c03",
    "manifest_sha256": "6f5473211540c4e187c20c2251350c79d1c6022ec887273f49bd35e5320f4fa1",
    "completed_steps": 60,
    "remote_tasks_used": 240,
}

base.TRAINING_PROTOCOLS[PROTOCOL_NAME] = {
    "training_kind": "real-cim-continuation",
    "training_run_id": TRAINING_RUN_ID,
    "inference_run_id": INFERENCE_RUN_ID,
    "inference_seed": 20261215,
    "inference_sample_number": 2000,
    "training": {
        "steps": 80,
        "continued_from_step": 60,
        "perturbations_per_step": 50,
        "temperature": 1.0,
        "learning_rate": 0.03,
        "l2": 0.0,
        "gradient_clip": 5.0,
        "parameter_clip": 4.0,
        "seed": 20261214,
    },
    "checkpoint_training": {
        "steps": 80,
        "perturbations_per_step": 50,
        "temperature": 1.0,
        "learning_rate": 0.03,
        "l2": 0.0,
        "gradient_clip": 5.0,
        "parameter_clip": 4.0,
        "seed": 20261214,
    },
    "sampler": {
        "reference_spins": 4,
        "synchronization_penalty": 1.984375,
        "unary_scale": 0.2,
        "pairwise_scale": 1.2,
        "quantization_scale_ceiling": 128.0,
        "sample_number": 2000,
        "max_physical_spins": 1000,
        "requested_device_profile": "spqc-1000",
        "candidate_policy": "all_returned",
        "maximum_remote_tasks": 80,
    },
    "budget": {
        "added_steps": 20,
        "perturbations_per_step": 50,
        "tasks_per_step": 4,
        "planned_new_remote_tasks": 80,
    },
    "parent": PARENT_BINDING,
    "remote_tasks": 80,
}


def _validate_continuation(
    checkpoint: Path,
    payload: dict[str, Any],
    manifest_path: Path,
    manifest: dict[str, Any],
    protocol: dict[str, Any],
) -> dict[str, Any]:
    configuration = manifest.get("configuration")
    if (
        manifest.get("schema")
        != "nqueens-real-cim-raw-frequency-continuation-v1"
        or manifest.get("run_id") != protocol["training_run_id"]
        or manifest.get("parent") != protocol["parent"]
        or not isinstance(configuration, dict)
        or configuration.get("n") != 8
    ):
        raise ValueError("model is not the reviewed raw-frequency continuation")
    for section in ("training", "sampler", "budget"):
        recorded = configuration.get(section)
        required = protocol[section]
        if not isinstance(recorded, dict):
            raise ValueError(f"continuation manifest omits {section}")
        for key, value in required.items():
            if recorded.get(key) != value:
                raise ValueError(
                    f"continuation manifest mismatch for {section}.{key}"
                )
    if (
        payload.get("config") != protocol["checkpoint_training"]
        or int(payload.get("step", -1)) != 79
    ):
        raise ValueError("model.pt is not the final 80-round checkpoint")
    history = payload.get("history")
    if (
        not isinstance(history, list)
        or len(history) != 80
        or [item.get("step") for item in history] != list(range(80))
    ):
        raise ValueError("80-round checkpoint history is malformed")
    metadata = payload.get("metadata", {})
    if (
        not isinstance(metadata, dict)
        or metadata.get("run_id") != TRAINING_RUN_ID
        or Path(str(metadata.get("manifest", ""))).resolve() != manifest_path
    ):
        raise ValueError("80-round checkpoint metadata is malformed")
    for step, metric in enumerate(history[60:], start=60):
        diagnostics = metric.get("sampler", {})
        probe = metric.get("cardinality_probe_after_update", {})
        if (
            diagnostics.get("candidate_policy") != "all_returned"
            or diagnostics.get("perturbations") != 50
            or diagnostics.get("tasks") != 4
            or diagnostics.get("discarded_aligned_candidates") != 0
            or metric.get("remote_tasks_used") != (step - 59) * 4
            or not isinstance(probe.get("legal_minus_best_partial_margin"), (int, float))
        ):
            raise ValueError(f"continuation history step {step} is malformed")
    progress_path = checkpoint.parent / "progress.json"
    metrics_path = checkpoint.parent / "metrics.json"
    progress = base._read_json_object(progress_path, "continuation progress")
    metrics = base._read_json_object(metrics_path, "continuation metrics")
    if (
        progress.get("status") != "complete"
        or progress.get("completed_steps") != 80
        or progress.get("configured_steps") != 80
        or progress.get("remote_tasks_used") != 80
        or metrics.get("status") != "complete"
        or metrics.get("steps") != 80
        or metrics.get("remote_tasks_used") != 80
        or metrics.get("history") != history
    ):
        raise ValueError("continuation completion evidence is inconsistent")
    data_path = Path(str(manifest.get("data", ""))).resolve()
    if (
        not data_path.is_file()
        or manifest.get("data_sha256") != base.sha256_file(data_path)
    ):
        raise ValueError("continuation dataset evidence changed")
    with np.load(data_path, allow_pickle=False) as archive:
        solutions = np.asarray(archive["solutions"], dtype=np.int8)
        stored_n = int(np.asarray(archive["n"]).item())
    if (
        stored_n != 8
        or not np.array_equal(solutions, base.enumerate_solutions(8))
    ):
        raise ValueError("continuation dataset is not the complete N=8 set")
    return {
        "manifest": manifest,
        "progress_path": str(progress_path.resolve()),
        "progress_sha256": base.sha256_file(progress_path),
        "metrics_path": str(metrics_path.resolve()),
        "metrics_sha256": base.sha256_file(metrics_path),
        "manifest_metadata_correction": None,
    }


_original_validate = base._validate_training_provenance


def _validate_training_provenance(
    checkpoint: Path,
    checkpoint_payload: dict[str, Any],
    manifest_path: Path,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    if protocol.get("training_kind") == "real-cim-continuation":
        manifest = base._read_json_object(manifest_path, "training manifest")
        return _validate_continuation(
            checkpoint,
            checkpoint_payload,
            manifest_path,
            manifest,
            protocol,
        )
    return _original_validate(
        checkpoint,
        checkpoint_payload,
        manifest_path,
        protocol,
    )


base._validate_training_provenance = _validate_training_provenance
base.SOURCE_FILES = (*base.SOURCE_FILES, Path(__file__).resolve())


if __name__ == "__main__":
    raise SystemExit(base.main())

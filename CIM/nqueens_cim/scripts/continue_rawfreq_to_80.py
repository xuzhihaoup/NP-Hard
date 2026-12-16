#!/usr/bin/env python3
"""Continue the completed raw-frequency real-CIM run from 60 to 80 rounds."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

import run_real_cim_training as base
from cram4x4_cim.kaiwu_backend import KaiwuBackend
from nqueens_cim.cardinality_probe import nonattacking_cardinality_probe
from nqueens_cim.energy import BinaryBM
from nqueens_cim.sampling import BinaryCIMSampler
from nqueens_cim.training import (
    TrainingConfig,
    _sampler_signature,
    flatten_numeric_metrics,
    train,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARENT = PROJECT_ROOT / "outputs" / "n8-rawfreq-p50-r2000-x60-1000-real-20261214"
OUTPUT = PROJECT_ROOT / "outputs" / "n8-rawfreq-p50-r2000-x80-1000-real-20261215"
PLAN = PROJECT_ROOT / "outputs" / "n8-rawfreq-p50-r2000-x80-1000-continuation-plan-v4-20261215"
DATA = PROJECT_ROOT / "data" / "nqueens_n8_all.npz"
RUN_ID = "nq8_rawfreq_p50r2000x80_20261215"
PARENT_STEPS = 60
TOTAL_STEPS = 80
PERTURBATIONS = 50
SAMPLE_NUMBER = 2000
TASKS_PER_STEP = 4
ADDED_TASKS = (TOTAL_STEPS - PARENT_STEPS) * TASKS_PER_STEP
SOURCE_FILES = (
    Path(__file__).resolve(),
    PROJECT_ROOT / "scripts" / "run_real_cim_training.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "cardinality_probe.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "problem.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "energy.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "encoding.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "sampling.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "training.py",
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_torch(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _source_hashes() -> dict[str, str]:
    return {str(path.resolve()): _sha256(path) for path in SOURCE_FILES}


def _configuration() -> dict[str, Any]:
    return {
        "n": 8,
        "training": {
            "steps": TOTAL_STEPS,
            "continued_from_step": PARENT_STEPS,
            "perturbations_per_step": PERTURBATIONS,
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
            "sample_number": SAMPLE_NUMBER,
            "max_physical_spins": 1000,
            "requested_device_profile": "spqc-1000",
            "candidate_policy": "all_returned",
            "maximum_remote_tasks": ADDED_TASKS,
        },
        "budget": {
            "added_steps": TOTAL_STEPS - PARENT_STEPS,
            "perturbations_per_step": PERTURBATIONS,
            "tasks_per_step": TASKS_PER_STEP,
            "planned_new_remote_tasks": ADDED_TASKS,
        },
        "monitoring": {
            "exact_nonattacking_partial_boards": 118969,
            "minimum_energy_for_queen_counts": list(range(9)),
            "success_condition": "q8 minimum < every q0..q7 minimum",
        },
        "tracking": {
            "backend": "wandb",
            "mode": "online",
            "project": "CIM-NP",
            "entity": None,
            "run_id": RUN_ID,
        },
    }


def _training_config() -> TrainingConfig:
    return TrainingConfig(
        steps=TOTAL_STEPS,
        perturbations_per_step=PERTURBATIONS,
        temperature=1.0,
        learning_rate=0.03,
        l2=0.0,
        gradient_clip=5.0,
        parameter_clip=4.0,
        seed=20261214,
    )


def _sampler(backend: object) -> BinaryCIMSampler:
    return BinaryCIMSampler(
        backend=backend,  # type: ignore[arg-type]
        evidence_dir=OUTPUT,
        task_prefix=RUN_ID,
        reference_spins=4,
        synchronization_penalty=1.984375,
        unary_scale=0.2,
        pairwise_scale=1.2,
        quantization_scale_ceiling=128.0,
        sample_number=SAMPLE_NUMBER,
        max_physical_spins=1000,
        requested_device_profile="spqc-1000",
        task_mode="sampling",
        candidate_policy="all_returned",
        maximum_remote_tasks=ADDED_TASKS,
    )


def _signature_sampler() -> BinaryCIMSampler:
    """Build a no-network sampler with the exact Kaiwu resume signature."""

    backend_type = type("KaiwuBackend", (), {})
    backend = backend_type()
    backend.project_no = None
    return _sampler(backend)


def _validate_parent() -> dict[str, Any]:
    required = (
        PARENT / "model.pt",
        PARENT / "checkpoints" / "latest.pt",
        PARENT / "run_manifest.json",
        PARENT / "progress.json",
        DATA,
    )
    if any(not path.is_file() for path in required):
        raise SystemExit("completed 60-round parent run is missing")
    progress = json.loads((PARENT / "progress.json").read_text(encoding="utf-8"))
    saved = torch.load(
        PARENT / "checkpoints" / "latest.pt",
        map_location="cpu",
        weights_only=True,
    )
    if (
        progress.get("status") != "complete"
        or progress.get("completed_steps") != PARENT_STEPS
        or progress.get("remote_tasks_used") != 240
        or int(saved.get("step", -1)) != PARENT_STEPS - 1
        or len(saved.get("history", [])) != PARENT_STEPS
    ):
        raise SystemExit("parent run is not the completed reviewed 60-round model")
    return saved


def _parent_binding() -> dict[str, Any]:
    return {
        "output": str(PARENT.resolve()),
        "model_sha256": _sha256(PARENT / "model.pt"),
        "latest_checkpoint_sha256": _sha256(
            PARENT / "checkpoints" / "latest.pt"
        ),
        "manifest_sha256": _sha256(PARENT / "run_manifest.json"),
        "completed_steps": PARENT_STEPS,
        "remote_tasks_used": 240,
    }


def _manifest() -> dict[str, Any]:
    return {
        "schema": "nqueens-real-cim-raw-frequency-continuation-v1",
        "run_id": RUN_ID,
        "data": str(DATA.resolve()),
        "data_sha256": _sha256(DATA),
        "configuration": _configuration(),
        "parent": _parent_binding(),
        "source_sha256": _source_hashes(),
    }


def _probe_metric(model: BinaryBM) -> dict[str, Any]:
    probe = nonattacking_cardinality_probe(model.to_binary_energy(), n=8)
    return {
        "nonattacking_state_count": probe["nonattacking_state_count"],
        "minimum_energy_by_queen_count": probe[
            "minimum_energy_by_queen_count"
        ],
        "best_partial_queen_count": probe["best_partial_queen_count"],
        "best_partial_energy": probe["best_partial_energy"],
        "legal_q8_minimum_energy": probe["legal_qn_minimum_energy"],
        "legal_minus_best_partial_margin": probe[
            "legal_minus_best_partial_margin"
        ],
        "legal_below_every_partial": probe["legal_below_every_partial"],
    }


def _write_preflight() -> int:
    saved = _validate_parent()
    if PLAN.exists() and any(PLAN.iterdir()):
        raise SystemExit("refusing to overwrite a nonempty continuation plan")
    PLAN.mkdir(parents=True, exist_ok=True)
    model = BinaryBM(8)
    with torch.no_grad():
        model.K.copy_(saved["K"])
        model.B.copy_(saved["B"])
    rng = np.random.default_rng()
    rng.bit_generator.state = saved["rng_state"]
    sampler = _sampler(object())
    blocks, metadata, logical = sampler._compile_blocks(
        model.to_binary_energy(),
        perturbations=PERTURBATIONS,
        temperature=1.0,
        rng=rng,
    )
    stack = np.stack(blocks)
    integer_path = PLAN / "integer_blocks.npz"
    np.savez_compressed(integer_path, integer_blocks=stack)
    payload = {
        "status": "passed-no-remote-submission",
        "remote_tasks_submitted": 0,
        "run_id": RUN_ID,
        "next_step": PARENT_STEPS,
        "configured_steps": TOTAL_STEPS,
        "added_steps": TOTAL_STEPS - PARENT_STEPS,
        "planned_new_remote_tasks": ADDED_TASKS,
        "parent": _parent_binding(),
        "configuration": _configuration(),
        "source_sha256": _source_hashes(),
        "integer_blocks_path": str(integer_path.resolve()),
        "integer_blocks_file_sha256": _sha256(integer_path),
        "integer_blocks_sha256": _array_sha256(stack),
        "integer_shape": list(stack.shape),
        "logical_spins_per_block": int(logical),
        "common_quantization_scale": float(metadata[0]["common_step_scale"]),
        "integer_minimum": int(stack.min()),
        "integer_maximum": int(stack.max()),
        "exact_zero_to_nonzero": int(
            sum(int(item["exact_zero_to_nonzero"]) for item in metadata)
        ),
    }
    _atomic_json(PLAN / "preflight.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _validate_preflight() -> dict[str, Any]:
    path = PLAN / "preflight.json"
    if not path.is_file():
        raise SystemExit("continuation preflight is missing")
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "status": "passed-no-remote-submission",
        "remote_tasks_submitted": 0,
        "run_id": RUN_ID,
        "next_step": PARENT_STEPS,
        "configured_steps": TOTAL_STEPS,
        "added_steps": TOTAL_STEPS - PARENT_STEPS,
        "planned_new_remote_tasks": ADDED_TASKS,
        "parent": _parent_binding(),
        "configuration": _configuration(),
        "source_sha256": _source_hashes(),
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise SystemExit(f"continuation preflight mismatch for {key}")
    integer_path = Path(str(payload.get("integer_blocks_path", ""))).resolve()
    if (
        integer_path != (PLAN / "integer_blocks.npz").resolve()
        or not integer_path.is_file()
        or payload.get("integer_blocks_file_sha256") != _sha256(integer_path)
    ):
        raise SystemExit("continuation preflight integer evidence changed")
    with np.load(integer_path, allow_pickle=False) as archive:
        blocks = np.asarray(archive["integer_blocks"])
    if (
        blocks.shape != (PERTURBATIONS, 68, 68)
        or blocks.dtype != np.int16
        or payload.get("integer_blocks_sha256") != _array_sha256(blocks)
        or payload.get("exact_zero_to_nonzero") != 0
    ):
        raise SystemExit("continuation preflight integer blocks are invalid")
    return payload


def _initialize_output(
    saved: dict[str, Any],
    sampler: BinaryCIMSampler,
    manifest: dict[str, Any],
) -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise SystemExit("continuation output exists without a resumable checkpoint")
    checkpoints = OUTPUT / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    continued = dict(saved)
    continued["config"] = {**continued["config"], "steps": TOTAL_STEPS}
    continued["sampler_signature"] = _sampler_signature(sampler)
    continued["metadata"] = {
        "run_id": RUN_ID,
        "manifest": str((OUTPUT / "run_manifest.json").resolve()),
        "data_sha256": manifest["data_sha256"],
        "parent_model_sha256": manifest["parent"]["model_sha256"],
        "tracking": manifest["configuration"]["tracking"],
    }
    continued["remote_tasks_used"] = 0
    continued["sampler_state"] = None
    model = BinaryBM(8)
    with torch.no_grad():
        model.K.copy_(continued["K"])
        model.B.copy_(continued["B"])
    continued["history"] = list(continued["history"])
    continued["history"][-1] = dict(continued["history"][-1])
    continued["history"][-1]["cardinality_probe_after_update"] = _probe_metric(
        model
    )
    _atomic_json(
        OUTPUT / "run_manifest.json",
        {"created_utc": datetime.now(timezone.utc).isoformat(), **manifest},
    )
    _atomic_torch(checkpoints / "continuation_start_step_0059.pt", continued)
    _atomic_torch(checkpoints / "latest.pt", continued)
    _atomic_json(
        OUTPUT / "progress.json",
        {
            "status": "checkpointed",
            "completed_steps": PARENT_STEPS,
            "configured_steps": TOTAL_STEPS,
            "latest_checkpoint": str((checkpoints / "latest.pt").resolve()),
            "remote_tasks_used": 0,
            "seconds": float(continued.get("seconds", 0.0)),
        },
    )


def _repair_unstarted_output(
    sampler: BinaryCIMSampler,
    manifest: dict[str, Any],
) -> None:
    """Repair the pre-submission placeholder signature from the first build."""

    latest_path = OUTPUT / "checkpoints" / "latest.pt"
    saved_manifest_path = OUTPUT / "run_manifest.json"
    latest = torch.load(latest_path, map_location="cpu", weights_only=True)
    saved_manifest = json.loads(saved_manifest_path.read_text(encoding="utf-8"))
    immutable = {
        key: value for key, value in saved_manifest.items() if key != "created_utc"
    }
    signature = _sampler_signature(sampler)
    if immutable == manifest and latest.get("sampler_signature") == signature:
        return
    evidence_patterns = (
        OUTPUT / "raw_tasks",
        OUTPUT / "task_records",
        OUTPUT / "inputs",
        OUTPUT / "submission_schedules",
        OUTPUT / "kaiwu_checkpoints",
    )
    has_task_evidence = any(
        directory.exists() and any(directory.iterdir())
        for directory in evidence_patterns
    )
    if (
        int(latest.get("step", -1)) != PARENT_STEPS - 1
        or int(latest.get("remote_tasks_used", -1)) != 0
        or len(latest.get("history", [])) != PARENT_STEPS
        or has_task_evidence
        or (OUTPUT / "model.pt").exists()
        or (OUTPUT / "metrics.json").exists()
    ):
        raise SystemExit(
            "continuation output differs from source/config after training began"
        )
    latest["sampler_signature"] = signature
    _atomic_torch(latest_path, latest)
    _atomic_torch(
        OUTPUT / "checkpoints" / "continuation_start_step_0059.pt", latest
    )
    _atomic_json(
        saved_manifest_path,
        {
            "created_utc": saved_manifest.get(
                "created_utc", datetime.now(timezone.utc).isoformat()
            ),
            **manifest,
        },
    )


def _patch_history(history: list[dict[str, Any]]) -> None:
    latest_path = OUTPUT / "checkpoints" / "latest.pt"
    latest = torch.load(latest_path, map_location="cpu", weights_only=True)
    latest["history"] = history
    _atomic_torch(latest_path, latest)
    step = int(latest["step"])
    _atomic_torch(OUTPUT / "checkpoints" / f"step_{step:04d}.pt", latest)
    metrics_path = OUTPUT / "metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics["history"] = history
        _atomic_json(metrics_path, metrics)
    model_path = OUTPUT / "model.pt"
    if model_path.is_file():
        model = torch.load(model_path, map_location="cpu", weights_only=True)
        model["history"] = history
        _atomic_torch(model_path, model)


def _run() -> int:
    _validate_preflight()
    saved = _validate_parent()
    if not os.environ.get("WANDB_API_KEY"):
        raise SystemExit("WANDB_API_KEY is required for continuation training")
    manifest = _manifest()
    latest_path = OUTPUT / "checkpoints" / "latest.pt"
    if not latest_path.is_file():
        _initialize_output(saved, _signature_sampler(), manifest)

    backend = KaiwuBackend(
        checkpoint_dir=OUTPUT / "kaiwu_checkpoints",
        poll_seconds=3.0,
        timeout_seconds=1800.0,
        max_attempts=20,
        project_no=None,
    )
    sampler = _sampler(backend)
    _repair_unstarted_output(sampler, manifest)

    wandb_args = Namespace(
        wandb_mode="online",
        wandb_project="CIM-NP",
        wandb_entity=None,
        run_id=RUN_ID,
        output=OUTPUT,
        n=8,
    )
    wandb_run, logger = base._init_wandb(wandb_args, _configuration())
    if wandb_run is None or logger is None:
        raise RuntimeError("W&B initialization failed")
    base._clear_proxy_environment_for_kaiwu()
    positives = base._load_data(DATA, 8)
    config = _training_config()
    metadata = torch.load(
        latest_path, map_location="cpu", weights_only=True
    )["metadata"]
    try:
        while True:
            current = torch.load(
                latest_path, map_location="cpu", weights_only=True
            )
            if int(current["step"]) + 1 >= TOTAL_STEPS:
                break
            model = BinaryBM(8)
            result = train(
                model,
                positives,
                sampler,
                OUTPUT,
                config,
                resume=True,
                max_steps_this_invocation=1,
                metadata=metadata,
                metric_logger=None,
            )
            step = len(result.history) - 1
            probe = _probe_metric(model)
            result.history[step]["cardinality_probe_after_update"] = probe
            _patch_history(result.history)
            logger.log(flatten_numeric_metrics(result.history[step]), step=step)
            print(
                json.dumps(
                    {
                        "step": step,
                        "negative_mean_queen_count": result.history[step][
                            "negative_mean_queen_count"
                        ],
                        "minimum_energy_by_queen_count": probe[
                            "minimum_energy_by_queen_count"
                        ],
                        "legal_minus_best_partial_margin": probe[
                            "legal_minus_best_partial_margin"
                        ],
                        "legal_below_every_partial": probe[
                            "legal_below_every_partial"
                        ],
                    },
                    ensure_ascii=False,
                )
            )
        logger.finish()
        final = torch.load(latest_path, map_location="cpu", weights_only=True)
        final_probe = final["history"][-1]["cardinality_probe_after_update"]
        wandb_run.summary["completed_steps"] = len(final["history"])
        wandb_run.summary["configured_steps"] = TOTAL_STEPS
        wandb_run.summary["remote_tasks_used"] = int(
            final.get("remote_tasks_used", 0)
        )
        wandb_run.summary["legal_below_every_partial"] = final_probe[
            "legal_below_every_partial"
        ]
        wandb_run.summary["legal_minus_best_partial_margin"] = final_probe[
            "legal_minus_best_partial_margin"
        ]
        wandb_run.finish(exit_code=0)
    except BaseException:
        logger.finish()
        wandb_run.finish(exit_code=1)
        raise
    print(
        json.dumps(
            {
                "status": "complete",
                "completed_steps": TOTAL_STEPS,
                "configured_steps": TOTAL_STEPS,
                "remote_tasks_used": ADDED_TASKS,
                "output": str(OUTPUT),
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    parser = ArgumentParser()
    parser.add_argument("mode", choices=("preflight", "train-run"))
    args = parser.parse_args()
    if args.mode == "preflight":
        return _write_preflight()
    return _run()


if __name__ == "__main__":
    raise SystemExit(main())

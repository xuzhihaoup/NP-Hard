#!/usr/bin/env python3
"""Preflight or run N-Queens binary BM training on the real 550-spin CIM."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import torch

from cram4x4_cim.kaiwu_backend import KaiwuBackend
from nqueens_cim.energy import BinaryBM
from nqueens_cim.problem import is_valid_board
from nqueens_cim.sampling import BinaryCIMSampler
from nqueens_cim.training import (
    TrainingConfig,
    flatten_numeric_metrics,
    train,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    PROJECT_ROOT / "scripts" / "run_real_cim_training.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "problem.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "energy.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "encoding.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "sampling.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "training.py",
    PROJECT_ROOT.parent / "cram4x4_cim" / "src" / "cram4x4_cim" / "kaiwu_backend.py",
    PROJECT_ROOT.parent / "cram4x4_cim" / "src" / "cram4x4_cim" / "encoding.py",
    PROJECT_ROOT.parent / "cram9x9_cim" / "src" / "cram9x9_cim" / "encoding.py",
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


class WandbMetricLogger:
    """Checkpoint-aware scalar logger for one resumable W&B run.

    The local checkpoint remains authoritative.  A small sync cursor permits a
    resumed process to replay a checkpointed round if the previous process died
    between the atomic checkpoint write and ``wandb.log``.
    """

    def __init__(self, run: Any, output: Path, run_id: str) -> None:
        self.run = run
        self.output = output
        self.run_id = run_id
        self.sync_path = output / "wandb_sync.json"
        self.last_synced_step = -1
        self.pending: dict[int, dict[str, float | int]] = {}
        if self.sync_path.is_file():
            payload = json.loads(self.sync_path.read_text(encoding="utf-8"))
            if payload.get("wandb_run_id") != run_id:
                raise RuntimeError("wandb sync cursor belongs to another run")
            self.last_synced_step = int(payload.get("last_synced_step", -1))

    def _save_cursor(self) -> None:
        _write_json(
            self.sync_path,
            {
                "wandb_run_id": self.run_id,
                "last_synced_step": self.last_synced_step,
            },
        )

    def _flush(self) -> None:
        for step in sorted(self.pending):
            if step <= self.last_synced_step:
                continue
            try:
                self.run.log(self.pending[step], step=step)
            except Exception as error:  # W&B must not invalidate a CIM checkpoint.
                print(
                    f"warning: W&B logging for step {step} failed: {error}",
                    file=sys.stderr,
                )
                return
            self.last_synced_step = step
            self._save_cursor()
        self.pending = {
            step: metrics
            for step, metrics in self.pending.items()
            if step > self.last_synced_step
        }

    def replay_checkpoint_history(self, checkpoint: Path) -> None:
        if not checkpoint.is_file():
            return
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        for metric in saved.get("history", []):
            step = int(metric["step"])
            if step > self.last_synced_step:
                self.pending[step] = flatten_numeric_metrics(metric)
        self._flush()

    def log(self, metrics: dict[str, float | int], *, step: int) -> None:
        self.pending[int(step)] = dict(metrics)
        self._flush()

    def finish(self) -> None:
        self._flush()


def _load_data(path: Path, n: int) -> np.ndarray:
    with np.load(path) as payload:
        solutions = np.asarray(payload["solutions"], dtype=np.int8)
        stored_n = int(np.asarray(payload["n"]).item())
    if stored_n != n or solutions.ndim != 2 or solutions.shape[1] != n * n:
        raise ValueError("dataset board size does not match --n")
    if not all(is_valid_board(board, n) for board in solutions):
        raise ValueError("dataset contains an invalid positive board")
    if len(np.unique(solutions, axis=0)) != len(solutions):
        raise ValueError("dataset contains duplicate positive boards")
    return solutions


def _training_config(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        steps=args.steps,
        perturbations_per_step=args.perturbations,
        temperature=args.temperature,
        learning_rate=args.learning_rate,
        l2=args.l2,
        gradient_clip=args.gradient_clip,
        parameter_clip=args.parameter_clip,
        seed=args.seed,
    )


def _sampler(
    args: argparse.Namespace,
    backend: object,
) -> BinaryCIMSampler:
    return BinaryCIMSampler(
        backend=backend,  # type: ignore[arg-type]
        evidence_dir=args.output,
        task_prefix=args.run_id,
        reference_spins=args.reference_spins,
        synchronization_penalty=args.synchronization_penalty,
        unary_scale=args.unary_scale,
        pairwise_scale=args.pairwise_scale,
        quantization_scale_ceiling=args.quantization_scale_ceiling,
        sample_number=args.sample_number,
        max_physical_spins=550,
        requested_device_profile="spqc-550",
        task_mode="sampling",
        candidate_policy="blockwise_map",
        maximum_remote_tasks=args.maximum_remote_tasks,
    )


def _configuration(args: argparse.Namespace) -> dict:
    physical = args.n * args.n + args.reference_spins
    blocks_per_task = 550 // physical
    return {
        "n": args.n,
        "training": {
            "steps": args.steps,
            "perturbations_per_step": args.perturbations,
            "temperature": args.temperature,
            "learning_rate": args.learning_rate,
            "l2": args.l2,
            "gradient_clip": args.gradient_clip,
            "parameter_clip": args.parameter_clip,
            "seed": args.seed,
        },
        "sampler": {
            "reference_spins": args.reference_spins,
            "synchronization_penalty": args.synchronization_penalty,
            "unary_scale": args.unary_scale,
            "pairwise_scale": args.pairwise_scale,
            "quantization_scale_ceiling": args.quantization_scale_ceiling,
            "quantization_scale_policy": "adaptive-under-fixed-ceiling",
            "sample_number": args.sample_number,
            "max_physical_spins": 550,
            "requested_device_profile": "spqc-550",
            "candidate_policy": "blockwise_map",
            "maximum_remote_tasks": args.maximum_remote_tasks,
        },
        "budget": {
            "logical_spins_per_block": args.n * args.n,
            "physical_spins_per_block": physical,
            "blocks_per_task": blocks_per_task,
            "tasks_per_step": math.ceil(args.perturbations / blocks_per_task),
            "planned_tasks": (
                args.steps * math.ceil(args.perturbations / blocks_per_task)
            ),
            "returned_rows_per_task": args.sample_number,
        },
        "tracking": {
            "backend": "wandb" if args.wandb_mode != "disabled" else "disabled",
            "mode": args.wandb_mode,
            "project": args.wandb_project,
            "entity": args.wandb_entity,
            "run_id": args.run_id,
        },
    }


def _init_wandb(
    args: argparse.Namespace,
    configuration: dict,
) -> tuple[Any | None, WandbMetricLogger | None]:
    if args.wandb_mode == "disabled":
        return None, None
    if args.wandb_mode == "online" and not os.environ.get("WANDB_API_KEY"):
        raise SystemExit(
            "WANDB_API_KEY is required for --wandb-mode online; inject it via "
            "the environment and never place it in source control"
        )
    try:
        import wandb
    except ModuleNotFoundError as error:
        raise SystemExit(
            "W&B monitoring requested but wandb is not installed; install the "
            "project's monitor extra"
        ) from error

    wandb_directory = args.output / "wandb"
    wandb_directory.mkdir(parents=True, exist_ok=True)
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        id=args.run_id,
        name=args.run_id,
        resume="allow",
        mode=args.wandb_mode,
        dir=str(wandb_directory),
        config=configuration,
        tags=["nqueens", f"n{args.n}", "real-cim", "negative-phase"],
    )
    if run is None:
        raise RuntimeError("wandb.init returned no run")
    logger = WandbMetricLogger(run, args.output, args.run_id)
    logger.replay_checkpoint_history(args.output / "checkpoints" / "latest.pt")
    _write_json(
        args.output / "wandb_run.json",
        {
            "mode": args.wandb_mode,
            "project": args.wandb_project,
            "entity": args.wandb_entity,
            "run_id": args.run_id,
            "name": args.run_id,
            "url": getattr(run, "url", None),
        },
    )
    return run, logger


def _preflight(
    args: argparse.Namespace,
    positives: np.ndarray,
    config: TrainingConfig,
) -> int:
    destination = args.preflight_output.expanduser().resolve()
    if destination.exists() and any(destination.iterdir()):
        raise SystemExit("refusing to overwrite a nonempty preflight directory")
    destination.mkdir(parents=True, exist_ok=True)
    model = BinaryBM(args.n)
    rng = np.random.default_rng(config.seed)
    next_step = 0
    checkpoint_sha256: str | None = None
    if args.resume:
        checkpoint = args.output / "checkpoints" / "latest.pt"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        with torch.no_grad():
            model.K.copy_(saved["K"])
            model.B.copy_(saved["B"])
        rng.bit_generator.state = saved["rng_state"]
        next_step = int(saved["step"]) + 1
        checkpoint_sha256 = _sha256_file(checkpoint)
    sampler = _sampler(args, backend=object())
    blocks, metadata, logical_spins = sampler._compile_blocks(
        model.to_binary_energy(),
        perturbations=config.perturbations_per_step,
        temperature=config.temperature,
        rng=rng,
    )
    stack = np.stack(blocks)
    integer_path = destination / "integer_blocks.npz"
    np.savez_compressed(integer_path, integer_blocks=stack)
    physical = logical_spins + args.reference_spins
    blocks_per_task = 550 // physical
    payload = {
        "status": "passed-no-remote-submission",
        "remote_tasks_submitted": 0,
        "run_id_to_reuse": args.run_id,
        "resume": bool(args.resume),
        "next_step": next_step,
        "checkpoint_sha256": checkpoint_sha256,
        "positive_solutions": int(len(positives)),
        "positive_solutions_sha256": _sha256_array(positives),
        "logical_spins_per_block": logical_spins,
        "reference_spins_per_block": args.reference_spins,
        "physical_spins_per_block": physical,
        "blocks_per_task": blocks_per_task,
        "planned_tasks_for_next_step": math.ceil(len(blocks) / blocks_per_task),
        "perturbations": len(blocks),
        "common_quantization_scale": float(metadata[0]["common_step_scale"]),
        "quantization_scale_ceiling": args.quantization_scale_ceiling,
        "integer_minimum": int(stack.min()),
        "integer_maximum": int(stack.max()),
        "exact_zero_to_nonzero": int(
            sum(int(item["exact_zero_to_nonzero"]) for item in metadata)
        ),
        "minimum_unary_perturbation_survival_rate": min(
            float(item["unary_reference_perturbation_survival_rate"])
            for item in metadata
        ),
        "minimum_pairwise_perturbation_survival_rate": min(
            float(item["pairwise_perturbation_survival_rate"])
            for item in metadata
        ),
        "integer_blocks_path": str(integer_path),
        "integer_blocks_sha256": _sha256_array(stack),
        "configuration": _configuration(args),
        "source_sha256": {
            str(path.resolve()): _sha256_file(path) for path in SOURCE_FILES
        },
    }
    _write_json(destination / "preflight.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--steps-this-invocation", type=int, default=1)
    parser.add_argument("--perturbations", type=int, default=104)
    parser.add_argument("--sample-number", type=int, default=1000)
    parser.add_argument("--reference-spins", type=int, default=4)
    parser.add_argument(
        "--synchronization-penalty", type=float, default=1.984375
    )
    parser.add_argument("--unary-scale", type=float, default=1.0)
    parser.add_argument("--pairwise-scale", type=float, default=0.0)
    parser.add_argument(
        "--quantization-scale-ceiling", type=float, default=128.0
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--l2", type=float, default=0.0)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--parameter-clip", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--maximum-remote-tasks", type=int, default=260)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--preflight-output", type=Path)
    parser.add_argument("--confirm-remote", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=3.0)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--max-network-attempts", type=int, default=20)
    parser.add_argument("--kaiwu-project-no")
    parser.add_argument(
        "--wandb-mode",
        choices=("disabled", "online", "offline"),
        default="disabled",
    )
    parser.add_argument("--wandb-project", default="nqueens-cim")
    parser.add_argument("--wandb-entity")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.data = args.data.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if re.fullmatch(r"[A-Za-z0-9_-]{1,48}", args.run_id) is None:
        raise SystemExit("run-id must contain 1..48 letters, digits, '_' or '-'")
    if args.n < 4 or args.n * args.n + args.reference_spins > 550:
        raise SystemExit("board/reference configuration does not fit the 550-spin CIM")
    if args.preflight_only != (args.preflight_output is not None):
        raise SystemExit("--preflight-only and --preflight-output must be used together")
    if not args.preflight_only and not args.confirm_remote:
        raise SystemExit("pass --confirm-remote only after reviewing preflight and task budget")
    if args.steps < 1 or args.steps_this_invocation < 1 or args.perturbations < 1:
        raise SystemExit("steps and perturbations must be positive")
    if args.maximum_remote_tasks < 1:
        raise SystemExit("maximum-remote-tasks must be positive")
    if not args.wandb_project.strip():
        raise SystemExit("wandb-project must not be empty")
    positives = _load_data(args.data, args.n)
    config = _training_config(args)
    configuration = _configuration(args)
    required_budget = int(configuration["budget"]["planned_tasks"])
    if required_budget > args.maximum_remote_tasks:
        raise SystemExit(
            f"planned training needs {required_budget} tasks, above explicit "
            f"maximum-remote-tasks={args.maximum_remote_tasks}"
        )

    manifest_path = args.output / "run_manifest.json"
    current_sources = {
        str(path.resolve()): _sha256_file(path) for path in SOURCE_FILES
    }
    if args.resume:
        if not manifest_path.is_file():
            raise SystemExit("--resume requires an existing run_manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("run_id") != args.run_id:
            raise SystemExit("run-id differs from the saved manifest")
        if manifest.get("configuration") != configuration:
            raise SystemExit("resume configuration differs from the saved manifest")
        if manifest.get("data_sha256") != _sha256_file(args.data):
            raise SystemExit("resume dataset hash mismatch")
        if manifest.get("source_sha256") != current_sources:
            raise SystemExit("source files changed since training began")
    else:
        if not args.preflight_only and args.output.exists() and any(args.output.iterdir()):
            raise SystemExit("refusing to mix a new run into a nonempty output")
        manifest = {
            "schema": "nqueens-real-cim-training-v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": args.run_id,
            "data": str(args.data),
            "data_sha256": _sha256_file(args.data),
            "positive_solutions": int(len(positives)),
            "positive_solutions_sha256": _sha256_array(positives),
            "configuration": configuration,
            "negative_phase": {
                "estimator": "one-winner-perturb-and-map",
                "one_winner_per_independent_perturbation": True,
                "nqueens_oracle_filtering": False,
                "gibbs_correction": False,
                "local_repair": False,
                "integer_map_selection": "first-absolute-minimum-returned-row",
            },
            "tracking": configuration["tracking"],
            "source_sha256": current_sources,
        }
    if args.preflight_only:
        return _preflight(args, positives, config)

    args.output.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        _write_json(manifest_path, manifest)
    wandb_run, metric_logger = _init_wandb(args, configuration)
    backend = KaiwuBackend(
        checkpoint_dir=args.output / "kaiwu_checkpoints",
        poll_seconds=args.poll_seconds,
        timeout_seconds=args.timeout_seconds,
        max_attempts=args.max_network_attempts,
        project_no=args.kaiwu_project_no,
    )
    sampler = _sampler(args, backend)
    model = BinaryBM(args.n)
    try:
        result = train(
            model,
            positives,
            sampler,
            args.output,
            config,
            resume=args.resume,
            max_steps_this_invocation=args.steps_this_invocation,
            metadata={
                "run_id": args.run_id,
                "manifest": str(manifest_path),
                "data_sha256": manifest["data_sha256"],
                "tracking": configuration["tracking"],
            },
            metric_logger=metric_logger,
        )
    except BaseException:
        if metric_logger is not None:
            metric_logger.finish()
        if wandb_run is not None:
            wandb_run.finish(exit_code=1)
        raise
    if metric_logger is not None:
        metric_logger.finish()
    if wandb_run is not None:
        wandb_run.summary["completed_steps"] = len(result.history)
        wandb_run.summary["configured_steps"] = args.steps
        wandb_run.summary["remote_tasks_used"] = sampler.remote_tasks_used
        wandb_run.summary["training_complete"] = result.complete
        wandb_run.finish(exit_code=0)
    print(
        json.dumps(
            {
                "status": "complete" if result.complete else "checkpointed",
                "completed_steps": len(result.history),
                "configured_steps": args.steps,
                "remote_tasks_used": sampler.remote_tasks_used,
                "output": str(args.output),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

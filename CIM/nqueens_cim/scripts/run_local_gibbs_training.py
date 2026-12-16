#!/usr/bin/env python3
"""Train the N-Queens binary BM with a local persistent Gibbs negative phase."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import torch

from nqueens_cim.energy import BinaryBM
from nqueens_cim.gibbs_sampling import LocalGibbsSampler
from nqueens_cim.problem import is_valid_board
from nqueens_cim.training import TrainingConfig, flatten_numeric_metrics, train


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    PROJECT_ROOT / "scripts" / "run_local_gibbs_training.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "problem.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "energy.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "gibbs_sampling.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "training.py",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _load_data(path: Path, n: int) -> np.ndarray:
    with np.load(path, allow_pickle=False) as payload:
        solutions = np.asarray(payload["solutions"], dtype=np.int8)
        stored_n = int(np.asarray(payload["n"]).item())
    if stored_n != n or solutions.ndim != 2 or solutions.shape[1] != n * n:
        raise ValueError("dataset board size does not match --n")
    if not all(is_valid_board(board, n) for board in solutions):
        raise ValueError("dataset contains an invalid positive board")
    if len(np.unique(solutions, axis=0)) != len(solutions):
        raise ValueError("dataset contains duplicate positive boards")
    return solutions


class WandbMetricLogger:
    """Checkpoint-aware W&B logger with a local committed-step cursor."""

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
                raise RuntimeError("W&B cursor belongs to another run")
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
                metrics = dict(self.pending[step])
                metrics["train/step"] = step
                self.run.log(metrics, step=step)
            except Exception as error:  # Local checkpoint remains authoritative.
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


def _configuration(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "n": args.n,
        "training": {
            "steps": args.steps,
            "temperature": args.temperature,
            "learning_rate": args.learning_rate,
            "l2": args.l2,
            "gradient_clip": args.gradient_clip,
            "parameter_clip": args.parameter_clip,
            "seed": args.seed,
        },
        "sampler": {
            "type": "persistent-single-site-gibbs",
            "chains": args.chains,
            "initial_burn_in_sweeps": args.initial_burn_in_sweeps,
            "adaptation_sweeps": args.adaptation_sweeps,
            "samples_per_chain": args.samples_per_chain,
            "thinning_sweeps": args.thinning_sweeps,
            "random_scan": True,
            "samples_per_step": args.chains * args.samples_per_chain,
            "gumbel_perturbation": False,
            "integer_quantization": False,
            "nqueens_oracle_filtering": False,
        },
        "tracking": {
            "backend": "wandb" if args.wandb_mode != "disabled" else "disabled",
            "mode": args.wandb_mode,
            "project": args.wandb_project,
            "entity": args.wandb_entity,
            "run_id": args.run_id,
        },
        "execution": {"steps_this_invocation": args.steps_this_invocation},
    }


def _init_wandb(
    args: argparse.Namespace,
    configuration: dict[str, Any],
) -> tuple[Any | None, WandbMetricLogger | None]:
    if args.wandb_mode == "disabled":
        return None, None
    if args.wandb_mode == "online" and not os.environ.get("WANDB_API_KEY"):
        raise SystemExit("WANDB_API_KEY is required for online W&B logging")
    try:
        import wandb
    except ModuleNotFoundError as error:
        raise SystemExit("wandb is not installed in the selected Python environment") from error
    args.output.mkdir(parents=True, exist_ok=True)
    wandb_dir = args.output.parent / "_wandb" / args.run_id
    wandb_dir.mkdir(parents=True, exist_ok=True)
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        id=args.run_id,
        name=args.run_id,
        resume="allow",
        mode=args.wandb_mode,
        dir=str(wandb_dir),
        config=configuration,
        tags=["nqueens", f"n{args.n}", "local-gibbs", "negative-phase"],
        save_code=False,
        settings=wandb.Settings(disable_git=True),
    )
    if run is None:
        raise RuntimeError("wandb.init returned no run")
    run.define_metric("train/step")
    run.define_metric("*", step_metric="train/step")
    logger = WandbMetricLogger(run, args.output, args.run_id)
    logger.replay_checkpoint_history(args.output / "checkpoints" / "latest.pt")
    _write_json(
        args.output / "wandb_run.json",
        {
            "mode": args.wandb_mode,
            "project": args.wandb_project,
            "entity": args.wandb_entity,
            "sdk_version": getattr(wandb, "__version__", None),
            "run_id": args.run_id,
            "name": args.run_id,
            "sdk_dir": str(wandb_dir.resolve()),
            "url": getattr(run, "url", None) if args.wandb_mode == "online" else None,
        },
    )
    return run, logger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--steps-this-invocation", type=int, default=20)
    parser.add_argument("--chains", type=int, default=15)
    parser.add_argument("--initial-burn-in-sweeps", type=int, default=1000)
    parser.add_argument("--adaptation-sweeps", type=int, default=100)
    parser.add_argument("--samples-per-chain", type=int, default=2000)
    parser.add_argument("--thinning-sweeps", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--l2", type=float, default=0.0)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--parameter-clip", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--wandb-mode", choices=("disabled", "online", "offline"), default="disabled"
    )
    parser.add_argument("--wandb-project", default="CIM-NP")
    parser.add_argument("--wandb-entity")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.data = args.data.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.run_id) is None:
        raise SystemExit("run-id must contain 1..64 letters, digits, '_' or '-'")
    if args.n < 4 or args.steps < 1 or args.steps_this_invocation < 1:
        raise SystemExit("n, steps, and steps-this-invocation must be positive")
    positives = _load_data(args.data, args.n)
    configuration = _configuration(args)
    source_sha256 = {
        str(path.resolve()): _sha256_file(path) for path in SOURCE_FILES
    }
    immutable = {
        "schema": "nqueens-local-persistent-gibbs-training-v1",
        "run_id": args.run_id,
        "data": str(args.data),
        "data_sha256": _sha256_file(args.data),
        "positive_solutions": int(len(positives)),
        "configuration": configuration,
        "negative_phase": {
            "estimator": "persistent-single-site-gibbs",
            "all_samples_retained": True,
            "duplicates_preserved": True,
            "gumbel_perturbation": False,
            "integer_quantization": False,
            "nqueens_oracle_filtering": False,
            "local_repair": False,
        },
        "source_sha256": source_sha256,
    }
    manifest_path = args.output / "run_manifest.json"
    if args.resume:
        if not manifest_path.is_file():
            raise SystemExit("--resume requires an existing run_manifest.json")
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        saved_immutable = {k: v for k, v in saved.items() if k != "created_utc"}
        if saved_immutable != immutable:
            raise SystemExit("saved local-Gibbs manifest differs from this command")
    else:
        entries = sorted(path.name for path in args.output.iterdir()) if args.output.exists() else []
        if entries:
            # Permit a clean retry if W&B failed after the immutable manifest
            # was committed but before the initial training checkpoint existed.
            if entries not in (["run_manifest.json"], ["run_manifest.json", "wandb_run.json"]):
                raise SystemExit("refusing to start a new run in a nonempty output directory")
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            saved_immutable = {k: v for k, v in saved.items() if k != "created_utc"}
            if saved_immutable != immutable:
                raise SystemExit("saved local-Gibbs manifest differs from this command")
        else:
            args.output.mkdir(parents=True, exist_ok=True)
            _write_json(
                manifest_path,
                {"created_utc": datetime.now(timezone.utc).isoformat(), **immutable},
            )

    config = TrainingConfig(
        steps=args.steps,
        perturbations_per_step=args.chains,
        temperature=args.temperature,
        learning_rate=args.learning_rate,
        l2=args.l2,
        gradient_clip=args.gradient_clip,
        parameter_clip=args.parameter_clip,
        seed=args.seed,
    )
    sampler = LocalGibbsSampler(
        chains=args.chains,
        initial_burn_in_sweeps=args.initial_burn_in_sweeps,
        adaptation_sweeps=args.adaptation_sweeps,
        samples_per_chain=args.samples_per_chain,
        thinning_sweeps=args.thinning_sweeps,
    )
    wandb_run, metric_logger = _init_wandb(args, configuration)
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
                "data_sha256": immutable["data_sha256"],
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
        wandb_run.summary["training_complete"] = result.complete
        wandb_run.finish(exit_code=0)
    print(
        json.dumps(
            {
                "status": "complete" if result.complete else "checkpointed",
                "completed_steps": len(result.history),
                "configured_steps": args.steps,
                "negative_samples_per_step": args.chains * args.samples_per_chain,
                "remote_tasks_used": 0,
                "output": str(args.output),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

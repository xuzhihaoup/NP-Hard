#!/usr/bin/env python3
"""Preflight or run N-Queens binary BM training on a real 550/1000-spin CIM."""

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
                metrics = dict(self.pending[step])
                metrics["train/step"] = step
                self.run.log(metrics, step=step)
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
        max_physical_spins=args.cim_max_spins,
        requested_device_profile=f"spqc-{args.cim_max_spins}",
        task_mode="sampling",
        candidate_policy=args.candidate_policy,
        maximum_remote_tasks=args.maximum_remote_tasks,
    )


def _configuration(args: argparse.Namespace) -> dict:
    physical = args.n * args.n + args.reference_spins
    blocks_per_task = args.cim_max_spins // physical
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
            "max_physical_spins": args.cim_max_spins,
            "requested_device_profile": f"spqc-{args.cim_max_spins}",
            "candidate_policy": args.candidate_policy,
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
        "execution": {
            "steps_this_invocation": args.steps_this_invocation,
            "poll_seconds": args.poll_seconds,
            "timeout_seconds": args.timeout_seconds,
            "max_network_attempts": args.max_network_attempts,
            "kaiwu_project_no": args.kaiwu_project_no,
        },
    }


def _validate_wandb_setup(args: argparse.Namespace) -> None:
    if args.wandb_mode == "disabled":
        return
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


def _clear_proxy_environment_for_kaiwu() -> None:
    """Keep W&B's spawned service proxied, then run Kaiwu without proxies."""

    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        os.environ.pop(name, None)


def _init_wandb(
    args: argparse.Namespace,
    configuration: dict,
) -> tuple[Any | None, WandbMetricLogger | None]:
    if args.wandb_mode == "disabled":
        return None, None
    _validate_wandb_setup(args)
    import wandb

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
        tags=["nqueens", f"n{args.n}", "real-cim", "negative-phase"],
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
            "url": (
                getattr(run, "url", None)
                if args.wandb_mode == "online"
                else None
            ),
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
    blocks_per_task = args.cim_max_spins // physical
    payload = {
        "status": "passed-no-remote-submission",
        "remote_tasks_submitted": 0,
        "run_id_to_reuse": args.run_id,
        "resume": bool(args.resume),
        "next_step": next_step,
        "checkpoint_sha256": checkpoint_sha256,
        "data_path": str(args.data),
        "data_sha256": _sha256_file(args.data),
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
        "integer_blocks_file_sha256": _sha256_file(integer_path),
        "configuration": _configuration(args),
        "source_sha256": {
            str(path.resolve()): _sha256_file(path) for path in SOURCE_FILES
        },
    }
    _write_json(destination / "preflight.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _read_json_object(path: Path, description: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise SystemExit(f"could not read {description}: {path}: {error}") from error
    if not isinstance(payload, dict):
        raise SystemExit(f"{description} must contain one JSON object")
    return payload


def _validate_reviewed_preflight(
    args: argparse.Namespace,
    positives: np.ndarray,
    configuration: dict[str, Any],
    current_sources: dict[str, str],
) -> dict[str, Any]:
    """Revalidate every immutable part of the reviewed no-submit plan.

    This gate deliberately recompiles nothing and performs no network action.
    It verifies the reviewed JSON and its exact NPZ evidence against the current
    command, dataset, and source tree before W&B or the Kaiwu backend exists.
    """

    if args.reviewed_preflight is None:
        raise SystemExit(
            "a real-CIM run requires --reviewed-preflight pointing to the "
            "reviewed preflight.json"
        )
    plan_path = args.reviewed_preflight.expanduser().resolve()
    if not plan_path.is_file():
        raise SystemExit(f"reviewed preflight does not exist: {plan_path}")
    payload = _read_json_object(plan_path, "reviewed preflight")

    def require_equal(key: str, expected: Any) -> None:
        if payload.get(key) != expected:
            raise SystemExit(
                f"reviewed preflight mismatch for {key}: expected {expected!r}"
            )

    require_equal("status", "passed-no-remote-submission")
    require_equal("remote_tasks_submitted", 0)
    require_equal("run_id_to_reuse", args.run_id)
    # A reviewed start plan remains the immutable contract for every resume.
    # It must not itself have depended on a mutable training checkpoint.
    require_equal("resume", False)
    require_equal("next_step", 0)
    require_equal("checkpoint_sha256", None)
    require_equal("data_path", str(args.data))
    require_equal("data_sha256", _sha256_file(args.data))
    require_equal("positive_solutions", int(len(positives)))
    require_equal("positive_solutions_sha256", _sha256_array(positives))
    require_equal("configuration", configuration)
    require_equal("source_sha256", current_sources)

    budget = configuration["budget"]
    sampler_config = configuration["sampler"]
    require_equal("logical_spins_per_block", int(budget["logical_spins_per_block"]))
    require_equal("reference_spins_per_block", int(sampler_config["reference_spins"]))
    require_equal("physical_spins_per_block", int(budget["physical_spins_per_block"]))
    require_equal("blocks_per_task", int(budget["blocks_per_task"]))
    require_equal("planned_tasks_for_next_step", int(budget["tasks_per_step"]))
    require_equal("perturbations", int(args.perturbations))
    require_equal(
        "quantization_scale_ceiling", float(args.quantization_scale_ceiling)
    )
    planned_tasks = int(budget["planned_tasks"])
    if planned_tasks < 1 or planned_tasks > int(args.maximum_remote_tasks):
        raise SystemExit("reviewed preflight task budget is invalid or exceeds the cap")
    if planned_tasks != int(budget["tasks_per_step"]) * int(args.steps):
        raise SystemExit("reviewed preflight task budget is internally inconsistent")

    declared_integer_path = payload.get("integer_blocks_path")
    if not isinstance(declared_integer_path, str) or not declared_integer_path:
        raise SystemExit("reviewed preflight omits integer_blocks_path")
    integer_path = Path(declared_integer_path).expanduser()
    if not integer_path.is_absolute():
        integer_path = plan_path.parent / integer_path
    integer_path = integer_path.resolve()
    expected_integer_path = (plan_path.parent / "integer_blocks.npz").resolve()
    if integer_path != expected_integer_path:
        raise SystemExit(
            "reviewed preflight integer_blocks_path does not name its sibling "
            "integer_blocks.npz"
        )
    if not integer_path.is_file():
        raise SystemExit(f"reviewed integer block archive does not exist: {integer_path}")
    integer_file_hash = _sha256_file(integer_path)
    require_equal("integer_blocks_file_sha256", integer_file_hash)
    try:
        with np.load(integer_path, allow_pickle=False) as archive:
            if archive.files != ["integer_blocks"]:
                raise SystemExit(
                    "reviewed integer block archive must contain only integer_blocks"
                )
            integer_blocks = np.asarray(archive["integer_blocks"])
    except (OSError, ValueError) as error:
        raise SystemExit(
            f"could not read reviewed integer block archive: {error}"
        ) from error

    physical = int(budget["physical_spins_per_block"])
    expected_shape = (int(args.perturbations), physical, physical)
    if integer_blocks.shape != expected_shape:
        raise SystemExit(
            "reviewed integer blocks have shape "
            f"{integer_blocks.shape}, expected {expected_shape}"
        )
    # The shared quantizer stores the signed-int8 domain in int16 so -128 can
    # be handled without arithmetic wraparound during packing/diagnostics.
    if integer_blocks.dtype != np.int16:
        raise SystemExit("reviewed integer blocks must use the int16 carrier")
    if integer_blocks.min() < -128 or integer_blocks.max() > 127:
        raise SystemExit("reviewed integer blocks exceed the signed-int8 domain")
    if not np.array_equal(integer_blocks, integer_blocks.swapaxes(1, 2)):
        raise SystemExit("reviewed integer blocks are not symmetric")
    if np.any(np.diagonal(integer_blocks, axis1=1, axis2=2) != 0):
        raise SystemExit("reviewed integer blocks have nonzero diagonal entries")
    integer_array_hash = _sha256_array(integer_blocks)
    require_equal("integer_blocks_sha256", integer_array_hash)
    require_equal("integer_minimum", int(integer_blocks.min()))
    require_equal("integer_maximum", int(integer_blocks.max()))
    common_scale = payload.get("common_quantization_scale")
    if (
        not isinstance(common_scale, (int, float))
        or isinstance(common_scale, bool)
        or not math.isfinite(float(common_scale))
        or not 0.0 < float(common_scale) <= args.quantization_scale_ceiling
    ):
        raise SystemExit("reviewed preflight common quantization scale is invalid")
    if payload.get("exact_zero_to_nonzero") != 0:
        raise SystemExit("reviewed preflight reports a zero-preservation violation")

    return {
        "schema": "nqueens-reviewed-preflight-binding-v1",
        "path": str(plan_path),
        "preflight_sha256": _sha256_file(plan_path),
        "integer_blocks_path": str(integer_path),
        "integer_blocks_file_sha256": integer_file_hash,
        "integer_blocks_array_sha256": integer_array_hash,
        "planned_tasks": planned_tasks,
    }


def _build_manifest(
    args: argparse.Namespace,
    positives: np.ndarray,
    configuration: dict[str, Any],
    current_sources: dict[str, str],
    reviewed_preflight: dict[str, Any],
) -> dict[str, Any]:
    if args.candidate_policy in {
        "all_returned",
        "deduplicated_all_returned",
    }:
        deduplicated = args.candidate_policy == "deduplicated_all_returned"
        negative_phase = {
            "estimator": (
                "factor-perturbed-per-block-deduplicated-support"
                if deduplicated
                else "factor-perturbed-all-returned-frequency"
            ),
            "one_winner_per_independent_perturbation": False,
            "all_reference_aligned_rows_retained": not deduplicated,
            "all_reference_aligned_unique_states_retained": True,
            "duplicates_preserved": not deduplicated,
            "duplicates_removed_within_perturbation": deduplicated,
            "equal_total_weight_per_perturbation": deduplicated,
            "equal_weight_within_each_deduplicated_support": deduplicated,
            "reference_misaligned_rows_rejected": True,
            "nqueens_oracle_filtering": False,
            "gibbs_correction": False,
            "local_repair": False,
            "integer_map_selection": None,
        }
    else:
        negative_phase = {
            "estimator": "one-winner-perturb-and-map",
            "one_winner_per_independent_perturbation": True,
            "nqueens_oracle_filtering": False,
            "gibbs_correction": False,
            "local_repair": False,
            "integer_map_selection": "first-absolute-minimum-returned-row",
        }
    return {
        "schema": "nqueens-real-cim-training-v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": args.run_id,
        "data": str(args.data),
        "data_sha256": _sha256_file(args.data),
        "positive_solutions": int(len(positives)),
        "positive_solutions_sha256": _sha256_array(positives),
        "configuration": configuration,
        "negative_phase": negative_phase,
        "tracking": configuration["tracking"],
        "source_sha256": current_sources,
        "reviewed_preflight": reviewed_preflight,
    }


def _validate_saved_manifest(
    saved: dict[str, Any], expected: dict[str, Any]
) -> None:
    """Require an exact immutable manifest match, ignoring only its timestamp."""

    if set(saved) != set(expected):
        raise SystemExit("saved manifest fields differ from the reviewed run")
    timestamp = saved.get("created_utc")
    if not isinstance(timestamp, str):
        raise SystemExit("saved manifest has no valid creation timestamp")
    try:
        parsed = datetime.fromisoformat(timestamp)
    except ValueError as error:
        raise SystemExit("saved manifest creation timestamp is invalid") from error
    if parsed.tzinfo is None:
        raise SystemExit("saved manifest creation timestamp must be timezone-aware")
    saved_immutable = {key: value for key, value in saved.items() if key != "created_utc"}
    expected_immutable = {
        key: value for key, value in expected.items() if key != "created_utc"
    }
    if saved_immutable != expected_immutable:
        raise SystemExit("saved manifest differs from the reviewed run contract")


def _load_manifest_only_retry(
    output: Path, expected: dict[str, Any]
) -> dict[str, Any]:
    """Permit a pre-checkpoint retry after a failed W&B initialization."""

    entries = sorted(path.name for path in output.iterdir())
    allowed = (
        ["run_manifest.json"],
        ["run_manifest.json", "wandb_run.json"],
    )
    if entries not in allowed:
        raise SystemExit("refusing to mix a new run into a nonempty output")
    manifest = _read_json_object(output / "run_manifest.json", "saved manifest")
    _validate_saved_manifest(manifest, expected)
    if "wandb_run.json" in entries:
        record = _read_json_object(output / "wandb_run.json", "saved W&B run")
        tracking = expected.get("configuration", {}).get("tracking", {})
        expected_values = {
            "mode": tracking.get("mode"),
            "project": tracking.get("project"),
            "entity": tracking.get("entity"),
            "run_id": tracking.get("run_id"),
            "name": tracking.get("run_id"),
            "sdk_dir": str(
                (output.parent / "_wandb" / str(tracking.get("run_id"))).resolve()
            ),
        }
        if any(record.get(key) != value for key, value in expected_values.items()):
            raise SystemExit("saved W&B run differs from the reviewed run")
        if not set(record) <= {*expected_values, "sdk_version", "url"}:
            raise SystemExit("saved W&B run contains unexpected fields")
    return manifest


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
    parser.add_argument(
        "--candidate-policy",
        choices=(
            "blockwise_map",
            "all_returned",
            "deduplicated_all_returned",
        ),
        default="blockwise_map",
        help=(
            "blockwise_map keeps one perturbed integer minimum per block; "
            "all_returned keeps every reference-aligned row with duplicates; "
            "deduplicated_all_returned keeps each distinct aligned state once "
            "per perturbation and weights perturbations equally"
        ),
    )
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
    parser.add_argument(
        "--cim-max-spins",
        type=int,
        choices=(550, 1000),
        default=550,
        help="CIM capacity; determines the spqc-550/spqc-1000 profile",
    )
    parser.add_argument("--maximum-remote-tasks", type=int, default=260)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--preflight-output", type=Path)
    parser.add_argument(
        "--reviewed-preflight",
        type=Path,
        help=(
            "reviewed preflight.json; mandatory for every real-CIM run and "
            "strictly revalidated before W&B or backend initialization"
        ),
    )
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
    parser.add_argument("--wandb-project", default="CIM-NP")
    parser.add_argument("--wandb-entity")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.data = args.data.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if re.fullmatch(r"[A-Za-z0-9_-]{1,48}", args.run_id) is None:
        raise SystemExit("run-id must contain 1..48 letters, digits, '_' or '-'")
    if args.n < 4 or args.n * args.n + args.reference_spins > args.cim_max_spins:
        raise SystemExit(
            "board/reference configuration does not fit the selected CIM"
        )
    if args.preflight_only != (args.preflight_output is not None):
        raise SystemExit("--preflight-only and --preflight-output must be used together")
    if args.preflight_only and args.reviewed_preflight is not None:
        raise SystemExit("--reviewed-preflight is only valid for a real-CIM run")
    if not args.preflight_only and not args.confirm_remote:
        raise SystemExit("pass --confirm-remote only after reviewing preflight and task budget")
    if not args.preflight_only and args.reviewed_preflight is None:
        raise SystemExit(
            "a real-CIM run requires --reviewed-preflight pointing to the "
            "reviewed preflight.json"
        )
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
    if args.preflight_only:
        return _preflight(args, positives, config)

    # This entire contract is checked before importing/initializing W&B and
    # before constructing any object capable of submitting a remote task.
    reviewed_preflight = _validate_reviewed_preflight(
        args,
        positives,
        configuration,
        current_sources,
    )
    _validate_wandb_setup(args)
    expected_manifest = _build_manifest(
        args,
        positives,
        configuration,
        current_sources,
        reviewed_preflight,
    )
    write_manifest = False
    if args.resume:
        if not manifest_path.is_file():
            raise SystemExit("--resume requires an existing run_manifest.json")
        checkpoint = args.output / "checkpoints" / "latest.pt"
        if not checkpoint.is_file():
            raise SystemExit("--resume requires an existing latest.pt checkpoint")
        manifest = _read_json_object(manifest_path, "saved manifest")
        _validate_saved_manifest(manifest, expected_manifest)
    elif args.output.exists() and any(args.output.iterdir()):
        # A failed W&B initialization may happen after the manifest's atomic
        # write but before any checkpoint.  Permit exactly that state, after a
        # complete manifest/preflight revalidation, without pretending it is a
        # training resume.
        manifest = _load_manifest_only_retry(args.output, expected_manifest)
    else:
        manifest = expected_manifest
        write_manifest = True

    args.output.mkdir(parents=True, exist_ok=True)
    if write_manifest:
        _write_json(manifest_path, manifest)
    wandb_run, metric_logger = _init_wandb(args, configuration)
    # W&B core is already running with the proxy environment inherited at
    # init.  Kaiwu must use the direct network path used by prior real runs.
    _clear_proxy_environment_for_kaiwu()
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
                "reviewed_preflight_sha256": reviewed_preflight[
                    "preflight_sha256"
                ],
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

#!/usr/bin/env python3
"""Run an explicitly budgeted real-Kaiwu negative-phase fine-tuning smoke."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from cram4x4_cim.energy import CRAM4x4
from cram4x4_cim.kaiwu_backend import KaiwuBackend, KaiwuPerturbAndMapSampler
from cram4x4_cim.sudoku import enumerate_solutions
from cram4x4_cim.training import (
    MLTrainingConfig,
    fit_maximum_likelihood,
    save_training_run,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-remote", action="store_true")
    parser.add_argument(
        "--input", type=Path, default=Path("outputs/train-gibbs-final/model.pt")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/train-cim-real-finetune-smoke")
    )
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--negative-samples", type=int, default=32)
    parser.add_argument("--max-remote-tasks", type=int, default=8)
    args = parser.parse_args()
    if not args.confirm_remote:
        parser.error("pass --confirm-remote after reviewing the task budget")
    if args.steps < 1 or args.negative_samples < 1 or args.max_remote_tasks < 1:
        parser.error("steps, negative-samples, and max-remote-tasks must be positive")
    minimum_tasks = args.steps * math.ceil(args.negative_samples / (8 * 2000))
    if minimum_tasks > args.max_remote_tasks:
        parser.error(
            f"at least {minimum_tasks} tasks are required for 65-spin blocks, "
            f"above --max-remote-tasks={args.max_remote_tasks}"
        )

    payload = torch.load(args.input, map_location="cpu", weights_only=True)
    model = CRAM4x4()
    with torch.no_grad():
        model.K.copy_(payload["K"])
        model.B.copy_(payload["B"])

    backend = KaiwuBackend(
        checkpoint_dir=args.output / "kaiwu_checkpoints",
        poll_seconds=5.0,
        timeout_seconds=1_800.0,
        max_attempts=5,
    )
    sampler = KaiwuPerturbAndMapSampler(
        backend=backend,
        onehot_penalty=4.0,
        matrix_scale=16.0,
        unary_scale=0.2,
        pairwise_scale=0.9,
        inner_sample_number=2000,
        candidate_policy="all_returned",
        fill_device_capacity=True,
        maximum_submission_factor=3,
        maximum_remote_tasks=args.max_remote_tasks,
        maximum_quantization_resamples=20,
        canonicalize_gauge=True,
        task_prefix="cram4x4_real_finetune",
    )
    config = MLTrainingConfig(
        steps=args.steps,
        negative_samples=args.negative_samples,
        temperature=1.0,
        learning_rate=0.005,
        l2=1e-3,
        gradient_clip=10.0,
        parameter_clip=8.0,
        seed=2718,
    )
    result = fit_maximum_likelihood(
        model,
        enumerate_solutions(),
        sampler,
        config,
        checkpoint_dir=args.output / "checkpoints",
    )
    checkpoint, report = save_training_run(
        args.output,
        model,
        config,
        result,
        sampler_name="kaiwu-real-factor-perturbed-all-returned-finetune",
    )
    summary = {
        "checkpoint": str(checkpoint),
        "report": str(report),
        "input_checkpoint": str(args.input),
        "evidence": "real-cim",
        "real_cim": True,
        "steps": args.steps,
        "negative_samples": args.negative_samples,
        "maximum_remote_tasks": args.max_remote_tasks,
        "remote_tasks_used": sampler.remote_tasks_used,
        "seconds": result.seconds,
        "last": result.history[-1],
    }
    summary_path = args.output / "run_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

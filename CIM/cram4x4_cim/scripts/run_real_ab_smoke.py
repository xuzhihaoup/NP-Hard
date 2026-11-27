#!/usr/bin/env python3
"""Evaluate one unique puzzle with Focused Gibbs and real Kaiwu CIM sampling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cram4x4_cim.energy import CRAM4x4
from cram4x4_cim.experiment import run_ab_evaluation_and_write
from cram4x4_cim.focused_search import FocusedGibbsConfig
from cram4x4_cim.kaiwu_backend import KaiwuBackend, KaiwuPerturbAndMapSampler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-remote", action="store_true")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/train-cim-real-finetune-smoke/model.pt"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/final_ab_real_smoke")
    )
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--puzzles", type=int, default=4)
    parser.add_argument("--max-remote-tasks", type=int, default=4)
    args = parser.parse_args()
    if not args.confirm_remote:
        parser.error("pass --confirm-remote after reviewing the task budget")
    if args.puzzles < 1 or args.samples < 1:
        parser.error("puzzles and samples must be positive")
    minimum_tasks = args.puzzles * ((args.samples + 15) // 16)
    if minimum_tasks > args.max_remote_tasks:
        parser.error(
            f"at least {minimum_tasks} tasks are required for this 8-clue suite, "
            f"above --max-remote-tasks={args.max_remote_tasks}"
        )

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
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
        inner_sample_number=10,
        maximum_submission_factor=3,
        maximum_remote_tasks=args.max_remote_tasks,
        task_prefix="cram4x4_real_ab_smoke",
    )
    bundle, paths = run_ab_evaluation_and_write(
        model.to_categorical(),
        sampler,
        args.output,
        title="4×4 CRAM A/B 真机 Smoke 报告",
        b_backend="Kaiwu SPQC-550 Sampling",
        b_evidence="real-cim",
        puzzle_count=args.puzzles,
        target_clues=8,
        suite_seed=20261127,
        evaluation_seed=1200,
        focused_config=FocusedGibbsConfig(chains=8, max_moves=20_000),
        b_samples=args.samples,
        b_temperature=0.2,
        context={
            "training_provenance": {
                "checkpoint": str(args.checkpoint),
                "software_gibbs_pretraining_steps": 80,
                "real_cim_finetune_steps": 1,
                "real_cim_finetune_negative_samples": 32,
            },
            "remote_budget": {
                "maximum_remote_tasks": args.max_remote_tasks,
                "task_count_is_recorded_in_each_sampler_diagnostic": True,
            },
        },
        notes=(
            "This is a one-puzzle real-hardware smoke, not a statistically powered benchmark.",
            "The factor-perturb-and-MAP distribution remains uncalibrated at production sample sizes.",
        ),
        raise_errors=True,
    )
    summary = {
        "evidence": "real-cim",
        "real_cim": True,
        "paths": {name: str(path) for name, path in paths.items()},
        "remote_tasks_used": sampler.remote_tasks_used,
        "summaries": [run.summary() for run in bundle.runs],
    }
    (args.output / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

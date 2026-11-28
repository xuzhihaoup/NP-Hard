#!/usr/bin/env python3
"""Exercise ML updates through the CIM integer-matrix path using a CPU simulator.

This is an integration experiment only.  It is not Kaiwu/CIM hardware training
and the resulting checkpoint must retain the ``cim-simulator`` provenance tag.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from cram4x4_cim.energy import CRAM4x4
from cram4x4_cim.kaiwu_backend import KaiwuPerturbAndMapSampler
from cram4x4_cim.simulator import SimulatedAnnealingCIMBackend
from cram4x4_cim.sudoku import enumerate_solutions
from cram4x4_cim.training import (
    MLTrainingConfig,
    fit_maximum_likelihood,
    save_training_run,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("outputs/train-gibbs-final/model.pt")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/train-cim-simulator-finetune")
    )
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--negative-samples", type=int, default=64)
    args = parser.parse_args()

    payload = torch.load(args.input, map_location="cpu", weights_only=True)
    model = CRAM4x4()
    with torch.no_grad():
        model.K.copy_(payload["K"])
        model.B.copy_(payload["B"])

    backend = SimulatedAnnealingCIMBackend(
        seed=404,
        sweeps=60,
        greedy_sweeps=16,
    )
    sampler = KaiwuPerturbAndMapSampler(
        backend=backend,
        onehot_penalty=4.0,
        matrix_scale=16.0,
        unary_scale=0.2,
        pairwise_scale=0.9,
        inner_sample_number=10,
        candidate_policy="all_returned",
        fill_device_capacity=True,
        maximum_submission_factor=3,
        maximum_remote_tasks=max(128, args.steps * args.negative_samples),
        task_prefix="cram4x4_sim_finetune",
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
        sampler_name="cim-simulator-factor-perturbed-all-returned-finetune",
    )
    print(
        {
            "checkpoint": str(checkpoint),
            "report": str(report),
            "steps": args.steps,
            "seconds": result.seconds,
            "last": result.history[-1],
            "real_cim": False,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

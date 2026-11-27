#!/usr/bin/env python3
"""Compare exact toy Boltzmann sampling with the local CIM-interface simulator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cram4x4_cim.kaiwu_backend import KaiwuPerturbAndMapSampler
from cram4x4_cim.sampling import ExactCategoricalSampler
from cram4x4_cim.simulator import SimulatedAnnealingCIMBackend
from cram4x4_cim.toy_calibration import calibrate_toy_sampler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/toy_calibration_simulator.json"),
    )
    parser.add_argument("--samples", type=int, default=5_000)
    parser.add_argument("--exact-samples", type=int, default=100_000)
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--sa-sweeps", type=int, default=40)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = []
    for index, temperature in enumerate(args.temperatures):
        exact = calibrate_toy_sampler(
            ExactCategoricalSampler(),
            n_samples=args.exact_samples,
            temperature=temperature,
            seed=17_309 + index,
        )
        backend = SimulatedAnnealingCIMBackend(
            seed=801 + index,
            sweeps=args.sa_sweeps,
            greedy_sweeps=12,
        )
        sampler = KaiwuPerturbAndMapSampler(
            backend=backend,
            onehot_penalty=4.0,
            matrix_scale=16.0,
            unary_scale=0.2,
            pairwise_scale=0.9,
            inner_sample_number=10,
            maximum_submission_factor=3,
            maximum_remote_tasks=1_000,
            task_prefix=f"toy_sim_t{index}",
        )
        simulated = calibrate_toy_sampler(
            sampler,
            n_samples=args.samples,
            temperature=temperature,
            seed=31_415 + index,
            step=index,
        )
        records.append(
            {
                "temperature": temperature,
                "exact_monte_carlo_baseline": exact.to_dict(),
                "cim_interface_cpu_simulator": simulated.to_dict(),
            }
        )

    payload = {
        "evidence": "cim-simulator",
        "real_cim": False,
        "warning": (
            "The backend is conventional CPU simulated annealing. These metrics "
            "do not measure Kaiwu hardware or coherent optical dynamics."
        ),
        "metric_conventions": {
            "tvd_and_marginals": "unsmoothed empirical frequencies",
            "kl": "KL(target || empirical with 0.5 pseudocount per state)",
        },
        "simulator": {
            "onehot_penalty": 4.0,
            "matrix_scale": 16.0,
            "unary_scale": 0.2,
            "pairwise_scale": 0.9,
            "inner_sample_number": 10,
            "sa_sweeps": args.sa_sweeps,
        },
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

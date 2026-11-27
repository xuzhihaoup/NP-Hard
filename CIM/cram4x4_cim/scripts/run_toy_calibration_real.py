#!/usr/bin/env python3
"""Run a small, explicitly budgeted toy calibration on real Kaiwu hardware."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cram4x4_cim.kaiwu_backend import KaiwuBackend, KaiwuPerturbAndMapSampler
from cram4x4_cim.toy_calibration import calibrate_toy_sampler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-remote", action="store_true")
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-remote-tasks", type=int, default=4)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/toy_calibration_real_smoke.json")
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("outputs/kaiwu_toy_checkpoints"),
    )
    args = parser.parse_args()
    if not args.confirm_remote:
        parser.error("pass --confirm-remote after reviewing the task budget")
    if args.samples < 1 or args.max_remote_tasks < 1:
        parser.error("samples and max-remote-tasks must be positive")

    backend = KaiwuBackend(
        checkpoint_dir=args.checkpoint_dir,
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
        maximum_quantization_resamples=20,
        canonicalize_gauge=True,
        task_prefix="cram4x4_toy_real_smoke",
    )
    result = calibrate_toy_sampler(
        sampler,
        n_samples=args.samples,
        temperature=args.temperature,
        seed=17_309,
    )
    payload = {
        "evidence": "real-cim",
        "backend": "KaiwuBackend",
        "real_cim": True,
        "scope": "small connectivity/distribution smoke, not final calibration",
        "budget": {
            "maximum_remote_tasks": args.max_remote_tasks,
            "minimum_tasks_if_no_rejection": (args.samples + 41) // 42,
        },
        "configuration": {
            "onehot_penalty": 4.0,
            "matrix_scale": 16.0,
            "unary_scale": 0.2,
            "pairwise_scale": 0.9,
            "inner_sample_number": 10,
        },
        "result": result.to_dict(),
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

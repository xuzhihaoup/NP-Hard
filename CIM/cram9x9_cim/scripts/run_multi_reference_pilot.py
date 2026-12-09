#!/usr/bin/env python3
"""True-hardware 9x9 pilot for the synchronized multi-reference encoding."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import numpy as np

from cram4x4_cim.kaiwu_backend import KaiwuBackend
from cram9x9_cim.energy import CRAM9x9
from cram9x9_cim.multi_reference_sampling import MultiReferenceCIMFactorSampler


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-remote", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", default="cram9x9_multiref_pilot_20261202a")
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--perturbations-per-batch", type=int, default=4)
    parser.add_argument("--sample-number", type=int, default=1000)
    parser.add_argument("--onehot-penalty", type=float, default=10.0)
    parser.add_argument("--unary-scale", type=float, default=1.0)
    parser.add_argument("--pairwise-scale", type=float, default=0.0)
    parser.add_argument("--reference-spins", type=int, default=8)
    parser.add_argument("--synchronization-penalty", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.confirm_remote:
        parser.error("pass --confirm-remote after reviewing the remote-task budget")
    if not os.environ.get("LICENSE_USER_ID") or not os.environ.get("LICENSE_SDK_CODE"):
        parser.error("LICENSE_USER_ID and LICENSE_SDK_CODE are required")
    if args.batches < 1 or args.perturbations_per_batch < 1:
        parser.error("batches and perturbations-per-batch must be positive")
    if not 10 <= args.sample_number <= 2000:
        parser.error("sample-number must be in [10,2000]")
    if 81 * 9 + args.reference_spins > 1000:
        parser.error("multi-reference full-board block exceeds 1000 spins")
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        parser.error("output directory must be empty")
    if args.resume and not (args.output / "progress.json").is_file():
        parser.error("--resume requires progress.json")

    args.output.mkdir(parents=True, exist_ok=True)
    backend = KaiwuBackend(
        checkpoint_dir=args.output / "kaiwu_checkpoints",
        poll_seconds=5.0,
        timeout_seconds=1800.0,
        max_attempts=20,
    )
    sampler = MultiReferenceCIMFactorSampler(
        backend=backend,
        evidence_dir=args.output,
        task_prefix=args.run_id,
        reference_spins=args.reference_spins,
        synchronization_penalty=args.synchronization_penalty,
        onehot_penalty=args.onehot_penalty,
        unary_scale=args.unary_scale,
        pairwise_scale=args.pairwise_scale,
        sample_number=args.sample_number,
    )
    energy = CRAM9x9().to_categorical()
    children = np.random.SeedSequence(args.seed).spawn(args.batches)
    if args.resume:
        previous = json.loads((args.output / "progress.json").read_text(encoding="utf-8"))
        results = previous["batches"]
    else:
        results: list[dict] = []

    for batch_index in range(len(results), args.batches):
        started = time.perf_counter()
        sampled = sampler.sample(
            energy,
            perturbations=args.perturbations_per_batch,
            temperature=1.0,
            rng=np.random.default_rng(children[batch_index]),
            step=batch_index,
            candidate_policy="all_returned",
        )
        diagnostics = sampled.diagnostics
        blocks = [
            block
            for task in diagnostics["task_records"]
            for block in task["blocks"]
        ]
        record = {
            "batch": batch_index,
            "elapsed_seconds": time.perf_counter() - started,
            "candidate_rows": diagnostics["candidate_rows"],
            "reference_alignment_rate": diagnostics["reference_alignment_rate"],
            "strict_onehot_valid_rate": diagnostics["onehot_valid_rate"],
            "onehot_valid_rate_given_reference_alignment": diagnostics[
                "onehot_valid_rate_given_reference_alignment"
            ],
            "retained_states": diagnostics["retained_states"],
            "unique_retained_states": diagnostics["unique_retained_states"],
            "blocks": [
                {
                    "task_name": diagnostics["task_records"][index]["task_name"],
                    "reference_alignment_rate": block["reference_alignment_rate"],
                    "strict_onehot_valid_rate": block["onehot_valid_rate"],
                    "onehot_valid_rate_given_reference_alignment": block[
                        "onehot_valid_rate_given_reference_alignment"
                    ],
                    "unique_valid_states": block["unique_valid_states"],
                    "zero_preserving_scale": block["zero_preserving_scale"],
                    "integer_minimum": block["integer_minimum"],
                    "integer_maximum": block["integer_maximum"],
                    "reference_field_perturbation_survival_rate": block[
                        "reference_field_perturbation_survival_rate"
                    ],
                    "reference_sync_coupling_survival_rate": block[
                        "reference_sync_coupling_survival_rate"
                    ],
                    "nonzero_to_zero_rate": block["nonzero_to_zero_rate"],
                }
                for index, block in enumerate(blocks)
            ],
        }
        results.append(record)
        _write_json(
            args.output / "progress.json",
            {
                "status": "running",
                "configuration": vars(args) | {"output": str(args.output)},
                "batches_completed": len(results),
                "batches_total": args.batches,
                "batches": results,
            },
        )
        print(json.dumps(record, ensure_ascii=False), flush=True)

    all_blocks = [block for batch in results for block in batch["blocks"]]
    total_candidates = sum(batch["candidate_rows"] for batch in results)
    total_retained = sum(batch["retained_states"] for batch in results)
    payload = {
        "experiment": "9x9 true-CIM synchronized-multi-reference stability pilot",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "complete",
        "configuration": vars(args) | {"output": str(args.output)},
        "remote_tasks": args.batches * args.perturbations_per_batch,
        "candidate_rows": total_candidates,
        "retained_states": total_retained,
        "aggregate_strict_acceptance_rate": total_retained / total_candidates,
        "minimum_block_reference_alignment_rate": min(
            block["reference_alignment_rate"] for block in all_blocks
        ),
        "minimum_block_strict_onehot_valid_rate": min(
            block["strict_onehot_valid_rate"] for block in all_blocks
        ),
        "median_block_strict_onehot_valid_rate": float(
            np.median([block["strict_onehot_valid_rate"] for block in all_blocks])
        ),
        "batches": results,
    }
    _write_json(args.output / "results.json", payload)
    _write_json(args.output / "progress.json", payload)
    print(
        json.dumps(
            {
                "aggregate_strict_acceptance_rate": payload[
                    "aggregate_strict_acceptance_rate"
                ],
                "minimum_block_strict_onehot_valid_rate": payload[
                    "minimum_block_strict_onehot_valid_rate"
                ],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

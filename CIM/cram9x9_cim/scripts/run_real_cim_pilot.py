#!/usr/bin/env python3
"""Real 730-spin pilot for 9x9 penalty and factor-perturbation survival."""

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
from cram9x9_cim.sampling import RealCIMFactorSampler


DEFAULT_CONFIGS = (
    (8.0, 0.0, 0.0, "penalty8_no_perturb"),
    (8.0, 0.225, 0.725, "penalty8_4x4_scale"),
    (8.0, 1.0, 2.0, "penalty8_pair2"),
    (8.0, 1.0, 5.0, "penalty8_pair5"),
    (8.0, 1.0, 10.0, "penalty8_pair10"),
    (10.0, 1.0, 10.0, "penalty10_pair10"),
    (12.0, 1.0, 10.0, "penalty12_pair10"),
)

UNARY_ONLY_CONFIGS = (
    (8.0, 0.225, 0.0, "penalty8_unary0225"),
    (8.0, 1.0, 0.0, "penalty8_unary1"),
    (8.0, 2.0, 0.0, "penalty8_unary2"),
    (8.0, 4.0, 0.0, "penalty8_unary4"),
    (10.0, 4.0, 0.0, "penalty10_unary4"),
    (10.0, 1.0, 0.0, "penalty10_unary1"),
    (12.0, 1.0, 0.0, "penalty12_unary1"),
)

# A single remote task proved too optimistic for the 9x9 full-board one-hot
# acceptance rate.  This suite repeats each candidate penalty four times with
# independent unary factor perturbations and RNG children.  The order starts
# at the smallest penalty so an interrupted run still answers the most useful
# question first.
STABILITY_CONFIGS = tuple(
    (penalty, 1.0, 0.0, f"penalty{int(penalty)}_unary1_repeat{repeat}")
    for penalty in (12.0, 13.0, 14.0)
    for repeat in range(4)
)

# The 1000-row diagnostics revealed task-level mode switching, so training
# should average many independent remote tasks instead of trusting one long
# return sequence.  Keep the Hamiltonian fixed at the selected P=10 unary-only
# configuration and measure the actual 50-row task distribution directly; do
# not infer it by truncating the first 50 rows of a 1000-row task.
P10_SHORT_STABILITY_CONFIGS = tuple(
    (10.0, 1.0, 0.0, f"penalty10_unary1_short_repeat{repeat}")
    for repeat in range(16)
)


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
    parser.add_argument("--sample-number", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--kaiwu-project-no")
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--max-network-attempts", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--suite",
        choices=(
            "dense-pair",
            "unary-only",
            "penalty-stability",
            "p10-short-stability",
        ),
        default="dense-pair",
    )
    args = parser.parse_args()
    if not args.confirm_remote:
        parser.error("pass --confirm-remote after reviewing the seven-task budget")
    if not os.environ.get("LICENSE_USER_ID") or not os.environ.get("LICENSE_SDK_CODE"):
        parser.error("LICENSE_USER_ID and LICENSE_SDK_CODE are required")
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        parser.error("output directory must be empty")
    if args.resume and not (args.output / "progress.json").is_file():
        parser.error("--resume requires progress.json")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.suite == "dense-pair":
        configurations = DEFAULT_CONFIGS
    elif args.suite == "unary-only":
        configurations = UNARY_ONLY_CONFIGS
    elif args.suite == "penalty-stability":
        configurations = STABILITY_CONFIGS
    else:
        configurations = P10_SHORT_STABILITY_CONFIGS
    backend = KaiwuBackend(
        checkpoint_dir=args.output / "kaiwu_checkpoints",
        poll_seconds=args.poll_seconds,
        timeout_seconds=args.timeout_seconds,
        max_attempts=args.max_network_attempts,
        project_no=args.kaiwu_project_no,
    )
    energy = CRAM9x9().to_categorical()
    seed_sequence = np.random.SeedSequence(args.seed)
    if args.resume:
        results = json.loads(
            (args.output / "progress.json").read_text(encoding="utf-8")
        )["results"]
    else:
        results: list[dict] = []
    children = seed_sequence.spawn(len(configurations))
    for index in range(len(results), len(configurations)):
        penalty, unary, pairwise, name = configurations[index]
        child = children[index]
        sampler = RealCIMFactorSampler(
            backend=backend,
            evidence_dir=args.output / name,
            task_prefix=f"cram9x9pilot_{index:02d}_{name}",
            onehot_penalty=penalty,
            unary_scale=unary,
            pairwise_scale=pairwise,
            sample_number=args.sample_number,
        )
        started = time.perf_counter()
        try:
            batch = sampler.sample(
                energy,
                perturbations=1,
                temperature=1.0,
                rng=np.random.default_rng(child),
                step=0,
                candidate_policy="all_returned",
            )
            diagnostics = batch.diagnostics
            block = diagnostics["task_records"][0]["blocks"][0]
            record = {
                "index": index,
                "name": name,
                "onehot_penalty": penalty,
                "unary_scale": unary,
                "pairwise_scale": pairwise,
                "status": "complete",
                "seconds": time.perf_counter() - started,
                "returned_rows": diagnostics["candidate_rows"],
                "onehot_valid_rows": diagnostics["onehot_valid_rows"],
                "onehot_valid_rate": diagnostics["onehot_valid_rate"],
                "unique_valid_states": diagnostics["unique_retained_states"],
                "zero_preserving_scale": block["common_step_scale"],
                "nonzero_to_zero_rate": block["nonzero_to_zero_rate"],
                "logical_pair_perturbation_survival_rate": block[
                    "logical_pair_perturbation_survival_rate"
                ],
                "reference_field_perturbation_survival_rate": block[
                    "reference_field_perturbation_survival_rate"
                ],
                "returned_batch_minimum_frequency": block[
                    "returned_batch_minimum_frequency"
                ],
                "task_record": diagnostics["task_records"][0],
            }
        except Exception as error:
            record = {
                "index": index,
                "name": name,
                "onehot_penalty": penalty,
                "unary_scale": unary,
                "pairwise_scale": pairwise,
                "status": "failed",
                "seconds": time.perf_counter() - started,
                "error_type": type(error).__name__,
                "error": str(error),
            }
        results.append(record)
        _write_json(
            args.output / "progress.json",
            {
                "status": "running",
                "completed": index + 1,
                "total": len(configurations),
                "results": results,
            },
        )
        print(json.dumps(record, ensure_ascii=False), flush=True)

    if args.suite == "dense-pair":
        eligible = [
            item
            for item in results
            if item["status"] == "complete"
            and item["pairwise_scale"] > 0
            and item["onehot_valid_rows"] >= 200
            and item["logical_pair_perturbation_survival_rate"] >= 0.1
        ]
    elif args.suite in {"unary-only", "penalty-stability"}:
        eligible = [
            item
            for item in results
            if item["status"] == "complete"
            and item["unary_scale"] > 0
            and item["onehot_valid_rows"] >= 400
            and item["reference_field_perturbation_survival_rate"] >= 0.8
        ]
    else:
        # A 50-row repeat is a stability observation, not a 400-row
        # hyperparameter candidate.  Retain every completed repeat with a
        # surviving unary perturbation and summarize the full set below.
        eligible = [
            item
            for item in results
            if item["status"] == "complete"
            and item["onehot_valid_rows"] > 0
            and item["reference_field_perturbation_survival_rate"] >= 0.8
        ]
    if eligible:
        recommended = max(
            eligible,
            key=lambda item: (
                item["unique_valid_states"],
                item["onehot_valid_rate"],
                item["logical_pair_perturbation_survival_rate"],
            ),
        )["name"]
    else:
        recommended = None
    payload = {
        "experiment": "9x9 real-CIM 730-spin perturbation/one-hot pilot",
        "suite": args.suite,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sample_number": args.sample_number,
        "selection_gate": {
            "onehot_valid_rows_minimum": 200,
            "logical_pair_perturbation_survival_rate_minimum": 0.1,
            "ranking": "maximum unique valid states, then valid rate, then survival",
        },
        "recommended": recommended,
        "aggregate": {
            "completed_tasks": sum(item["status"] == "complete" for item in results),
            "candidate_rows": sum(
                item.get("returned_rows", 0) for item in results
            ),
            "onehot_valid_rows": sum(
                item.get("onehot_valid_rows", 0) for item in results
            ),
            "pooled_onehot_valid_rate": (
                sum(item.get("onehot_valid_rows", 0) for item in results)
                / sum(item.get("returned_rows", 0) for item in results)
                if sum(item.get("returned_rows", 0) for item in results)
                else 0.0
            ),
        },
        "results": results,
    }
    _write_json(args.output / "results.json", payload)
    print(json.dumps({"recommended": recommended}, ensure_ascii=False), flush=True)
    return 0 if recommended is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())

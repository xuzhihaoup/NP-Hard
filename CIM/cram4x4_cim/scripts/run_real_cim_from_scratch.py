#!/usr/bin/env python3
"""Train from zero with a fail-closed real-Kaiwu CIM negative phase.

Every negative categorical state in this run must originate from a returned
Kaiwu CIM candidate.  Every valid returned row from every packed block is kept
with multiplicity; no best-of-N selection, sorting, de-duplication, or tail
truncation is allowed.  The script never imports a Gibbs/SA sampler, never loads
a software-trained model, and never falls back when a remote task fails.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import secrets

import numpy as np
import torch

from cram4x4_cim.energy import CRAM4x4
from cram4x4_cim.kaiwu_backend import (
    KaiwuBackend,
    KaiwuPerturbAndMapSampler,
    checkpoint_matrix_hashes,
)
from cram4x4_cim.sudoku import enumerate_solutions
from cram4x4_cim.training import (
    MLTrainingConfig,
    fit_maximum_likelihood,
    save_training_run,
)


def _sha256_arrays(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _require_new_output(output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise ValueError(
            f"refusing a new from-scratch run in nonempty directory {output}; "
            "choose a new --output or pass --resume from this run"
        )


def _validate_resume(output: Path, resume: Path) -> dict:
    resolved = resume.resolve()
    checkpoint_root = (output / "checkpoints").resolve()
    try:
        resolved.relative_to(checkpoint_root)
    except ValueError as error:
        raise ValueError("--resume must belong to this output/checkpoints directory") from error
    if not resolved.is_file():
        raise ValueError(f"resume checkpoint does not exist: {resolved}")
    return torch.load(resolved, map_location="cpu", weights_only=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-remote", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/train-cim-real-from-scratch-1000-allrows"),
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--run-id",
        help="unique task namespace; generated for a new run and recovered on resume",
    )
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--negative-samples", type=int, default=64)
    parser.add_argument("--cim-max-spins", type=int, choices=(550, 1000), default=1000)
    parser.add_argument(
        "--cim-task-mode", choices=("sampling", "optimization"), default="sampling"
    )
    parser.add_argument("--cim-sample-number", type=int, default=2000)
    parser.add_argument("--kaiwu-project-no")
    parser.add_argument("--max-remote-tasks", type=int, default=90)
    parser.add_argument("--maximum-submission-factor", type=int, default=4)
    parser.add_argument("--onehot-penalty", type=float, default=4.0)
    parser.add_argument("--matrix-scale", type=float, default=16.0)
    parser.add_argument("--unary-scale", type=float, default=0.2)
    parser.add_argument("--pairwise-scale", type=float, default=0.9)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--parameter-clip", type=float, default=8.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--max-network-attempts", type=int, default=20)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not args.confirm_remote:
        parser.error("pass --confirm-remote after reviewing the explicit task budget")
    if args.steps < 1 or args.negative_samples < 1:
        parser.error("steps and negative-samples must be positive")
    if args.cim_task_mode != "sampling":
        parser.error("all-returned negative statistics require --cim-task-mode sampling")
    if not 10 <= args.cim_sample_number <= 2000:
        parser.error("cim-sample-number must be in [10, 2000]")
    if (
        args.max_remote_tasks < 1
        or args.maximum_submission_factor < 1
        or args.max_network_attempts < 1
    ):
        parser.error("remote task and submission budgets must be positive")

    output = args.output.resolve()
    resume_payload: dict | None = None
    if args.resume is None:
        _require_new_output(output)
    else:
        resume_payload = _validate_resume(output, args.resume)

    if resume_payload is None:
        run_id = args.run_id or (
            "purecimallrows1000_"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")
            + secrets.token_hex(4)
        )
    else:
        saved_run_id = resume_payload.get("run_metadata", {}).get("run_id")
        if not isinstance(saved_run_id, str) or not saved_run_id:
            raise ValueError("resume checkpoint has no pure-CIM run_id")
        if args.run_id is not None and args.run_id != saved_run_id:
            raise ValueError("--run-id does not match the resume checkpoint")
        run_id = saved_run_id
    if re.fullmatch(r"[A-Za-z0-9_-]{1,48}", run_id) is None:
        parser.error("run-id must contain 1..48 ASCII letters, digits, '_' or '-'")

    model = CRAM4x4()
    if bool(torch.count_nonzero(model.K)) or bool(torch.count_nonzero(model.B)):
        raise RuntimeError("CRAM4x4 is no longer zero-initialized")
    initial_hash = _sha256_arrays(model.K.detach().numpy(), model.B.detach().numpy())
    positives = enumerate_solutions()
    positive_hash = _sha256_arrays(positives)

    physical_per_block = 16 * 4 + 1
    blocks_per_task = args.cim_max_spins // physical_per_block
    if blocks_per_task < 1:
        parser.error("selected CIM capacity cannot hold one complete perturbation block")
    completed_steps = 0
    tasks_already_used = 0
    if resume_payload is not None:
        completed_steps = int(resume_payload["step"]) + 1
        tasks_already_used = int(resume_payload.get("remote_tasks_used", 0))
    remaining_steps = max(0, args.steps - completed_steps)
    candidates_per_task = blocks_per_task * args.cim_sample_number
    minimum_remaining_tasks = remaining_steps * math.ceil(
        args.negative_samples / candidates_per_task
    )
    maximum_remaining_tasks = remaining_steps * args.maximum_submission_factor
    if tasks_already_used + minimum_remaining_tasks > args.max_remote_tasks:
        parser.error(
            "minimum remaining task count plus prior tasks exceeds --max-remote-tasks: "
            f"{tasks_already_used}+{minimum_remaining_tasks}>{args.max_remote_tasks}"
        )

    backend = KaiwuBackend(
        checkpoint_dir=output / "kaiwu_checkpoints",
        poll_seconds=args.poll_seconds,
        timeout_seconds=args.timeout_seconds,
        max_attempts=args.max_network_attempts,
        project_no=args.kaiwu_project_no,
    )
    # Exact type check: a fake, simulator, wrapper, or fallback backend is forbidden.
    if type(backend) is not KaiwuBackend:
        raise RuntimeError("from-scratch CIM-only training requires the real KaiwuBackend")
    sampler = KaiwuPerturbAndMapSampler(
        backend=backend,
        onehot_penalty=args.onehot_penalty,
        matrix_scale=args.matrix_scale,
        unary_scale=args.unary_scale,
        pairwise_scale=args.pairwise_scale,
        inner_sample_number=args.cim_sample_number,
        max_physical_spins=args.cim_max_spins,
        requested_device_profile=f"spqc-{args.cim_max_spins}",
        task_mode=args.cim_task_mode,
        candidate_policy="all_returned",
        fill_device_capacity=True,
        maximum_submission_factor=args.maximum_submission_factor,
        maximum_remote_tasks=args.max_remote_tasks,
        maximum_quantization_resamples=20,
        canonicalize_gauge=True,
        task_prefix=f"cram4x4_{run_id}",
    )
    config = MLTrainingConfig(
        steps=args.steps,
        negative_samples=args.negative_samples,
        temperature=args.temperature,
        learning_rate=args.learning_rate,
        l2=args.l2,
        gradient_clip=args.gradient_clip,
        parameter_clip=args.parameter_clip,
        seed=args.seed,
    )
    lineage = {
        "provenance": "real-cim-from-zero",
        "initialization": "all-zero-K-B-and-Adam",
        "initial_parameter_sha256": initial_hash,
        "positive_dataset": "all-288-valid-4x4-solutions",
        "positive_dataset_sha256": positive_hash,
        "negative_phase": "kaiwu-real-cim-factor-perturbed-all-returned-rows",
        "candidate_policy": "all_returned",
        "cim_sample_number": args.cim_sample_number,
        "software_negative_samples": 0,
        "post_cim_gibbs_sweeps": 0,
        "post_cim_local_moves": 0,
        "fallback_backend": None,
        "sudoku_filter_on_negative_states": False,
        "cim_max_spins": args.cim_max_spins,
        "physical_spins_per_block": physical_per_block,
        "blocks_per_task": blocks_per_task,
        "requested_device_profile": f"spqc-{args.cim_max_spins}",
        "device_resource_verified_from_platform": False,
        "task_mode": args.cim_task_mode,
        "run_id": run_id,
    }

    budget = {
        "completed_steps_before_run": completed_steps,
        "remaining_steps": remaining_steps,
        "remote_tasks_already_used": tasks_already_used,
        "minimum_remaining_tasks": minimum_remaining_tasks,
        "maximum_remaining_tasks_if_all_submission_budget_used": maximum_remaining_tasks,
        "hard_cumulative_remote_task_limit": args.max_remote_tasks,
    }
    print(json.dumps({"lineage": lineage, "budget": budget}, indent=2, ensure_ascii=False))

    result = fit_maximum_likelihood(
        model,
        positives,
        sampler,
        config,
        checkpoint_dir=output / "checkpoints",
        resume_checkpoint=args.resume,
        required_negative_evidence="real-cim-all-returned",
        run_metadata=lineage,
    )
    checkpoint, report = save_training_run(
        output,
        model,
        config,
        result,
        sampler_name="kaiwu-real-cim-only-from-zero",
        run_metadata=lineage,
    )
    backend_records = [
        record
        for metric in result.history
        for record in metric.get("sampler", {}).get("backend_task_records", [])
    ]
    resource_evidence = {
        "kaiwu_sdk_task_records": len(backend_records),
        "submitted_spin_dimensions": sorted(
            {int(record["submitted_spins"]) for record in backend_records}
        ),
        "capacity_over_550_verified_by_returned_task": any(
            bool(record.get("capacity_over_550_verified_by_result"))
            for record in backend_records
        ),
        "checkpoint_matrix_hashes": sorted(
            {
                matrix_hash
                for record in backend_records
                for matrix_hash in checkpoint_matrix_hashes(record)
            }
        ),
        # Compatibility alias for readers of older run summaries.
        "platform_task_ids_from_checkpoints": sorted(
            {
                matrix_hash
                for record in backend_records
                for matrix_hash in checkpoint_matrix_hashes(record)
            }
        ),
        "platform_task_ids_from_checkpoints_deprecated": True,
        "checkpoint_suffix_semantics": (
            "SDK MD5 of submitted matrix CSV; not a platform task ID"
        ),
        "requested_device_profile": f"spqc-{args.cim_max_spins}",
        "note": (
            "A successful returned matrix wider than 550 verifies >550-spin capacity; "
            "checkpoint filename suffixes are matrix MD5s; exact platform task IDs and "
            "resource labels still require console/task metadata."
        ),
    }
    summary = {
        "checkpoint": str(checkpoint),
        "report": str(report),
        "lineage": lineage,
        "budget": budget,
        "resource_evidence": resource_evidence,
        "steps_completed": len(result.history),
        "remote_tasks_used": sampler.remote_tasks_used,
        "seconds": result.seconds,
        "last": result.history[-1],
    }
    summary_path = output / "run_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

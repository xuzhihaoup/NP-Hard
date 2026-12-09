#!/usr/bin/env python3
"""Interleaved real-CIM A/B test with a fixed integer scale and fixed nuisance terms.

Without ``--confirm-remote`` this command only materializes and audits the exact
matrices and randomized task order.  It never initializes a Kaiwu license or
submits a task.  Review the dry-run artifacts, then rerun with both
``--confirm-remote --resume`` to submit those byte-identical matrices.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from cram4x4_cim.kaiwu_backend import (
    CIMRequest,
    KaiwuBackend,
    normalize_spin_result,
)
from cram9x9_cim.energy import CRAM9x9
from cram9x9_cim.exact_ground_audit import (
    audit_factorized_multi_reference_matrix,
)
from cram9x9_cim.fixed_integer_penalty_ab import (
    analyze_all_returned_rows,
    build_fixed_integer_penalty_bank,
    make_randomized_interleaved_schedule,
    sha256_array,
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _json_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _condition_label(target: int) -> str:
    return f"m{abs(int(target)):03d}" if target < 0 else f"p{int(target):03d}"


def _configuration(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "run_id": args.run_id,
        "target_onehot_integers": [int(value) for value in args.onehot_levels],
        "common_scale": args.common_scale,
        "unary_integer_amplitude": args.unary_integer_amplitude,
        "reference_sync_integer": args.reference_sync_integer,
        "reference_spins": args.reference_spins,
        "perturbation_seed": args.perturbation_seed,
        "schedule_seed": args.schedule_seed,
        "repeats": args.repeats,
        "sample_number": args.sample_number,
        "task_mode": "sampling",
        "candidate_policy": "all_returned",
        "sort_solutions": False,
        "requested_device_profile": "spqc-1000",
        "max_physical_spins": 1000,
    }


def _prepare_plan(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[int, Any], np.ndarray]:
    configuration = _configuration(args)
    energy = CRAM9x9().to_categorical()
    variants, unary, matrix_audit = build_fixed_integer_penalty_bank(
        energy,
        target_onehot_integers=args.onehot_levels,
        common_scale=args.common_scale,
        unary_integer_amplitude=args.unary_integer_amplitude,
        reference_sync_integer=args.reference_sync_integer,
        reference_spins=args.reference_spins,
        perturbation_seed=args.perturbation_seed,
    )
    schedule = make_randomized_interleaved_schedule(
        variants,
        repeats=args.repeats,
        seed=args.schedule_seed,
    )
    for job in schedule:
        variant = variants[job["target_onehot_integer"]]
        job["condition"] = _condition_label(job["target_onehot_integer"])
        job["integer_matrix_sha256"] = variant.integer_sha256

    conditions: dict[str, Any] = {}
    for target, variant in variants.items():
        float_exact = audit_factorized_multi_reference_matrix(
            variant.floating_matrix,
            n_variables=energy.n_variables,
            n_values=energy.n_values,
            reference_spins=args.reference_spins,
        )
        integer_exact = audit_factorized_multi_reference_matrix(
            variant.integer_matrix,
            n_variables=energy.n_variables,
            n_values=energy.n_values,
            reference_spins=args.reference_spins,
        )
        conditions[str(target)] = {
            **matrix_audit["conditions"][str(target)],
            "condition": _condition_label(target),
            "floating_exact_ground_audit": float_exact.to_dict(),
            "integer_exact_ground_audit": integer_exact.to_dict(),
        }

    immutable = {
        "experiment": "fixed-integer one-hot-penalty interleaved identification",
        "configuration": configuration,
        "matrix_audit": {
            key: value
            for key, value in matrix_audit.items()
            if key != "conditions"
        },
        "conditions": conditions,
        "schedule": schedule,
        "remote_task_budget": len(schedule),
        "all_returned_rows_are_counted": True,
        "map_or_best_of_n_selection": False,
    }
    plan = immutable | {"plan_sha256": _json_hash(immutable)}
    return plan, variants, unary


def _materialize_plan(
    output: Path,
    plan: dict[str, Any],
    variants: dict[int, Any],
    unary: np.ndarray,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    matrix_dir = output / "matrices"
    matrix_dir.mkdir(exist_ok=True)
    np.save(matrix_dir / "integer_unary_perturbation.npy", unary)
    for target, variant in variants.items():
        label = _condition_label(target)
        np.save(matrix_dir / f"{label}_integer.npy", variant.integer_matrix)
        np.save(matrix_dir / f"{label}_floating.npy", variant.floating_matrix)
    _write_json(output / "plan.json", plan)


def _verify_materialized_plan(
    output: Path, plan: dict[str, Any], variants: dict[int, Any]
) -> None:
    existing = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    if existing["plan_sha256"] != plan["plan_sha256"]:
        raise RuntimeError("resume configuration does not match dry-run plan")
    unary_path = output / "matrices" / "integer_unary_perturbation.npy"
    unary = np.asarray(np.load(unary_path), dtype=np.int16)
    expected_unary_hash = plan["matrix_audit"][
        "unary_integer_perturbation_sha256"
    ]
    if sha256_array(unary) != expected_unary_hash:
        raise RuntimeError("materialized unary-perturbation hash mismatch")
    for target, variant in variants.items():
        stem = output / "matrices" / _condition_label(target)
        integer = np.asarray(np.load(f"{stem}_integer.npy"), dtype=np.int16)
        floating = np.asarray(np.load(f"{stem}_floating.npy"), dtype=np.float64)
        if sha256_array(integer) != variant.integer_sha256:
            raise RuntimeError(f"materialized matrix hash mismatch for {target}")
        if sha256_array(floating) != variant.floating_sha256:
            raise RuntimeError(f"materialized floating matrix hash mismatch for {target}")


def _aggregate(records: list[dict[str, Any]], targets: list[int]) -> dict[str, Any]:
    conditions: dict[str, Any] = {}
    for target in targets:
        selected = [
            record
            for record in records
            if record["target_onehot_integer"] == target
        ]
        rows = sum(record["returned_rows"] for record in selected)
        aligned = sum(record["reference_aligned_rows"] for record in selected)
        valid = sum(record["strict_onehot_valid_rows"] for record in selected)
        rates = [record["strict_onehot_valid_rate"] for record in selected]
        conditions[str(target)] = {
            "tasks_completed": len(selected),
            "returned_rows": rows,
            "reference_aligned_rows": aligned,
            "strict_onehot_valid_rows": valid,
            "pooled_reference_alignment_rate": aligned / rows if rows else None,
            "pooled_strict_onehot_valid_rate": valid / rows if rows else None,
            "minimum_task_strict_valid_rate": min(rates) if rates else None,
            "median_task_strict_valid_rate": (
                float(np.median(rates)) if rates else None
            ),
            "maximum_task_strict_valid_rate": max(rates) if rates else None,
        }
    total_rows = sum(record["returned_rows"] for record in records)
    total_valid = sum(record["strict_onehot_valid_rows"] for record in records)
    return {
        "tasks_completed": len(records),
        "returned_rows": total_rows,
        "strict_onehot_valid_rows": total_valid,
        "pooled_strict_onehot_valid_rate": (
            total_valid / total_rows if total_rows else None
        ),
        "conditions": conditions,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confirm-remote", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--run-id", default="cram9x9_fixed_integer_penalty_ab_20261209a"
    )
    parser.add_argument(
        "--onehot-levels",
        type=int,
        nargs="+",
        default=[-64, -96, -127],
        help="negative submitted same-cell edge coefficients",
    )
    parser.add_argument("--common-scale", type=float, default=16.0)
    parser.add_argument("--unary-integer-amplitude", type=int, default=8)
    parser.add_argument("--reference-sync-integer", type=int, default=127)
    parser.add_argument("--reference-spins", type=int, default=8)
    parser.add_argument("--perturbation-seed", type=int, default=20261209)
    parser.add_argument("--schedule-seed", type=int, default=20261210)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--sample-number", type=int, default=50)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--max-network-attempts", type=int, default=20)
    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("repeats must be positive")
    if not 10 <= args.sample_number <= 2000:
        parser.error("sample-number must be in [10,2000]")
    if 81 * 9 + args.reference_spins > 1000:
        parser.error("multi-reference block exceeds 1000 physical spins")
    if args.resume and not (args.output / "plan.json").is_file():
        parser.error("--resume requires a prior dry-run plan.json")
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        parser.error("output directory must be empty unless --resume is used")

    plan, variants, unary = _prepare_plan(args)
    if args.resume:
        _verify_materialized_plan(args.output, plan, variants)
    else:
        _materialize_plan(args.output, plan, variants, unary)

    progress_path = args.output / "progress.json"
    if progress_path.is_file():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress["plan_sha256"] != plan["plan_sha256"]:
            raise RuntimeError("progress belongs to a different experiment plan")
        records: list[dict[str, Any]] = progress.get("task_records", [])
    else:
        records = []

    if not args.confirm_remote:
        dry_run = {
            "status": "dry-run-complete-no-remote-submission",
            "created_or_updated_utc": datetime.now(timezone.utc).isoformat(),
            "plan_sha256": plan["plan_sha256"],
            "remote_tasks_submitted": len(records),
            "remote_task_budget": len(plan["schedule"]),
            "review_next": (
                "rerun the same command with --confirm-remote --resume only "
                "after reviewing plan.json and matrices/"
            ),
            "task_records": records,
            "aggregate": _aggregate(records, args.onehot_levels),
        }
        _write_json(progress_path, dry_run)
        print(json.dumps(dry_run, ensure_ascii=False), flush=True)
        return 0

    if not os.environ.get("LICENSE_USER_ID") or not os.environ.get(
        "LICENSE_SDK_CODE"
    ):
        parser.error("LICENSE_USER_ID and LICENSE_SDK_CODE are required for remote mode")

    raw_dir = args.output / "raw_tasks"
    record_dir = args.output / "task_records"
    raw_dir.mkdir(exist_ok=True)
    record_dir.mkdir(exist_ok=True)
    backend = KaiwuBackend(
        checkpoint_dir=args.output / "kaiwu_checkpoints",
        poll_seconds=args.poll_seconds,
        timeout_seconds=args.timeout_seconds,
        max_attempts=args.max_network_attempts,
    )

    for index in range(len(records), len(plan["schedule"])):
        job = plan["schedule"][index]
        target = int(job["target_onehot_integer"])
        variant = variants[target]
        task_name = (
            f"{args.run_id}_j{index:03d}_{job['condition']}_"
            f"r{job['repeat']:02d}_{variant.integer_sha256[:12]}"
        )
        request = CIMRequest(
            variant.integer_matrix,
            task_name,
            sample_number=args.sample_number,
            sort_solutions=False,
            max_spins=1000,
            task_mode="sampling",
            requested_device_profile="spqc-1000",
        )
        started = time.perf_counter()
        raw = normalize_spin_result(
            backend.solve(request), variant.integer_matrix.shape[0]
        )
        summary, arrays = analyze_all_returned_rows(
            raw,
            variant.integer_matrix,
            n_variables=81,
            n_values=9,
            reference_spins=args.reference_spins,
        )
        backend_record = dict(backend.solve_records[-1])
        if backend_record.get("task_name") != task_name:
            raise RuntimeError("backend task-name evidence mismatch")
        if backend_record.get("matrix_sha256") != variant.integer_sha256:
            raise RuntimeError("backend matrix-hash evidence mismatch")
        if backend_record.get("result_sha256") != summary["result_sha256"]:
            raise RuntimeError("backend result-hash evidence mismatch")

        raw_path = raw_dir / f"job_{index:03d}_{job['condition']}.npz"
        np.savez_compressed(raw_path, **arrays)
        record = {
            **job,
            **summary,
            "task_name": task_name,
            "sample_number_requested": args.sample_number,
            "matrix_shape": list(variant.integer_matrix.shape),
            "integer_matrix_sha256": variant.integer_sha256,
            "raw_evidence_path": str(raw_path.relative_to(args.output)),
            "elapsed_seconds": time.perf_counter() - started,
            "backend_record": backend_record,
        }
        _write_json(record_dir / f"job_{index:03d}.json", record)
        records.append(record)
        progress = {
            "status": "remote-running",
            "created_or_updated_utc": datetime.now(timezone.utc).isoformat(),
            "plan_sha256": plan["plan_sha256"],
            "remote_task_budget": len(plan["schedule"]),
            "remote_tasks_submitted": len(records),
            "all_returned_rows_are_counted": True,
            "map_or_best_of_n_selection": False,
            "task_records": records,
            "aggregate": _aggregate(records, args.onehot_levels),
        }
        _write_json(progress_path, progress)
        print(json.dumps(record, ensure_ascii=False), flush=True)

    final = {
        "status": "complete",
        "created_or_updated_utc": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": plan["plan_sha256"],
        "remote_task_budget": len(plan["schedule"]),
        "remote_tasks_submitted": len(records),
        "all_returned_rows_are_counted": True,
        "map_or_best_of_n_selection": False,
        "task_records": records,
        "aggregate": _aggregate(records, args.onehot_levels),
    }
    _write_json(args.output / "results.json", final)
    _write_json(progress_path, final)
    print(json.dumps(final["aggregate"], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

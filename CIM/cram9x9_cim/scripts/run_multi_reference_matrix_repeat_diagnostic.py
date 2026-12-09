#!/usr/bin/env python3
"""Repeat one frozen multi-reference int8 matrix on real CIM hardware.

This diagnostic distinguishes a matrix-specific encoding failure from
run-to-run hardware sampling variability.  Every returned row is preserved;
no best-of-N, Sudoku filtering, repair, or post-CIM Markov chain is used.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from cram4x4_cim.kaiwu_backend import CIMRequest, KaiwuBackend, normalize_spin_result
from cram9x9_cim.fixed_integer_penalty_ab import analyze_all_returned_rows


N_VARIABLES = 81
N_VALUES = 9


def _sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes(order="C")).hexdigest()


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
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--reference-spins", type=int, default=8)
    parser.add_argument("--sample-number", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--max-network-attempts", type=int, default=20)
    args = parser.parse_args()

    if not args.confirm_remote:
        parser.error("pass --confirm-remote after reviewing the task budget")
    if not os.environ.get("LICENSE_USER_ID") or not os.environ.get("LICENSE_SDK_CODE"):
        parser.error("LICENSE_USER_ID and LICENSE_SDK_CODE are required")
    if args.reference_spins < 2:
        parser.error("reference-spins must be at least 2")
    if not 10 <= args.sample_number <= 2000:
        parser.error("sample-number must be in [10,2000]")
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        parser.error("output directory must be empty")
    if args.resume and not (args.output / "progress.json").is_file():
        parser.error("--resume requires progress.json")

    matrix = np.asarray(np.load(args.matrix), dtype=np.int16)
    expected_width = N_VARIABLES * N_VALUES + args.reference_spins
    if matrix.shape != (expected_width, expected_width):
        parser.error(
            f"expected a ({expected_width},{expected_width}) matrix, got {matrix.shape}"
        )
    if not np.array_equal(matrix, matrix.T):
        parser.error("matrix must be exactly symmetric")
    if matrix.min(initial=0) < -128 or matrix.max(initial=0) > 127:
        parser.error("matrix must fit signed int8")

    matrix_hash = _sha256(matrix)
    args.output.mkdir(parents=True, exist_ok=True)
    raw_dir = args.output / "raw"
    raw_dir.mkdir(exist_ok=True)
    backend = KaiwuBackend(
        checkpoint_dir=args.output / "kaiwu_checkpoints",
        poll_seconds=args.poll_seconds,
        timeout_seconds=args.timeout_seconds,
        max_attempts=args.max_network_attempts,
    )

    if args.resume:
        progress = json.loads((args.output / "progress.json").read_text(encoding="utf-8"))
        if progress["matrix_sha256"] != matrix_hash:
            raise RuntimeError("resume matrix hash mismatch")
        if progress["sample_number"] != args.sample_number:
            raise RuntimeError("resume sample-number mismatch")
        if progress["reference_spins"] != args.reference_spins:
            raise RuntimeError("resume reference-spins mismatch")
        records = list(progress["records"])
    else:
        records: list[dict] = []

    for repeat in range(len(records), args.repeats):
        task_name = f"{args.run_id}_r{repeat:02d}_{matrix_hash[:12]}"
        started = time.perf_counter()
        raw = normalize_spin_result(
            backend.solve(
                CIMRequest(
                    matrix,
                    task_name,
                    sample_number=args.sample_number,
                    sort_solutions=False,
                    max_spins=1000,
                    task_mode="sampling",
                    requested_device_profile="spqc-1000",
                )
            ),
            expected_width,
        )
        summary, arrays = analyze_all_returned_rows(
            raw,
            matrix,
            n_variables=N_VARIABLES,
            n_values=N_VALUES,
            reference_spins=args.reference_spins,
        )
        valid = np.asarray(arrays["strict_onehot_valid"], dtype=bool)
        windows = np.array_split(np.arange(len(raw)), min(4, len(raw)))
        record = {
            "repeat": repeat,
            "task_name": task_name,
            "matrix_sha256": matrix_hash,
            "matrix_minimum": int(matrix.min()),
            "matrix_maximum": int(matrix.max()),
            **summary,
            "quarter_strict_valid_rates": [
                float(valid[window].mean()) for window in windows
            ],
            "elapsed_seconds": time.perf_counter() - started,
            "backend_record": dict(backend.solve_records[-1]),
        }
        np.savez_compressed(raw_dir / f"repeat_{repeat:02d}.npz", **arrays)
        records.append(record)
        progress = {
            "experiment": "frozen multi-reference int8 matrix repeat diagnostic",
            "created_or_updated_utc": datetime.now(timezone.utc).isoformat(),
            "source_matrix": str(args.matrix.resolve()),
            "matrix_sha256": matrix_hash,
            "reference_spins": args.reference_spins,
            "sample_number": args.sample_number,
            "repeats_requested": args.repeats,
            "repeats_completed": len(records),
            "all_returned_rows_counted": True,
            "records": records,
        }
        _write_json(args.output / "progress.json", progress)
        print(json.dumps(record, ensure_ascii=False), flush=True)

    total_rows = sum(int(record["returned_rows"]) for record in records)
    total_aligned = sum(int(record["reference_aligned_rows"]) for record in records)
    total_valid = sum(int(record["strict_onehot_valid_rows"]) for record in records)
    progress.update(
        {
            "status": "complete",
            "total_returned_rows": total_rows,
            "pooled_reference_alignment_rate": total_aligned / total_rows,
            "pooled_strict_onehot_valid_rate": total_valid / total_rows,
            "minimum_repeat_strict_onehot_valid_rate": min(
                float(record["strict_onehot_valid_rate"]) for record in records
            ),
            "maximum_repeat_strict_onehot_valid_rate": max(
                float(record["strict_onehot_valid_rate"]) for record in records
            ),
        }
    )
    _write_json(args.output / "results.json", progress)
    _write_json(args.output / "progress.json", progress)
    print(
        json.dumps(
            {
                key: progress[key]
                for key in (
                    "status",
                    "total_returned_rows",
                    "pooled_reference_alignment_rate",
                    "pooled_strict_onehot_valid_rate",
                    "minimum_repeat_strict_onehot_valid_rate",
                    "maximum_repeat_strict_onehot_valid_rate",
                )
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

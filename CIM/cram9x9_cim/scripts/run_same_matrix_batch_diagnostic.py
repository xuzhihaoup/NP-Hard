#!/usr/bin/env python3
"""Resubmit one identical 730-spin matrix with different Sampling batch sizes."""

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
from cram9x9_cim.encoding import (
    decode_reference_spin,
    matrix_energy,
    onehot_valid_mask,
    spins_to_binary,
)


PLAN = ((50, 2), (100, 2), (200, 2), (2000, 1))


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
    parser.add_argument("--run-id", default="cram9x9_same_matrix_batch_20261202a")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--max-network-attempts", type=int, default=20)
    args = parser.parse_args()
    if not args.confirm_remote:
        parser.error("pass --confirm-remote after reviewing the seven-task budget")
    if not os.environ.get("LICENSE_USER_ID") or not os.environ.get("LICENSE_SDK_CODE"):
        parser.error("LICENSE_USER_ID and LICENSE_SDK_CODE are required")
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        parser.error("output directory must be empty")
    if args.resume and not (args.output / "progress.json").is_file():
        parser.error("--resume requires progress.json")

    matrix = np.asarray(np.load(args.matrix), dtype=np.int16)
    if matrix.shape != (730, 730):
        parser.error(f"expected a (730,730) matrix, got {matrix.shape}")
    matrix_hash = _sha256(matrix)
    jobs = [
        (sample_number, repeat)
        for sample_number, repeats in PLAN
        for repeat in range(repeats)
    ]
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
        results = progress["results"]
    else:
        results: list[dict] = []

    for index in range(len(results), len(jobs)):
        sample_number, repeat = jobs[index]
        task_name = (
            f"{args.run_id}_n{sample_number:04d}_r{repeat:02d}_{matrix_hash[:12]}"
        )
        started = time.perf_counter()
        raw = normalize_spin_result(
            backend.solve(
                CIMRequest(
                    matrix,
                    task_name,
                    sample_number=sample_number,
                    sort_solutions=False,
                    max_spins=1000,
                    task_mode="sampling",
                    requested_device_profile="spqc-1000",
                )
            ),
            730,
        )
        logical = decode_reference_spin(raw)
        binary = spins_to_binary(logical)
        valid = onehot_valid_mask(binary, 81, 9)
        counts = binary.reshape(len(raw), 81, 9).sum(axis=2)
        invalid_cells = np.count_nonzero(counts != 1, axis=1)
        energies = np.asarray(matrix_energy(raw, matrix), dtype=np.float64)
        windows = np.array_split(np.arange(len(raw)), min(4, len(raw)))
        record = {
            "index": index,
            "sample_number_requested": sample_number,
            "repeat": repeat,
            "task_name": task_name,
            "matrix_sha256": matrix_hash,
            "returned_rows": int(len(raw)),
            "result_sha256": _sha256(raw),
            "onehot_valid_rows": int(valid.sum()),
            "onehot_valid_rate": float(valid.mean()),
            "quarter_valid_rates": [float(valid[window].mean()) for window in windows],
            "mean_invalid_cells": float(invalid_cells.mean()),
            "median_invalid_cells": float(np.median(invalid_cells)),
            "valid_energy_mean": float(energies[valid].mean()) if valid.any() else None,
            "invalid_energy_mean": float(energies[~valid].mean()) if (~valid).any() else None,
            "minimum_energy": float(energies.min()),
            "elapsed_seconds": time.perf_counter() - started,
            "backend_record": dict(backend.solve_records[-1]),
        }
        np.savez_compressed(
            raw_dir / f"job_{index:02d}_n{sample_number:04d}_r{repeat:02d}.npz",
            raw=raw,
            valid=valid,
            invalid_cells=invalid_cells,
            energies=energies,
        )
        results.append(record)
        progress = {
            "experiment": "identical-matrix Sampling batch-size/history diagnostic",
            "created_or_updated_utc": datetime.now(timezone.utc).isoformat(),
            "source_matrix": str(args.matrix.resolve()),
            "matrix_sha256": matrix_hash,
            "sort_solutions": False,
            "jobs_total": len(jobs),
            "jobs_completed": len(results),
            "results": results,
        }
        _write_json(args.output / "progress.json", progress)
        print(json.dumps(record, ensure_ascii=False), flush=True)

    progress["status"] = "complete"
    _write_json(args.output / "results.json", progress)
    _write_json(args.output / "progress.json", progress)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

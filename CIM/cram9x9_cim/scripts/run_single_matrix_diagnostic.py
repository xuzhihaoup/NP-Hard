#!/usr/bin/env python3
"""Run one fresh-process real-CIM Sampling task for a frozen integer matrix."""

from __future__ import annotations

import argparse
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


def _sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes(order="C")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-remote", action="store_true")
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--sample-number", type=int, required=True)
    args = parser.parse_args()
    if not args.confirm_remote:
        parser.error("pass --confirm-remote")
    if not os.environ.get("LICENSE_USER_ID") or not os.environ.get("LICENSE_SDK_CODE"):
        parser.error("LICENSE_USER_ID and LICENSE_SDK_CODE are required")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be empty")
    matrix = np.asarray(np.load(args.matrix), dtype=np.int16)
    if matrix.shape != (730, 730):
        parser.error(f"expected (730,730), got {matrix.shape}")
    args.output.mkdir(parents=True, exist_ok=True)
    backend = KaiwuBackend(
        checkpoint_dir=args.output / "kaiwu_checkpoints",
        poll_seconds=5.0,
        timeout_seconds=1800.0,
        max_attempts=20,
    )
    started = time.perf_counter()
    raw = normalize_spin_result(
        backend.solve(
            CIMRequest(
                matrix,
                args.task_name,
                sample_number=args.sample_number,
                sort_solutions=False,
                max_spins=1000,
                task_mode="sampling",
                requested_device_profile="spqc-1000",
            )
        ),
        730,
    )
    binary = spins_to_binary(decode_reference_spin(raw))
    valid = onehot_valid_mask(binary, 81, 9)
    valid_cells = np.count_nonzero(binary.reshape(len(raw), 81, 9).sum(2) == 1, axis=1)
    energies = np.asarray(matrix_energy(raw, matrix), dtype=np.float64)
    windows = np.array_split(np.arange(len(raw)), min(4, len(raw)))
    record = {
        "process_semantics": "fresh Python process, backend, license init, and checkpoint dir",
        "task_name": args.task_name,
        "sample_number_requested": args.sample_number,
        "returned_rows": int(len(raw)),
        "matrix_sha256": _sha256(matrix),
        "result_sha256": _sha256(raw),
        "onehot_valid_rows": int(valid.sum()),
        "onehot_valid_rate": float(valid.mean()),
        "observed_cell_onehot_rate": float(valid_cells.sum() / (81 * len(raw))),
        "quarter_valid_rates": [float(valid[w].mean()) for w in windows],
        "first_ten_valid_rate": float(valid[:10].mean()),
        "last_ten_valid_rate": float(valid[-10:].mean()),
        "energy_mean": float(energies.mean()),
        "energy_minimum": float(energies.min()),
        "elapsed_seconds": time.perf_counter() - started,
        "backend_record": dict(backend.solve_records[-1]),
    }
    np.savez_compressed(args.output / "raw.npz", raw=raw, valid=valid, energies=energies)
    (args.output / "result.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

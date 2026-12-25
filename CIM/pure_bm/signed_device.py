"""Submit one job per unique experiment matrix and mode. No training data sent."""

import argparse
import fcntl
import json
from pathlib import Path
import time

import numpy as np
from hardware import MODES, save, sha, CIMRequest, KaiwuBackend

ROOT = Path(__file__).resolve().parent / "outputs/signed-v1/hardware"
SEEDS = (17, 29, 43, 71, 97, 113)
SPINS = {"queens": 901, "graph": 1000, "sudoku": 998}


def read(task):
    template = None
    for seed in SEEDS:
        folder = ROOT / f"{task}-calibrated-{seed}"
        info = json.loads((folder / "plan.json").read_text())
        with np.load(folder / "input.npz", allow_pickle=False) as z:
            matrix = z["matrix"]
        if (
            info["task"] != task
            or sha(matrix) != info["matrix_sha256"]
            or matrix.shape != (SPINS[task], SPINS[task])
            or any(b["max_rounding_error"] != 0 for b in info["blocks"])
        ):
            raise ValueError("invalid integer export")
        if template is None:
            template = (folder, info, matrix)
        elif not np.array_equal(matrix, template[-1]):
            raise ValueError("seeds have different matrices; cannot share one run")
    return template


def run_label(mode, sampling_rows=None):
    if sampling_rows is None:
        return mode
    if mode != "sampling" or not 10 <= sampling_rows <= 2000:
        raise ValueError(
            "sampling_rows requires sampling mode and a count in [10, 2000]"
        )
    return mode if sampling_rows == 2000 else f"sampling-{sampling_rows}"


def request(task, mode, matrix, sampling_rows=None):
    label = run_label(mode, sampling_rows)
    suffix = mode[:3] if label == mode else f"sam{sampling_rows}"
    return CIMRequest(
        matrix=matrix,
        task_name=f"sbm1_{task}_{suffix}_{sha(matrix)[:14]}",
        task_mode=mode,
        sample_number=2000 if sampling_rows is None else sampling_rows,
        sort_solutions=False,
        max_spins=1000,
        requested_device_profile="spqc-1000",
    )


def submit(task, mode, sampling_rows=None):
    base, _, matrix = read(task)
    req = request(task, mode, matrix, sampling_rows)
    dest = base / run_label(mode, sampling_rows)
    dest.mkdir(exist_ok=True)
    with (dest / ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        path = dest / "raw.npz"
        if path.exists():
            print("saved result already exists", req.task_name)
            return
        sdk = KaiwuBackend(
            checkpoint_dir=dest / "checkpoints", poll_seconds=8, timeout_seconds=1800
        )
        print("request", req.task_name, flush=True)
        start = time.monotonic()
        spins = sdk.solve(req)
        meta = sdk.solve_records[-1]
        meta["requested_rows"] = req.sample_number if mode == "sampling" else None
        meta["wall_seconds"] = time.monotonic() - start
        save(path, spins=spins, record=json.dumps(meta))
        print("received", req.task_name, spins.shape, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("task", choices=SPINS)
    cli.add_argument("mode", choices=MODES)
    cli.add_argument("--sampling-rows", type=int)
    cli.add_argument("--submit", action="store_true")
    args = cli.parse_args()
    if args.submit:
        submit(args.task, args.mode, args.sampling_rows)
    else:
        print(
            request(
                args.task, args.mode, read(args.task)[2], args.sampling_rows
            ).task_name
        )

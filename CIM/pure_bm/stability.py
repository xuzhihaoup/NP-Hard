"""Repeated Kaiwu sampling for the fixed queen matrix or the paired 500-row study.
Running without --submit only checks the frozen matrix and prints the plan.
"""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time


from signed_device import ROOT, read, request, sha, save, KaiwuBackend

MATRIX_SHA = "a1368e33efb4bdc93455db67c50e975839be0ffc19e498e797d091850bf62db1"
OUT = ROOT / "queens-calibrated-17" / "stability-v1"
PAIR_OUT = ROOT / "paired-500-v1"
PAIR_HASHES = {
    "graph": "58e6476b6227d33292b34eab310bdad6b8ed9e0825aa7f29110c859181c07509",
    "sudoku": "63834663a7ea7e1abc76b8b8daaa9d78b5767dd3277fc26635839e364f8ec8fa",
}
COUNTS = (100, 500, 1000, 2000)
# Four balanced permutations (one occurrence at each position), plus a fifth.
SCHEDULE = (
    (100, 500, 2000, 1000),
    (500, 1000, 100, 2000),
    (1000, 2000, 500, 100),
    (2000, 100, 1000, 500),
    (500, 100, 2000, 1000),
)


def jobs():
    return [
        dict(
            index=4 * r + i + 1,
            repeat=r + 1,
            requested_rows=count,
            name=f"sbq1_r{r + 1}_n{count}_{MATRIX_SHA[:12]}",
        )
        for r, order in enumerate(SCHEDULE)
        for i, count in enumerate(order)
    ]


def frozen():
    _, p, m = read("queens")
    if (
        sha(m) != MATRIX_SHA
        or p["blocks"][0]["clues"] != [43, 541, 655]
        or p["perturbation"] != 0
        or m.shape != (901, 901)
    ):
        raise ValueError("matrix or task has changed")
    return p, m


def paired_jobs():
    return [
        dict(
            index=2 * r + i + 1,
            repeat=r + 1,
            task=task,
            requested_rows=500,
            name=f"sbp1_{task}_r{r + 1}_n500_{digest[:12]}",
        )
        for r in range(5)
        for i, (task, digest) in enumerate(PAIR_HASHES.items())
    ]


def paired_input(task):
    _, plan, matrix = read(task)
    if sha(matrix) != PAIR_HASHES[task] or plan["perturbation"] != 0:
        raise ValueError("unexpected matrix or perturbation")
    return plan, matrix


def build(job, matrix):
    return replace(
        request(job.get("task", "queens"), "sampling", matrix, job["requested_rows"]),
        task_name=job["name"],
    )


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_one(job, matrix, out=OUT):
    folder = out / job["name"]
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        raw = folder / "raw.npz"
        if raw.exists():
            return
        req = build(job, matrix)
        backend = KaiwuBackend(
            checkpoint_dir=folder / "checkpoints", poll_seconds=12, timeout_seconds=2700
        )
        t0 = utc()
        start = time.monotonic()
        spins = backend.solve(req)
        meta = backend.solve_records[-1]
        meta.update(
            **job, started=t0, finished=utc(), wall_seconds=time.monotonic() - start
        )
        save(raw, spins=spins, record=json.dumps(meta))
        print("saved", req.task_name, spins.shape, flush=True)


def launch(paired=False):
    # Separate SDK processes isolate the SDK's global checkpoint setting. Stable
    # names and per-job locks make a restart skip all previously saved results.
    out = PAIR_OUT if paired else OUT
    out.mkdir(parents=True, exist_ok=True)
    plan = dict(
        matrix_sha256=PAIR_HASHES if paired else MATRIX_SHA,
        profile="spqc-1000",
        mode="sampling",
        perturbation=0,
        jobs=paired_jobs() if paired else jobs(),
    )
    path = out / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("an existing run has another schedule")
    path.write_text(json.dumps(plan, indent=2))
    pending = [j for j in plan["jobs"] if not (out / j["name"] / "raw.npz").exists()]
    active = []
    failed = []
    while active or pending:
        if pending and len(active) < 4:
            job = pending.pop(0)
            folder = out / job["name"]
            folder.mkdir(exist_ok=True)
            with (folder / "sdk.log").open("a") as log:
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        str(Path(__file__).resolve()),
                        "--submit",
                        *(["--paired-500"] if paired else []),
                        "--index",
                        str(job["index"]),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            print("started", job["index"], job["name"], flush=True)
            active.append((job, proc))
            time.sleep(2)
        else:
            time.sleep(4)
        for job, proc in active.copy():
            if proc.poll() is None:
                continue
            active.remove((job, proc))
            if proc.returncode:
                failed.append(job["index"])
            print("finished", job["index"], "exit", proc.returncode, flush=True)
    if failed:
        raise SystemExit(f"unsaved request indices: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit", action="store_true")
    parser.add_argument(
        "--paired-500",
        action="store_true",
        help="graph and Sudoku only, five runs each",
    )
    parser.add_argument("--index", type=int, choices=range(1, 21))
    args = parser.parse_args()
    if args.paired_500:
        schedule = paired_jobs()
        matrices = {t: paired_input(t)[1] for t in PAIR_HASHES}
    else:
        schedule = jobs()
        matrices = {"queens": frozen()[1]}
    if args.index and args.index > len(schedule):
        parser.error("index outside selected experiment")
    if not args.submit:
        for job in schedule:
            req = build(job, matrices[job.get("task", "queens")])
            print(job["index"], req.task_name, req.sample_number, req.matrix.shape)
    elif args.index is not None:
        selected = schedule[args.index - 1]
        run_one(
            selected,
            matrices[selected.get("task", "queens")],
            PAIR_OUT if args.paired_500 else OUT,
        )
    else:
        launch(args.paired_500)

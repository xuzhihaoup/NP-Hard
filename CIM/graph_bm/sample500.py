"""Precommitted, paired 960-node hardware test. Offline unless --submit/--fetch is used."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import subprocess
import sys
import time
import numpy as np

from real_cim import BASE, TASKS, checkpoint, fetch_existing, save, sha, submit_matrix

SEED = 20261224
ROWS = 500
MODE = "sampling"
OUT = BASE / "kaiwu-sampling500-v1"
STRATA = (("block", 6), ("band_sparse", 2), ("band_dense", 2))


def select(names):
    """Sample by family only. No grades, targets, or observed energies as inputs."""
    rng = np.random.default_rng(SEED)
    graphs = []
    for prefix, n in STRATA:
        pool = sorted(key for key in names if key.startswith(f"{prefix}-960-"))
        if len(pool) != n * 2:
            raise ValueError("unexpected pool of certified test graphs")
        graphs.extend(rng.choice(pool, n, replace=False).tolist())
    if len(set(graphs)) != 10:
        raise ValueError("need ten distinct graphs")
    return graphs


def build():
    from export_cim import compile_graph
    from model import load_model

    # Interleave problems, rotating task order, without reassignment after submission.
    with np.load(BASE / "heldout.npz", allow_pickle=False) as bank:
        names = select(bank.files)
        for index, key in enumerate(names):
            a = bank[key]
            order = TASKS[index % 4 :] + TASKS[: index % 4]
            for task in order:
                f = checkpoint(task)
                matrix, scale, offset, refs = compile_graph(a, load_model(f))
                with np.load(
                    BASE / "cim" / f"{key}-{task}.npz", allow_pickle=False
                ) as orig:
                    np.testing.assert_array_equal(matrix, orig["matrix"])
                    if (scale, offset, refs) != (
                        orig["scale"].item(),
                        orig["offset"].item(),
                        orig["refs"].item(),
                    ):
                        raise ValueError("matrix metadata mismatch")
                m = matrix.astype(np.int16)
                job = f"g{index + 1:02d}_{task}"
                plan = dict(
                    job=job,
                    task=task,
                    n=960,
                    graph=key,
                    graph_sha=sha(a),
                    mode=MODE,
                    sampling_rows=ROWS,
                    task_name=f"gb5_{job}_{sha(m)[:14]}",
                    checkpoint=hashlib.sha256(f.read_bytes()).hexdigest(),
                    refs=refs,
                    scale=scale,
                    offset=offset,
                    spins=len(m),
                    sha=sha(m),
                    seed=SEED,
                )
                yield plan, m


def freeze():
    OUT.mkdir(exist_ok=True)
    plans = []
    for p, m in build():
        folder = OUT / p["job"]
        folder.mkdir(exist_ok=True)
        path = folder / "input.npz"
        if not path.exists():
            save(path, matrix=m)
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["matrix"], m)
        plans.append(p)
    if len(plans) != 40 or len({p["task_name"] for p in plans}) != 40:
        raise ValueError("unexpected job count")
    path = OUT / "manifest.json"
    if path.exists() and plans != json.loads(path.read_text()):
        raise ValueError("refuse to change a frozen run")
    if not path.exists():
        path.write_text(json.dumps(plans, indent=2))
    print(
        "verified",
        len(plans),
        "requests,",
        sorted(set(p["spins"] for p in plans)),
        "spins",
        flush=True,
    )


def manifest():
    plans = json.loads((OUT / "manifest.json").read_text())
    with np.load(BASE / "heldout.npz", allow_pickle=False) as z:
        graphs = select(z.files)
    keys = {f"g{j:02d}_{t}" for j in range(1, 11) for t in TASKS}
    if len(plans) != 40 or {p["job"] for p in plans} != keys:
        raise ValueError("invalid request list")
    for p in plans:
        idx = graphs.index(p["graph"]) + 1
        if (
            p["job"] != f"g{idx:02d}_{p['task']}"
            or p["mode"] != MODE
            or p["sampling_rows"] != ROWS
            or p["task_name"] != f"gb5_{p['job']}_{p['sha'][:14]}"
            or p["checkpoint"]
            != hashlib.sha256(checkpoint(p["task"]).read_bytes()).hexdigest()
        ):
            raise ValueError("invalid plan")
    return plans


def read(p):
    with np.load(OUT / p["job"] / "input.npz", allow_pickle=False) as z:
        m = z["matrix"]
    if m.shape != (p["spins"], p["spins"]) or len(m) > 1000 or sha(m) != p["sha"]:
        raise ValueError("frozen input changed")
    return m


def execute(p, action):
    folder = OUT / p["job"]
    with (folder / ".job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder / "raw.npz").is_file():
            return
        m = read(p)
        if action == "fetch" or (folder / "started.json").exists():
            fetch_existing(folder, p, m)
        elif action == "submit":
            with (folder / "started.json").open("x") as f:
                json.dump(dict(task=p["task_name"], time=time.time()), f)
            submit_matrix(folder, p["task_name"], MODE, m, ROWS)
        else:
            raise ValueError("unknown action")


def status(plans):
    for task in TASKS:
        folders = [OUT / p["job"] for p in plans if p["task"] == task]
        print(
            task,
            dict(
                Counter(
                    "done"
                    if (d / "raw.npz").exists()
                    else "started"
                    if (d / "started.json").exists()
                    else "new"
                    for d in folders
                )
            ),
        )


def launch(plans, action):
    # Separate processes isolate the SDK's global checkpoint directory.
    def worker(p):
        folder = OUT / p["job"]
        if (folder / "raw.npz").is_file():
            return 0
        with (folder / "device.log").open("a") as f:
            code = subprocess.call(
                [sys.executable, "-u", __file__, action, "--job", p["job"]],
                stdout=f,
                stderr=f,
            )
        print(p["job"], code, flush=True)
        return code

    with (OUT / ".batch.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(10) as pool:
            pending = []
            for p in plans:
                if (OUT / p["job"] / "raw.npz").is_file():
                    continue
                pending.append(pool.submit(worker, p))
                time.sleep(2)
            codes = [w.result() for w in pending]
    if any(codes):
        raise SystemExit(1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["prepare", "status", "submit", "fetch"])
    cli.add_argument("--job")
    args = cli.parse_args()
    if args.action == "prepare":
        freeze()
    elif args.action == "status":
        status(manifest())
    elif args.job:
        execute(next(p for p in manifest() if p["job"] == args.job), args.action)
    else:
        launch(manifest(), args.action)

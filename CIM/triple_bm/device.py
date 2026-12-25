"""Offline compilation by default. One 500-row sampling task for each 960-bit instance."""

import argparse
import hashlib
import json
import sys
import numpy as np

from energy import HERE, OUT, expand, features, read_model
from data import TASKS
from prepare import checkpoint

sys.path.insert(0, str(HERE.parent / "pure_bm"))
from hardware import save, sha, submit_matrix
from continuous_device import fetch_existing

DEVICE = OUT / "kaiwu500"
ROWS = 500
MODE = "sampling"
JOBS = tuple(f"{task}_960_{i:02d}" for i in range(10) for task in TASKS)


def compile_model(n, t, theta):
    from bit_bm import Polynomial
    from bit_eval import compile_aligned

    b, w = expand(n, t, theta)
    i, j = np.nonzero(np.triu(w, 1))
    p = Polynomial(b, np.column_stack((i, j)), w[i, j])
    m, scale, offset, refs = compile_aligned(p, 1.0, max_refs=8)
    if refs == 1 and not m[-1].any():
        m = m[:-1, :-1]
        refs = 0
    if len(m) > 1000:
        raise OverflowError("insufficient spins")
    raw = m[:n, :n].astype(np.int64)
    np.testing.assert_array_equal(-8 * raw, w * scale)
    np.testing.assert_array_equal(4 * (raw.sum(1) - m[:n, n:].sum(1)), b * scale)
    baseline = np.r_[-np.ones(n, int), np.ones(refs, int)]
    assert offset * scale == baseline @ m @ baseline
    return m.astype(np.int16), scale, offset, refs


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def name(key, m):
    return "tbm1_" + key + "_" + sha(m)[:12]


def build(key, t):
    task, ns, _ = key.split("_")
    n = int(ns)
    f = checkpoint(task)
    theta = read_model(f)
    m, scale, offset, refs = compile_model(n, t, theta)
    x = np.vstack(
        [
            np.zeros(n, int),
            np.ones(n, int),
            np.random.default_rng(219).integers(2, size=(8, n)),
        ]
    )
    s = np.column_stack((2 * x - 1, np.ones((len(x), refs), int)))
    np.testing.assert_array_equal(
        offset - ((s @ m) * s).sum(1) / scale, features(n, t, x) @ theta
    )
    return dict(
        job=key,
        n=n,
        triples=len(t),
        task=task,
        mode=MODE,
        sampling_rows=ROWS,
        task_name=name(key, m),
        sha=sha(m),
        input_sha=sha(t),
        checkpoint=digest(f),
        refs=refs,
        width=len(m),
        scale=scale,
        offset=offset,
    ), m


def prepare():
    DEVICE.mkdir(exist_ok=True, parents=True)
    plans = []
    with np.load(OUT / "inputs.npz") as ds:
        for key in JOBS:
            plan, m = build(key, ds[key])
            folder = DEVICE / key
            folder.mkdir(exist_ok=True)
            file = folder / "input.npz"
            if file.exists():
                with np.load(file) as z:
                    np.testing.assert_array_equal(z["matrix"], m)
            else:
                save(file, matrix=m)
            plans.append(plan)
    if len({p["sha"] for p in plans}) != len(JOBS):
        raise ValueError("unexpected repeated input")
    target = DEVICE / "manifest.json"
    if target.exists() and json.loads(target.read_text()) != plans:
        raise ValueError("frozen plan changed")
    if not target.exists():
        target.write_text(json.dumps(plans, indent=2))
    for task in TASKS:
        rows = [p for p in plans if p["task"] == task]
        print(task, len(rows), sorted({p["width"] for p in rows}), ROWS)


def read(key):
    if key not in JOBS:
        raise ValueError("not a planned job")
    p = json.loads((DEVICE / "manifest.json").read_text())[JOBS.index(key)]
    with np.load(DEVICE / key / "input.npz") as z:
        m = z["matrix"]
    task = key.split("_")[0]
    if (
        p["job"] != key
        or p["mode"] != "sampling"
        or p["sampling_rows"] != ROWS
        or p["sha"] != sha(m)
        or p["task_name"] != name(key, m)
        or p["checkpoint"] != digest(checkpoint(task))
        or m.shape != (p["width"], p["width"])
        or p["width"] > 1000
    ):
        raise ValueError("task mismatch")
    return p, m


def run(key, action):
    p, m = read(key)
    folder = DEVICE / key
    if (folder / "raw.npz").exists():
        return
    started = folder / "started"
    if action == "fetch" or started.exists():
        fetch_existing(folder, p, m)
    elif action == "submit":
        with started.open("x") as f:
            f.write(p["task_name"])
        submit_matrix(folder, p["task_name"], p["mode"], m, ROWS)
    else:
        raise ValueError("unknown action")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["prepare", "submit", "fetch", "status"])
    cli.add_argument("--job", choices=JOBS)
    args = cli.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "status":
        for task in TASKS:
            jobs = [DEVICE / k for k in JOBS if k.startswith(task)]
            print(
                task,
                "started",
                sum((p / "started").exists() for p in jobs),
                "saved",
                sum((p / "raw.npz").exists() for p in jobs),
            )
    elif args.job:
        run(args.job, args.action)
    else:
        cli.error("specify --job")

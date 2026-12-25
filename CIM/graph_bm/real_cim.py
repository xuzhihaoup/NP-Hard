"""Frozen graph BM requests. No labels, witnesses or objective values sent to Kaiwu."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pure_bm"))
from hardware import pack_blocks, save, sha, submit_matrix  # noqa: E402
from continuous_device import fetch_existing  # noqa: E402

BASE = HERE / "outputs/v1"
ROOT = BASE / "kaiwu-band-v1"
TASKS = ("maxcut", "mis", "clique", "cover")
JOBS = TASKS + ("small",)
MODE = "optimization"


def graph_key(n):
    return f"band_sparse-{n}-w9-p0.7"


def checkpoint(t):
    return BASE / "seed-17" / t / "integer.json"


def name(job, m):
    return f"gb1_{job}_{sha(m)[:14]}"


def build(job):
    from export_cim import compile_graph
    from model import load_model

    n = 192 if job == "small" else 960
    with np.load(BASE / "heldout.npz", allow_pickle=False) as bank:
        a = bank[graph_key(n)]
    blocks, meta = [], []
    for t in TASKS if job == "small" else (job,):
        f = checkpoint(t)
        m, scale, offset, refs = compile_graph(a, load_model(f))
        if n == 960:
            with np.load(BASE / "cim" / f"{graph_key(n)}-{t}.npz") as prev:
                np.testing.assert_array_equal(prev["matrix"], m)
                assert (
                    prev["scale"].item(),
                    prev["offset"].item(),
                    prev["refs"].item(),
                ) == (scale, offset, refs)
        m = m.astype(np.int16)
        blocks.append(m)
        meta.append(
            dict(
                task=t,
                checkpoint=hashlib.sha256(f.read_bytes()).hexdigest(),
                matrix_sha=sha(m),
                refs=refs,
                offset=offset,
                scale=scale,
            )
        )
    packed, spans = pack_blocks(blocks, max_spins=1000)
    for record, sl in zip(meta, spans, strict=True):
        record.update(start=sl.start, stop=sl.stop)
    return dict(
        job=job,
        graph=graph_key(n),
        n=n,
        graph_sha=sha(a),
        blocks=meta,
        mode=MODE,
        task_name=name(job, packed),
        sha=sha(packed),
        spins=len(packed),
    ), packed


def read(job):
    folder = ROOT / job
    plan = json.loads((folder / "plan.json").read_text())
    with np.load(folder / "input.npz", allow_pickle=False) as f:
        m = f["matrix"]
    if (
        plan["job"] != job
        or plan["mode"] != MODE
        or plan["task_name"] != name(job, m)
        or plan["sha"] != sha(m)
        or m.shape != (plan["spins"],) * 2
        or len(m) > 1000
    ):
        raise ValueError("invalid frozen request")
    return plan, m


def freeze():
    plans = []
    for job in JOBS:
        p, m = build(job)
        folder = ROOT / job
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "plan.json").exists():
            saved, old = read(job)
            if p != saved or not np.array_equal(m, old):
                raise ValueError("experiment changed")
        else:
            save(folder / "input.npz", matrix=m)
            (folder / "plan.json").write_text(json.dumps(p, indent=2))
        plans.append(p)
        print(job, p["task_name"], m.shape, int(m.min()), int(m.max()))
    (ROOT / "manifest.json").write_text(json.dumps(plans, indent=2))


def execute(job, action):
    folder = ROOT / job
    plan, m = read(job)
    if (folder / "raw.npz").is_file():
        return
    if action == "fetch" or (folder / "started").exists():
        fetch_existing(folder, plan, m)
    elif action == "submit":
        with (folder / "started").open("x") as f:
            f.write(plan["task_name"])
        submit_matrix(folder, plan["task_name"], MODE, m, 10)
    else:
        raise ValueError("unexpected action")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "submit", "fetch"])
    p.add_argument("--job", choices=JOBS)
    args = p.parse_args()
    if args.action == "prepare":
        freeze()
    elif args.job is not None:
        execute(args.job, args.action)
    else:
        p.error("specify --job")

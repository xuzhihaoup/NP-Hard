"""Three fixed hardware requests using the four frozen balanced_bm seed-17 exports."""

import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch
from cram4x4_cim.kaiwu_backend import (
    CIMRequest,
    KaiwuBackend,
    pack_blocks,
    normalize_spin_result,
)
from holdout import cases_for
from relations import load, predict
from model import upper_to_matrix
from solve import condition, integer_unit, compile_matrix

BASE = Path("outputs/relations")
OUT = Path("outputs/hardware-relations-v1")
JOBS = {
    "std": ("standard300-d5-0",),
    "typed": ("typed300-d5-0",),
    "pack": ("test-373713", "standard150-d3-0"),
}


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def save(path, **data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **data)
    tmp.replace(path)


def example(name):
    task = "sudoku" if name.startswith("test-") else "color"
    return next(
        ex for ex in cases_for(task, BASE / "confirm.npz", True) if ex.name == name
    )


@torch.no_grad()
def prepare(job):
    parts = []
    details = []
    for name in JOBS[job]:
        ex = example(name)
        root = BASE / f"{ex.family}-balanced_bm-17"
        ck = root / "final.pt"
        model, cfg = load(ck)
        if (cfg["task"], cfg["mode"], cfg["seed"], cfg["steps"]) != (
            ex.family,
            "balanced_bm",
            17,
            1200,
        ):
            raise ValueError("unexpected checkpoint")
        a, rho = map(float, model.scalars())
        mask = upper_to_matrix(ex.inst.width, predict(model, ex.inst))
        free, w, b = condition(mask, ex.fixed)
        unit = integer_unit(w, b, a, rho)
        matrix = compile_matrix(w, b, a, rho, unit)
        with np.load(root / f"{name}-int8.npz", allow_pickle=False) as z:
            for key, value in [
                ("matrix", matrix),
                ("fixed", ex.fixed),
                ("free", free),
                ("unit", unit),
                ("A", a),
                ("rho", rho),
            ]:
                if not np.array_equal(z[key], value):
                    raise ValueError(f"{name} inconsistent {key}")
        parts.append(matrix)
        details.append(
            dict(
                name=name,
                spins=len(matrix),
                checkpoint=hashlib.sha256(ck.read_bytes()).hexdigest(),
                export_sha256=digest(matrix),
                unit=unit,
                A=a,
                rho=rho,
                effective_rho=round(unit * rho / 2) * 2 / unit,
            )
        )
    matrix, spans = pack_blocks(parts, max_spins=1000)
    for data, s in zip(details, spans, strict=True):
        data.update(start=s.start, stop=s.stop)
    fp = digest(matrix)
    plan = dict(
        job=job,
        name=f"ug17r_{job}_{fp[:14]}",
        matrix_sha256=fp,
        blocks=details,
        spins=len(matrix),
        max_spins=1000,
        samples=2000,
        perturbation=0,
        selection="first minimum integer energy per block over all returned rows",
    )
    dest = OUT / job
    dest.mkdir(parents=True, exist_ok=True)
    manifest = dest / "plan.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != plan:
            raise ValueError("existing hardware plan changed")
    else:
        save(dest / "input.npz", matrix=matrix)
        write(manifest, plan)
    return plan


def read_input(job):
    folder = OUT / job
    plan = json.loads((folder / "plan.json").read_text())
    with np.load(folder / "input.npz", allow_pickle=False) as z:
        matrix = z["matrix"]
    if (
        plan["job"] != job
        or digest(matrix) != plan["matrix_sha256"]
        or plan["name"] != f"ug17r_{job}_{digest(matrix)[:14]}"
        or plan["samples"] != 2000
    ):
        raise ValueError("invalid request manifest")
    return plan, matrix


def request(job):
    dest = OUT / job
    with (dest / ".lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, matrix = read_input(job)
        if (dest / "raw.npz").exists():
            return
        backend = KaiwuBackend(
            checkpoint_dir=(dest / "kaiwu_checkpoints").resolve(),
            poll_seconds=10,
            timeout_seconds=1800,
            max_attempts=5,
        )
        req = CIMRequest(
            matrix=matrix,
            task_name=plan["name"],
            sample_number=2000,
            sort_solutions=False,
            max_spins=1000,
            task_mode="sampling",
            requested_device_profile="spqc-1000",
        )
        t = time.monotonic()
        print("request", job, plan["name"], flush=True)
        spins = normalize_spin_result(backend.solve(req), len(matrix))
        meta = backend.solve_records[-1]
        meta["wall_seconds"] = time.monotonic() - t
        save(dest / "raw.npz", spins=spins, record=json.dumps(meta))
        print("received", job, spins.shape, flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["preflight", "run", "replay"])
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.action in ("preflight", "run"):
        for job in JOBS:
            info = prepare(job)
            print(job, info["spins"], info["name"], flush=True)
    if args.action == "run":
        pending = [k for k in JOBS if not (OUT / k / "raw.npz").exists()]
        if pending:
            with mp.get_context("spawn").Pool(len(pending)) as pool:
                pool.map(request, pending, chunksize=1)
    if args.action == "replay":
        from hardware_review import review

        review()


if __name__ == "__main__":
    main()

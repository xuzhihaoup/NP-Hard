"""Frozen 3-colour models. Preflight, submit or replay one batch of real Kaiwu measurements."""

# ruff: noqa: E402
# Import sibling packages after setting their project-relative search paths.
from __future__ import annotations

import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
for pkg in (ROOT, ROOT.parent / "cram4x4_cim", ROOT.parent / "cram9x9_cim"):
    sys.path.insert(0, str(pkg / "src"))

from cram4x4_cim.kaiwu_backend import CIMRequest, KaiwuBackend, normalize_spin_result
from graph_coloring_cim.encoding import BITS, compile_int8, extend, to_qubo
from graph_coloring_cim.graph import Graph, planted, violations
from graph_coloring_cim.model import project
from graph_coloring_cim.sampling import energy


CASES = [
    (task, n, d)
    for n, d in [(498, 4), (300, 4), (400, 4), (498, 3), (498, 5)]
    for task in ("standard", "typed")
]
ROWS = 2000
REFS = 4


def digest(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def write_json(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False))
    tmp.replace(path)


def save_npz(path, **data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **data)
    tmp.replace(path)


def prepare(output, models, task, n, degree):
    ckpt = models / f"{task}-17/model.npz"
    with np.load(ckpt, allow_pickle=False) as z:
        b, tables = project(z["theta"])
    seed = [20261221, n, degree, 0]
    graph, reference = planted(task, n, degree, seed)
    fields, ext, p = extend(graph, b, tables)
    q = to_qubo(graph, b, tables, p)
    enc, matrix, scale = compile_int8(q)
    # The backend hashes contiguous int16 bytes, even though values fit int8.
    matrix = matrix.astype(np.int16)
    bits = BITS[reference].ravel()
    spins = np.r_[bits * 2 - 1, np.ones(REFS)]
    if (
        violations(task, graph, reference)
        or q.energy(bits) != 0
        or enc.offset - (spins @ matrix @ spins) / scale != 0
    ):
        raise ValueError("the generated witness or its encoding was invalid")
    folder = output / f"{task}-n{n}-d{degree}"
    folder.mkdir(parents=True, exist_ok=True)
    fingerprint = digest(matrix)
    plan = dict(
        task=task,
        n=n,
        degree=degree,
        edges=len(graph.edges),
        seed=seed,
        graph_sha256=digest(graph.edges),
        checkpoint_sha256=sha256(ckpt.read_bytes()).hexdigest(),
        matrix_sha256=fingerprint,
        spins=len(matrix),
        logical=2 * n,
        refs=REFS,
        requested_rows=ROWS,
        mode="sampling",
        capacity=1000,
        scale=scale,
        minimum=int(matrix.min()),
        maximum=int(matrix.max()),
        offset=enc.offset,
        task_name=f"gc3_{task[0]}{n}d{degree}_v1_{fingerprint[:12]}",
        perturbation=0,
        selection="first global minimum over all returned rows",
    )
    if (folder / "plan.json").exists():
        if json.loads((folder / "plan.json").read_text()) != plan:
            raise ValueError("existing case differs from this input")
    else:
        save_npz(
            folder / "input.npz",
            matrix=matrix,
            edges=graph.edges,
            fields=fields,
            ext=ext,
        )
        write_json(folder / "plan.json", plan)
    return folder, plan


def request_for(plan, matrix):
    if digest(matrix) != plan["matrix_sha256"] or matrix.shape != (plan["spins"],) * 2:
        raise ValueError("matrix mismatch")
    return CIMRequest(
        matrix=matrix,
        task_name=plan["task_name"],
        sample_number=ROWS,
        max_spins=1000,
        requested_device_profile="spqc-1000",
        task_mode="sampling",
        sort_solutions=False,
    )


def analyze(plan, graph, matrix, raw, fields, ext):
    """先从所有行中选最低整数能量，再对齐参考位并判题。"""
    s = raw.astype(np.float64)
    integer = -np.einsum("bi,bi->b", s @ matrix, s)
    j = int(integer.argmin())
    aligned = (raw[:, -REFS:] == raw[:, [-1]]).all(1)
    decoded = raw[:, :-REFS] * raw[:, [-1]]
    bits = (decoded + 1) // 2
    x = bits[:, 0::2] * 2 + bits[:, 1::2]
    illegal = (x == 3).sum(1)
    assigned = aligned & (illegal == 0)
    logical = plan["offset"] + integer / plan["scale"]
    # 检查所有对齐样本，包括含 11 的行。求和使用浮点，防止整数溢出。
    if aligned.any() and not np.allclose(
        energy(graph, fields, ext, x[aligned]), logical[aligned], atol=1e-8, rtol=0
    ):
        raise ValueError("decoded energy does not match matrix")
    conflicts = np.full(len(raw), -1)
    for i in np.flatnonzero(assigned):
        conflicts[i] = violations(plan["task"], graph, x[i])
    valid = assigned & (conflicts == 0)
    return dict(
        returned=len(raw),
        aligned=int(aligned.sum()),
        decoded=int(assigned.sum()),
        valid_rows=int(valid.sum()),
        unique_valid=len(np.unique(x[valid], axis=0)),
        min_rows=int((integer == integer[j]).sum()),
        selected_row=j,
        integer_energy=int(integer[j]),
        aligned_selected=bool(aligned[j]),
        energy=float(logical[j]) if aligned[j] else None,
        invalid_codes=int(illegal[j]) if aligned[j] else None,
        violations=int(conflicts[j]) if assigned[j] else None,
        colors=x[j].tolist() if aligned[j] else None,
        solved=bool(valid[j]),
    )


def execute(folder, plan, backend):
    with np.load(folder / "input.npz", allow_pickle=False) as z:
        matrix, edges, fields, ext = (
            z[k] for k in ("matrix", "edges", "fields", "ext")
        )
    graph = Graph(plan["n"], edges)
    if digest(edges) != plan["graph_sha256"]:
        raise ValueError("graph changed")
    request = request_for(plan, matrix)
    dest = folder / "raw.npz"
    if not dest.exists():
        if backend is None:
            raise FileNotFoundError(dest)
        print(f"request {plan['task_name']} {len(matrix)} spins", flush=True)
        start = time.monotonic()
        raw = normalize_spin_result(backend.solve(request), len(matrix))
        record = backend.solve_records[-1]
        record["wall_seconds"] = time.monotonic() - start
        save_npz(dest, spins=raw, record=np.array(json.dumps(record)))
    with np.load(dest, allow_pickle=False) as z:
        raw = z["spins"]
        record = json.loads(z["record"].item())
    if (
        record["task_name"] != plan["task_name"]
        or record["matrix_sha256"] != plan["matrix_sha256"]
        or digest(raw) != record["result_sha256"]
        or raw.shape[1] != len(matrix)
    ):
        raise ValueError("saved result does not match request")
    result = analyze(plan, graph, matrix, raw, fields, ext)
    write_json(folder / "results.json", dict(plan=plan, record=record, result=result))
    print(
        folder.name,
        {
            k: result[k]
            for k in (
                "returned",
                "aligned",
                "decoded",
                "valid_rows",
                "energy",
                "invalid_codes",
                "violations",
                "solved",
            )
        },
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preflight", "run", "replay", "queue"])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/cim-1000-v1")
    parser.add_argument("--models", type=Path, default=ROOT / "outputs/three-color-v1")
    parser.add_argument(
        "--limit",
        type=int,
        default=len(CASES),
        help="number of cases in the fixed prefix including existing results",
    )
    args = parser.parse_args()
    if not 1 <= args.limit <= len(CASES):
        parser.error("limit outside fixed suite")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.action == "queue":
        # Only pre-submit already planned tasks, using the same key/CSV as the result collector.
        # No per-case worker loops and no extra repetitions.
        with (args.output / ".queue.lock").open("a") as queue_lock:
            fcntl.flock(queue_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            backend = KaiwuBackend(checkpoint_dir=args.output / "kaiwu_checkpoints")
            kw, mode = backend._connect()
            for task, n, d in reversed(CASES[: args.limit]):
                folder = args.output / f"{task}-n{n}-d{d}"
                marker = folder / "queued.json"
                if marker.exists() or (folder / "raw.npz").exists():
                    continue
                plan = json.loads((folder / "plan.json").read_text())
                log = args.output / "submit.log"
                if log.exists() and (
                    "request " + plan["task_name"] + " "
                ) in log.read_text(errors="ignore"):
                    continue
                with np.load(folder / "input.npz", allow_pickle=False) as z:
                    request = request_for(plan, z["matrix"])
                start = time.time()
                optimizer = kw.cim.CIMOptimizer(
                    task_name=request.task_name,
                    wait=False,
                    task_mode=mode.SAMPLING,
                    sample_number=request.sample_number,
                )
                ready = optimizer.solve(
                    request.matrix, negtail_flip=False, sort_solutions=False
                )
                write_json(
                    marker,
                    dict(
                        task_name=request.task_name,
                        matrix_sha256=digest(request.matrix),
                        started_at=start,
                        first_check=time.time(),
                        ready=ready is not None,
                    ),
                )
                print("queued", request.task_name, flush=True)
        return
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        backend = None
        if args.action == "run":
            backend = KaiwuBackend(
                checkpoint_dir=args.output / "kaiwu_checkpoints",
                poll_seconds=5,
                timeout_seconds=1800,
                max_attempts=5,
            )
        for task, n, d in CASES[: args.limit]:
            if args.action == "replay":
                folder = args.output / f"{task}-n{n}-d{d}"
                plan = json.loads((folder / "plan.json").read_text())
            else:
                folder, plan = prepare(args.output, args.models, task, n, d)
            if args.action == "preflight":
                print(folder.name, plan["spins"], plan["minimum"], plan["maximum"])
            else:
                execute(folder, plan, backend)


if __name__ == "__main__":
    main()

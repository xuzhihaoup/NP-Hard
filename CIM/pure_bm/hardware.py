"""Matched Kaiwu requests for frozen pure BM models. Only 'submit' uses the SDK."""

# ruff: noqa: E402
import argparse
import fcntl
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE / "outputs" / "kaiwu-paired-v1"
sys.path.insert(0, str(HERE.parent / "cram4x4_cim/src"))
from cram4x4_cim.kaiwu_backend import CIMRequest, KaiwuBackend, pack_blocks

TASKS = ("color", "sudoku")
ONEHOT = "sudoku_onehot"
MODES = ("optimization", "sampling")


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def save(path, **kw):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **kw)
    tmp.replace(path)


def instances(task):
    import torch
    from train import load, planted, OUT
    from cases import CONFIRM

    torch.set_num_threads(1)
    name = "graph-17" if task == "color" else "long-smooth-17"
    ckpt = OUT / name / "model.pt"
    fingerprint = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    if task == "color":
        graph, _ = planted("standard", 498, 5, [20261226, 0, 498, 5, 0])
        k = load("graph", 17)(3).detach().numpy()
        yield (
            "standard498-d5-0",
            graph.edges[:, :2],
            k[graph.edges[:, 2]],
            np.full(498, -1),
            fingerprint,
        )
    else:
        k = load("smooth", 17, "long-")(9).detach().numpy()
        pairs = np.column_stack(np.triu_indices(81, 1))
        with np.load(CONFIRM, allow_pickle=False) as z:
            for i, given in zip(z["indices"][:2], z["given"][:2], strict=True):
                yield f"test-{i}", pairs, k, given, fingerprint


def compile_onehot(pairs, k, fixed):
    """Use exactly the conditional one-hot compilation from hardware_neighbors."""
    from audit import (
        compile_multi_reference_encoding,
        quantize_zero_preserving,
        qubo_to_ising,
    )
    from cram4x4_cim.energy import CategoricalEnergy
    from cram4x4_cim.encoding import categorical_to_qubo

    d = k.shape[1]
    base = CategoricalEnergy(k, np.zeros((len(fixed), d)), pairs)
    reduced, free = base.reduce_clues(fixed)
    np.testing.assert_array_equal(free, np.flatnonzero(fixed < 0))
    qubo = categorical_to_qubo(reduced, onehot_penalty=8.0)
    enc = compile_multi_reference_encoding(
        qubo_to_ising(qubo), reference_spins=4, synchronization_penalty=2.0
    )
    quantized = quantize_zero_preserving(enc.matrix)
    x = np.tile(fixed, (32, 1))
    x[:, free] = np.random.default_rng(13).integers(d, size=(len(x), len(free)))
    bits = np.eye(d, dtype=int)[x[:, free]].reshape(len(x), -1)
    spins = np.column_stack([2 * bits - 1, np.ones((len(x), 4), dtype=int)])
    raw = base.evaluate(x)
    err = max(
        float(np.abs(raw - e).max())
        for e in (qubo.energy(bits), enc.energy(spins), enc.energy(-spins))
    )
    if err > 1e-7:
        raise ArithmeticError("one-hot matrix differs from native energy")
    return dict(
        free=len(free),
        spins=len(enc.matrix),
        max_difference=err,
        scale=quantized.scale,
        nonzero_lost=quantized.nonzero_to_zero,
        nonzeros=quantized.nonzero_coefficients,
        onehot_penalty=8.0,
        bits_per_site=d,
    ), quantized.integer


def prepare(task):
    from audit import compile_check

    parts, blocks = [], []
    for name, pairs, k, fixed, fp in instances(task):
        if task == ONEHOT:
            info, matrix = compile_onehot(pairs, k, fixed)
        else:
            info, matrix = compile_check(pairs, k, fixed, export=True)
        parts.append(matrix)
        blocks.append(
            dict(name=name, checkpoint_sha256=fp, matrix_sha256=sha(matrix), **info)
        )
    matrix, spans = pack_blocks(parts, max_spins=1000)
    if task == ONEHOT:
        if [b["name"] for b in blocks] != ["test-76478", "test-407015"] or [
            len(m) for m in parts
        ] != [499, 499]:
            raise ValueError("expected the original two 55-blank boards")
        if (ROOT / "sudoku" / "plan.json").exists():
            original, _ = read("sudoku")
            for old, new in zip(original["blocks"], blocks, strict=True):
                if (old["name"], old["checkpoint_sha256"]) != (
                    new["name"],
                    new["checkpoint_sha256"],
                ):
                    raise ValueError(
                        "compact comparison instance or checkpoint changed"
                    )
    for b, s in zip(blocks, spans, strict=True):
        b.update(start=s.start, stop=s.stop)
    if not 550 < len(matrix) <= 1000:
        raise ValueError("expected the large device class")
    plan = dict(
        task=task,
        blocks=blocks,
        spins=len(matrix),
        matrix_sha256=sha(matrix),
        selection="first minimum signed integer energy per block, all rows",
        references=4,
        sampling_rows=2000,
        perturbation=0,
    )
    dest = ROOT / task
    dest.mkdir(exist_ok=True, parents=True)
    manifest = dest / "plan.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != plan:
            raise ValueError("existing request differs, refusing to overwrite")
    else:
        save(dest / "input.npz", matrix=matrix)
        manifest.write_text(json.dumps(plan, indent=2))
    print(
        task,
        len(matrix),
        plan["matrix_sha256"][:12],
        [(b["name"], b["max_difference"]) for b in blocks],
    )


def read(task):
    folder = ROOT / task
    plan = json.loads((folder / "plan.json").read_text())
    with np.load(folder / "input.npz", allow_pickle=False) as z:
        matrix = z["matrix"]
    if (
        plan["task"] != task
        or sha(matrix) != plan["matrix_sha256"]
        or not 550 < len(matrix) <= 1000
    ):
        raise ValueError("unmatched submission matrix")
    return plan, matrix


def task_name(task, mode, matrix):
    return f"pbm1_{task}_{mode[:3]}_{sha(matrix)[:14]}"


def submit(task, mode):
    plan, matrix = read(task)
    if task == ONEHOT and (len(matrix) != 998 or plan["sampling_rows"] != 2000):
        raise ValueError("unexpected one-hot experiment")
    folder = ROOT / task / mode
    submit_matrix(
        folder, task_name(task, mode, matrix), mode, matrix, plan["sampling_rows"]
    )


def submit_matrix(folder, name, mode, matrix, sampling_rows):
    """Submit a frozen matrix once, keeping SDK state local to this request."""
    folder.mkdir(exist_ok=True)
    with (folder / ".lock").open("a") as guard:
        # A simultaneous replay waits for the same request to finish, then
        # reuses its raw file instead of calling the device a second time.
        fcntl.flock(guard, fcntl.LOCK_EX)
        if (folder / "raw.npz").exists():
            print("already saved", name, flush=True)
            return
        request = CIMRequest(
            matrix=matrix,
            task_name=name,
            task_mode=mode,
            sample_number=sampling_rows,
            sort_solutions=False,
            max_spins=1000,
            requested_device_profile="spqc-1000",
        )
        backend = KaiwuBackend(
            checkpoint_dir=folder / "checkpoints", poll_seconds=5, timeout_seconds=1800
        )
        print("request", request.task_name, len(matrix), flush=True)
        start = time.monotonic()
        rows = backend.solve(request)
        record = backend.solve_records[-1]
        record["requested_rows"] = sampling_rows if mode == "sampling" else None
        record["wall_seconds"] = time.monotonic() - start
        save(folder / "raw.npz", spins=rows, record=json.dumps(record))
        print(
            "received",
            request.task_name,
            rows.shape,
            round(record["wall_seconds"], 2),
            flush=True,
        )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["prepare", "submit"])
    cli.add_argument("--task", choices=(*TASKS, ONEHOT))
    cli.add_argument("--mode", choices=MODES)
    args = cli.parse_args()
    if args.action == "prepare":
        for task in (args.task,) if args.task else TASKS:
            prepare(task)
    else:
        if not args.task or not args.mode:
            cli.error("select one explicit task and mode")
        submit(args.task, args.mode)


if __name__ == "__main__":
    main()

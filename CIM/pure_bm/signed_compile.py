"""Historical native-category export with code penalties, for replay only.

For matching binary training and inference domains use bit_bm.py and bit_eval.py.
"""

import argparse
import json
from math import gcd
import numpy as np
import torch
from signed_audit import Frozen, BASE
from train import planted
from signed_eval import queen_cases
from cases import CONFIRM
from graph_coloring_cim.encoding import BITS, extend, to_qubo
from cram4x4_cim.encoding import QUBO, categorical_to_qubo, qubo_to_ising
from cram9x9_cim.encoding import (
    compile_multi_reference_encoding,
    maximum_zero_preserving_scale,
    quantize_zero_preserving,
)
from cram4x4_cim.energy import CategoricalEnergy
from cram4x4_cim.kaiwu_backend import pack_blocks
from nqueens_cim.multisize_inference import condition
from hardware import sha, save

JOBS = ("queens", "graph", "sudoku")
ROOT = BASE / "hardware"


def integer_fields(net, d):
    # Shift every candidate by the same constant, cancel a common factor.
    b = net.bias(d)
    div = gcd(net.m, *map(int, b - b.min()))
    return (b - b.min()) // div, div, int(b.min())


def exact_encoding(qubo):
    enc = compile_multi_reference_encoding(
        qubo_to_ising(qubo), reference_spins=4, synchronization_penalty=2.0
    )
    # All QUBO entries are integers. With four reference spins 32*M is integral.
    # Use the actual common denominator, which can divide 32 strictly.
    scaled = enc.matrix * 32
    if not np.array_equal(scaled, np.rint(scaled)):
        raise ValueError("expected an integer QUBO")
    common = int(np.gcd.reduce(np.abs(scaled.astype(np.int64)).ravel(), initial=32))
    step = 32 // common
    scale = step * int(maximum_zero_preserving_scale(enc.matrix) / step)
    if scale <= 0:
        raise OverflowError("no exact positive integer scale fits signed int8")
    quant = quantize_zero_preserving(enc.matrix, scale=scale)
    if quant.nonzero_to_zero or quant.maximum_absolute_error != 0:
        raise ArithmeticError("inexact integer coefficients")
    return enc, quant.integer, scale


def check(qubo, encoded, raw, div):
    enc, matrix, scale = exact_encoding(qubo)
    s = np.column_stack(
        [2 * encoded.astype(int) - 1, np.ones((len(encoded), 4), dtype=int)]
    )
    recovered = enc.offset - ((s @ matrix) * s).sum(1) / scale
    np.testing.assert_array_equal(qubo.energy(encoded) * div, raw)
    np.testing.assert_array_equal(recovered * div, raw)
    err = float(np.abs(enc.matrix * scale - matrix).max())
    if err != 0:
        raise ArithmeticError("not exact")
    return matrix.astype(np.int16), dict(
        spins=len(matrix),
        scale=scale,
        divisor=div,
        matrix_min=int(matrix.min()),
        matrix_max=int(matrix.max()),
        max_rounding_error=err,
        checked=len(raw),
        offset=enc.offset,
    )


def graph_matrix(net, rng):
    g, _ = planted("standard", 498, 5, [20261226, 0, 498, 5, 0])
    bias, div, shift = integer_fields(net, 3)
    gates = net.tables(3)
    k = gates // div
    _, _, penalty = extend(g, bias, k)
    qubo = to_qubo(g, bias, k, penalty)
    x = rng.integers(3, size=(32, g.n))
    encoded = BITS[x].reshape(len(x), -1)
    i, j, t = g.edges.T
    raw = net.bias(3)[x].sum(1) + gates[t, x[:, i], x[:, j]].sum(1) - shift * g.n
    matrix, info = check(qubo, encoded, raw, div)
    return [
        (
            matrix,
            dict(
                name="standard498-d5-0",
                constant_removed=shift * g.n,
                penalty_range=[int(penalty.min()), int(penalty.max())],
                **info,
            ),
        )
    ]


def queen_matrix(net, rng):
    clues = queen_cases(30)[220]["clues"]
    b, k, c = net.binary(30)
    free, matrix, linear, offset = condition(k, b, clues)
    div = gcd(net.m, *map(int, linear))
    qubo = QUBO(linear / div, matrix / div, 0.0)
    encoded = rng.integers(2, size=(32, len(free)))
    x = np.ones((len(encoded), 900), int)
    x[:, free] = encoded
    raw = x @ b + ((x @ k) * x).sum(1) // 2 - int(offset)
    matrix, info = check(qubo, encoded, raw, div)
    return [
        (
            matrix,
            dict(
                name="n30-k3-case0220",
                constant_removed=int(c + offset),
                clues=clues,
                **info,
            ),
        )
    ]


def sudoku_matrix(net, rng):
    bias, div, shift = integer_fields(net, 9)
    k = net.tables(9)
    pairs = np.column_stack(np.triu_indices(81, 1))
    base = CategoricalEnergy(k // div, np.broadcast_to(bias, (81, 9)), pairs)
    outputs = []
    with np.load(CONFIRM, allow_pickle=False) as z:
        for number, given in zip(z["indices"][:2], z["given"][:2], strict=True):
            reduced, free = base.reduce_clues(given)
            # Code penalty only. For nonnegative tables and a feasible zero-energy
            # board any positive penalty suffices. Do not silently drop unary costs.
            penalty = net.m // div
            qubo = categorical_to_qubo(reduced, onehot_penalty=penalty)
            x = np.tile(given, (32, 1))
            x[:, free] = rng.integers(9, size=(len(x), len(free)))
            encoded = np.eye(9, dtype=int)[x[:, free]].reshape(len(x), -1)
            i, j = pairs.T
            raw = (
                net.bias(9)[x].sum(1)
                + k[np.arange(len(k)), x[:, i], x[:, j]].sum(1)
                - 81 * shift
            )
            matrix, info = check(qubo, encoded, raw, div)
            outputs.append(
                (
                    matrix,
                    dict(
                        name=f"test-{number}",
                        constant_removed=81 * shift,
                        penalty=penalty,
                        **info,
                    ),
                )
            )
    return outputs


def prepare(job, model_name):
    net = Frozen(BASE / model_name)
    if net.task != job and not (job == "queens" and net.task == "queens_full"):
        raise ValueError("task mismatch")
    compiled = {"queens": queen_matrix, "graph": graph_matrix, "sudoku": sudoku_matrix}[
        job
    ](net, np.random.default_rng(13))
    matrix, spans = pack_blocks([a for a, _ in compiled], max_spins=1000)
    blocks = [
        dict(start=s.start, stop=s.stop, matrix_sha256=sha(a), **info)
        for (a, info), s in zip(compiled, spans, strict=True)
    ]
    plan = dict(
        task=job,
        model=model_name,
        bias_codes=net.bias(dict(queens=2, graph=3, sudoku=9)[job]).tolist(),
        m=net.m,
        unit=net.unit,
        spins=len(matrix),
        matrix_sha256=sha(matrix),
        blocks=blocks,
        sampling_rows=2000,
        references=4,
        perturbation=0,
    )
    folder = ROOT / model_name
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "plan.json"
    if manifest.exists() and json.loads(manifest.read_text()) != plan:
        raise ValueError("inconsistent export")
    save(folder / "input.npz", matrix=matrix)
    manifest.write_text(json.dumps(plan, indent=2))
    return plan


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--pattern", default="{job}-calibrated-{seed}")
    cli.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43, 71, 97, 113])
    cli.add_argument("--tasks", nargs="+", choices=JOBS, default=JOBS)
    args = cli.parse_args()
    torch.set_num_threads(1)
    for task in args.tasks:
        for seed in args.seeds:
            model_name = args.pattern.format(job=task, seed=seed)
            info = prepare(task, model_name)
            print(
                model_name,
                info["matrix_sha256"][:12],
                info["spins"],
                [b["scale"] for b in info["blocks"]],
            )

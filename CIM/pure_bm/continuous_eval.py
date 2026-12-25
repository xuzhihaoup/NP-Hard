"""Continuous full-visible BM and an offline replay of its quantized reference matrix."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import torch

from bit_bm import ROOT, Polynomial, kernel, load, occupancy, sudoku_layout
from bit_eval import (
    clues,
    check_sudoku,
    QUBO,
    qubo_to_ising,
    compile_reference_matrix,
    quantize_zero_preserving,
)
from cases import CONFIRM, judge
from multilevel_eval import FRESH, fingerprint, verify_split

DEST = ROOT / "continuous"


def model_dir(steps, seed):
    return ROOT / f"float4-{steps}-sudoku-{seed}"


def load_poly(root):
    model = load(root)
    if model.coupling != "continuous":
        raise ValueError("expected a continuous checkpoint")
    unit = torch.nn.functional.softplus(model.log_unit).item()
    return model, model.build(sudoku_layout(9)), unit


def compile_int8(poly, unit):
    """Condition first. Express E in units of Delta before scaling the complete matrix."""
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("expected positive finite energy unit")
    n = len(poly.b)
    q = np.zeros((n, n))
    i, j = poly.pairs.T
    np.add.at(q, (i, j), poly.costs / unit)
    ising = qubo_to_ising(QUBO(poly.b / unit, q + q.T, poly.constant / unit))
    original = compile_reference_matrix(ising)
    mapped = quantize_zero_preserving(original)
    matrix = mapped.integer
    return matrix, float(mapped.scale), float(ising.offset)


def from_int8(matrix):
    """Reverse -s'Ms, with the last spin fixed to +1, to integer binary coefficients."""
    m = np.asarray(matrix)
    if (
        m.ndim != 2
        or m.shape[0] != m.shape[1]
        or not np.issubdtype(m.dtype, np.integer)
        or not np.array_equal(m, m.T)
        or m.diagonal().any()
        or m.min() < -128
        or m.max() > 127
    ):
        raise ValueError("expected symmetric, zero-diagonal, signed int8-range matrix")
    w = m[:-1, :-1].astype(np.int64)
    h = m[:-1, -1].astype(np.int64)
    i, j = np.nonzero(np.triu(w, 1))
    return Polynomial(
        4 * (w.sum(1) - h),
        np.column_stack((i, j)),
        -8 * w[i, j],
        float(2 * h.sum() - w.sum()),
    )


def best_of_chains(poly, initial, temp_scale, seed, sweeps):
    # Never round continuous energies. Preserve the archive's initial state, update order
    # and relative temperature schedule for both polynomials.
    _, best = poly.sample(initial, 8 * temp_scale * np.geomspace(1, 0.04, sweeps), seed)
    scores = poly.score(best)
    return best[int(scores.argmin())]


def describe(bits, given):
    cells = bits.reshape(81, 9)
    counts = cells.sum(1)
    x = np.where(counts == 1, cells.argmax(1), -1)
    return dict(
        valid=judge(x, given, 9),
        missing=int((counts == 0).sum()),
        multi=int((counts > 1).sum()),
        active=np.flatnonzero(bits).tolist(),
        solution=x.tolist(),
    )


def trial(poly, unit, number, given, chains, sweeps):
    seed = 900000 + number
    fixed = clues(given, 9)
    reduced, free = poly.condition(fixed)
    m, scale, offset = compile_int8(reduced, unit)
    integer = from_int8(m)
    x0 = np.random.default_rng(seed).integers(
        2, size=(chains, len(free)), dtype=np.uint8
    )
    states = [
        best_of_chains(reduced, x0, unit, seed, sweeps),
        best_of_chains(integer, x0, scale, seed, sweeps),
    ]
    record = dict(
        index=number,
        scale=scale,
        offset=offset,
        spins=len(m),
        input_edges=len(reduced.pairs),
        rounded_zero=len(reduced.pairs) - len(integer.pairs),
    )
    for mode, state in zip(("float", "int8"), states, strict=True):
        bits = fixed.copy()
        bits[free] = state
        integer_energy = integer.score(state)[0]
        s = np.r_[2 * state.astype(np.int64) - 1, 1]
        assert integer_energy == -s @ m @ s
        e = poly.score(bits)[0] / unit
        np.testing.assert_allclose(reduced.score(state)[0] / unit, e, atol=1e-8, rtol=0)
        record[mode] = dict(
            **describe(bits, given),
            float_energy=float(e),
            int8_raw=int(integer_energy),
            int8_energy=float(integer_energy / scale + offset),
        )
    return record


def grade(poly, unit, record, given, answer):
    # Reference solutions enter only after both searches have committed their states.
    correct = occupancy(answer, 9)[0].astype(np.int64)
    fixed = clues(given, 9)
    reduced, free = poly.condition(fixed)
    m, scale, offset = compile_int8(reduced, unit)
    assert record["scale"] == scale and record["offset"] == offset
    s = np.r_[2 * correct[free] - 1, 1]
    ref_raw = int(-s @ m @ s)
    ref_float = float(poly.score(correct)[0] / unit)
    record.update(answer_float=ref_float, answer_raw=ref_raw)
    i, j = reduced.pairs.T
    field = reduced.b.copy()
    x = correct[free]
    np.add.at(field, i, reduced.costs * x[j])
    np.add.at(field, j, reduced.costs * x[i])
    record["float_min_flip"] = float((field * (1 - 2 * x)).min() / unit)
    record["int8_min_flip"] = float((4 * s * (m @ s))[:-1].min() / scale)
    for mode in ("float", "int8"):
        row = record[mode]
        row.update(
            matched=bool(np.array_equal(row["solution"], answer)),
            float_gap=row["float_energy"] - ref_float,
            int8_gap=(row["int8_raw"] - ref_raw) / scale,
        )


def summarize(rows):
    overview = {}
    for mode in ("float", "int8"):
        c = [r[mode] for r in rows]
        overview[mode] = dict(
            solved=sum(r["valid"] for r in c),
            missing=sum(r["missing"] > 0 for r in c),
            multi=sum(r["multi"] > 0 for r in c),
            lower=sum(not r["valid"] and r[mode + "_gap"] < -1e-8 for r in c),
            tied=sum(not r["valid"] and abs(r[mode + "_gap"]) <= 1e-8 for r in c),
            downhill_answer=sum(r[mode + "_min_flip"] < -1e-8 for r in rows),
        )
    return overview


def evaluate(steps, seed, path, chains, sweeps, workers, *, root=None):
    if root is None:
        root = model_dir(steps, seed)
    dest = DEST / root.name
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / f"{path.stem}-{chains}x{sweeps}.json"
    cfg = dict(
        model=root.name,
        checkpoint=fingerprint(root / "model.pt"),
        dataset=fingerprint(path),
        chains=chains,
        sweeps=sweeps,
        seed_offset=900000,
        temperature_units=[8, 0.32],
        refs=1,
    )
    if file.exists():
        result = json.loads(file.read_text())
        if cfg != result["config"]:
            raise ValueError("stale output")
    else:
        net, poly, unit = load_poly(root)
        with np.load(path) as z:
            ids, givens = z["indices"], z["given"]

        def run(job):
            num, given = job
            return trial(poly, unit, int(num), given, chains, sweeps)

        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(run, zip(ids, givens, strict=True)))
            with np.load(path) as z:
                answers = z["answers"]

            def check(job):
                grade(poly, unit, *job)

            list(pool.map(check, zip(rows, givens, answers, strict=True)))
        result = dict(
            config=cfg,
            unit=unit,
            bias=float(poly.b[0] / unit),
            audit=check_sudoku(net, 9),
            summary=summarize(rows),
            cases=rows,
        )
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False))
        tmp.replace(file)
    print(root.name, file.stem, result["audit"]["extra"], result["summary"], flush=True)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--steps", type=int, default=1000)
    cli.add_argument("--seeds", type=int, nargs="+", default=[17])
    cli.add_argument("--chains", type=int, default=20)
    cli.add_argument("--sweeps", type=int, default=800)
    cli.add_argument("--workers", type=int, default=12)
    cli.add_argument("--fresh", action="store_true")
    args = cli.parse_args()
    if min(args.chains, args.sweeps, args.workers, args.steps) < 1:
        cli.error("budgets must be positive")
    torch.set_num_threads(1)
    path = FRESH if args.fresh else CONFIRM
    verify_split(path)
    kernel()
    for seed in args.seeds:
        evaluate(args.steps, seed, path, args.chains, args.sweeps, args.workers)

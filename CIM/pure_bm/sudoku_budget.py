"""Paired 9x9 annealing budget study on the original 100 held-out boards. CPU only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import torch

from native_refs import Encoded, cpp, kernel
from signed_compile import (
    CategoricalEnergy,
    categorical_to_qubo,
    exact_encoding,
    integer_fields,
)
from signed_eval import BASE, Frozen, digest, judge, puzzles
from signed_device import read, sha
from signed_review import decode
from graph_coloring_cim.sampling import energy

ROOT = BASE / "sudoku-calibrated-17"
BUDGETS = {800: (20, 80), 3200: (5, 20, 80)}


def inputs():
    model = Frozen(ROOT)
    old = json.loads((ROOT / "anneal.json").read_text())
    if digest(model) != old["normalized_energy_sha256"]:
        raise ValueError("baseline model mismatch")
    original = {r["index"]: r for r in old["cases"] if r["size"] == 9}
    _, hw, _ = read("sudoku")
    submitted = {b["name"]: b["matrix_sha256"] for b in hw["blocks"]}
    bias, div, _ = integer_fields(model, 9)
    base = CategoricalEnergy(
        model.tables(9) // div,
        np.broadcast_to(bias, (81, 9)),
        np.column_stack(np.triu_indices(81, 1)),
    )
    for index, given, target in puzzles(9, confirm=True):
        name = f"test-{index}"
        reduced, sites = base.reduce_clues(given)
        enc, m, scale = exact_encoding(
            categorical_to_qubo(reduced, onehot_penalty=model.m // div)
        )
        m = m.astype(np.int16)
        if name in submitted and sha(m) != submitted[name]:
            raise ValueError("different matrix for historical paired example")
        block = dict(name=name, matrix_sha256=sha(m), scale=scale, offset=enc.offset)
        yield Encoded("sudoku", block, m), sites, given, target, original[int(index)]


def neighbors(data, labels):
    """Exact energy changes for all single-site replacements, for diagnosis after selection."""
    u, v, t = data.native.edges.T
    local = data.bias.copy()
    np.add.at(local, u, data.k[t, :, labels[v]])
    np.add.at(local, v, data.k[t, labels[u], :])
    delta = local - local[np.arange(len(labels)), labels, None]
    return dict(
        lower=int((delta < 0).sum()), tied=int((delta == 0).sum() - len(labels))
    )


def run(job):
    data, sites, given, target, old = job
    seed = data.seed
    results = []
    for sweeps, chains in BUDGETS.items():
        x0 = (
            np.random.default_rng(seed)
            .integers(9, size=(max(chains), data.n))
            .astype(np.int32)
        )
        temps = np.geomspace(1, 0.04, sweeps)
        _, best, _ = data.raw_sampler.run(data.bias, data.k, x0, temps, seed)
        native = energy(data.native, data.bias, data.k, best)
        for mode in ("fixed", "random"):
            labels, s, cost, mixed, visits = data.simulate(x0, temps, seed, mode)
            gap = cost / data.block["scale"] + data.block["offset"]
            if mode == "fixed":
                np.testing.assert_array_equal(labels, best)
                np.testing.assert_array_equal(gap, native)
            for c in chains:
                j = int(cost[:c].argmin())
                x, _, ok, _, _ = decode("sudoku", s[j : j + 1], data.block)
                solved = bool(ok[0] and judge(x[0], given, 9))
                if solved != (gap[j] == 0):
                    raise ArithmeticError("judging and energy disagree")
                if mode == "fixed" and sweeps == 800 and c == 20:
                    np.testing.assert_array_equal(x[0], old["solution"])
                    if solved != old["valid"] or old["energy"] != gap[j]:
                        raise ValueError("cannot reproduce original 11/100 protocol")
                results.append(
                    dict(
                        index=old["index"],
                        mode=mode,
                        sweeps=sweeps,
                        chains=c,
                        solved=solved,
                        aligned=bool(ok[0]),
                        gap=float(gap[j]),
                        selected=j,
                        winning_chains=int((gap[:c] == 0).sum()),
                        mixed=int(mixed[:c].sum()),
                        initial_mixed_updates=int(visits[:c].sum()),
                        clues=81 - len(sites),
                        mismatch=int((x[0] != target).sum()),
                        solution=x[0].tolist(),
                        **neighbors(data, labels[j]),
                    )
                )
    return results


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=12)
    args = cli.parse_args()
    torch.set_num_threads(1)
    cpp()
    kernel()
    jobs = list(inputs())
    if len(jobs) != 100 or len({j[-1]["index"] for j in jobs}) != 100:
        raise ValueError("expected the 100 confirmation puzzles")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = [r for records in pool.map(run, jobs) for r in records]
    for mode in ("fixed", "random"):
        for sweeps, counts in BUDGETS.items():
            for c in counts:
                a = [
                    r
                    for r in results
                    if r["mode"] == mode and r["sweeps"] == sweeps and r["chains"] == c
                ]
                bad = [r for r in a if not r["solved"]]
                print(
                    mode,
                    c,
                    sweeps,
                    "solved",
                    len(a) - len(bad),
                    "hits",
                    sum(r["winning_chains"] for r in a),
                    "gaps",
                    np.unique([r["gap"] for r in a], return_counts=True),
                    "locally stuck",
                    sum(r["lower"] == 0 for r in bad),
                    "median mismatches",
                    np.median([r["mismatch"] for r in bad]) if bad else 0,
                    "mixed draws",
                    sum(r["mixed"] for r in a),
                    flush=True,
                )
    (ROOT / "budget100.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

"""Offline Sudoku search controls. Keep the model, evidence and objective frozen."""

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import ctypes
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from bit_bm import ROOT, load, sudoku_layout, kernel
from bit_eval import clues, judge, puzzles
from bit_search import RepulsiveSearch, indices, exchange_kernel


@lru_cache(maxsize=1)
def pair_kernel():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "pair.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-shared",
                "-fPIC",
                "-O3",
                str(Path(__file__).with_name("pair_probe.cpp")),
                "-o",
                str(path),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(path)).pair_probe
    f = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    b = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS,WRITEABLE")
    fn.argtypes = [ctypes.c_int] * 4 + [ctypes.c_uint64, f, f, f, b, b]
    fn.restype = None
    return fn


def paired(f, x0, temperatures, seed, linked):
    n = len(f.b)
    if (
        x0.ndim != 2
        or not len(x0)
        or x0.shape[1] != n
        or not np.isin(x0, [0, 1]).all()
        or temperatures.ndim != 1
        or not len(temperatures)
        or not np.isfinite(temperatures).all()
        or np.min(temperatures) <= 0
    ):
        raise ValueError("invalid states or temperatures")
    w = np.zeros((n, n))
    i, j = f.pairs.T
    np.add.at(w, (i, j), f.costs)
    w = w + w.T
    states = np.array(x0, order="C", dtype=np.uint8, copy=True)
    best = np.empty_like(states)
    pair_kernel()(
        n,
        len(x0),
        len(temperatures),
        int(linked),
        seed,
        w,
        f.b,
        np.ascontiguousarray(temperatures, dtype=float),
        states,
        best,
    )
    return states, best


def plateau(search, fixed, bits, cap=100000):
    """Explore equal-size independent sets connected by one-for-one swaps."""
    start_info = search._start(fixed)
    if start_info is None:
        raise ValueError("incompatible evidence")
    chosen, available, _ = start_info
    full = sum(1 << i for i, b in enumerate(bits) if b)
    start = full ^ chosen
    if (
        (full & chosen) != chosen
        or start & ~available
        or any(search.adj[i] & full for i in indices(full))
    ):
        raise ValueError("expected conflict-free state preserving the evidence")
    eligible = [
        i
        for i in indices(available ^ start)
        if (search.adj[i] & start).bit_count() == 1
    ]
    removable = {search.adj[i] & start for i in eligible}
    seen = {start}
    queue = deque([start])
    status = "closed"
    while queue:
        x = queue.popleft()
        if len(seen) > cap:
            status = "capped"
            break
        for i in indices(available ^ x):
            clashes = search.adj[i] & x
            if not clashes:
                status = "exit"
                break
            if clashes.bit_count() == 1:
                z = (x ^ clashes) | (1 << i)
                if z not in seen:
                    seen.add(z)
                    queue.append(z)
        if status == "exit":
            break
    return dict(
        status=status,
        states=len(seen),
        movable=start.bit_count(),
        exchanges=len(eligible),
        useful_removals=len(removable),
    )


def main(workers):
    torch.set_num_threads(1)
    folder = ROOT / "sudoku-17"
    net = load(folder)
    unit = torch.nn.functional.softplus(net.log_unit).item()
    poly = net.build(sudoku_layout(9))
    search = RepulsiveSearch(poly)
    old = {
        r["index"]: r
        for r in json.loads((folder / "local-20x800.json").read_text())["cases"]
    }
    long = {
        r["index"]: r
        for r in json.loads((folder / "local-80x3200.json").read_text())["cases"]
    }
    exchange = {
        r["index"]: r["exchange"]
        for r in json.loads(
            (folder / "search-confirm100-exchange-exact.json").read_text()
        )["cases"]
    }
    kernel()
    pair_kernel()
    exchange_kernel()

    def trial(job):
        idx, g = job
        seed = 900000 + idx
        fixed = clues(g, 9)
        f, free = poly.condition(fixed)
        x0 = np.random.default_rng(seed).integers(
            2, size=(20, len(free)), dtype=np.uint8
        )
        results = {}

        def record(name, bits):
            bits = bits.astype(int)
            if not np.all((fixed < 0) | (bits == fixed)):
                raise ArithmeticError("lost evidence")
            code = bits.reshape(81, 9)
            score = poly.score(bits)[0] / unit
            solved = bool((code.sum(1) == 1).all() and judge(code.argmax(1), g, 9))
            if solved != np.isclose(score * unit, search.lower_bound):
                raise ArithmeticError("energy and judge disagree")
            results[name] = dict(solved=solved, energy=round(float(score)))

        for name, hi, lo in (
            ("single", 8.0, 0.32),
            ("cool", 0.8, 0.32),
            ("narrow", 0.48, 0.32),
            ("colder", 8.0, 0.08),
            ("random_pair", 8.0, 0.32),
            ("linked_pair", 8.0, 0.32),
        ):
            temps = 8 * unit * np.geomspace(hi / 8, lo / 8, 800)
            if name.endswith("_pair"):
                _, best = paired(f, x0, temps, seed, name == "linked_pair")
            else:
                _, best = f.sample(x0, temps, seed)
            row = fixed.copy()
            row[free] = best[np.rint(f.score(best) / unit).argmin()]
            record(name, row)
            if name == "single":
                if old[idx]["multi"]:
                    raise ValueError("ambiguous saved bit pattern")
                np.testing.assert_array_equal(
                    row, clues(np.array(old[idx]["solution"]), 9).clip(0, 1)
                )
        for kick in (0.0, 0.03):
            res = search.exchange(fixed, seed, 20, 100000, kick)
            key = f"exchange_{kick}"
            record(key, res.state)
            results[key]["moves"] = res.visited
            if kick and results[key]["solved"] != exchange[idx]["valid"]:
                raise ArithmeticError("exchange baseline drift")
        return dict(index=idx, results=results)

    cases = [(int(i), g) for i, g, _ in puzzles(9, True)]
    traps = []
    for idx, g in cases:
        r = long[idx]
        if r["valid"]:
            continue
        if r["multi"] or r["missing"] != 2:
            raise ValueError("expected a two-hole failure")
        bits = clues(np.array(r["solution"]), 9).clip(0, 1)
        traps.append(dict(index=idx, **plateau(search, clues(g, 9), bits)))
    print("plateaus", Counter(a["status"] for a in traps), flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(trial, cases))
    hits = {k: sum(r["results"][k]["solved"] for r in rows) for k in rows[0]["results"]}
    print(hits, flush=True)
    (folder / "dynamics.json").write_text(
        json.dumps(dict(hits=hits, traps=traps, cases=rows), indent=1)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=12)
    args = cli.parse_args()
    if args.workers < 1:
        cli.error("positive worker count required")
    main(args.workers)

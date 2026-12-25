"""Local controlled experiment on the archived integer matrices. No device calls."""

import argparse
import ctypes
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from signed_device import read, sha
from signed_eval import BASE, Frozen, color_jobs, sudoku_jobs, Sampler, Graph, kernel
from signed_review import decode, grade
from hardware_review import costs

OUT = BASE / "native-refs"
MODES = ("fixed", "aligned", "random")
BUDGETS = ((20, 800), (20, 3200), (80, 3200))


@lru_cache(maxsize=1)
def cpp():
    with tempfile.TemporaryDirectory(prefix="native-refs-") as folder:
        path = Path(folder) / "refs.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(path),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(path)).native_refs
    i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    f = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [ctypes.c_int] * 4 + [
        ctypes.c_uint64,
        i,
        i,
        f,
        f,
        f,
        f,
        f,
        i,
        i,
        i,
        i,
        ctypes.c_int,
        i,
        i,
        f,
    ]
    fn.restype = None
    return fn


def native_input(task, block):
    model = Frozen(BASE / f"{task}-calibrated-17")
    if task == "graph":
        g, b, k, _, _, _, _ = next(
            job
            for job in color_jobs(model, False, True)
            if job[3:6] == ("standard", 5, 0)
        )
        return g, np.broadcast_to(b, (g.n, 3)), k, 4980500
    d, num, given, _, bias, p, v = next(
        job for job in sudoku_jobs(model, False) if f"test-{job[1]}" == block["name"]
    )
    u, w = np.triu_indices(len(given), 1)
    u, w = u[p > 0], w[p > 0]
    free = np.flatnonzero(given < 0)
    local = np.full(len(given), -1)
    local[free] = np.arange(len(free))
    b = np.broadcast_to(bias, (len(free), d)).copy()
    known1, known2 = given[u] >= 0, given[w] >= 0
    t = known1 & ~known2
    np.add.at(b, local[w[t]], v[given[u[t]], :])
    t = ~known1 & known2
    np.add.at(b, local[u[t]], v[:, given[w[t]]].T)
    t = ~known1 & ~known2
    g = Graph(
        len(free), np.column_stack((local[u[t]], local[w[t]], np.zeros(t.sum(), int)))
    )
    return g, b, v[None], 100000 * d + num


def spins(labels, masks, code):
    r = 2 * ((masks[:, None] >> np.arange(4)) & 1) - 1
    data = code[labels].reshape(len(labels), -1) * r[:, :1]
    return np.column_stack((data, r))


class Encoded:
    def __init__(self, task, block, m):
        self.task = task
        self.block = block
        if sha(m) != block["matrix_sha256"]:
            raise ValueError("wrong block")
        self.m = m.astype(np.int64)
        self.code = (
            2
            * (
                np.array([[0, 0], [0, 1], [1, 0]])
                if task == "graph"
                else np.eye(9, dtype=int)
            )
            - 1
        )
        d, width = self.code.shape
        n = (len(m) - 4) // width
        scale = block["scale"]
        r = self.m[-4:, -4:]
        h = self.m[:-4, -4:]
        if np.ptp(h, axis=1).any() or np.ptp(r[np.triu_indices(4, 1)]):
            raise ValueError(
                "requires four equivalent references and uniform synchronization"
            )
        matrix = self.m[:-4, :-4].reshape(n, width, n, width).transpose(0, 2, 1, 3)
        local = matrix[np.arange(n), np.arange(n)]
        a, b = np.nonzero(np.triu(np.any(matrix != 0, axis=(2, 3)), 1))
        g = Graph(n, np.column_stack((a, b, np.arange(len(a)))))
        self.n = n
        self.d = d
        # All costs in integer matrix units; temperature is scaled accordingly.
        table = -2 * (self.code @ matrix[a, b] @ self.code.T)
        self.h = 4 * (h[:, 0].reshape(n, width) @ self.code.T)
        self.b = -np.einsum("ai,nij,aj->na", self.code, local, self.code) - 2 * self.h
        self.sync = 4 * r[0, 1] * np.arange(4) * (4 - np.arange(4))
        self.constant = -int(r.sum())
        self.sampler = Sampler(g)
        self.arcs = np.ascontiguousarray(
            np.concatenate((table, table.transpose(0, 2, 1)))[self.sampler.order], float
        )
        self.native, self.bias, self.k, self.seed = native_input(task, block)
        self.raw_sampler = Sampler(self.native)
        # Compare both models exactly on all assignments by reducing each table
        # to its contrast relative to category zero plus induced one-body costs.
        left, right, kind = self.native.edges.T
        lo, hi = np.minimum(left, right), np.maximum(left, right)
        order = np.lexsort((hi, lo))
        np.testing.assert_array_equal(np.column_stack((lo, hi))[order], g.edges[:, :2])
        native_table = self.k[kind].copy()
        native_table[left > right] = native_table[left > right].transpose(0, 2, 1)
        diff = table - native_table[order] * scale
        residual = diff - diff[:, :, :1] - diff[:, :1, :] + diff[:, :1, :1]
        np.testing.assert_array_equal(residual, 0)
        unary = self.b - self.bias * scale
        np.add.at(unary, a, diff[:, :, 0] - diff[:, :1, 0])
        np.add.at(unary, b, diff[:, 0, :] - diff[:, 0, :1])
        np.testing.assert_array_equal(np.ptp(unary, axis=1), 0)
        if (
            unary[:, 0].sum()
            + diff[:, 0, 0].sum()
            + self.constant
            + block["offset"] * scale
            != 0
        ):
            raise ValueError("offset mismatch")
        self.inputs = [
            np.ascontiguousarray(z, float) for z in (self.b, self.h, self.sync)
        ]

    def simulate(self, x0, temps, seed, mode):
        x0 = np.asarray(x0)
        temps = np.asarray(temps, dtype=float)
        if (
            mode not in MODES
            or x0.ndim != 2
            or not len(x0)
            or x0.shape[1] != self.n
            or x0.dtype.kind not in "iu"
            or x0.min() < 0
            or x0.max() >= self.d
            or temps.ndim != 1
            or not len(temps)
            or not np.isfinite(temps).all()
            or temps.min() <= 0
        ):
            raise ValueError(
                "invalid initial labels, references or temperature schedule"
            )
        total = len(x0)
        init = np.full(total, 15, dtype=np.int32)
        if mode == "random":
            init = np.random.default_rng([seed, 4]).integers(
                16, size=total, dtype=np.int32
            )
        x = np.array(x0, dtype=np.int32, order="C", copy=True)
        best = np.empty_like(x)
        masks = np.empty_like(init)
        after = np.zeros_like(init)
        visits = np.zeros_like(init)
        energies = np.empty(total, float)
        cpp()(
            self.n,
            self.d,
            total,
            len(temps),
            seed,
            self.sampler.ptr,
            self.sampler.dst,
            self.arcs,
            *self.inputs,
            temps * self.block["scale"],
            x,
            best,
            init,
            masks,
            int(mode != "fixed"),
            after,
            visits,
            energies,
        )
        s = spins(best, masks, self.code)
        scores = costs(s, self.m)
        np.testing.assert_array_equal(scores, energies + self.constant)
        return best, s, scores, after, visits

    def trial(self, params):
        seed, steps = params
        chains = max(c for c, t in BUDGETS if steps == t)
        x0 = (
            np.random.default_rng(seed)
            .integers(self.d, size=(chains, self.n))
            .astype(np.int32)
        )
        temps = np.geomspace(1, 0.04, steps)
        _, base, _ = self.raw_sampler.run(self.bias, self.k, x0, temps, seed)
        records = []
        for mode in MODES:
            labels, s, scores, after, visits = self.simulate(x0, temps, seed, mode)
            same = np.all(base == labels, axis=1)
            if mode == "fixed" and not same.all():
                raise ArithmeticError(
                    "fixed spin trajectory did not reproduce native best candidates"
                )
            for count, t in BUDGETS:
                if steps != t:
                    continue
                j = int(scores[:count].argmin())
                x, aligned, good, _, _ = decode(self.task, s[j : j + 1], self.block)
                valid, bad = (
                    grade(self.task, x[0], self.block) if good[0] else (False, None)
                )
                gap = float(scores[j] / self.block["scale"] + self.block["offset"])
                if valid != (gap == 0):
                    raise ValueError("ground energy and independent judge disagree")
                records.append(
                    dict(
                        mode=mode,
                        seed=seed,
                        chains=count,
                        sweeps=t,
                        success=valid,
                        energy=int(scores[j]),
                        gap=gap,
                        aligned=bool(aligned[0]),
                        conflicts=bad,
                        identical_chain_bests=int(same[:count].sum()),
                        mixed_reference_draws=int(after[:count].sum()),
                        visits_with_mixed_refs=int(visits[:count].sum()),
                        candidate=x[0].tolist(),
                    )
                )
        return records


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--runs", default=10, type=int)
    cli.add_argument("--workers", default=10, type=int)
    args = cli.parse_args()
    if min(args.runs, args.workers) < 1:
        cli.error("need positive runs and workers")
    torch.set_num_threads(1)
    kernel()
    cpp()
    OUT.mkdir(parents=True, exist_ok=True)
    for task in ("graph", "sudoku"):
        _, plan, m = read(task)
        for block in plan["blocks"]:
            region = slice(block["start"], block["stop"])
            data = Encoded(task, block, m[region, region])
            params = [
                (data.seed + i, t)
                for t in sorted(set(t for c, t in BUDGETS))
                for i in range(args.runs)
            ]
            with ThreadPoolExecutor(args.workers) as pool:
                rows = [r for batch in pool.map(data.trial, params) for r in batch]
            print(block["name"], flush=True)
            for c, t in BUDGETS:
                for mode in MODES:
                    group = [
                        r
                        for r in rows
                        if r["chains"] == c and r["sweeps"] == t and r["mode"] == mode
                    ]
                    print(
                        c,
                        t,
                        mode,
                        sum(r["success"] for r in group),
                        [r["gap"] for r in group],
                        "mixed draws/visits",
                        sum(r["mixed_reference_draws"] for r in group),
                        sum(r["visits_with_mixed_refs"] for r in group),
                        "identical best",
                        sum(r["identical_chain_bests"] for r in group),
                        flush=True,
                    )
            (OUT / f"{block['name']}-r{args.runs}.json").write_text(
                json.dumps(dict(block=block, rows=rows))
            )


if __name__ == "__main__":
    main()

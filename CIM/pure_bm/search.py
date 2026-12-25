"""Minimize raw BM energy on multi-state nodes. No task-dependent solver inputs."""

import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import numpy as np


@lru_cache(maxsize=1)
def kernel():
    with tempfile.TemporaryDirectory(prefix="bm-solve-") as tmp:
        lib = Path(tmp) / "search.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        solve = ctypes.CDLL(str(lib)).solve
    i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    f = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    solve.argtypes = [ctypes.c_int] * 6 + [ctypes.c_uint64, i, f, f, i, i]
    solve.restype = ctypes.c_double
    return solve


def minimize(graph, weights, tables, given, seed, chains=8, moves=20000):
    """K_e = weights[e] * tables[t_e]. A fixed site keeps its supplied value."""
    edges = np.ascontiguousarray(graph.edges, dtype=np.int32)
    w = np.ascontiguousarray(weights, dtype=np.float64)
    k = np.ascontiguousarray(tables, dtype=np.float64)
    fixed = np.ascontiguousarray(given, dtype=np.int32)
    n = graph.n
    if k.ndim != 3 or k.shape[1] != k.shape[2] or k.shape[1] < 2:
        raise ValueError("invalid pair tables")
    d = k.shape[1]
    if (
        w.shape != (len(edges),)
        or np.any(w < 0)
        or not np.isfinite(w).all()
        or not np.isfinite(k).all()
        or fixed.shape != (n,)
        or np.any((fixed < -1) | (fixed >= d))
        or chains < 1
        or moves < 0
        or np.any(edges[:, 2] >= len(k))
        or np.any(edges < 0)
        or np.any(edges[:, :2] >= n)
    ):
        raise ValueError("invalid search inputs")
    x = np.empty(n, dtype=np.int32)
    cost = kernel()(
        n, d, len(edges), len(k), chains, moves, seed, edges, w, k, fixed, x
    )
    i, j, t = edges.T
    exact = float(w @ k[t, x[i], x[j]])
    if not np.isclose(cost, exact, rtol=1e-9, atol=1e-7) or np.any(
        (fixed >= 0) & (x != fixed)
    ):
        raise ArithmeticError("energy or evidence mismatch")
    return x, exact


@lru_cache(maxsize=1)
def beam_kernel():
    with tempfile.TemporaryDirectory(prefix="bm-beam-") as tmp:
        lib = Path(tmp) / "beam.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("beam.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        run = ctypes.CDLL(str(lib)).beam
    i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    f = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    run.argtypes = [ctypes.c_int] * 3 + [f, f, i, i]
    run.restype = ctypes.c_double
    return run


def beam(weights, table, given, width=128):
    fixed = np.ascontiguousarray(given, dtype=np.int32)
    v = np.ascontiguousarray(table, dtype=np.float64)
    n, d = len(fixed), len(v)
    u, j = np.triu_indices(n, 1)
    weights = np.asarray(weights, dtype=np.float64)
    if (
        n < 1
        or d < 2
        or width < 1
        or v.shape != (d, d)
        or not np.array_equal(v, v.T)
        or fixed.shape != (n,)
        or np.any((fixed < -1) | (fixed >= d))
        or weights.shape != u.shape
        or np.any(weights < 0)
        or not np.isfinite(weights).all()
        or not np.isfinite(v).all()
    ):
        raise ValueError(
            "expected symmetric finite candidate table and nonnegative pair weights"
        )
    w = np.zeros((n, n))
    w[u, j] = w[j, u] = weights
    x = np.empty(n, dtype=np.int32)
    cost = beam_kernel()(n, d, width, w, v, fixed, x)
    exact = float(weights @ v[x[u], x[j]])
    if not np.isclose(cost, exact, rtol=1e-9, atol=1e-7) or np.any(
        (fixed >= 0) & (x != fixed)
    ):
        raise ArithmeticError("energy or evidence mismatch")
    return x, exact


def low_energy(weights, table, given, limit=1_000_000, relative=1e-3):
    """Find a state near the sum of independent edge minima. May abstain.

    Each partial assignment accumulates its exact nonnegative residual. The
    sum of independent minima of the free fields is an admissible lower bound.
    No dropping of small weights or alteration of candidate costs.
    """
    x = np.array(given, dtype=np.int64, copy=True)
    n = len(x)
    v = np.asarray(table, dtype=float)
    d = len(v)
    i, j = np.triu_indices(n, 1)
    weights = np.asarray(weights, dtype=float)
    if (
        v.shape != (d, d)
        or d < 2
        or not np.array_equal(v, v.T)
        or x.shape != (n,)
        or np.any((x < -1) | (x >= d))
        or weights.shape != i.shape
        or np.any(weights < 0)
        or not np.isfinite(weights).all()
        or not np.isfinite(v).all()
        or relative < 0
    ):
        raise ValueError("invalid symmetric factor energy")
    w = np.zeros((n, n))
    w[i, j] = w[j, i] = weights
    scale = weights.max(initial=0) * np.ptp(v)
    offset = weights.sum() * v.min()
    residual = v - v.min()
    known = (x[i] >= 0) & (x[j] >= 0)
    initial = weights[known] @ residual[x[i[known]], x[j[known]]]
    free = np.flatnonzero(x < 0)
    fields = w[free][:, x >= 0] @ residual[x[x >= 0]]
    visited = 0

    def visit(nodes, f, budget):
        nonlocal visited
        if budget < 0 or visited >= limit:
            return False
        if not len(nodes):
            return True
        visited += 1
        minima = f.min(1)
        remaining = budget - minima.sum()
        if remaining < 0:
            return False
        available = f <= remaining + minima[:, None]
        pos = available.sum(1).argmin()
        k = nodes[pos]
        mask = nodes != k
        others = nodes[mask]
        for a in np.argsort(f[pos]):
            if not available[pos, a] or visited >= limit:
                break
            x[k] = a
            new = f[mask] + w[others, k, None] * residual[a]
            if visit(others, new, budget - f[pos, a]):
                return True
        x[k] = -1
        return False

    if not visit(free, fields, relative * scale - initial):
        return None, None, visited
    energy = float(weights @ v[x[i], x[j]])
    if energy > offset + relative * scale + 1e-8 or not np.all(
        (np.asarray(given) < 0) | (x == given)
    ):
        raise ArithmeticError("energy bound or evidence mismatch")
    return x, energy, visited

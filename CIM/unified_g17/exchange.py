"""Optional optimization-only local baseline on learned binary matrices, never used for training."""

import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from solve import condition


@lru_cache(maxsize=1)
def kernel():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "exchange.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(path),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(path)).exchange
    b = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    counters = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
    fn.argtypes = [
        ctypes.c_int,
        b,
        i,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        b,
        counters,
    ]
    fn.restype = ctypes.c_int
    return fn


def solve(matrix, fixed, sites, seed, attempts=20, moves=100000, kick=0.03):
    """A clique bound is only used for early termination after verifying every required edge."""
    n = len(fixed)
    if (
        matrix.shape != (n, n)
        or sites.shape != (n,)
        or not np.array_equal(matrix, matrix.T)
        or not np.isin(matrix, (0, 1)).all()
        or matrix.diagonal().any()
        or not np.isin(fixed, (-1, 0, 1)).all()
        or not 0 <= kick <= 1
        or min(moves, attempts) <= 0
    ):
        raise ValueError("invalid binary graph or search parameters")
    free, w, counts = condition(matrix, fixed)
    bound = 0
    for site in np.unique(sites[free]):
        ids = np.flatnonzero(sites[free] == site)
        clique = w[np.ix_(ids, ids)].sum() == len(ids) * (len(ids) - 1)
        bound += 1 if clique else len(ids)
    x = np.zeros(len(free), np.uint8)
    stats = np.zeros(2, np.int64)
    rng = np.random.default_rng(seed)
    score = kernel()(
        len(x),
        np.ascontiguousarray(w, np.uint8),
        counts.astype(np.int32),
        int(rng.integers(2**63)),
        attempts,
        moves,
        bound,
        kick,
        x,
        stats,
    )
    if score != int(x.sum()) or counts @ x or x.astype(float) @ w @ x:
        raise RuntimeError("inconsistent exchange search result")
    full = fixed.copy()
    full[free] = x
    return full, int(score), bound, stats

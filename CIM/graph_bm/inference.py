"""Task-blind inference. All decisions are functions of the learned polynomial."""

import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from model import binary_energy


@lru_cache(maxsize=1)
def kernel():
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "graph.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("graph_sweep.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(lib)).graph_gibbs
    dbl = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    bits = np.ctypeslib.ndpointer(np.uint8, flags=("C_CONTIGUOUS", "WRITEABLE"))
    fn.argtypes = [ctypes.c_int] * 3 + [
        ctypes.c_uint64,
        ctypes.c_double,
        dbl,
        dbl,
        dbl,
        bits,
        bits,
        dbl,
    ]
    fn.restype = None
    return fn


def sample(b, K, x, temp, seed, common=None):
    n = len(b)
    if n < 1 or np.shape(b) != (n,) or not np.isin(x, (0, 1)).all():
        raise ValueError("expected a bias vector and binary starting states")
    x = np.array(x, dtype=np.uint8, copy=True, order="C")
    temp = np.ascontiguousarray(temp, float)
    if (
        K.shape != (n, n)
        or x.ndim != 2
        or x.shape[1] != n
        or not len(x)
        or not np.array_equal(K, K.T)
        or np.any(K.diagonal())
        or temp.ndim != 1
        or not len(temp)
        or np.any(temp <= 0)
        or not all(np.isfinite(t).all() for t in (b, K, temp))
    ):
        raise ValueError("invalid Gibbs inputs")
    if common is None:
        vals, counts = np.unique(K, return_counts=True)
        common = float(vals[counts.argmax()])
    best = np.empty_like(x)
    low = np.empty(len(x))
    kernel()(
        n,
        len(x),
        len(temp),
        int(seed),
        common,
        np.ascontiguousarray(b, float),
        np.ascontiguousarray(K, float),
        temp,
        x,
        best,
        low,
    )
    # Recompute the complete energy independently after incremental updates.
    exact = best @ b + 0.5 * ((best @ K) * best).sum(1)
    np.testing.assert_allclose(low, exact, atol=1e-6, rtol=1e-10)
    return x, best, exact


def infer(a, theta, seed, chains=20, sweeps=800):
    if chains <= 0 or sweeps <= 0:
        raise ValueError("invalid budget")
    offset, b, K = binary_energy(a, theta)
    x0 = np.random.default_rng(seed).integers(2, size=(chains, len(a)), dtype=np.uint8)
    amp = float(np.max(np.abs(K))) or float(np.max(np.abs(b))) or 1.0
    high = max(amp, 0.5 * np.sqrt((K * K).sum() / len(a)))
    temp = np.geomspace(high, 0.04 * amp, sweeps)
    _, best, e = sample(b, K, x0, temp, seed)
    pick = int(e.argmin())
    return best[pick], float(e[pick] + offset)

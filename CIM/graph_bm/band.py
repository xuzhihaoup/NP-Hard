"""A second, independent graded graph family with no designated solution."""

import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def _kernel():
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "reference.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("reference.cpp")),
                "-o",
                str(so),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(so)).band_optima
    arg = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    fn.argtypes = [ctypes.c_int, ctypes.c_int, arg, ctypes.c_int, arg]
    fn.restype = None
    return fn


def optima(a, w, dense):
    n = len(a)
    if (
        not 0 < w <= 12
        or n > 2000
        or np.any(np.tril(a, -w - 1))
        or not np.array_equal(a, a.T)
    ):
        raise ValueError("not a supported band graph")
    prev = np.zeros(n, np.int32)
    for d in range(1, min(w + 1, n)):
        prev[d:] |= np.diag(a, -d).astype(np.int32) << (d - 1)
    out = np.empty(4, np.int32)
    _kernel()(n, w, prev, int(bool(dense)), out)
    return dict(zip(("mis", "maxcut", "clique", "cover"), out.tolist(), strict=True))


def band_graphs():
    rng = np.random.default_rng(73458)
    for n in (48, 192, 480, 960):
        for dense in (False, True):
            kind = "band_dense" if dense else "band_sparse"
            for w in (6, 9):
                for p in (0.4, 0.7):
                    a = np.zeros((n, n), np.uint8)
                    for d in range(1, w + 1):
                        j = np.arange(d, n)
                        a[j, j - d] = 1 if d == 1 else (rng.random(n - d) < p)
                    a = a + a.T
                    values = optima(a, w, dense)
                    if dense:
                        a = 1 - a
                        np.fill_diagonal(a, 0)
                    order = rng.permutation(n)
                    yield f"{kind}-{n}-w{w}-p{p}", kind, a[order][:, order], values

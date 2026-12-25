"""Reusable local single-bit Gibbs kernel. PCD consumes the last sweeps, never the minimum."""

import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import numpy as np


@lru_cache(maxsize=1)
def kernel():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "binary.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("binary.cpp")),
                "-o",
                str(path),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(path)).run_binary
    b = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        b,
        ctypes.c_double,
        d,
        ctypes.c_int,
        d,
        ctypes.c_int,
        ctypes.c_uint64,
        b,
        b,
        b,
    ]
    fn.restype = None
    return fn


def sample(matrix, A, bias, x, temp, keep, rng):
    if (
        np.ndim(matrix) != 2
        or np.ndim(x) != 2
        or np.ndim(temp) != 1
        or len(x) == 0
        or len(temp) == 0
        or not 0 <= keep <= len(temp)
        or matrix.shape != (x.shape[1], x.shape[1])
        or np.shape(bias) != (len(matrix),)
        or not np.all(np.isfinite(temp))
        or not np.all(np.isfinite(bias))
        or not np.isfinite(A)
        or np.min(temp) <= 0
        or np.any((x != 0) & (x != 1))
        or np.any((matrix != 0) & (matrix != 1))
        or not np.array_equal(matrix, matrix.T)
        or np.diag(matrix).any()
    ):
        raise ValueError("invalid Gibbs input")
    x = np.array(x, order="C", dtype=np.uint8, copy=True)
    out = np.empty_like(x)
    history = np.empty((keep * len(x), x.shape[1]), np.uint8)
    kernel()(
        len(matrix),
        len(x),
        np.ascontiguousarray(matrix, np.uint8),
        A,
        np.ascontiguousarray(bias, np.float64),
        len(temp),
        np.ascontiguousarray(temp, np.float64),
        keep,
        int(rng.integers(2**63)),
        x,
        out,
        history,
    )
    return x, out, history

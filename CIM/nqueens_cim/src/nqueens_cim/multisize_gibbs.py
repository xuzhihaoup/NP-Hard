"""Optional CPU sweep acceleration for the multisize experiments."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import tempfile
import warnings

import numpy as np

from .gibbs_sampling import LocalGibbsSampler


@lru_cache(maxsize=1)
def sweep_kernel():
    """Compile once per process in a private temporary directory, or use NumPy."""
    source = Path(__file__).with_name("gibbs_sweep.c")
    compiler = shutil.which("cc")
    if not compiler or not source.is_file():
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="nq-gibbs-") as tmp:
            library = str(Path(tmp) / "sweep.so")
            subprocess.run(
                [compiler, "-O3", "-shared", "-fPIC", str(source), "-o", library, "-lm"], check=True
            )
            kernel = ctypes.CDLL(library).gibbs_sweep
    except (OSError, subprocess.CalledProcessError) as error:
        warnings.warn(f"Using NumPy Gibbs sweeps: {error}")
        return None
    array = np.ctypeslib.ndpointer
    kernel.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        array(np.int8, ndim=2, flags="C_CONTIGUOUS,WRITEABLE"),
        array(np.float64, ndim=2, flags="C_CONTIGUOUS,WRITEABLE"),
        array(np.float64, ndim=2, flags="C_CONTIGUOUS"),
        array(np.int64, ndim=2, flags="C_CONTIGUOUS"),
        array(np.float64, ndim=2, flags="C_CONTIGUOUS"),
    ]
    kernel.restype = None
    return kernel


class MultisizeSampler(LocalGibbsSampler):
    """保留原持久链、预热和抽样协议，只加速最内层的逐格更新。"""

    @staticmethod
    def _run_sweeps(states, fields, coupling, *, sweeps, temperature, rng):
        kernel = sweep_kernel()
        if kernel is None:
            return LocalGibbsSampler._run_sweeps(
                states, fields, coupling, sweeps=sweeps, temperature=temperature, rng=rng
            )
        chains, bits = states.shape
        if fields.shape != states.shape or coupling.shape != (bits, bits):
            raise ValueError("incompatible state, field or coupling shape")
        fields = np.ascontiguousarray(fields)
        for _ in range(sweeps):
            order = np.argsort(rng.random(states.shape), axis=1).astype(np.int64, copy=False)
            draws = rng.random((bits, chains))
            kernel(chains, bits, temperature, states, fields, coupling, order, draws)
        return fields

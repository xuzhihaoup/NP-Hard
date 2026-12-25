"""Shared local sampler for training, distribution audits and annealed inference."""

import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def kernel():
    with tempfile.TemporaryDirectory(prefix="gc-gibbs-") as tmp:
        lib = Path(tmp) / "gibbs.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("gibbs.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        run = ctypes.CDLL(str(lib)).gibbs
    i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    run.argtypes = [ctypes.c_int] * 4 + [
        ctypes.c_uint64,
        i,
        i,
        d,
        d,
        d,
        i,
        i,
        ctypes.c_int,
        i,
    ]
    run.restype = None
    return run


def energy(graph, bias, tables, states):
    x = np.atleast_2d(states)
    u, v, t = graph.edges.T
    return bias[np.arange(graph.n), x].sum(1) + tables[t, x[:, u], x[:, v]].sum(1)


class Sampler:
    def __init__(self, graph):
        self.n = graph.n
        u, v, t = graph.edges.T
        src = np.r_[u, v]
        order = np.argsort(src, kind="stable")
        self.ptr = np.r_[0, np.cumsum(np.bincount(src, minlength=self.n))].astype(
            np.int32
        )
        self.dst = np.r_[v, u][order].astype(np.int32)
        self.types = t
        self.order = order

    def run(self, bias, tables, states, temperatures, seed, keep=0):
        """返回链尾、各链最低点和可选的最后 keep 个 sweep。训练只用链尾。"""
        temp = np.ascontiguousarray(temperatures, dtype=np.float64)
        bias = np.ascontiguousarray(bias, dtype=np.float64)
        x = np.array(states, dtype=np.int32, order="C", copy=True)
        if bias.ndim != 2 or bias.shape[0] != self.n:
            raise ValueError("invalid bias")
        q = bias.shape[1]
        if (
            q < 2  # 内核按 q 动态分配候选数组，支持跨尺寸的多值变量。
            or tables.ndim != 3
            or tables.shape[1:] != (q, q)
            or x.ndim != 2
            or x.shape[1] != self.n
            or not len(x)
            or (x < 0).any()
            or (x >= q).any()
            or temp.ndim != 1
            or not len(temp)
            or np.any(temp <= 0)
            or not 0 <= keep <= len(temp)
            or not all(np.isfinite(a).all() for a in (bias, tables, temp))
        ):
            raise ValueError("invalid Gibbs inputs")
        # 图的边只存一个方向。反向访问时用转置，支持非对称类型。
        forward = tables[self.types]
        arcs = np.ascontiguousarray(
            np.concatenate([forward, forward.transpose(0, 2, 1)])[self.order],
            dtype=np.float64,
        )
        best = np.empty_like(x)
        history = np.empty((keep, *x.shape), dtype=np.int32)
        kernel()(
            self.n,
            q,
            len(x),
            len(temp),
            int(seed),
            self.ptr,
            self.dst,
            arcs,
            bias,
            temp,
            x,
            best,
            keep,
            history,
        )
        return x, best, history

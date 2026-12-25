"""Shared two-state pair energy. No objective, target, graph size or solver as input."""

from itertools import product
from pathlib import Path
import json

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "v1"
FEATURES = ("one", "r0_00", "r0_11", "r1_00", "r1_11")


def validate(a):
    a = np.asarray(a)
    if (
        a.ndim != 2
        or a.shape[0] != a.shape[1]
        or not len(a)
        or not np.isin(a, [0, 1]).all()
        or a.diagonal().any()
        or not np.array_equal(a, a.T)
    ):
        raise ValueError("expected a simple undirected adjacency matrix")
    return a.astype(np.int32, copy=False)


def statistics(a, x):
    """按输入的关系值和端点位统计。混合端点 01/10 是每张对称表的零点。"""
    a = validate(a)
    x = np.atleast_2d(x).astype(float, copy=False)
    if x.shape[1] != len(a) or not np.isin(x, [0, 1]).all():
        raise ValueError("expected binary states")
    i, j = np.triu_indices(len(a), 1)
    feats = [x.sum(1)]
    for rel in (0, 1):
        keep = a[i, j] == rel
        left = x[:, i[keep]]
        right = x[:, j[keep]]
        feats.extend([((1 - left) * (1 - right)).sum(1), (left * right).sum(1)])
    return np.stack(feats, axis=1)


def binary_energy(a, theta):
    """通用展开，返回常数、线性项及对称零对角矩阵。E=c+b@x+x@K@x/2。"""
    a = validate(a)
    unary, lo0, hi0, lo1, hi1 = np.asarray(theta, dtype=float)
    w00 = np.array([lo0, lo1])[a]
    w11 = np.array([hi0, hi1])[a]
    np.fill_diagonal(w00, 0)
    np.fill_diagonal(w11, 0)
    return float(w00.sum() / 2), unary - w00.sum(axis=1), w00 + w11


def load_model(path):
    d = json.loads(Path(path).read_text())
    if tuple(d["features"]) != FEATURES:
        raise ValueError("unknown checkpoint")
    return np.array(d["theta"], dtype=float)


class FullBM:
    """Exact log-normalizer and negative phase, grouped only by identical sufficient statistics."""

    def __init__(self, feature_sets, observed):
        blocks = [np.unique(f, axis=0, return_counts=True) for f in feature_sets]
        self.starts = np.cumsum([0] + [len(f) for f, _ in blocks[:-1]])
        self.ids = np.repeat(np.arange(len(blocks)), [len(f) for f, _ in blocks])
        self.f = np.vstack([f for f, _ in blocks])
        self.log_counts = np.log(np.concatenate([c for _, c in blocks]))
        observed = np.asarray(observed, float)
        if observed.shape != (len(blocks), len(FEATURES)):
            raise ValueError("need one observed state per graph")
        self.pos = observed.mean(0)
        self.size = len(blocks)

    def phase(self, theta):
        # -log p(x+|A)=E(x+)+log Z(A)。所有位串都参与，重数不能丢弃。
        scores = self.log_counts - self.f @ theta
        high = np.maximum.reduceat(scores, self.starts)
        ex = np.exp(scores - high[self.ids])
        denom = np.add.reduceat(ex, self.starts)
        neg = (ex / denom[self.ids]) @ self.f / self.size
        nll = float(self.pos @ theta + (high + np.log(denom)).mean())
        return nll, self.pos - neg

    def normalizers(self, candidates, chunk=80):
        """逐图精确计算每个候选参数下的 log Z，与任务标签无关。"""
        means = []
        for k in range(0, len(candidates), chunk):
            logits = self.log_counts[:, None] - self.f @ candidates[k : k + chunk].T
            high = np.maximum.reduceat(logits, self.starts, axis=0)
            logits -= high[self.ids]
            np.exp(logits, out=logits)
            total = np.add.reduceat(logits, self.starts, axis=0)
            means.extend((high + np.log(total)).mean(0))
        return np.asarray(means)


def codebook():
    """Same sign-symmetric finite precision for all tasks, no tie-breaking by sparsity."""
    return np.unique(
        np.vstack(
            [s * np.array(list(product(range(-2, 3), repeat=5))) for s in (1, 2, 4)]
        ),
        axis=0,
    )


def fit_adam(bm, steps=1000, lr=0.08):
    """Exact positive minus negative phase gradient; no regularizer or auxiliary loss."""
    t = np.zeros(5)
    m = np.zeros(5)
    v = np.zeros(5)
    history = []
    for step in range(steps + 1):
        loss, g = bm.phase(t)
        if step % 25 == 0 or step == steps:
            history.append(
                dict(step=step, nll=loss, theta=t.tolist(), gradient=g.tolist())
            )
        if step == steps:
            break
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        t -= (
            lr
            * (m / (1 - 0.9 ** (step + 1)))
            / (np.sqrt(v / (1 - 0.999 ** (step + 1))) + 1e-8)
        )
    return t, history

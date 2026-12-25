"""Task-independent visible BM on an incidence structure of triples."""

from pathlib import Path
from itertools import product
import json
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "v1"


def triples(n, rows):
    t = np.asarray(rows)
    if (
        n < 3
        or t.ndim != 2
        or t.shape[1] != 3
        or not len(t)
        or not np.issubdtype(t.dtype, np.integer)
        or t.min() < 0
        or t.max() >= n
        or np.any(np.diff(np.sort(t, axis=1), axis=1) == 0)
    ):
        raise ValueError("expected triples of distinct zero-based indices")
    return t


def features(n, rows, x):
    """One count per active endpoint and one per co-active pair, with multiplicity.
    The third feature is an optional additional unary field per variable.
    """
    t = triples(n, rows)
    x = np.atleast_2d(x)
    if x.shape[1] != n or not np.isin(x, [0, 1]).all():
        raise ValueError("bad binary states")
    x = x.astype(np.int32, copy=False)
    f = np.zeros((len(x), 3), np.int32)
    for i, j, k in t:
        a, b, c = x[:, i], x[:, j], x[:, k]
        f[:, 0] += a + b + c
        f[:, 1] += a * b + b * c + c * a
    f[:, 2] = x.sum(axis=1)
    return f


def expand(n, rows, theta):
    """Drop no terms. A repeated pair in different triples contributes repeatedly."""
    t = triples(n, rows)
    b, k, u = np.asarray(theta, dtype=float)
    field = b * np.bincount(t.ravel(), minlength=n) + u
    w = np.zeros((n, n), float)
    for i, j in ((0, 1), (1, 2), (0, 2)):
        np.add.at(w, (t[:, i], t[:, j]), k)
    return field, w + w.T


def read_model(path):
    d = json.loads(Path(path).read_text())
    if d["features"] != ["active_incidences", "coactive_pairs", "active_bits"]:
        raise ValueError("unexpected energy representation")
    return np.array(d["theta"], float)


def grid(extended):
    """Uniform signed integer search space, identical across the two tasks."""
    allowed = range(-8, 9)
    return np.asarray(
        list(product(allowed, allowed, allowed if extended else [0])), dtype=np.int64
    )


class Exact:
    """Each graph has an independent partition function. All bit strings contribute."""

    def __init__(self, histograms):
        lengths = [len(h[0]) for h in histograms]
        self.start = np.cumsum([0] + lengths[:-1])
        self.ids = np.repeat(np.arange(len(lengths)), lengths)
        self.f = np.vstack([h[0] for h in histograms]).astype(float)
        self.log_count = np.log(np.concatenate([h[1] for h in histograms]))
        self.n = len(lengths)

    def phase(self, t):
        logits = self.log_count - self.f @ t
        high = np.maximum.reduceat(logits, self.start)
        ex = np.exp(logits - high[self.ids])
        norms = np.add.reduceat(ex, self.start)
        return (high + np.log(norms)).mean(), (ex / norms[self.ids]) @ self.f / self.n

    def normalizers(self, params):
        values = []
        for j in range(0, len(params), 64):
            logits = self.log_count[:, None] - self.f @ params[j : j + 64].T
            high = np.maximum.reduceat(logits, self.start, axis=0)
            logits -= high[self.ids]
            np.exp(logits, out=logits)
            values.extend(
                (high + np.log(np.add.reduceat(logits, self.start, axis=0))).mean(
                    axis=0
                )
            )
        return np.array(values)


def fit_continuous(bm, pos, extended, steps=1000, lr=0.08):
    t = np.zeros(3)
    first, second = np.zeros(3), np.zeros(3)
    history = []
    for i in range(steps + 1):
        logz, neg = bm.phase(t)
        g = pos - neg
        if not extended:
            g[2] = 0
        if i % 50 == 0 or i == steps:
            history.append(
                dict(
                    step=i,
                    nll=float(logz + pos @ t),
                    theta=t.tolist(),
                    neg=neg.tolist(),
                )
            )
        if i == steps:
            break
        first = 0.9 * first + 0.1 * g
        second = 0.999 * second + 0.001 * g * g
        t -= (
            lr
            * (first / (1 - 0.9 ** (i + 1)))
            / (np.sqrt(second / (1 - 0.999 ** (i + 1))) + 1e-8)
        )
    return t, history

"""Data and external scoring only. No labels or objectives imported by model.py."""

from functools import lru_cache

import numpy as np
from model import validate

TASKS = ("mis", "maxcut", "clique", "cover")
TRAIN_N = (6, 8, 10, 12)
SEEDS = (17, 29, 43)


@lru_cache(maxsize=6)
def states(n):
    if not 1 <= n <= 20:
        raise ValueError("enumeration limited to small instances")
    return (
        (np.arange(1 << n, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32))
        & 1
    ).astype(np.uint8)


def er(n, p, rng):
    up = np.triu(rng.random((n, n)) < p, 1)
    return (up | up.T).astype(np.uint8)


def train_graphs(seed):
    rng = np.random.default_rng([12024, seed])
    seen = set()
    for n in TRAIN_N:
        for j in range(64):
            while True:
                a = er(n, rng.uniform(0.05, 0.95), rng)
                if a.tobytes() not in seen:
                    seen.add(a.tobytes())
                    yield a
                    break


def exact_labels(a, rng):
    """Enumerate every bit string and draw one optimal labeling uniformly per task."""
    x = states(len(a))
    k = x.sum(1, dtype=np.int32)
    v = x.astype(float)
    inside = ((v @ a) * v).sum(axis=1).astype(np.int32) // 2
    cut = (v @ a.sum(1)).astype(np.int32) - 2 * inside
    outside = int(a.sum() // 2) - cut - inside
    criteria = dict(
        mis=np.where(inside == 0, k, -1),
        maxcut=cut,
        clique=np.where(inside == k * (k - 1) // 2, k, -1),
        cover=np.where(outside == 0, -k, -len(a) - 1),
    )
    labels = {}
    objectives = {}
    for name, value in criteria.items():
        opt = int(value.max())
        labels[name] = x[rng.choice(np.flatnonzero(value == opt))].copy()
        objectives[name] = abs(opt)
    return labels, objectives


def grade(a, x, task):
    a = validate(a)
    if x.shape != (len(a),) or not np.isin(x, [0, 1]).all():
        raise ValueError("bad output")
    s = x.astype(bool)
    k = int(s.sum())
    if task == "mis":
        return not a[s][:, s].any(), k
    if task == "cover":
        return not a[~s][:, ~s].any(), k
    if task == "clique":
        return bool(a[s][:, s].sum() == k * (k - 1)), k
    if task == "maxcut":
        return True, int(a[s][:, ~s].sum())
    raise ValueError(task)


def planted(n, k, degree, rng):
    """Held-out certificate family. Block IDs, permutation and witnesses stay with grader."""
    if n % k or k % 2:
        raise ValueError("need even blocks of equal size")
    block, slot = np.divmod(np.arange(n), k)
    side = slot < k // 2
    # Disjoint k-cliques plus random inter-block edges crossing the hidden split.
    outer = er(n, min(1.0, 2 * degree / (n - k)), rng)
    outer &= (block[:, None] != block) & (side[:, None] != side)
    a = outer | ((block[:, None] == block) & ~np.eye(n, dtype=bool))
    perm = rng.permutation(n)
    a = a[perm][:, perm]
    labels = dict(mis=(slot == 0), cover=(slot != 0), clique=(block == 0), maxcut=side)
    values = dict(
        mis=n // k,
        cover=n - n // k,
        clique=k,
        maxcut=(n // k) * (k * k // 4) + int(outer.sum() // 2),
    )
    for name, y in labels.items():
        assert grade(a, y[perm].astype(np.uint8), name) == (True, values[name])
    return a, values


def test_graphs():
    """Disjoint node counts and random seeds. The same graphs serve all four tasks."""
    rng = np.random.default_rng(20261224)
    for j in range(32):
        a = er(16, rng.uniform(0.08, 0.92), rng)
        yield f"er16-{j:02d}", "er16", a, exact_labels(a, rng)[1]
    for n in (48, 192, 480, 960):
        for k in (4, 6, 8, 12):
            for degree in (3, 7, 12):
                a, values = planted(n, k, degree, rng)
                yield f"block-{n}-{k}-{degree}", "block", a, values
        for tag, p in (
            ("sparse", 6 / (n - 1)),
            ("dense", 0.5),
            ("verydense", 1 - 6 / (n - 1)),
        ):
            for j in range(2):
                yield f"{tag}-{n}-{j}", tag, er(n, p, rng), None
    from band import band_graphs

    yield from band_graphs()

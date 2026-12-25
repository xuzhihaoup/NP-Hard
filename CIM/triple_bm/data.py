"""Generate satisfiable instances and grade outputs outside training and search."""

from functools import lru_cache
from itertools import combinations

import numpy as np

TASKS = ("exact1", "nae")
TRAIN = (6, 9, 12, 15)
SEEDS = (17, 29, 43)
SIZES = (30, 60, 120, 240, 480, 960)


@lru_cache(maxsize=6)
def states(n):
    if n < 1 or n > 18:
        raise ValueError("only enumerate up to 18 bits")
    return ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)


def violations(t, x, task):
    """The only two grading rules. One is never passed to the other model."""
    y = np.atleast_2d(x)
    if not np.isin(y, [0, 1]).all():
        raise ValueError("not a bit string")
    a, b, c = (y[:, idx] for idx in t.T)
    if task == "exact1":
        return ((a.astype(int) + b + c) != 1).sum(1)
    if task == "nae":
        return ((a == b) & (b == c)).sum(1)
    raise ValueError(task)


def train_inputs(seed):
    rng = np.random.default_rng([20261225, seed])
    for n in TRAIN:
        pool = np.array(list(combinations(range(n), 3)), np.int32)
        x = states(n)
        seen = set()
        while len(seen) < 32:
            m = int(rng.integers((n + 1) // 2, 5 * n // 4 + 1))
            t = pool[np.sort(rng.choice(len(pool), m, replace=False))]
            if len(np.unique(t)) < n or t.tobytes() in seen:
                continue
            keep = violations(t, x, "exact1") == 0
            if not keep.any():
                continue
            # The two positive datasets have identical incidence matrices.
            seen.add(t.tobytes())
            yield n, t, {"exact1": x[keep], "nae": x[violations(t, x, "nae") == 0]}


def paired(n, rng):
    """Cover all variables, then add random triples; reject unless both are satisfiable."""
    import pycosat

    for _ in range(1000):
        s = set(tuple(sorted(r)) for r in rng.permutation(n).reshape(-1, 3).tolist())
        while len(s) < round(0.6 * n):
            s.add(tuple(sorted(rng.choice(n, 3, replace=False).tolist())))
        t = np.array(sorted(s), np.int32)
        cnf = [
            cl
            for a, b, c in (t + 1).tolist()
            for cl in ((a, b, c), (-a, -b), (-a, -c), (-b, -c))
        ]
        result = pycosat.solve(cnf, prop_limit=500000)
        if not isinstance(result, list):
            continue
        witness = (np.asarray(result) > 0).astype(np.uint8)
        assert all(not violations(t, witness, task)[0] for task in TASKS)
        return t, witness
    raise RuntimeError("no verified solvable input")


def regular(n, degree, task, rng):
    """Independent regular planted instances. Every variable occurs once per layer."""
    if n % 6:
        raise ValueError("regular test sizes must be divisible by 6")
    x = np.zeros(n, np.uint8)
    x[rng.choice(n, n // (3 if task == "exact1" else 2), replace=False)] = 1
    s = set()
    for _ in range(degree):
        for _ in range(1000):
            on = rng.permutation(np.flatnonzero(x))
            off = rng.permutation(np.flatnonzero(1 - x))
            if task == "exact1":
                layer = np.column_stack((on, off.reshape(-1, 2)))
            elif task == "nae":
                m = n // 6
                layer = np.vstack(
                    [
                        np.column_stack((on[:m], off[m:].reshape(-1, 2))),
                        np.column_stack((off[:m], on[m:].reshape(-1, 2))),
                    ]
                )
            else:
                raise ValueError(task)
            layer = {tuple(sorted(triple)) for triple in layer.tolist()}
            if not s.intersection(layer):
                s.update(layer)
                break
        else:
            raise RuntimeError("could not build distinct layers")
    t = np.asarray(sorted(s), np.int32)
    assert np.all(np.bincount(t.ravel(), minlength=n) == degree)
    assert not violations(t, x, task)[0]
    return t, x


def tests(n):
    # 4 same inputs, 3 independent degree-3 and 3 degree-6 inputs per task.
    for j in range(10):
        if j < 4:
            t, x = paired(n, np.random.default_rng([2501, n, j]))
            for task in TASKS:
                yield j, task, "paired", t.copy(), x.copy()
        else:
            degree = 3 if j < 7 else 6
            for ti, task in enumerate(TASKS):
                t, x = regular(n, degree, task, np.random.default_rng([2502, n, j, ti]))
                yield j, task, f"d{degree}", t, x

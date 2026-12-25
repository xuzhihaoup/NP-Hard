"""Ground-state search using only a learned repulsive bit polynomial and evidence.

The exact search tries to attain a lower bound, and never calls an unattained
bound an optimum. No site groups, coordinate layout or target board are inputs.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np


def indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def maximal_cliques(adj, limit=100000):
    """Bron–Kerbosch on integer bit sets, including singleton cliques."""
    result = []

    def visit(clique, p, x):
        if not (p | x):
            if len(result) >= limit:
                raise ValueError("too many maximal cliques for this method")
            result.append(clique)
            return
        pivot = max(indices(p | x), key=lambda i: (p & adj[i]).bit_count())
        for i in indices(p & ~adj[pivot]):
            bit = 1 << i
            visit(clique | bit, p & adj[i], x & adj[i])
            p ^= bit
            x |= bit

    visit(0, (1 << len(adj)) - 1, 0)
    return result


@lru_cache(maxsize=1)
def exchange_kernel():
    # Reuse only the graph-only local search primitive. No learned weights
    # or task features from the historical G17 experiments are loaded.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "unified_g17"))
    try:
        from exchange import kernel

        return kernel()
    finally:
        sys.path.pop(0)


@dataclass
class Result:
    state: np.ndarray | None
    visited: int
    status: str


class RepulsiveSearch:
    def __init__(self, poly):
        if (
            not len(poly.b)
            or np.ptp(poly.b) != 0
            or poly.b[0] >= 0
            or np.any(poly.costs <= -poly.b[0])
        ):
            raise ValueError(
                "requires uniform negative bias and stronger repulsion on every active edge"
            )
        self.poly = poly
        self.n = len(poly.b)
        self.mask = (1 << self.n) - 1
        self.adj = [0] * self.n
        for a, b in poly.pairs.tolist():
            self.adj[a] |= 1 << b
            self.adj[b] |= 1 << a
        # Derive all cliques from the learned bit graph before conditioning.
        self.cliques = maximal_cliques(self.adj)
        incidence = [0] * self.n
        for k, clique in enumerate(self.cliques):
            for i in indices(clique):
                incidence[i] |= 1 << k
        self.incidence = incidence
        sizes = {a.bit_count() for a in incidence}
        if len(sizes) != 1 or 0 in sizes:
            raise ValueError(
                "irregular clique incidence; tight-cover solver not applicable"
            )
        self.degree = sizes.pop()
        if len(self.cliques) % self.degree:
            raise ValueError("non-integral clique bound")
        self.limit = len(self.cliques) // self.degree
        self.lower_bound = float(poly.constant + self.limit * poly.b[0])
        self.dense = np.zeros((self.n, self.n), np.uint8)
        i, j = poly.pairs.T
        self.dense[i, j] = self.dense[j, i] = 1

    def _start(self, fixed):
        fixed = np.asarray(fixed)
        if fixed.shape != (self.n,) or not np.isin(fixed, [-1, 0, 1]).all():
            raise ValueError("evidence must use -1, 0 or 1")
        chosen = 0
        available = self.mask
        uncovered = (1 << len(self.cliques)) - 1
        for i in np.flatnonzero(fixed >= 0).tolist():
            if fixed[i]:
                if self.adj[i] & chosen:
                    return None
                chosen |= 1 << i
                uncovered &= ~self.incidence[i]
                available &= ~self.adj[i]
            available &= ~(1 << i)
        return chosen, available, uncovered

    def _finish(self, chosen, visits):
        x = np.zeros(self.n, np.uint8)
        x[list(indices(chosen))] = 1
        if any(self.adj[i] & chosen for i in indices(chosen)):
            raise ArithmeticError("repulsive edge in returned independent set")
        hit = chosen.bit_count() == self.limit
        if hit and not np.isclose(
            self.poly.score(x)[0], self.lower_bound, atol=1e-8, rtol=0
        ):
            raise ArithmeticError("certificate and polynomial disagree")
        return Result(x, visits, "optimal" if hit else "candidate")

    def exact(self, fixed, max_nodes=1_000_000):
        """Certify a global minimum by saturating all learned clique bounds."""
        start = self._start(fixed)
        if start is None:
            return Result(None, 0, "incompatible_evidence")
        visits = 0
        exhausted = False

        def visit(chosen, available, uncovered):
            nonlocal visits, exhausted
            if not uncovered:
                return chosen
            if visits >= max_nodes:
                exhausted = True
                return None
            visits += 1
            width = self.n + 1
            for k in indices(uncovered):
                options = self.cliques[k] & available
                count = options.bit_count()
                if not count:
                    return None
                if count < width:
                    width, choices = count, options
                    if width == 1:
                        break
            for i in indices(choices):
                bit = 1 << i
                found = visit(
                    chosen | bit,
                    available & ~(bit | self.adj[i]),
                    uncovered & ~self.incidence[i],
                )
                if found is not None or exhausted:
                    return found
            return None

        chosen = visit(*start)
        if chosen is None:
            return Result(None, visits, "budget" if exhausted else "unattainable_bound")
        return self._finish(chosen, visits)

    def exchange(self, fixed, seed, attempts=20, moves=100000, kick=0.03):
        """Independent stochastic multi-bit optimization, never a Gibbs repair."""
        if not 0 <= kick <= 1 or min(attempts, moves) < 1:
            raise ValueError("invalid exchange budget")
        start = self._start(fixed)
        if start is None:
            return Result(None, 0, "incompatible_evidence")
        chosen, available, _ = start
        ids = list(indices(available))
        if not ids:
            return self._finish(chosen, 0)
        a = np.ascontiguousarray(self.dense[np.ix_(ids, ids)])
        out = np.zeros(len(ids), np.uint8)
        stats = np.zeros(2, np.int64)
        size = exchange_kernel()(
            len(ids),
            a,
            np.zeros(len(ids), np.int32),
            int(seed),
            attempts,
            moves,
            self.limit - chosen.bit_count(),
            kick,
            out,
            stats,
        )
        if size != int(out.sum()):
            raise ArithmeticError("inconsistent exchange kernel result")
        for i in np.flatnonzero(out):
            chosen |= 1 << ids[i]
        return self._finish(chosen, int(stats[1]))

"""Independent offline lower-bound audit of the frozen CIM objective.

Only the integer matrix goes to the solver. Raw readouts and known solutions
are consulted after optimization, never used to change the hardware candidate.
"""

import argparse
from itertools import combinations
import json

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from bit_search import indices, maximal_cliques
from continuous_device import paths, read
from continuous_eval import from_int8, clues, describe, CONFIRM, occupancy


def minimize_block(matrix, timeout=120):
    """Linearize repulsive pairs with one auxiliary variable per edge."""
    p = from_int8(matrix)
    if np.any(p.costs <= 0):
        raise ValueError("expected strictly repulsive nonzero couplings")
    n = len(p.b)
    c = np.r_[p.b, p.costs]
    ub = np.ones(len(c))
    # With repulsive edges only, a strictly positive unary can always be deleted.
    ub[:n][p.b > 0] = 0
    graph = [0] * n
    edge_ids = {}
    rows, cols, values, rhs = [], [], [], []

    def add(nodes, edges):
        # For k selected vertices of a clique, k - k*(k-1)/2 <= 1.
        rows.extend([len(rhs)] * (len(nodes) + len(edges)))
        cols.extend(nodes + edges)
        values.extend([1] * len(nodes) + [-1] * len(edges))
        rhs.append(1)

    for e, (i, j) in enumerate(p.pairs.tolist()):
        # z >= x_i + x_j - 1. Positive cost ensures z=x_i*x_j at a minimum.
        add([i, j], [n + e])
        if max(p.b[i], p.b[j]) + p.costs[e] > 0:
            # If both were on, removing one would strictly decrease the cost.
            ub[n + e] = 0
        graph[i] |= 1 << j
        graph[j] |= 1 << i
        edge_ids[(i, j)] = n + e
    for mask in maximal_cliques(graph):
        nodes = list(indices(mask))
        if len(nodes) > 2:
            add(nodes, [edge_ids[ij] for ij in combinations(nodes, 2)])
    a = coo_matrix((values, (rows, cols)), shape=(len(rhs), len(c))).tocsc()
    res = milp(
        c,
        integrality=np.r_[np.ones(n), np.zeros(len(p.costs))],
        bounds=Bounds(0, ub),
        constraints=LinearConstraint(a, -np.inf, rhs),
        options={"time_limit": timeout, "mip_rel_gap": 0.0},
    )
    if not res.success:
        raise RuntimeError(res.message)
    x = np.rint(res.x[:n]).astype(int)
    s = np.r_[2 * x - 1, 1]
    energy = int(-s @ matrix @ s)
    np.testing.assert_allclose(
        [res.fun + p.constant, res.mip_dual_bound + p.constant, p.score(x)[0]],
        energy,
        atol=1e-5,
        rtol=0,
    )
    return x, energy, float(res.mip_dual_bound + p.constant)


def audit(steps):
    plan, matrix = read(steps)
    output = paths(steps)[1]
    stats = []
    for block in plan["blocks"]:
        sl = slice(block["start"], block["stop"])
        m = matrix[sl, sl]
        x, energy, bound = minimize_block(m)
        with np.load(CONFIRM) as z:
            j = np.flatnonzero(z["indices"] == block["index"]).item()
            g, ans = z["given"][j], z["answers"][j]
        bits = clues(g, 9)
        free = bits < 0
        bits[free] = x
        candidate = describe(bits, g)
        ref = np.r_[2 * occupancy(ans, 9)[0, free].astype(int) - 1, 1]
        reference = int(-ref @ m @ ref)
        row = dict(
            index=block["index"],
            minimum=energy,
            lower_bound=bound,
            reference=reference,
            valid=candidate["valid"],
            missing=candidate["missing"],
            multi=candidate["multi"],
            matched=bool(np.array_equal(candidate["solution"], ans)),
        )
        print(steps, row, flush=True)
        stats.append(dict(**row, active=candidate["active"]))
    (output / "offline-optimum.json").write_text(
        json.dumps(dict(matrix_sha256=plan["sha"], blocks=stats), indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, choices=(400, 1000), default=400)
    audit(parser.parse_args().steps)

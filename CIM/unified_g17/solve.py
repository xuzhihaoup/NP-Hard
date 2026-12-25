"""Same binary optimization, clamping and integer ranking for every task."""

import numpy as np
from sampler import sample


def condition(matrix, fixed):
    free = np.flatnonzero(fixed < 0)
    given = np.flatnonzero(fixed == 1)
    return (
        free,
        matrix[np.ix_(free, free)],
        matrix[np.ix_(free, given)].sum(1).astype(float),
    )


def integer_unit(w, neighbors, a, rho):
    # M_ij=-u*g_ij; M_i,ref=u*(2*rho-2*neighbors-degree_i)/4.
    # Choose a multiple of four so the quantized unary reward remains uniform.
    deg = w.sum(1).astype(float)
    peak = np.max(abs(2 * rho - 2 * neighbors - deg), initial=0.0) / 4
    max_unit = min(127.0, 127 / max(peak, 1.0), 128.0 * a / 8)
    unit = int(max_unit // 4) * 4
    # Enforce the original synchronization coefficient gamma=1.984375.
    if unit < 4 or not 0 < 2 * round(unit * rho / 2) < unit:
        return None
    return unit


def compile_matrix(w, counts, a, rho, unit):
    n = len(w)
    deg = w.sum(1).astype(float)
    ref = np.rint(unit * (2 * rho - 2 * counts - deg) / 4)
    m = np.zeros((n + 4, n + 4), dtype=np.int32)
    m[:n, :n] = -unit * w.astype(np.int32)
    m[:n, n:] = ref[:, None]
    m[n:, :n] = ref[None, :]
    m[n:, n:] = round(1.984375 * 4 * unit / a)
    np.fill_diagonal(m, 0)
    if m.min() < -128 or m.max() > 127:
        raise OverflowError("int8")
    return m.astype(np.int8)


def solve(matrix, fixed, a, rho, seed, chains, sweeps):
    free, w, counts = condition(matrix, fixed)
    rng = np.random.default_rng(seed)
    init = rng.integers(2, size=(chains, len(free)), dtype=np.uint8)
    temps = np.repeat([1.0, 0.8, 0.6, 0.4, 0.25, 0.15, 0.10, 0.05], sweeps)
    _, best, _ = sample(w, a, a * (counts - rho), init, temps, 0, rng)
    # Cross-chain ranking by actual integer energy if deployable. Never clip a dense
    # graph to force int8. Otherwise use high-precision software ranking and mark it.
    unit = integer_unit(w, counts, a, rho)
    if unit is not None:
        mat = compile_matrix(w, counts, a, rho, unit)
        spin = np.column_stack((2 * best.astype(float) - 1, np.ones((chains, 4))))
        score = -((spin @ mat) * spin).sum(1)
        eff = round(unit * rho / 2) * 2 / unit
        if not 0 < eff < 1:
            raise ValueError("placement reward lost in quantization")
        check = (
            8
            * unit
            * (best @ (counts - eff) + ((best.astype(float) @ w) * best).sum(1) / 2)
        )
        if not np.allclose(score - score[0], check - check[0], atol=1e-7, rtol=0):
            raise RuntimeError("quantization mismatch")
    else:
        score = np.rint(
            (best @ (counts - rho) + ((best.astype(float) @ w) * best).sum(1) / 2)
            * 2**24
        )
    states = np.broadcast_to(fixed, (chains, len(fixed))).copy().astype(np.uint8)
    states[:, free] = best
    return states, int(score.argmin()), unit


def logical_energy(matrix, x, rho):
    y = np.asarray(x, float)
    return float(0.5 * y @ matrix @ y - rho * y.sum())

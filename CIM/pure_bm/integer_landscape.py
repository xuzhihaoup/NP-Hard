"""Replay archived CIM matrices locally. No SDK access and no parameter updates."""

from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np

from hardware_review import (
    ROOT,
    ONEHOT,
    MODES,
    instances,
    read,
    sha,
    costs,
    encode,
    reference,
    conflicts,
)
from cases import peers, judge
from train import OUT, Graph, Sampler
from graph_coloring_cim.sampling import kernel, energy


def binary_form(m):
    """For data spins s=2y-1 and all four reference spins +1, E=c+u@y+0.5*y@q@y."""
    m = m.astype(np.int64)
    assert np.array_equal(m, m.T) and not np.diag(m).any()
    # Identical columns and positive synchronization ensure aligned refs at all global minima.
    assert not np.ptp(m[:-4, -4:], axis=1).any()
    assert (m[-4:, -4:][np.triu_indices(4, 1)] > 0).all()
    w = m[:-4, :-4]
    u = 4 * (w.sum(1) - m[:-4, -4:].sum(1))
    return int(-m.sum() + 4 * m[:-4, -4:].sum()), u, -8 * w


def check_matrix(m, states):
    c, u, q = binary_form(m)
    y = (states[:, :-4] == states[:, [-1]]).astype(np.int64)
    np.testing.assert_array_equal(
        costs(states, m), c + y @ u + ((y @ q) * y).sum(1) // 2
    )


def count_minima(domains, q):
    """Count all assignments saturating the bound from integer coefficients only."""

    def visit(sites, allowed):
        if not len(sites):
            return 1
        pos = allowed.sum(axis=1).argmin()
        i = sites[pos]
        keep = sites != i
        nodes = sites[keep]
        return sum(
            visit(nodes, allowed[keep] & (q[i, nodes, a, :] == 0))
            for a in np.flatnonzero(allowed[pos])
        )

    return visit(np.arange(len(domains)), domains)


def certify_sudoku(m, fixed, answer):
    """Check a tight lower bound over all spin states, including illegal codes."""
    c, u, q = binary_form(m)
    free = np.flatnonzero(fixed < 0)
    clues = np.flatnonzero(fixed >= 0)
    n = len(free)
    u = u.reshape(n, 9)
    q = q.reshape(n, 9, n, 9).transpose(0, 2, 1, 3)
    idx = np.arange(n)
    intra = q[idx, idx][:, ~np.eye(9, dtype=bool)]
    q[idx, idx] = 0
    # An empty cell costs zero; every additional selected bit costs strictly more.
    assert np.all(u.min(1) < 0) and int(intra.min()) + int(u.min()) > 0
    assert np.all(q >= 0)
    lower = int(c + u.min(1).sum())
    count = count_minima(u == u.min(1)[:, None], q)
    witness = encode(answer, fixed, 9, onehot=True)
    assert judge(answer, fixed, 9) and int(costs(witness[None], m)[0]) == lower
    check_matrix(m, witness[None])
    # Rule information enters only after compilation, to check all equality conditions.
    adj = np.zeros((81, 81), bool)
    i, j = np.column_stack(np.triu_indices(81, 1))[peers(9)].T
    adj[i, j] = adj[j, i] = True
    blocked = (
        adj[np.ix_(free, clues)].astype(int) @ np.eye(9, dtype=int)[fixed[clues]]
    ) > 0
    assert np.array_equal(u > u.min(1)[:, None], blocked)
    expected = adj[np.ix_(free, free)][:, :, None, None] & np.eye(9, dtype=bool)
    assert np.array_equal(q > 0, expected)
    return dict(
        global_min=lower,
        distinct_minimum_boards=count,
        within_min=int(intra.min()),
        unary_min=int(u.min()),
        largest_group_min=int(u.min(1).max()),
        min_clue_gap=int((u - u.min(1)[:, None])[blocked].min()),
        min_pair_gap=int(q[expected].min()),
    )


def graph_trials(problem, m, scale):
    """Hold integer coefficients fixed; update whole 3-state variables instead of individual bits."""
    _, pairs, k, fixed, _ = problem
    c, u, q = binary_form(m)
    n = len(fixed)
    # Native colors correspond to 00, 10, 01 in the submitted encoding.
    code = np.array([[0, 0], [1, 0], [0, 1]], np.int64)
    bias = (u.reshape(n, 2) @ code.T) / scale
    a, b = pairs.T
    tables = (code @ q.reshape(n, 2, n, 2)[a, :, b, :] @ code.T) / scale
    g = Graph(n, np.column_stack((a, b, np.arange(len(a)))))
    sampler = Sampler(g)
    kernel()

    def trial(seed):
        x = np.random.default_rng(seed).integers(3, size=(80, n))
        _, best, _ = sampler.run(
            bias, tables, x, np.geomspace(1, 0.04, 3200) * np.ptp(k), seed
        )
        spins = np.stack([encode(y, fixed, 3) for y in best])
        scores = costs(spins, m)
        np.testing.assert_allclose(
            scores, c + energy(g, bias, tables, best) * scale, rtol=0, atol=1e-7
        )
        selected = int(scores.argmin())
        errors = conflicts("color", pairs, best)
        return dict(
            seed=seed,
            energy=int(scores[selected]),
            conflicts=int(errors[selected]),
            legal_candidates=int((errors == 0).sum()),
            solution=best[selected].tolist(),
        )

    with ThreadPoolExecutor(3) as pool:
        return list(pool.map(trial, [4980500, 4980501, 4980502]))


def local(task, problem, m, mode, region):
    name, pairs, k, fixed, _ = problem
    d = k.shape[1]
    folder = ROOT / task / mode
    with np.load(folder / "raw.npz", allow_pickle=False) as z:
        rows = z["spins"][:, region]
    meta = next(
        t
        for t in json.loads((folder / "review.json").read_text())["blocks"]
        if t["name"] == name
    )
    winner = costs(rows, m).argmin()
    assert winner == meta["selected_row"]
    s = rows[winner].astype(np.int64)
    flip = 4 * s * (m @ s)
    out = dict(
        energy=meta["selected_energy"],
        gap_to_reference=meta["gap_to_reference"],
        conflicts=meta["selected_conflicts"],
        min_spin_step=int(flip.min()),
        downhill_spins=int((flip < 0).sum()),
    )
    if meta["selected_assignment"] is None:
        return out
    x = np.array(meta["selected_assignment"])
    free = np.flatnonzero(fixed < 0)
    states = np.repeat(x[None], len(free) * (d - 1) + 1, axis=0)
    for j, i in enumerate(free):
        states[1 + j * (d - 1) : 1 + (j + 1) * (d - 1), i] = np.delete(
            np.arange(d), x[i]
        )
    i, j = pairs.T
    raw = k[np.arange(len(k)), states[:, i], states[:, j]].sum(1)
    ref = reference(task, name)
    ref_e = k[np.arange(len(k)), ref[i], ref[j]].sum()
    enc = np.stack([encode(y, fixed, d, onehot=task == ONEHOT) for y in states])
    integers = costs(enc, m)
    assert integers[0] == out["energy"]
    check_matrix(m, enc[:8])
    diff = integers[1:] - integers[0]
    native = raw[1:] - raw[0]
    out.update(
        moves=len(diff),
        native_gap=float(raw[0] - ref_e),
        native_downhill=int((native < -1e-8).sum()),
        native_min=float(native.min()),
        integer_downhill=int((diff < 0).sum()),
        integer_min=int(diff.min()),
        integer_ties=int((diff == 0).sum()),
    )
    return out


def queens():
    folder = OUT.parent.parent / "nqueens_cim/outputs/multi-G17/cim-n30-k3-case0220"
    plan = json.loads((folder / "plan.json").read_text())
    with np.load(folder / "input.npz") as z:
        m, free = z["matrix"], z["free"]
    with np.load(folder / "raw.npz") as z:
        rows = z["spins"]
    assert sha(m) == plan["matrix_sha256"]
    c, u, q = binary_form(m)

    def attack(a, b):
        r, t = np.divmod(a[:, None], 30)
        s, v = np.divmod(b[None, :], 30)
        return ((r == s) | (t == v) | (np.abs(r - s) == np.abs(t - v))) & (
            a[:, None] != b[None, :]
        )

    clues = np.array(plan["clues"])
    assert not attack(clues, clues).any()
    assert np.array_equal(q, 32 * attack(free, free))
    assert np.array_equal(u, -16 + 32 * attack(free, clues).sum(1))
    assert np.all(rows[:, -4:] == rows[:, [-1]])
    y = (rows[:, :-4] == rows[:, [-1]]).astype(np.int64)
    e = costs(rows, m)
    n = y.sum(1) + len(clues)
    clashes = ((y @ q) * y).sum(1) // 64 + y @ ((u + 16) // 32)
    np.testing.assert_array_equal(e, c - 16 * (n - len(clues)) + 32 * clashes)
    valid = (n == 30) & (clashes == 0)
    assert np.array_equal(valid, e == e.min())
    return dict(
        rows=len(rows),
        legal=int(valid.sum()),
        unique=len(np.unique(y[valid], axis=0)),
        one_short=int(((n == 29) & (clashes == 0)).sum()),
        scale=plan["scale"],
    )


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that all numerical assertions execute.")
    report = {"queens": queens()}
    for task in ["color", "sudoku", ONEHOT]:
        plan, full = read(task)
        for b, problem in zip(plan["blocks"], instances(task), strict=True):
            region = slice(b["start"], b["stop"])
            m = full[region, region]
            assert sha(m) == b["matrix_sha256"]
            item = {mode: local(task, problem, m, mode, region) for mode in MODES}
            if task == ONEHOT:
                item["certificate"] = certify_sudoku(
                    m, problem[3], reference(task, b["name"])
                )
            if task == "color":
                item["integer_gibbs"] = graph_trials(problem, m, b["scale"])
            report[task + "-" + b["name"]] = item
    (ROOT / "landscape.json").write_text(json.dumps(report, indent=2))
    for trial in report["color-standard498-d5-0"]["integer_gibbs"]:
        trial.pop("solution")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

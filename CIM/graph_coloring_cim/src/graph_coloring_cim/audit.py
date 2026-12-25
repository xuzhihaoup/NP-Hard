"""8 节点独立复核。分别枚举三色赋值与包括非法码的四态编码。"""

import json

import numpy as np

from cram4x4_cim.encoding import qubo_to_ising
from cram9x9_cim.encoding import compile_multi_reference_encoding
from .encoding import BITS, extend, to_qubo, compile_int8
from .graph import planted, rules
from .model import unpack, project, moments
from .sampling import Sampler, energy


def states(n, q):
    return ((np.arange(q**n)[:, None] // (q ** np.arange(n))) % q).astype(np.int32)


def boltzmann(e):
    weights = np.exp(e.min() - e)
    return weights / weights.sum()


def distribution(graph, bias, tables, x, p, seed, warm=200):
    rng = np.random.default_rng(seed)
    q = bias.shape[1]
    chains, keep = 128, 1000
    init = rng.integers(q, size=(chains, graph.n))
    _, _, saved = Sampler(graph).run(
        bias, tables, init, np.ones(warm + keep), seed, keep
    )
    freq = np.bincount(
        (saved.reshape(-1, graph.n) @ (q ** np.arange(graph.n))), minlength=len(x)
    )
    freq = freq / freq.sum()
    # multinomial 将末项当作余量；让最大概率放在末尾以免累积舍入超出 1。
    order = np.argsort(p)
    iid = rng.multinomial(chains * keep, p[order]) / (chains * keep)
    return dict(
        samples=keep * chains,
        warmup=warm,
        empirical=freq,
        iid_tv=float(np.abs(iid - p[order]).sum() / 2),
        gibbs_tv=float(np.abs(freq - p).sum() / 2),
    )


def gradient_check(graph, x, theta, positive):
    """对精确 NLL 做中心差分，与正相矩减去精确负相矩独立对照。"""

    def all_energy(t):
        b, table = unpack(t)
        return energy(graph, np.tile(b, (graph.n, 1)), table, x)

    def nll(t):
        e = all_energy(t)
        return e[positive].mean() + np.logaddexp.reduce(-e)

    prob = boltzmann(all_energy(theta))
    num_types = len(unpack(theta)[1])
    plus = moments(graph, x[positive], num_types)
    u, v, t = graph.edges.T
    unary = np.array([prob @ (x == i).sum(1) for i in range(3)])
    indices = t * 9 + 3 * x[:, u] + x[:, v]
    pair = np.bincount(
        indices.ravel(), weights=np.repeat(prob, len(t)), minlength=num_types * 9
    )
    analytic = plus - np.r_[unary, pair]
    eps = 1e-4
    numeric = np.array(
        [
            (nll(theta + d) - nll(theta - d)) / (2 * eps)
            for d in np.eye(len(theta)) * eps
        ]
    )
    return float(np.max(np.abs(analytic - numeric)))


def audit(args):
    n = 8
    graph, _ = planted(args.task, n, 4, [909, n, 4, 0])
    theta = np.load(args.run / "model.npz")["theta"]
    if len(unpack(theta)[1]) != len(rules(args.task)):
        raise ValueError("task/checkpoint relation count mismatch")
    seed = json.loads((args.run / "metrics.json").read_text())["seed"]
    x = states(n, 3)
    y = states(n, 4)
    bits = BITS[y].reshape(len(y), -1)
    spins = np.column_stack((2 * bits - 1, np.ones((len(y), 4))))
    u, v, t = graph.edges.T
    legal = ~(rules(args.task)[t, x[:, u]] == x[:, v]).any(1)
    unphysical = (y == 3).any(1)
    assert np.array_equal(y[~unphysical], x)
    grad_error = gradient_check(graph, x, theta, legal)
    if grad_error > 1e-6:
        raise RuntimeError(f"gradient error {grad_error}")
    report = dict(
        task=args.task,
        n=n,
        edges=graph.edges.tolist(),
        legal_count=int(legal.sum()),
        assignments=len(x),
        binary_states=len(y),
        gradient_max_error=grad_error,
        uniform_nll=float(np.log(len(x))),
        best_uniform_legal_nll=float(np.log(legal.sum())),
    )
    arrays = dict(colors=x, legal=legal, edges=graph.edges)
    for mode, (b, tables) in [("raw", unpack(theta)), ("gate", project(theta))]:
        bias = np.tile(b, (n, 1))
        e = energy(graph, bias, tables, x)
        p = boltzmann(e)
        fields, ext, penalty = extend(graph, b, tables)
        e4 = energy(graph, fields, ext, y)
        q = to_qubo(graph, b, tables, penalty)
        enc = compile_multi_reference_encoding(
            qubo_to_ising(q), reference_spins=4, synchronization_penalty=2.0
        )
        error = max(
            abs(e4[~unphysical] - e).max(),
            abs(e4 - q.energy(bits)).max(),
            abs(e4 - enc.energy(spins)).max(),
            abs(e4 - enc.energy(-spins)).max(),
        )
        if mode == "gate":
            enc, matrix, scale = compile_int8(q)
            recovered = enc.offset - ((spins @ matrix) * spins).sum(1) / scale
            error = max(error, abs(recovered - e4).max())
        if error > 1e-8 or e4[unphysical].min() <= e.min():
            raise RuntimeError("energy equivalence or invalid-code minimum failed")
        empirical = distribution(graph, bias, tables, x, p, 303 + seed)
        sampled = empirical.pop("empirical")
        if mode == "raw":
            extended = distribution(graph, bias, tables, x, p, 303 + seed, warm=20000)
            arrays["long_empirical"] = extended.pop("empirical")
            report["long_warmup"] = dict(
                **extended,
                gibbs_legal_mass=float(arrays["long_empirical"][legal].sum()),
            )
        arrays.update({mode + "_exact": p, mode + "_empirical": sampled})
        report[mode] = dict(
            max_encoding_error=float(error),
            exact_legal_mass=float(p[legal].sum()),
            gibbs_legal_mass=float(sampled[legal].sum()),
            exact_nll=float(-np.log(p[legal]).mean()),
            invalid_mass_4state=float(boltzmann(e4)[unphysical].sum()),
            ground_gap=float(e[~legal].min() - e[legal].min()),
            **empirical,
        )
    np.savez_compressed(args.run / "audit.npz", **arrays)
    (args.run / "audit.json").write_text(json.dumps(report, indent=2))
    print(
        args.task,
        args.run.name,
        report["legal_count"],
        grad_error,
        [
            (k, report[k]["exact_legal_mass"], report[k]["gibbs_tv"])
            for k in ("raw", "gate")
        ],
    )

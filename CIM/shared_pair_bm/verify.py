"""Post-training audit of encoders, held-out instances, and device export. No SDK calls."""

import json
import torch
import numpy as np
from structures import OUT, SEEDS, TASKS, incidence, board
from fit import load, Pool, structure_input, ScopeGate
from experiment import check_triples, condition, expand
from nqueens_cim.problem import is_valid_board, attack_pair_mask
from bit_bm import Polynomial
from bit_eval import compile_aligned


def compile_energy(poly, clues):
    c, b, K = poly
    free, w, u, offset = condition(K, b, clues)
    i, j = np.nonzero(np.triu(w, 1))
    p = Polynomial(u, np.column_stack([i, j]), w[i, j], c + offset)
    if not p.costs.any() and not u.any():
        raise ValueError("constant energy")
    m, scale, bias, refs = compile_aligned(p, 1.0, max_refs=12)
    if refs == 1 and not m[-1].any():
        m = m[:-1, :-1]
        refs = 0
    if len(m) > 1000:
        raise OverflowError("spin budget exceeded")
    assert np.array_equal(-8 * m[: len(free), : len(free)].astype(int), w * scale)
    return free, m, scale, bias, refs


def audit_variant(name):
    inputs = (
        "fresh"
        if name
        in (
            "empirical-pool",
            "stable-pool",
            "annealed-pool",
            "continuous-pool",
            "continuation-pool",
            "scope-pool",
            "role-pool",
        )
        else "holdout"
    )
    metric = "fresh" if inputs == "fresh" else "paired"
    path = OUT / name
    rows = json.loads((path / f"{metric}.json").read_text())
    archive = {}
    with np.load(OUT / f"{inputs}.npz") as ds:
        for task in TASKS:
            for seed in SEEDS:
                net = load(path / f"{task}-{seed}" / "model.pt")
                points = []
                expected = net.gates(
                    torch.tensor(
                        [[0.0, 0.0], [0.0, 0.5], [0.5, 0.5]], dtype=torch.double
                    ),
                    True,
                )
                for r in rows:
                    if r["task"] != task or r["seed"] != seed or r["size"] == 18:
                        continue
                    n, j = r["size"], r["index"]
                    if task == "queens":
                        s = board(n)
                        fixed = ds[f"q30_{j}"].tolist()
                    else:
                        t = ds[f"t{n}_{j}"]
                        s = incidence(n, t, name.endswith("-pool"))
                        fixed = []
                    c, b, k = expand(net, s)
                    y = np.zeros(s.n, int)
                    y[r["selected"]] = 1
                    assert y[fixed].all()
                    # Independently re-evaluate the unexpanded state tables.
                    with torch.no_grad():
                        unary, table = Pool(net)(
                            2,
                            structure_input(net, s),
                            True,
                        )
                    v = (
                        np.broadcast_to(unary.numpy(), (s.n, 2))[
                            np.arange(s.n), y
                        ].sum()
                        + table.numpy()[
                            s.group, y[s.pairs[:, 0]], y[s.pairs[:, 1]]
                        ].sum()
                    )
                    np.testing.assert_allclose(
                        v / net.unit().item(), r["energy"], atol=1e-6
                    )
                    if task == "queens":
                        assert bool(is_valid_board(y, n)) == r["valid"]
                    else:
                        assert int(check_triples(task, t, y)[0]) == r["violations"]
                    block = dict(instance=j)
                    try:
                        free, m, scale, offset, refs = compile_energy((c, b, k), fixed)
                    except (ValueError, OverflowError) as err:
                        block["error"] = str(err)
                    else:
                        z = np.r_[2 * y[free] - 1, np.ones(refs, int)]
                        np.testing.assert_allclose(
                            offset - z @ m @ z / scale, r["energy"], rtol=0, atol=1e-6
                        )
                        block.update(spins=len(m), refs=refs, scale=scale)
                    points.append(block)
                assert len(points) == 10
                item = dict(
                    unit=net.unit().item(),
                    threshold=net.cuts,
                    unary=net.bias_codes(2, True).detach().tolist(),
                    coefficient=net.coefficient(True).item()
                    if hasattr(net, "coefficient")
                    else 0,
                    exports=points,
                )
                if isinstance(net, ScopeGate):
                    item.pop("coefficient")
                    item["raw_shift"] = (net.m * net.shift.tanh()).item()
                if task == "queens":
                    item["wrong_edges"] = {
                        n: int(
                            (
                                (expand(net, board(n))[2] > 0) != attack_pair_mask(n)
                            ).sum()
                            // 2
                        )
                        for n in (6, 7, 8, 9, 12, 16, 20, 30)
                    }
                elif name.endswith("-pool"):
                    item["token_gates"] = expected[:, 1, 1].int().tolist()
                archive[f"{task}-{seed}"] = item
                print(
                    name,
                    task,
                    seed,
                    item.get("wrong_edges", {}).get(30, item.get("token_gates")),
                    sum("spins" in b for b in points),
                    max([b.get("spins", 0) for b in points]),
                    flush=True,
                )
    (path / "check.json").write_text(json.dumps(archive, indent=1))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "variants", nargs="*", default=["strict", "centered-pool", "empirical-pool"]
    )
    torch.set_num_threads(1)
    for name in p.parse_args().variants:
        audit_variant(name)

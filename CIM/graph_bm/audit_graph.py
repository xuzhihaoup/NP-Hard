"""Post-training checks. Do not import this module during training or solving."""

import json

import numpy as np
from model import OUT, load_model, statistics, binary_energy
from instances import grade, TASKS, SEEDS, states


def verify_all_five(weights):
    """All small labeled graphs, including graphs with several optimal answers."""
    n = 5
    left, right = np.triu_indices(n, 1)
    x = states(n).astype(int)
    checked = 0
    for graph_bits in states(len(left)):
        a = np.zeros((n, n), np.uint8)
        a[left, right] = graph_bits
        a = a + a.T
        f = statistics(a, x)
        size = x.sum(1)
        inside = ((x @ a) * x).sum(1) // 2
        outside = (((1 - x) @ a) * (1 - x)).sum(1) // 2
        cut = ((x @ a) * (1 - x)).sum(1)
        feasible = {
            "mis": inside == 0,
            "clique": inside == size * (size - 1) // 2,
            "cover": outside == 0,
            "maxcut": np.ones(len(x), bool),
        }
        value = {"mis": size, "clique": size, "maxcut": cut, "cover": -size}
        for t in TASKS:
            cost = f @ weights[t]
            best = value[t][feasible[t]].max()
            correct = feasible[t] & (value[t] == best)
            if not np.array_equal(cost == cost.min(), correct):
                raise AssertionError((t, a))
            checked += 1
    return checked


def main():
    theta = {t: load_model(OUT / "seed-17" / t / "integer.json") for t in TASKS}
    for seed in SEEDS:
        with np.load(OUT / f"seed-{seed}" / "train.npz") as z:
            for t in TASKS:
                np.testing.assert_array_equal(
                    load_model(OUT / f"seed-{seed}" / t / "integer.json"), theta[t]
                )
                for n in (6, 8, 10, 12):
                    for a, selected in zip(z[f"{n}_adj"], z[f"{n}_{t}"], strict=True):
                        assert grade(a, selected, t)[0]
    result = dict(five_node_graph_tasks=verify_all_five(theta), designs={})
    rng = np.random.default_rng(781)
    with np.load(OUT / "heldout.npz") as bank:
        for i in bank.files:
            a = bank[i]
            order = rng.permutation(len(a))
            aa = a[order][:, order]
            for t in TASKS:
                c, b, k = binary_energy(a, theta[t])
                c2, b2, k2 = binary_energy(aa, theta[t])
                assert c == c2
                np.testing.assert_array_equal(b2, b[order])
                np.testing.assert_array_equal(k2, k[order][:, order])
        result["permutation_equivariance_checks"] = len(bank.files) * len(TASKS)
        for name in [
            "integer-17-20x800",
            "integer-17-80x3200",
            "continuous-17-20x800",
            "shuffle-17-20x800",
        ]:
            r = json.loads((OUT / f"eval-{name}.json").read_text())
            rows = r["cases"]
            assert r["complete"] and len(rows) == len(bank.files) * 4
            assert len({(q["name"], q["task"]) for q in rows}) == len(rows)
            summary = {}
            for t in TASKS:
                task_rows = [q for q in rows if q["task"] == t]
                for q in task_rows:
                    a = bank[q["name"]]
                    x = np.zeros(len(a), np.uint8)
                    x[q["selected"]] = 1
                    assert grade(a, x, t) == (q["valid"], q["value"])
                    if r["mode"] == "integer" and q["valid"]:
                        low = {
                            "mis": -4 * q["value"],
                            "maxcut": 8 * (q["edges"] - q["value"]),
                            "clique": -4 * q["value"],
                            "cover": 4 * q["value"],
                        }[t]
                        assert q["energy"] == low
                scored = [q for q in task_rows if q["optimal_value"] is not None]
                summary[t] = {}
                for n in (16, 48, 192, 480, 960, None):
                    group = [q for q in scored if n is None or q["n"] == n]
                    distances = [
                        abs(q["value"] - q["optimal_value"])
                        for q in group
                        if q["valid"]
                    ]
                    summary[t]["all" if n is None else str(n)] = dict(
                        total=len(group),
                        feasible=len(distances),
                        solved=sum(q["solved"] for q in group),
                        worst_gap=max(distances, default=None),
                        mean_gap=float(np.mean(distances)) if distances else None,
                    )
                summary[t]["ungraded_feasible"] = sum(
                    q["valid"] for q in task_rows if q["optimal_value"] is None
                )
                for kind in ("block", "band_sparse", "band_dense"):
                    group = [q for q in scored if q["kind"] == kind and q["n"] == 960]
                    summary[t][kind + "960"] = sum(q["solved"] for q in group)
            result["designs"][name] = summary
    print(result["five_node_graph_tasks"], result["permutation_equivariance_checks"])
    (OUT / "checks.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

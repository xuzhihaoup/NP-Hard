"""Frozen test suite and exhaustive validation at 18 variables, offline only."""

import json
import numpy as np
from energy import OUT, features, read_model
from data import SEEDS, SIZES, TASKS, tests, states, violations


def checkpoint(task, model="A", seed=17):
    return OUT / f"seed-{seed}" / task / f"{model}.json"


def suite():
    triples = {}
    witnesses = {}
    seen = set()
    for n in (18, *SIZES):
        for j, task, family, t, witness in tests(n):
            key = f"{task}_{n}_{j:02d}"
            if (n, task, t.tobytes()) in seen:
                raise ValueError("duplicate problem")
            seen.add((n, task, t.tobytes()))
            if not np.all(np.bincount(t.ravel(), minlength=n) > 0):
                raise ValueError("uncovered variable")
            assert len(t) == len(np.unique(t, axis=0))
            assert not violations(t, witness, task)[0]
            triples[key] = t
            witnesses[key] = witness
    for name, items in [("inputs", triples), ("witnesses", witnesses)]:
        path = OUT / (name + ".npz")
        if path.exists():
            with np.load(path) as ds:
                if set(ds.files) != set(items) or any(
                    not np.array_equal(ds[k], v) for k, v in items.items()
                ):
                    raise ValueError("refuse to overwrite changed test suite")
        else:
            np.savez_compressed(path, **items)
    return triples


def audit(bank):
    report = []
    for task in TASKS:
        main = read_model(checkpoint(task))
        for seed in SEEDS:
            for name in ["A", "B"]:
                assert np.array_equal(read_model(checkpoint(task, name, seed)), main)
    x = states(18)
    for key, t in bank.items():
        task, s, j = key.split("_")
        if int(s) != 18:
            continue
        feats = features(18, t, x)
        valid = violations(t, x, task) == 0
        assert valid.any()
        for model in ("A", "B", "A_adam", "B_adam", "A_shuffle", "B_shuffle"):
            theta = read_model(checkpoint(task, model))
            costs = feats @ theta
            ground = np.isclose(costs, costs.min(), atol=1e-9, rtol=0)
            report.append(
                dict(
                    key=key,
                    task=task,
                    model=model,
                    valid_count=int(valid.sum()),
                    minimum_count=int(ground.sum()),
                    both=int((ground & valid).sum()),
                    exact=bool(np.array_equal(valid, ground)),
                    gap=float(costs[~valid].min() - costs[valid].max()),
                )
            )
    (OUT / "validation.json").write_text(json.dumps(report, indent=1))
    for task in TASKS:
        for model in ("A", "B", "A_adam", "B_adam", "A_shuffle", "B_shuffle"):
            rows = [r for r in report if r["task"] == task and r["model"] == model]
            print(
                task,
                model,
                "all minima exactly feasible",
                sum(r["exact"] for r in rows),
                len(rows),
                "min separation",
                round(min(r["gap"] for r in rows), 6),
            )
            if model in ("A", "B"):
                assert all(r["exact"] for r in rows)


if __name__ == "__main__":
    bank = suite()
    print("test instances including validation", len(bank), flush=True)
    audit(bank)

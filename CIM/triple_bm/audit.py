"""Independent checks only. No witness, clause grader or SAT oracle in the sampler."""

import argparse
import json
import numpy as np
import pycosat

from data import TASKS, SEEDS, SIZES, TRAIN, states, violations
from energy import OUT, expand, read_model
from prepare import checkpoint


def indicator(t, n):
    h = np.zeros((len(t), n), np.int32)
    h[np.arange(len(t))[:, None], t] = 1
    assert (h.sum(1) == 3).all()
    return h


def check_energy(n, t, theta):
    h = indicator(t, n)
    b, w = expand(n, t, theta)
    pair = h.T @ h
    np.fill_diagonal(pair, 0)
    np.testing.assert_array_equal(theta[0] * h.sum(0) + theta[2], b)
    np.testing.assert_array_equal(theta[1] * pair, w)
    order = np.random.default_rng(2).permutation(n)
    b2, w2 = expand(n, order[t[::-1, ::-1]], theta)
    np.testing.assert_array_equal(b2[order], b)
    np.testing.assert_array_equal(w2[order][:, order], w)


def alternative(t, witness):
    # Post-hoc uniqueness check for the positive 1-in-3 instances only.
    clauses = [
        cl
        for a, b, c in (t + 1).tolist()
        for cl in ((a, b, c), (-a, -b), (-a, -c), (-b, -c))
    ]
    clauses.append(
        ((np.arange(len(witness)) + 1) * (1 - 2 * witness.astype(int))).tolist()
    )
    other = pycosat.solve(clauses, prop_limit=2000000)
    if isinstance(other, list):
        x = (np.asarray(other) > 0).astype(np.uint8)
        assert not np.array_equal(x, witness) and not violations(t, x, "exact1")[0]
        return "multiple"
    return "unique" if other == "UNSAT" else "unknown"


def training():
    counts = {}
    for seed in SEEDS:
        row = {}
        with np.load(OUT / f"seed-{seed}" / "positives.npz") as data:
            for task in TASKS:
                total = 0
                for j in range(128):
                    n = TRAIN[j // 32]
                    t = data[f"h{j}"]
                    y = data[f"{task}_{j}"]
                    # Check that saved positives include all solutions, using H @ x.
                    x = states(n)
                    a = x @ indicator(t, n).T
                    legal = (
                        (a == 1).all(1)
                        if task == "exact1"
                        else ((a == 1) | (a == 2)).all(1)
                    )
                    np.testing.assert_array_equal(x[legal], y)
                    total += len(y)
                row[task] = total
        counts[str(seed)] = row
    return counts


def device_checks(problem):
    from device import DEVICE, JOBS, read
    from device_review import rank

    summary = json.loads((DEVICE / "review.json").read_text())
    by_key = {r["key"]: r for r in summary["cases"]}
    assert len(set(r["row_hash"] for r in by_key.values())) == 20
    counts = {}
    for key in JOBS:
        r = by_key[key]
        p, m = read(key)
        t = problem[key]
        with np.load(DEVICE / key / "raw.npz") as z:
            spins = z["spins"]
        e, k, aligned, x = rank(spins, m, 960, p["refs"])
        assert aligned.all() and k == r["selected_row"]
        # Upper triangular sum, never accumulating products in int8.
        i, j = np.nonzero(np.triu(m, 1))
        direct = -2 * ((spins[:, i] * spins[:, j]) @ m[i, j].astype(np.int64))
        np.testing.assert_array_equal(direct, e)
        # Check clause semantics without the runner's grading function.
        a = x[:, t].sum(2)
        ok = (a == 1).all(1) if p["task"] == "exact1" else ((a == 1) | (a == 2)).all(1)
        assert bool(ok[k]) == r["valid"] and int(ok.sum()) == r["valid_rows_all"]
        counts[key] = int(ok.sum())
    return counts


def main(device):
    result = dict(positives=training(), objective={}, sizes={}, alternative_solution={})
    with np.load(OUT / "inputs.npz") as z, np.load(OUT / "witnesses.npz") as labels:
        items = {k: z[k] for k in z.files}
        for key, t in items.items():
            task, size, j = key.split("_")
            n = int(size)
            witness = labels[key]
            assert not violations(t, witness, task)[0]
            if int(j) < 4:
                np.testing.assert_array_equal(
                    items[f"exact1_{size}_{j}"], items[f"nae_{size}_{j}"]
                )
            if int(j) >= 4:
                assert (np.bincount(t.ravel()) == (3 if int(j) < 7 else 6)).all()
            theta = read_model(checkpoint(task))
            check_energy(n, t, theta)
            if n == 960 and task == "exact1":
                result["alternative_solution"][key] = alternative(t, witness)
            k = np.arange(4)
            table = theta[0] * k + theta[1] * k * (k - 1) / 2
            assert theta[2] == 0
            np.testing.assert_array_equal(
                np.flatnonzero(table == table.min()),
                [1] if task == "exact1" else [1, 2],
            )
            result["objective"][task] = table.tolist()
    for path in sorted(OUT.glob("local-*.json")):
        rows = json.loads(path.read_text())["cases"]
        key = path.stem
        for r in rows:
            y = np.zeros(r["n"], int)
            y[r["selected"]] = 1
            vals = y[items[r["key"]]].sum(1)
            bad = (vals != 1) if r["task"] == "exact1" else ((vals == 0) | (vals == 3))
            assert (
                int(bad.sum()) == r["violations"] and bool(not bad.any()) == r["valid"]
            )
        result["sizes"][key] = {
            t: {
                n: sum(r["valid"] for r in rows if r["task"] == t and r["n"] == n)
                for n in SIZES
                if any(r["n"] == n for r in rows)
            }
            for t in TASKS
        }
    if device:
        result["checked_device_rows"] = device_checks(items)
    (OUT / ("audit-device.json" if device else "audit-local.json")).write_text(
        json.dumps(result, indent=2)
    )
    print(
        result["positives"],
        result["objective"],
        len(items),
        "test and validation instances",
    )
    print(result["alternative_solution"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", action="store_true")
    main(p.parse_args().device)

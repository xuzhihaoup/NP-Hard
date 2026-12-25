"""Grade unfiltered physical readouts and paired local outcomes. No SDK calls."""

import argparse
import csv
import json

import numpy as np

from instances import grade, test_graphs
from model import load_model, statistics
from real_review import decode
from sample500 import BASE, TASKS, MODE, ROWS, OUT, manifest, read, sha, checkpoint


def quality(task, valid, value, target):
    """Normalized objective for feasible solutions. Missing for infeasible states."""
    if not valid:
        return None
    if value == target:
        return 1.0
    if task == "cover":
        return target / value
    return value / target


def decoded_rows(a, x, task):
    """Verify logical energies directly from counts, without a 500 by 460320 table."""
    ones = x.sum(1)
    zeros = len(a) - ones
    edges = int(a.sum() // 2)
    # Counts are exact in float64 at this size.
    deg1 = x @ a.sum(1, dtype=np.int64)
    prod = x.astype(float) @ a.astype(float)
    twice = ((prod * x).sum(1)).astype(np.int64)
    assert not (twice % 2).any()
    e11 = twice // 2
    cut = deg1 - twice
    e00 = edges - e11 - cut
    n11 = ones * (ones - 1) // 2 - e11
    n00 = zeros * (zeros - 1) // 2 - e00
    counts = np.column_stack((ones, n00, n11, e00, e11))
    violations = {
        "mis": e11,
        "clique": n11,
        "cover": e00,
        "maxcut": np.zeros(len(x), np.int64),
    }[task]
    return counts, cut if task == "maxcut" else ones, violations


def summarize_states(a, s, m, p, theta):
    # Decide once, before decoding or checking any graph constraint.
    z = s.astype(np.float64)
    energies = -((z @ m.astype(np.float64)) * z).sum(1).astype(np.int64)
    k = int(energies.argmin())
    task = p["task"]
    aligned, x = decode(s, p["refs"])
    assert x.shape == (len(s), len(a))
    f, vals, violations = decoded_rows(a, x, task)
    logical = p["offset"] + energies[aligned] / p["scale"]
    np.testing.assert_allclose(f[aligned] @ theta, logical, rtol=0, atol=1e-8)
    valid = aligned & (violations == 0)
    # Independently verify the chosen row, including if it is invalid.
    state = s[k].astype(np.int64)
    np.testing.assert_equal(-state @ m.astype(np.int64) @ state, energies[k])
    if aligned[k]:
        assert grade(a, x[k], task) == (bool(valid[k]), int(vals[k]))
        np.testing.assert_array_equal(statistics(a, x[k])[0], f[k])
    change = 4 * state * (m.astype(np.int64) @ state)
    return dict(
        pick=k,
        pick500=int(energies[:ROWS].argmin()),
        aligned=aligned,
        valid=valid,
        values=vals,
        violations=violations,
        energies=energies,
        states=x,
        down=int((change[: len(a)] < 0).sum()),
        flat=int((change[: len(a)] == 0).sum()),
    )


def physical(p, a):
    folder = OUT / p["job"]
    m = read(p)
    with np.load(folder / "raw.npz", allow_pickle=False) as f:
        s = f["spins"]
        record = json.loads(f["record"].item())
    if (
        record["task_mode"] != MODE
        or record["requested_rows"] != ROWS
        or record["task_name"] != p["task_name"]
        or record["requested_device_profile"] != "spqc-1000"
        or record["matrix_sha256"] != sha(m)
        or record["result_sha256"] != sha(s)
        or record["returned_shape"] != list(s.shape)
        or len(s) == 0
        or s.shape[1] != len(m)
        or not np.isin(s, [-1, 1]).all()
        or record.get("checkpoint_preexisting", False)
        or p["graph_sha"] != sha(a)
    ):
        raise ValueError("unverified device output: " + p["job"])
    return summarize_states(a, s, m, p, load_model(checkpoint(p["task"]))), record


def score(p, a, trial, record, local, target):
    task = p["task"]
    k = trial["pick"]
    first = trial["pick500"]
    aligned = trial["aligned"]
    valid = trial["valid"]
    values = trial["values"]
    e = trial["energies"]
    x = trial["states"]
    solved = valid & (values == target)
    # Independent lower bound in integer matrix units for the learned tables.
    edges = int(a.sum() // 2)
    minimum = {
        "maxcut": 8 * (edges - target),
        "mis": -4 * target,
        "clique": -4 * target,
        "cover": 4 * target,
    }[task]
    emin = round(p["scale"] * (minimum - p["offset"]))
    assert e.min() >= emin
    np.testing.assert_array_equal(solved, e == emin)
    assert (
        (values[valid] >= target).all()
        if task == "cover"
        else (values[valid] <= target).all()
    )
    y = np.zeros(len(a), np.uint8)
    y[local["selected"]] = 1
    assert grade(a, y, task) == (local["valid"], local["value"])
    assert target == local["optimal_value"]
    assert local["solved"] == (local["valid"] and local["value"] == target)
    assert float(statistics(a, y)[0] @ load_model(checkpoint(task))) == local["energy"]
    # Keep every returned row, even if more than 500 or unaligned.
    flags = np.column_stack(
        [
            e,
            aligned.astype(int),
            np.where(aligned, values, -1),
            np.where(aligned, trial["violations"], -1),
            valid.astype(int),
            solved.astype(int),
        ]
    )
    np.savetxt(
        OUT / p["job"] / "scores.csv",
        flags,
        fmt="%d",
        delimiter=",",
        comments="",
        header="energy,aligned,objective_if_aligned,violations_if_aligned,valid,optimal",
    )
    return dict(
        job=p["job"],
        graph=p["graph"],
        task=task,
        edges=edges,
        spins=p["spins"],
        refs=p["refs"],
        rows=len(e),
        aligned_rows=int(aligned.sum()),
        valid_rows=int(valid.sum()),
        optimal_rows=int(solved.sum()),
        prefix_rows=min(len(e), ROWS),
        prefix_valid_rows=int(valid[:ROWS].sum()),
        prefix_optimal_rows=int(solved[:ROWS].sum()),
        prefix_pick=first,
        prefix_valid=bool(valid[first]),
        prefix_optimal=bool(solved[first]),
        distinct_aligned=int(len(np.unique(x[aligned], axis=0))),
        picked=k,
        aligned=bool(aligned[k]),
        valid=bool(valid[k]),
        optimal=bool(solved[k]),
        value=int(values[k]) if aligned[k] else None,
        violations=int(trial["violations"][k]) if aligned[k] else None,
        optimum=target,
        quality=quality(task, valid[k], int(values[k]), target),
        integer_energy=int(e[k]),
        minimum_integer=emin,
        energy_gap=int(e[k] - emin),
        objective_gap=abs(int(values[k]) - target) if valid[k] else None,
        ties=int((e == e[k]).sum()),
        down=trial["down"],
        flat=trial["flat"],
        local_valid=local["valid"],
        local_optimal=local["solved"],
        local_value=local["value"],
        local_quality=quality(task, local["valid"], local["value"], target),
        elapsed_seconds=record.get("wall_seconds"),
        row_hash=record["result_sha256"],
        selected=np.flatnonzero(x[k]).tolist() if aligned[k] else None,
    )


def aggregate(rows):
    def avg(k):
        vals = [r[k] for r in rows if r[k] is not None]
        return float(np.mean(vals)) if vals else None

    result = {
        k: sum(r[k] for r in rows)
        for k in (
            "rows",
            "aligned_rows",
            "valid_rows",
            "optimal_rows",
            "prefix_rows",
            "prefix_valid_rows",
            "prefix_optimal_rows",
            "prefix_valid",
            "prefix_optimal",
            "valid",
            "optimal",
            "local_valid",
            "local_optimal",
        )
    }
    result.update(
        total=len(rows),
        any_feasible=sum(r["valid_rows"] > 0 for r in rows),
        any_optimal=sum(r["optimal_rows"] > 0 for r in rows),
        mean_quality=avg("quality"),
        local_mean_quality=avg("local_quality"),
    )
    return result


def review(partial=False):
    plans = manifest()
    if partial:
        plans = [p for p in plans if (OUT / p["job"] / "raw.npz").is_file()]
    if not plans:
        print("No results yet")
        return
    outputs = []
    with np.load(BASE / "heldout.npz") as bank:
        for p in plans:
            trial, record = physical(p, bank[p["graph"]])
            outputs.append((p, trial, record))
    # Answer labels and the hidden graph-generation order are used after all selections.
    names = {p["graph"] for p in plans}
    refs = {
        name: (a, targets) for name, _, a, targets in test_graphs() if name in names
    }
    local = json.loads((BASE / "eval-integer-17-80x3200.json").read_text())["cases"]
    paired = {(q["task"], q["name"]): q for q in local}
    rows = []
    for p, trial, record in outputs:
        a, targets = refs[p["graph"]]
        assert sha(a) == p["graph_sha"]
        rows.append(
            score(
                p, a, trial, record, paired[p["task"], p["graph"]], targets[p["task"]]
            )
        )
    totals = {t: aggregate([r for r in rows if r["task"] == t]) for t in TASKS}
    totals["all"] = aggregate(rows)
    for t, d in totals.items():
        print(
            t,
            "CIM valid, optimal, Gibbs optimal, n:",
            d["valid"],
            d["optimal"],
            d["local_optimal"],
            d["total"],
            "row hits",
            d["optimal_rows"],
            d["rows"],
            "quality",
            d["mean_quality"],
        )
    label = "review" if len(rows) == 40 else "interim"
    (OUT / (label + ".json")).write_text(
        json.dumps(dict(summary=totals, cases=rows), indent=2, allow_nan=False)
    )
    columns = [k for k in rows[0] if k != "selected"]
    with (OUT / (label + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--partial", action="store_true")
    review(cli.parse_args().partial)

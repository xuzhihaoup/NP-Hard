"""Score all physical candidates first; validate each clause after selection."""

import argparse
import json
import csv
import numpy as np
from data import TASKS, violations
from device import DEVICE, JOBS, ROWS, MODE, read, build, sha
from energy import OUT, features, read_model
from prepare import checkpoint


def rank(spins, m, n, refs, limit=ROWS):
    if spins.shape[1] != n + refs or not np.isin(spins, [-1, 1]).all():
        raise ValueError("bad physical readout")
    z = spins.astype(float)
    energies = -((z @ m.astype(float)) * z).sum(1).astype(np.int64)
    if len(spins) < limit:
        raise ValueError("not enough returned rows")
    pick = int(energies[:limit].argmin())
    if refs:
        aligned = (spins[:, n:] == spins[:, [-1]]).all(1)
        x = (spins[:, :n] == spins[:, [-1]]).astype(np.uint8)
    else:
        aligned = np.ones(len(spins), bool)
        x = (spins > 0).astype(np.uint8)
    return energies, pick, aligned, x


def review_one(key, t, local):
    folder = DEVICE / key
    p, m = read(key)
    fresh, rebuilt = build(key, t)
    if fresh != p or not np.array_equal(m, rebuilt):
        raise ValueError("changed device input")
    with np.load(folder / "raw.npz") as ds:
        spins = ds["spins"]
        rec = json.loads(ds["record"].item())
    if (
        rec["task_name"] != p["task_name"]
        or rec["task_mode"] != MODE
        or rec.get("requested_device_profile") != "spqc-1000"
        or rec["matrix_sha256"] != p["sha"]
        or rec["result_sha256"] != sha(spins)
        or rec["returned_shape"] != list(spins.shape)
        or rec["requested_rows"] != ROWS
        or rec.get("checkpoint_preexisting", False)
    ):
        raise ValueError("unverified readout")
    e, pick, aligned, x = rank(spins, m, p["n"], p["refs"])
    # Validate device score independently in logical units before grading.
    theta = read_model(checkpoint(p["task"]))
    simulated = features(p["n"], t, x[aligned]) @ theta
    np.testing.assert_allclose(
        simulated, p["offset"] + e[aligned] / p["scale"], rtol=0, atol=1e-8
    )
    bad = violations(t, x, p["task"])
    good = aligned & (bad == 0)
    # Verify theoretical bound directly from this frozen model for all local patterns.
    k = np.arange(4)
    table = theta[0] * k + theta[1] * (k * (k - 1) // 2)
    assert theta[2] == 0
    expected = round((len(t) * table.min() - p["offset"]) * p["scale"])
    assert e.min() >= expected
    np.testing.assert_array_equal(good, e == expected)
    chosen = spins[pick].astype(np.int64)
    assert int(-chosen @ m @ chosen) == int(e[pick])
    change = 4 * chosen * (m @ chosen)
    # Keep all returned states on disk. Evaluate the first 500 in file order.
    np.savetxt(
        folder / "scores.csv",
        np.column_stack((e, aligned, np.where(aligned, bad, -1), good)),
        delimiter=",",
        header="energy,aligned,violations,valid",
        comments="",
        fmt="%d",
    )
    return dict(
        key=key,
        task=p["task"],
        family=local["family"],
        triples=len(t),
        spins=len(m),
        returned=len(spins),
        rows=ROWS,
        valid_rows=int(good[:ROWS].sum()),
        valid_rows_all=int(good.sum()),
        aligned_rows=int(aligned[:ROWS].sum()),
        distinct=int(len(np.unique(x[:ROWS][aligned[:ROWS]], axis=0))),
        selected_row=pick,
        valid=bool(good[pick]),
        all_pick=int(e.argmin()),
        all_valid=bool(good[e.argmin()]),
        violations=int(bad[pick]) if aligned[pick] else None,
        selected=np.flatnonzero(x[pick]).tolist() if aligned[pick] else None,
        energy=int(e[pick]),
        minimum=expected,
        gap=int(e[pick] - expected),
        uphill_min=int(change[: p["n"]].min()),
        downhill=int((change[: p["n"]] < 0).sum()),
        flat=int((change[: p["n"]] == 0).sum()),
        local_valid=local["valid"],
        local_violations=local["violations"],
        seconds=rec.get("wall_seconds"),
        row_hash=rec["result_sha256"],
    )


def review(partial=False):
    local = json.loads((OUT / "local-A-17-80x3200.json").read_text())
    baseline = {r["key"]: r for r in local["cases"]}
    rows = []
    with np.load(OUT / "inputs.npz") as ds:
        for key in JOBS:
            if partial and not (DEVICE / key / "raw.npz").exists():
                continue
            rows.append(review_one(key, ds[key], baseline[key]))
    summary = {}
    for task in TASKS:
        cases = [r for r in rows if r["task"] == task]
        summary[task] = dict(
            cases=len(cases),
            solved=sum(r["valid"] for r in cases),
            legal_rows=sum(r["valid_rows"] for r in cases),
            rows=sum(r["rows"] for r in cases),
            local_solved=sum(r["local_valid"] for r in cases),
        )
        print(task, summary[task])
    if not rows:
        return
    name = "review" if len(rows) == len(JOBS) else "interim"
    (DEVICE / (name + ".json")).write_text(
        json.dumps(dict(summary=summary, cases=rows), indent=2)
    )
    with (DEVICE / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=[k for k in rows[0] if k != "selected"], extrasaction="ignore"
        )
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    review(parser.parse_args().partial)

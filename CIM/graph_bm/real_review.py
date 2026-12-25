"""Validate frozen graph jobs, rank physical rows and independently grade the outputs."""

import json
import numpy as np

from band import band_graphs
from instances import grade
from model import load_model, statistics
from real_cim import BASE, ROOT, MODE, JOBS, build, read, checkpoint, sha, graph_key


def costs(spins, matrix):
    # Scores in integer Hamiltonian units, never accumulate int8 products.
    s = spins.astype(np.int64)
    return -((s @ matrix.astype(np.int64)) * s).sum(axis=1)


def decode(spins, refs):
    if refs == 0:
        return np.ones(len(spins), bool), (spins > 0).astype(np.int64)
    aligned = (spins[:, -refs:] == spins[:, [-1]]).all(axis=1)
    return aligned, (spins[:, :-refs] == spins[:, [-1]]).astype(np.int64)


def details(a, x, task):
    ok, val = grade(a, x, task)
    inside = int(x @ a @ x // 2)
    if task == "mis":
        bad = inside
    elif task == "cover":
        bad = int((1 - x) @ a @ (1 - x) // 2)
    elif task == "clique":
        bad = val * (val - 1) // 2 - inside
    else:
        bad = 0
    assert ok == (bad == 0)
    return bool(ok), int(val), int(bad)


def best_row(spins, matrix):
    scores = costs(spins, matrix)
    return scores, int(scores.argmin())


def score_block(spins, m, block, a):
    # No use of labels, rules or reference objectives in this choice.
    energies, k = best_row(spins, m)
    aligned, x = decode(spins, block["refs"])
    theta = load_model(checkpoint(block["task"]))
    assert x.shape == (len(spins), len(a)) and sha(m) == block["matrix_sha"]
    if aligned.any():
        np.testing.assert_allclose(
            statistics(a, x[aligned]) @ theta,
            block["offset"] + energies[aligned] / block["scale"],
            atol=1e-9,
            rtol=0,
        )
    row = spins[k].astype(np.int64)
    change = 4 * row * (m @ row)
    options = []
    for i, y in enumerate(x):
        info = dict(
            row=i,
            aligned=bool(aligned[i]),
            integer_energy=int(energies[i]),
            valid=False,
            value=None,
            violations=None,
        )
        if aligned[i]:
            ok, val, bad = details(a, y, block["task"])
            info.update(valid=ok, value=val, violations=bad)
        options.append(info)
    return dict(
        task=block["task"],
        nodes=len(a),
        edges=int(a.sum() // 2),
        spins=len(m),
        refs=block["refs"],
        returned=len(spins),
        aligned=int(aligned.sum()),
        selected=options[k],
        selected_ones=np.flatnonzero(x[k]).tolist() if aligned[k] else None,
        feasible_rows=sum(r["valid"] for r in options),
        ties=int(np.sum(energies == energies[k])),
        distinct=int(len(np.unique(x[aligned], axis=0))),
        all_rows=options,
        downhill=int(np.sum(change[: len(a)] < 0)),
        flat=int(np.sum(change[: len(a)] == 0)),
        min_delta=int(change[: len(a)].min()),
        scale=block["scale"],
        offset=block["offset"],
    )


def review_job(job):
    plan, m = read(job)
    check, rebuilt = build(job)
    if plan != check or not np.array_equal(m, rebuilt):
        raise ValueError("inputs no longer match the checkpoint")
    with np.load(ROOT / job / "raw.npz", allow_pickle=False) as d:
        s = d["spins"]
        meta = json.loads(d["record"].item())
    if (
        meta["task_mode"] != MODE
        or meta["task_name"] != plan["task_name"]
        or meta["matrix_sha256"] != sha(m)
        or meta["result_sha256"] != sha(s)
        or meta["returned_shape"] != list(s.shape)
        or not len(s)
        or s.shape[1] != len(m)
        or not np.isin(s, [-1, 1]).all()
        or meta.get("checkpoint_preexisting", False)
    ):
        raise ValueError("unverified hardware outputs")
    with np.load(BASE / "heldout.npz") as z:
        a = z[plan["graph"]]
    assert sha(a) == plan["graph_sha"]
    total = np.zeros(len(s), np.int64)
    results = []
    for b in plan["blocks"]:
        sl = slice(b["start"], b["stop"])
        result = score_block(s[:, sl], m[sl, sl], b, a)
        total += np.array([opt["integer_energy"] for opt in result["all_rows"]])
        results.append(result)
    np.testing.assert_array_equal(costs(s, m), total)
    return dict(
        job=job,
        graph=plan["graph"],
        name=plan["task_name"],
        seconds=meta.get("wall_seconds"),
        returned=len(s),
        spins=len(m),
        results=results,
    )


def review():
    jobs = [review_job(job) for job in JOBS]
    # Only now reconstruct optima, using the original bandwidth order for the external grader.
    targets = {}
    for key, _, a, values in band_graphs():
        if key not in (graph_key(192), graph_key(960)):
            continue
        with np.load(BASE / "heldout.npz") as bank:
            np.testing.assert_array_equal(bank[key], a)
        targets[key] = values
    previous = json.loads((BASE / "eval-integer-17-80x3200.json").read_text())["cases"]
    local = {(r["name"], r["task"]): r for r in previous}
    for job in jobs:
        for r in job["results"]:
            t, key = r["task"], job["graph"]
            target = targets[key][t]
            base = local[key, t]
            assert base["optimal_value"] == target
            # This is an offline identity for the four learned integer tables.
            e_min = {
                "mis": -4 * target,
                "clique": -4 * target,
                "cover": 4 * target,
                "maxcut": 8 * (r["edges"] - target),
            }[t]
            physical_min = round((e_min - r["offset"]) * r["scale"])
            pick = r["selected"]
            solved = pick["valid"] and pick["value"] == target
            gap = abs(pick["value"] - target) if pick["valid"] else None
            for row in r["all_rows"]:
                assert row["integer_energy"] >= physical_min
                assert (row["integer_energy"] == physical_min) == (
                    row["valid"] and row["value"] == target
                )
            r.update(
                optimal_value=target,
                solved=solved,
                gap=gap,
                local_value=base["value"],
                optimal_rows=sum(
                    z["valid"] and z["value"] == target for z in r["all_rows"]
                ),
                minimum_integer=physical_min,
                integer_gap=pick["integer_energy"] - physical_min,
            )
            print(
                r["nodes"],
                t,
                "best",
                pick,
                "opt",
                target,
                "rows",
                r["feasible_rows"],
                r["optimal_rows"],
                "local",
                r["local_value"],
                "down",
                r["downhill"],
                "flat",
                r["flat"],
            )
    (ROOT / "review.json").write_text(json.dumps(jobs, indent=2))
    return jobs


if __name__ == "__main__":
    review()

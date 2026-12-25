"""Solve the exact submitted graphs locally; never call Kaiwu or adjust the hardware outputs."""

import argparse
import json
from pathlib import Path

import numpy as np

from real_cim import CASES, ROOT, Graph, digest, project, violations, write_json
from graph_coloring_cim.experiment import solve
from graph_coloring_cim.sampling import kernel
from graph_coloring_cim.encoding import BITS


def local_baseline(folder, models):
    plan = json.loads((folder / "plan.json").read_text())
    task = plan["task"]
    with np.load(folder / "input.npz", allow_pickle=False) as archive:
        graph = Graph(plan["n"], archive["edges"])
        matrix = archive["matrix"]
    if (
        digest(graph.edges) != plan["graph_sha256"]
        or digest(matrix) != plan["matrix_sha256"]
    ):
        raise ValueError("mismatched local input")
    with np.load(models / f"{task}-17/model.npz", allow_pickle=False) as archive:
        b, tables = project(archive["theta"])
    stats = {}
    for sweeps in (100, 400):
        best, j, energies, _, seconds, _ = solve(
            graph, b, tables, plan["seed"] + [17], 20, sweeps
        )
        spins = np.column_stack((2 * BITS[best].reshape(20, -1) - 1, np.ones((20, 4))))
        back = plan["offset"] - ((spins @ matrix) * spins).sum(1) / plan["scale"]
        np.testing.assert_allclose(energies, back, rtol=0, atol=1e-8)
        legal = [bool((x != 3).all() and violations(task, graph, x) == 0) for x in best]
        stats[str(sweeps)] = dict(
            chains=20,
            temperature_levels=8,
            seconds=seconds,
            energy=float(energies[j]),
            valid_chains=sum(legal),
            solved=legal[j],
            selected=j,
            colors=best[j].tolist(),
        )
    write_json(
        folder / "local.json", dict(matrix_sha256=plan["matrix_sha256"], stats=stats)
    )
    print(
        folder.name,
        [(v["energy"], round(v["seconds"], 3)) for v in stats.values()],
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=ROOT / "outputs/cim-1000-v1")
    cli.add_argument("--models", type=Path, default=ROOT / "outputs/three-color-v1")
    args = cli.parse_args()
    kernel()
    for task, n, d in CASES:
        local_baseline(args.output / f"{task}-n{n}-d{d}", args.models)

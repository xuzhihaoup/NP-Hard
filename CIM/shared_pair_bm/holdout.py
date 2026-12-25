"""Paired structural holdout. Freeze the trials before loading the checkpoints."""

import json
from concurrent.futures import ThreadPoolExecutor
import sys

import numpy as np
import torch
from structures import ROOT, OUT, TRIPLES, TASKS, SEEDS, board, incidence
from experiment import kernel, expand, infer, check_triples, truth, load
from nqueens_cim.multisize_inference import puzzles
from nqueens_cim.problem import is_valid_board

sys.path.insert(0, str(ROOT / "triple_bm"))
from data import paired, regular

PRIMARY = ("strict", "centered-pool", "strict-shuffle", "centered-pool-shuffle")
EXPLORATORY = ("sparse-pool", "spin-pool", "spin-sparse-pool")


def make(fresh=False):
    inputs = {}
    salt = 20261227 if fresh else 20261226
    previous = {}
    if fresh:
        with np.load(OUT / "holdout.npz") as z:
            previous = {key: z[key] for key in z.files}
    with np.load(TRIPLES / "inputs.npz") as old:
        for n in (18, 960):
            for j in range(10):
                rng = np.random.default_rng([salt, n, j])
                t, y = (
                    paired(n, rng)
                    if j < 4
                    else regular(n, 3 if j < 7 else 6, "exact1", rng)
                )
                assert all(not check_triples(k, t, y)[0] for k in TASKS[1:])
                assert not any(
                    np.array_equal(t, old[k])
                    for k in old.files
                    if int(k.split("_")[1]) == n
                )
                assert not any(
                    np.array_equal(t, v)
                    for k, v in previous.items()
                    if k.startswith("t")
                )
                inputs[f"t{n}_{j}"] = t
            assert len({inputs[f"t{n}_{j}"].tobytes() for j in range(10)}) == 10
    path = ROOT / "nqueens_cim/outputs/multi-G17/test/n30/puzzles.json"
    old = (
        json.loads(path.read_text())["cases"]
        if path.exists()
        else puzzles(30, seed=20261217)
    )
    seen = {tuple(sorted(o["clues"])) for o in old}
    seen.update(tuple(v.tolist()) for k, v in previous.items() if k.startswith("q"))
    remaining = {1: 3, 2: 3, 3: 2, 15: 2}
    for j, item in enumerate(
        puzzles(30, limit=6 if fresh else 3, empty_trials=0, seed=salt)
    ):
        clues = tuple(sorted(item["clues"]))
        if clues in seen or remaining[len(clues)] == 0:
            continue
        remaining[len(clues)] -= 1
        seen.add(clues)
        inputs[f"q30_{sum(k.startswith('q30') for k in inputs)}"] = np.array(clues)
    assert len(inputs) == 30
    output = OUT / ("fresh.npz" if fresh else "holdout.npz")
    if not output.exists():
        np.savez_compressed(output, **inputs)
    with np.load(output) as ds:
        for k, v in inputs.items():
            np.testing.assert_array_equal(v, ds[k])
    return inputs


def paired_trials(
    variant,
    workers=10,
    fresh=False,
    large=False,
    *,
    panel=None,
    seeds=SEEDS,
    base_seed=None,
):
    if panel is None:
        panel = "fresh" if fresh else "holdout"
    if base_seed is None:
        base_seed = 4800000 if fresh else 4700000
    with np.load(OUT / f"{panel}.npz") as data:
        inputs = {k: data[k] for k in data.files}
    nets = {
        (t, s): load(OUT / variant / f"{t}-{s}" / "model.pt")
        for t in TASKS
        for s in seeds
    }
    pooled = variant.removesuffix("-shuffle").endswith("-pool")
    queen = board(30)

    def trial(config):
        n, j = config
        clues = inputs[f"q30_{j}"].tolist() if n == 30 else []
        graph = queen if n == 30 else incidence(n, inputs[f"t{n}_{j}"], pooled)
        results = []
        for task in ("queens",) if n == 30 else TASKS[1:]:
            for seed in seeds:
                net = nets[task, seed]
                poly = expand(net, graph)
                r = dict(task=task, size=n, index=j, seed=seed)
                if n == 18:
                    r.update(truth(poly, task, inputs[f"t{n}_{j}"]))
                else:
                    y, energy = infer(
                        poly,
                        clues,
                        base_seed + n * 100 + j,
                        chains=80 if large else 20,
                        per_stage=400 if large else 100,
                    )
                    if n == 30:
                        valid = bool(y[clues].all() and is_valid_board(y, n))
                        r["clues"] = clues
                    else:
                        r["violations"] = int(
                            check_triples(task, inputs[f"t{n}_{j}"], y)[0]
                        )
                        valid = r["violations"] == 0
                    r.update(
                        valid=valid,
                        energy=energy,
                        selected=np.flatnonzero(y == 1).tolist(),
                    )
                results.append(r)
        return results

    kernel()
    with ThreadPoolExecutor(workers) as pool:
        rows = [
            r
            for result in pool.map(
                trial, [(n, j) for n in (18, 960, 30) for j in range(10)]
            )
            for r in result
        ]
    stem = "paired" if panel == "holdout" else panel
    filename = stem + ("-large" if large else "") + ".json"
    (OUT / variant / filename).write_text(json.dumps(rows, separators=(",", ":")))
    for task in TASKS:
        r = [x for x in rows if x["task"] == task]
        print(
            variant,
            task,
            [
                [sum(a.get(field, False) for a in r if a["seed"] == s) for s in seeds]
                for field in ("equal", "pure", "valid")
            ],
            flush=True,
        )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("variants", nargs="*")
    cli.add_argument("--prepare", action="store_true")
    cli.add_argument("--fresh", action="store_true")
    cli.add_argument("--large", action="store_true")
    cli.add_argument("--workers", type=int, default=10)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.prepare:
        make(args.fresh)
    for variant in args.variants:
        paired_trials(variant, args.workers, args.fresh, args.large)

"""One frozen compiler, annealing protocol and energy-only selector. Rules only in audit."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import sys

import numpy as np
import torch
from fit import load, Pool
from structures import TASKS, SEEDS, OUT, ROOT, TRIPLES, board, incidence

sys.path.insert(0, str(ROOT / "graph_bm"))
from inference import kernel, sample
from nqueens_cim.multisize_inference import condition, TEMPERATURES
from nqueens_cim.problem import is_valid_board, attack_pair_mask


@torch.no_grad()
def expand(net, structure, hard=True):
    """Standard 2x2 table-to-bit reduction, including induced unary costs in every task."""
    inp = (
        structure.features
        if structure.counts is None
        else (structure.features, structure.counts)
    )
    bias, tables = Pool(net)(2, inp, hard)
    divisor = net.unit().item()
    b = bias.numpy() / divisor
    t = tables.numpy() / divisor
    if hard:
        np.testing.assert_allclose(t, t.round(), atol=1e-10)
        np.testing.assert_allclose(b, b.round(), atol=1e-10)
        b, t = b.round(), t.round()
    n = structure.n
    i, j = structure.pairs.T
    w = t[structure.group]
    unary = np.full(n, b[1] - b[0])
    np.add.at(unary, i, w[:, 1, 0] - w[:, 0, 0])
    np.add.at(unary, j, w[:, 0, 1] - w[:, 0, 0])
    pair = np.zeros((n, n))
    pair[i, j] = pair[j, i] = w[:, 1, 1] + w[:, 0, 0] - w[:, 1, 0] - w[:, 0, 1]
    return n * b[0] + w[:, 0, 0].sum(), unary, pair


def infer(energy, clues, seed, chains=20, per_stage=100):
    c, b, k = energy
    free, w, u, offset = condition(k, b, clues)
    init = np.random.default_rng(seed).integers(
        2, size=(chains, len(free)), dtype=np.uint8
    )
    _, best, scores = sample(u, w, init, 8 * np.repeat(TEMPERATURES, per_stage), seed)
    which = int(scores.argmin())
    y = np.ones(len(b), np.int64)
    y[free] = best[which]
    full = c + y @ b + 0.5 * y @ k @ y
    np.testing.assert_allclose(full, c + offset + scores[which], atol=1e-7)
    return y, float(full)


def check_triples(task, t, x):
    v = np.atleast_2d(x).astype(np.int8, copy=False)
    s = v[:, t[:, 0]] + v[:, t[:, 1]] + v[:, t[:, 2]]
    if task == "exact1":
        return (s != 1).sum(1)
    if task == "nae":
        return ((s == 0) | (s == 3)).sum(1)
    raise ValueError(task)


def truth(energy, task, t):
    c, b, w = energy
    x = ((np.arange(1 << len(b))[:, None] >> np.arange(len(b))) & 1).astype(np.float64)
    e = c + x @ b + 0.5 * ((x @ w) * x).sum(1)
    good = check_triples(task, t, x) == 0
    ground = np.isclose(e, e.min(), atol=1e-8, rtol=0.0)
    return dict(
        equal=bool(np.array_equal(ground, good)),
        pure=bool(good[ground].all()),
        any=bool((ground & good).any()),
        valid_count=int(good.sum()),
        minima=int(ground.sum()),
        good_minima=int((good & ground).sum()),
        lowest_valid=float(e[good].min()),
        lowest_invalid=float(e[~good].min()),
    )


@lru_cache(maxsize=6)
def queen_inputs(n):
    path = ROOT / f"nqueens_cim/outputs/multi-G17/test/n{n}/puzzles.json"
    if path.exists():
        rows = json.loads(path.read_text())["cases"]
    else:
        from nqueens_cim.multisize_inference import puzzles

        rows = puzzles(n)
    return [
        row["clues"]
        for i, row in enumerate(rows)
        if i in (0, 1, 20, 21, 120, 121, 220, 221, 320, 321)
    ]


def inputs():
    for n in (12, 16, 20, 30):
        s = board(n)
        for index, clues in enumerate(queen_inputs(n)):
            yield n, index, s, clues, None
    with np.load(TRIPLES / "inputs.npz") as ds:
        for n in (18, 30, 60, 120, 240, 480, 960):
            for j in range(10):
                yield (
                    n,
                    j,
                    None,
                    [],
                    {task: ds[f"{task}_{n}_{j:02d}"] for task in TASKS[1:]},
                )


def run(variant, workers):
    torch.set_num_threads(1)
    kernel()
    nets = {
        (task, seed): load(OUT / variant / f"{task}-{seed}" / "model.pt")
        for task in TASKS
        for seed in SEEDS
    }
    archive = {}
    for seed in SEEDS:
        if variant == "strict":
            ref = torch.load(
                ROOT / f"pure_bm/outputs/signed-v1/queens-calibrated-{seed}/model.pt",
                map_location="cpu",
                weights_only=True,
            )
            net = nets["queens", seed]
            archive[seed] = dict(
                threshold_equal=ref["cuts"] == net.cuts,
                identical=all(
                    torch.equal(ref["model"][k], v) for k, v in net.state_dict().items()
                ),
            )

    def evaluate(job):
        n, j, s, fixed, triples = job
        answers = []
        for task in ("queens",) if s is not None else TASKS[1:]:
            structure = (
                s
                if s is not None
                else incidence(n, triples[task], variant.endswith("-pool"))
            )
            for seed in SEEDS:
                net = nets[task, seed]
                energy = expand(net, structure)
                c, b, w = energy
                record = dict(
                    task=task,
                    seed=seed,
                    size=n,
                    index=j,
                    bounds=[float(b.min()), float(b.max())],
                    coupling=np.unique(w).tolist(),
                    pairs=int(np.count_nonzero(w) // 2),
                )
                if n == 18:
                    record.update(truth(energy, task, triples[task]))
                else:
                    # All tasks use the same n-dependent seed with no scoring feedback.
                    y, score = infer(energy, fixed, 728000 + 100 * n + j)
                    if task == "queens":
                        valid = bool(is_valid_board(y, n) and y[fixed].all())
                        if j == 0:
                            i, k = structure.pairs.T
                            expected = attack_pair_mask(n)
                            record["attack_mismatch"] = int(
                                np.sum((w[i, k] > 0) != expected[i, k])
                            )
                    else:
                        bad = int(check_triples(task, triples[task], y)[0])
                        valid = bad == 0
                        record["violations"] = bad
                    record.update(
                        valid=valid, energy=score, selected=np.flatnonzero(y).tolist()
                    )
                answers.append(record)
        return answers

    with ThreadPoolExecutor(workers) as pool:
        rows = [r for job in pool.map(evaluate, inputs()) for r in job]
    (OUT / variant / "evaluation.json").write_text(
        json.dumps(dict(rows=rows, replay=archive), separators=(",", ":"))
    )
    for t in TASKS:
        for seed in SEEDS:
            r = [q for q in rows if q["task"] == t and q["seed"] == seed]
            vals = {
                n: sum(q["valid"] for q in r if q["size"] == n)
                for n in sorted({q["size"] for q in r} - {18})
            }
            print(
                variant,
                t,
                seed,
                vals,
                [
                    sum(q[k] for q in r if q["size"] == 18)
                    for k in ("equal", "pure", "any")
                ],
            )
    print("replay", archive)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("variants", nargs="+")
    cli.add_argument("--workers", type=int, default=10)
    args = cli.parse_args()
    for v in args.variants:
        run(v, args.workers)

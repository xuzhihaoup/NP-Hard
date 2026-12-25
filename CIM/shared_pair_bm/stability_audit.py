"""Out-of-sample checks only. This module never changes any model or cutoff."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product, combinations
import json

import torch
import numpy as np

from stability import ROOT, OLD_RATE, NEW, NEW_QUEENS, VARIANT, CONTROLS
from structures import OUT, SEEDS, TRIPLES, board, incidence
from experiment import truth, infer, expand, kernel, load, is_valid_board, queen_inputs
from holdout import puzzles, paired, regular, paired_trials
from data import states
from seed29_audit import audit, direction_scores
from fit import ScopeGate

PANEL = "independent"
SALT = 20261228
SEARCH = 4900000


def diverse_counts(rng):
    """No planted partition. Require solutions of at least two different weights."""
    pool = np.array(list(combinations(range(18), 3)))
    for _ in range(10000):
        t = pool[rng.choice(len(pool), rng.integers(10, 16), replace=False)]
        if len(np.unique(t)) != 18:
            continue
        candidates = states(18)
        for i, j, k in t:
            candidates = candidates[
                candidates[:, i] + candidates[:, j] + candidates[:, k] == 1
            ]
            if len(candidates) < 2:
                break
        if len(np.unique(candidates.sum(1))) > 1:
            return t
    raise RuntimeError("failed to draw a multi-cardinality instance")


def independent_inputs():
    result = {}
    seen = set()
    for name in ("fresh", "holdout"):
        with np.load(OUT / f"{name}.npz") as z:
            seen.update(tuple(sorted(z[f"q30_{j}"])) for j in range(10))
    remaining = {1: 3, 2: 3, 3: 2, 15: 2}
    for item in puzzles(30, limit=10, empty_trials=0, seed=SALT):
        key = tuple(sorted(item["clues"]))
        if key not in seen and remaining[len(key)]:
            result[f"q30_{len(result)}"] = np.array(key)
            seen.add(key)
            remaining[len(key)] -= 1
    assert len(result) == 10
    for j in range(10):
        result[f"t18_{j}"] = diverse_counts(np.random.default_rng([SALT, 18, j]))
        rng = np.random.default_rng([SALT, 960, j])
        t, _ = (
            paired(960, rng)
            if j < 4
            else regular(960, 3 if j < 7 else 6, "exact1", rng)
        )
        result[f"t960_{j}"] = t
    output = OUT / f"{PANEL}.npz"
    if not output.exists():
        np.savez_compressed(output, **result)
    with np.load(output) as z:
        for key, rows in result.items():
            np.testing.assert_array_equal(rows, z[key])


def describe(path):
    net = load(path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    return dict(
        step=saved["step"],
        votes=saved.get("mode_count"),
        threshold=net.cuts,
        a=net.coefficient(True).item(),
        scores=direction_scores(net),
        **audit(net, 30),
    )


def controls():
    rows = {
        k: describe(OUT / "stability-screen" / k / "queens-29" / "model.pt")
        for k in CONTROLS
    }
    (ROOT / "screen.json").write_text(json.dumps(rows, indent=2))


def compare(workers):
    # Same ten puzzles and search RNG for every cell within a panel.
    kernel()
    q = board(30)
    for panel, cases, base in (
        ("fresh", list(product(SEEDS, repeat=2)), 4800000),
        (PANEL, [(s, s) for s in NEW_QUEENS], SEARCH),
    ):
        with np.load(OUT / f"{panel}.npz") as z:
            clues = [z[f"q30_{j}"].tolist() for j in range(10)]
        for label, root, name in (
            ("original", OLD_RATE, "last.pt"),
            ("mode_only", OLD_RATE, "model.pt"),
            ("lr_only", ROOT, "last.pt"),
            ("both", ROOT, "model.pt"),
        ):
            paths = [
                root / (f"queens-{i}" + (f"-pcd-{j}" if i != j else "")) / name
                for i, j in cases
            ]
            info = [describe(path) for path in paths]
            polys = [expand(load(p), q) for p in paths]

            def trial(job):
                idx, j = job
                y, energy = infer(polys[idx], clues[j], base + 3000 + j)
                assert y[clues[j]].all()
                return dict(
                    index=j,
                    energy=energy,
                    valid=bool(is_valid_board(y, 30)),
                    selected=np.flatnonzero(y).tolist(),
                )

            with ThreadPoolExecutor(workers) as pool:
                results = list(pool.map(trial, product(range(len(cases)), range(10))))
            for idx, (i, j) in enumerate(cases):
                trials = results[idx * 10 : (idx + 1) * 10]
                info[idx].update(
                    init=i, pcd=j, hits=sum(t["valid"] for t in trials), cases=trials
                )
            print(panel, label, [r["hits"] for r in info], flush=True)
            (ROOT / f"comparison-{panel}-{label}.json").write_text(
                json.dumps(info, indent=1)
            )


def exact_checks(root=ROOT, seeds=SEEDS + NEW):
    # Grade all small training graphs only after checkpoint selection.
    for task in ("exact1", "nae"):
        result = {}
        for s in seeds:
            m = load(root / f"{task}-{s}" / "model.pt")
            with np.load(TRIPLES / f"seed-{s}" / "positives.npz") as ds:
                rows = []
                for j in range(128):
                    t = ds[f"h{j}"]
                    n = ds[f"{task}_{j}"].shape[1]
                    rows.append(truth(expand(m, incidence(n, t, True)), task, t))
            result[s] = rows
            print(task, s, sum(r["equal"] for r in rows), flush=True)
        (root / f"exact-training-{task}.json").write_text(json.dumps(result, indent=1))


def shuffle_checks(variant_name=VARIANT):
    """Expose what survives permutation of the positive variables."""
    rows = []
    graphs = []
    with np.load(OUT / f"{PANEL}.npz") as z:
        for j in range(10):
            t = z[f"t18_{j}"]
            graphs.append((incidence(18, t, True), t))
    for task, seed in product(("exact1", "nae"), SEEDS):
        for variant in (variant_name, variant_name + "-shuffle"):
            model = load(OUT / variant / f"{task}-{seed}" / "model.pt")
            cases = [truth(expand(model, s), task, t) for s, t in graphs]
            tokens = graphs[0][0].features
            row = dict(
                task=task,
                seed=seed,
                variant=variant,
                scores=model.gates(tokens, False)[:, 1, 1].tolist(),
                gates=model.gates(tokens, True)[:, 1, 1].tolist(),
                threshold=model.cuts,
                **(
                    dict(raw_shift=(model.m * model.shift.tanh()).item())
                    if isinstance(model, ScopeGate)
                    else dict(a=model.coefficient(True).item())
                ),
                b=model.bias_codes(2, True).diff().item(),
                cases=cases,
            )
            rows.append(row)
            print(
                variant,
                task,
                seed,
                [sum(x[k] for x in cases) for k in ("equal", "pure", "any")],
            )
    (OUT / variant_name / "shuffle-check.json").write_text(json.dumps(rows, indent=1))


def unique_queens(workers, root=ROOT):
    """One frozen model, 100 distinct clue sets, and one search seed per puzzle."""
    used = {tuple(sorted(c)) for c in queen_inputs(30)}
    for panel in ("holdout", "fresh", PANEL):
        with np.load(OUT / f"{panel}.npz") as z:
            used.update(tuple(sorted(z[f"q30_{j}"])) for j in range(10))
    cases = []
    remaining = {1: 25, 2: 25, 3: 25, 15: 25}
    for item in puzzles(30, limit=35, empty_trials=0, seed=20261229):
        key = tuple(sorted(item["clues"]))
        if key in used or not remaining[len(key)]:
            continue
        used.add(key)
        remaining[len(key)] -= 1
        cases.append(list(key))
    assert len(cases) == 100
    kernel()
    energy = expand(load(root / "queens-29/model.pt"), board(30))

    def solve(case):
        j, clues = case
        seed = 5000000 + j
        y, e = infer(energy, clues, seed)
        assert y[clues].all()
        return dict(
            seed=seed,
            clues=clues,
            valid=bool(is_valid_board(y, 30)),
            selected=np.flatnonzero(y).tolist(),
            energy=e,
        )

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(solve, enumerate(cases)))
    print({k: sum(r["valid"] for r in rows if len(r["clues"]) == k) for k in remaining})
    (root / "queens-29-distinct.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "phase",
        choices=("independent", "compare", "exact", "screen", "distinct", "shuffle"),
    )
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.phase == "independent":
        independent_inputs()
        for large in (False, True):
            paired_trials(
                VARIANT,
                args.workers,
                large=large,
                panel=PANEL,
                seeds=NEW,
                base_seed=SEARCH,
            )
    elif args.phase == "compare":
        compare(args.workers)
    elif args.phase == "exact":
        exact_checks()
    elif args.phase == "distinct":
        unique_queens(args.workers)
    elif args.phase == "shuffle":
        shuffle_checks()
    else:
        controls()

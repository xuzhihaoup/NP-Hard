"""Post-training checks. The oracle is only used to score the already saved choices."""

import json
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import torch
from data import FAMILIES, board, network
from model import predict, upper_to_matrix
from solve import condition, logical_energy
from evaluate import load
from evaluation import Example, examples, grading, target
from controls import collect, count_gate


def fixtures():
    from graph_coloring_cim.graph import Graph

    q = board(4)
    yield Example(
        "q4",
        "small",
        "queens",
        q,
        np.full(16, -1),
        np.eye(4, dtype=int)[[1, 3, 0, 2]].ravel(),
    )
    graph = Graph(3, [[0, 1, 0], [1, 2, 0], [2, 0, 0]])
    yield Example(
        "triangle",
        "small",
        "color",
        network(graph, False),
        np.full(9, -1),
        np.eye(3, dtype=int).ravel(),
        graph,
    )
    sdk = next(examples("sudoku"))
    fixed = sdk.witness.astype(int).reshape(81, 9).copy()
    fixed[:2, :] = -1
    giv = np.where(fixed[:, 0] < 0, -1, fixed.argmax(1))
    yield Example(
        "two_blanks", "small", "sudoku", sdk.inst, fixed.ravel(), sdk.witness, given=giv
    )


def tiny_check(ex, gate, rho):
    # Exact evaluation of 2^16, 2^9 and 2^18 binary assignments respectively.
    full = upper_to_matrix(ex.inst.width, gate)
    free, w, b = condition(full, ex.fixed)
    assert len(free) <= 18
    states = ((np.arange(1 << len(free))[:, None] >> np.arange(len(free))) & 1).astype(
        float
    )
    e = (states @ w * states).sum(1) / 2 + states @ (b - rho)
    ref = ex.witness[free]
    witness = float(ref @ w.astype(float) @ ref / 2 + ref @ (b - rho))
    valid = states.sum(1) == ref.sum()
    # The independent oracle & cardinality determine validity on these feasible examples.
    _, truth, offset = condition(upper_to_matrix(ex.inst.width, target(ex)), ex.fixed)
    valid &= (states @ truth * states).sum(1) / 2 + states @ offset == 0
    minimal = np.isclose(e, e.min(), rtol=0, atol=1e-8)
    return dict(
        free=len(free),
        legal=int(valid.sum()),
        minima=int(minimal.sum()),
        legal_minima=int((valid & minimal).sum()),
        gap=float(e[~valid].min() - e[valid].min()),
        witness_above_min=float(witness - e.min()),
    )


def check_selected(root):
    fresh = {}
    for task in FAMILIES:
        source = root / "selection"
        picked = json.loads((source / f"{task}.json").read_text())["selected"]
        batches = json.loads((source / f"{task}-fresh.json").read_text())
        assert [r["seed"] for r in picked] == [17, 29, 43]
        heldout = list(examples(task, True))
        totals = []
        for row, batch in zip(picked, batches, strict=True):
            assert row == batch["used"]
            model, config = load(root / row["path"])
            assert config["task"] == task and config["seed"] == row["seed"]
            a, rho = [float(x.detach()) for x in model.scalars()]
            last = None
            for ex, r in zip(heldout, batch["records"], strict=True):
                assert r["name"] == ex.name
                if last is not ex.inst:
                    m = predict(model, ex.inst, config["features"])
                    matrix = upper_to_matrix(ex.inst.width, m)
                    last = ex.inst
                x = np.zeros(ex.inst.width, np.uint8)
                x[r["positions"]] = 1
                assert bool(grading(ex, x[None])[0]) == r["valid"]
                assert abs(a * logical_energy(matrix, x, rho) - r["energy"]) < 1e-6
            assert sum(r["valid"] for r in batch["records"]) == batch["solved"]
            totals.append(batch["solved"])
        fresh[task] = dict(solved_by_seed=totals, n=3 * len(heldout))
    return fresh


def audit(root):
    frozen = {e.name: e for f in FAMILIES for e in examples(f)}
    assert len(frozen) == 95
    stats = defaultdict(Counter)
    tiny = {}
    n = 0
    counted = {family: collect(family) for family in FAMILIES}
    for stage in ("first", "decay", "probe", "controls", "evidence", "evidence_decay"):
        files = sorted(
            (root / stage).glob(
                "*.json" if stage == "controls" else "*/final-eval-20x100.json"
            )
        )
        for p in files:
            task, mode, seed = (p.stem if stage == "controls" else p.parent.name).split(
                "-"
            )
            if task not in FAMILIES:
                continue
            data = json.loads(p.read_text())
            rows = data["records"]
            assert [r["name"] for r in rows] == [
                key for key, ex in frozen.items() if ex.family == task
            ]
            name = f"{stage}/{mode}/solo"
            if stage != "controls":
                model, cfg = load(p.parent / "final.pt")
                assert (
                    cfg["task"] == task
                    and cfg["features"] == mode
                    and cfg["seed"] == int(seed)
                )
                aa, rr = [float(z.detach()) for z in model.scalars()]
            else:
                aa, rr = float(np.log(2)), 0.5
            cache = {}
            for r in rows:
                ex = frozen[r["name"]]
                inst = ex.inst
                x = np.zeros(inst.width, np.uint8)
                x[r["positions"]] = 1
                assert bool(grading(ex, x[None])[0]) == r["valid"]
                assert bool(grading(ex, ex.witness[None])[0])
                if id(inst) not in cache:
                    y = target(ex)
                    if stage != "controls":
                        m = predict(model, inst, mode)
                    elif mode == "init":
                        m = np.zeros_like(y)
                    elif mode == "count":
                        m = count_gate(inst, counted[task])
                    elif mode == "ideal":
                        m = y
                    else:
                        raise ValueError(mode)
                    cache[id(inst)] = (
                        upper_to_matrix(inst.width, m),
                        int(((m == 1) & ~y).sum()),
                        int(((m == 0) & y).sum()),
                    )
                matrix, fp, fn = cache[id(inst)]
                assert (fp, fn) == (r["fp"], r["fn"])
                assert abs(r["energy"] - aa * logical_energy(matrix, x, rr)) < 1e-6
                assert (
                    abs(r["witness"] - aa * logical_energy(matrix, ex.witness, rr))
                    < 1e-6
                )
                keys = {
                    name + "/" + ex.family,
                    name + "/" + ex.group,
                    name + "/" + ex.family + "/" + seed,
                }
                for key in keys:
                    stats[key].update(
                        dict(
                            n=1,
                            solved=int(r["valid"]),
                            first=int(r["first"]),
                            any_valid=int(r["any_valid"]),
                            fp=r["fp"],
                            fn=r["fn"],
                            int8=int(r["unit"] is not None),
                            below_witness=int(r["below_witness"]),
                            exact=int(r["fp"] + r["fn"] == 0),
                        )
                    )
                n += 1
            if stage == "first" and mode == "full":
                for ex in fixtures():
                    if ex.family == task:
                        tiny[f"{task}/{seed}/{ex.name}"] = tiny_check(
                            ex, predict(model, ex.inst, mode), rr
                        )
    assert n == 3 * 95 * (3 + 1 + 1 + 3 + 1 + 1)
    (root / "independent_verified.json").write_text(
        json.dumps(
            dict(records=n, summary=stats, small=tiny, fresh=check_selected(root)),
            indent=2,
        )
    )
    print(n, "records verified")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, nargs="?", default=Path("outputs"))
    torch.set_num_threads(1)
    audit(parser.parse_args().output)

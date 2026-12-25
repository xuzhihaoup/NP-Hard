"""Post-training verification of stored masks, objective values and solver outputs."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch

from audit import fixtures, tiny_check
from data import DATA
from evaluation import examples, target, grading
from holdout import cases_for
from model import upper_to_matrix
from relation_train import prepare
from relations import VALUES, layout, load
from solve import condition, integer_unit, compile_matrix, logical_energy
from support_fit import pool


def check_splits(base):
    prior = set()
    for name in ("split/train-s0.npz", "dev10k/dev.npz"):
        with np.load(DATA / name) as z:
            prior.update(map(tuple, z["solutions"]))
    old = Path("../sudoku_coloring_cim/outputs/sudoku9-v1/official.npz")
    if old.exists():
        with np.load(old) as z:
            prior.update(map(tuple, z["answers"] + 1))
    for file in ("holdout.npz", "confirm.npz"):
        with np.load(base / file) as z:
            answers = set(map(tuple, z["answers"] + 1))
            assert len(answers) == 100 and not answers & prior
            prior.update(answers)
    graph_ids = set()
    for source in (
        examples("color"),
        examples("color", True),
        cases_for("color"),
        cases_for("color", confirm=True),
    ):
        for ex in source:
            key = ex.graph.n, ex.graph.edges.tobytes()
            assert key not in graph_ids
            graph_ids.add(key)


def baseline(task, divisor):
    ctx, counts = pool(prepare(task, 17, 16, divisor), with_noise=True)
    keys = {tuple(x): i for i, x in enumerate(ctx)}
    status = Counter()
    for ex in examples(task):
        geo = layout(ex.inst)
        group = np.array([keys[tuple(x)] for x in geo.context])
        idx = group[geo.index // VALUES] * VALUES + geo.index % VALUES
        exposure, hits, noise = counts[idx].T
        true = target(ex)
        for name, pred in [
            ("unobserved", (hits == 0) & (exposure > 0)),
            ("ratio", 4 * hits < noise),
        ]:
            status[name + "_extra"] += int((pred & ~true).sum())
            status[name + "_missed"] += int((~pred & true).sum())
        status["graphs"] += 1
        if task == "sudoku":
            break
    return status


def matrix_audit(folder, ex, mask, rho, a, selected, export):
    free, w, b = condition(mask, ex.fixed)
    unit = integer_unit(w, b, a, rho)
    assert unit is not None
    m = compile_matrix(w, b, a, rho, unit)
    assert np.array_equal(m, m.T) and not np.diag(m).any()
    assert np.array_equal(-m[:-4, :-4].astype(int), unit * w.astype(int))
    eff = round(rho * unit / 2) * 2 / unit
    linear = -0.5 * (m[:-4, -4:].sum(1) / unit + w.sum(1).astype(float))
    assert np.allclose(linear, b - eff, rtol=0, atol=1e-9) and 0 < eff < 1
    vals = np.vstack((np.zeros(len(free)), selected[free], ex.witness[free]))
    spins = np.column_stack((2 * vals - 1, np.ones((3, 4))))
    energies = -((spins @ m) * spins).sum(1)
    q = (vals @ w * vals).sum(1) / 2 + vals @ linear
    np.testing.assert_allclose((energies - energies[0]) / (8 * unit), q, atol=1e-8)
    if export:
        np.savez_compressed(
            folder / f"{ex.name}-int8.npz",
            matrix=m,
            free=free,
            fixed=ex.fixed,
            unit=unit,
            A=a,
            rho=rho,
            effective_rho=eff,
        )
    return unit


def verify_rows(path, net, cfg, primary, f, rows, suite, agg, split, search):
    a, rho = map(float, net.scalars())
    last = None
    for i, (ex, r) in enumerate(zip(suite, rows, strict=True)):
        assert ex.name == r["name"], (f, ex.name, r["name"])
        assert r.get("seed", r.get("case_seed")) == [20261222, cfg["seed"], i]
        if ex.inst is not last:
            last = ex.inst
            z = net(*layout(last, net.absolute).tensors("cpu")).numpy()
            pred = z > 0
            true = target(ex)
            fp, fn = int((pred & ~true).sum()), int((~pred & true).sum())
            margin = float(min(z[true].min(), -z[~true].max()))
            w = upper_to_matrix(last.width, pred)
            agg["margin"] = (
                margin if agg["margin"] is None else min(agg["margin"], margin)
            )
        assert (fp, fn) == (r["fp"], r["fn"])
        selected = np.zeros(last.width, dtype=np.uint8)
        selected[r.get("positions", r.get("selected"))] = 1
        valid = bool(grading(ex, selected[None])[0])
        assert valid == r["valid"]
        assert abs(a * logical_energy(w, selected, rho) - r["energy"]) < 1e-6
        if primary:
            assert not (fp or fn)
            export = (
                split == "confirm"
                and search == "exchange"
                and cfg["seed"] == 17
                and (i == 0 or ex.name in ("typed300-d5-0", "standard300-d5-0"))
            )
            unit = matrix_audit(path.parent, ex, w, rho, a, selected, export)
            assert r["unit"] == unit and r.get("int_error", 0) < 1e-7
        for stat in [agg["counts"], agg["details"].setdefault(ex.group, Counter())]:
            stat.update(
                dict(
                    n=1,
                    solved=int(valid),
                    exact=int(fp + fn == 0),
                    matches=int(np.array_equal(selected, ex.witness)),
                    extra=fp,
                    missed=fn,
                    int8=int(r["unit"] is not None),
                )
            )
    agg["per_seed"][str(cfg["seed"])] = sum(r["valid"] for r in rows)


@torch.no_grad()
def check(root):
    base = root / "relations"
    check_splits(base)
    suites = {}
    for task in ("color", "sudoku"):
        suites[task, "dev"] = list(examples(task))
        suites[task, "heldout"] = list(cases_for(task, base / "holdout.npz"))
        suites[task, "confirm"] = list(cases_for(task, base / "confirm.npz", True))
    suites["queens", "dev"] = list(examples("queens"))
    for batch in suites.values():
        for ex in batch:
            assert grading(ex, ex.witness[None])[0]
    summary = {}
    raw_controls = {
        f"{t}-{d}": baseline(t, d) for t in ("color", "sudoku") for d in (1, 4)
    }
    small = {}
    total = 0
    for directory in ("relations", "quarter", "relative", "regression"):
        for path in sorted((root / directory).glob("*/*.pt")):
            if path.stem not in ("warm", "final"):
                continue
            net, cfg = load(path)
            task = cfg["task"]
            assert cfg["seed"] in (17, 29, 43)
            mode = cfg["mode"]
            primary = directory == "relations" and mode == "balanced_bm"
            if primary:
                for ex in fixtures():
                    if ex.family == task:
                        z = net(*layout(ex.inst).tensors("cpu"))
                        info = tiny_check(
                            ex,
                            (z > 0).numpy().astype(np.uint8),
                            float(net.scalars()[1]),
                        )
                        assert (
                            info["legal_minima"] == info["legal"] == info["minima"]
                            and info["gap"] > 0
                        )
                        small[path.parent.name] = info
            files = list(path.parent.glob(path.stem + "-*.json"))
            assert files and any("dev-20x100" in f.name for f in files)
            if primary:
                assert len(files) == 6
            for f in files:
                split = f.name.split("-")[1]
                search = "exchange" if f.stem.endswith("exchange") else "gibbs"
                data = json.loads(f.read_text())
                assert data["config"] == cfg
                if search == "exchange":
                    assert (
                        data["checkpoint_sha256"]
                        == sha256(path.read_bytes()).hexdigest()
                    )
                    assert (data["attempts"], data["moves"], data["kick"]) == (
                        20,
                        100000,
                        0.03,
                    )
                else:
                    assert (data["chains"], data["sweeps"]) == (20, 100)
                rows = data["records"]
                group = f"{directory}/{task}/{mode}/{split}/{search}"
                agg = summary.setdefault(
                    group, dict(counts=Counter(), per_seed={}, details={}, margin=None)
                )
                assert str(cfg["seed"]) not in agg["per_seed"]
                verify_rows(
                    path,
                    net,
                    cfg,
                    primary,
                    f,
                    rows,
                    suites[task, split],
                    agg,
                    split,
                    search,
                )
                total += len(rows)
    assert len(small) == 6 and all(len(v["per_seed"]) == 3 for v in summary.values())
    assert total == 6960 and len(summary) == 48, "incomplete relation experiment"
    for task in ("color", "sudoku"):
        for split, size in [
            ("dev", 40 if task == "color" else 25),
            ("heldout", 80 if task == "color" else 100),
            ("confirm", 60 if task == "color" else 100),
        ]:
            for solver in ("gibbs", "exchange"):
                result = summary[f"relations/{task}/balanced_bm/{split}/{solver}"][
                    "counts"
                ]
                assert result["n"] == result["int8"] == result["exact"] == size * 3
    result = dict(records=total, baseline=raw_controls, small=small, summary=summary)
    (base / "verified.json").write_text(json.dumps(result, indent=2))
    print(
        total,
        "checked records",
        len(summary),
        "groups",
        len(small),
        "exact enumeration checks",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, nargs="?", default=Path("outputs"))
    torch.set_num_threads(1)
    check(p.parse_args().root)

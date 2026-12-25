"""Fixed G17 puzzle split, random streams, annealing and float candidate selection."""

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
import numpy as np
import torch

from data import board
from evaluate import load
from model import describe, predict, relation_keys, upper_to_matrix
from nqueens_cim.multisize_gibbs import sweep_kernel
from nqueens_cim.multisize_inference import TEMPERATURES, evaluate_case
from nqueens_cim.multisize_training import load_model


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def verify(path):
    """Recheck assignments and isolate the pooled feature for out-of-training directions."""
    result = json.loads(path.read_text())
    stats_path = Path("outputs/evidence_decay/queens-evidence-17/final.pt")
    net, cfg = load(stats_path)
    assert cfg["features"] == "evidence"
    summary = {}
    for name, rows in result["cases"].items():
        n = int(name)
        assert digest(stats_path) == result["weights"][f"{n}-stats1200"]["sha256"]
        out = {"old": sum(r["old"] for r in rows)}
        for variant in ("full400", "full1200", "stats1200"):
            for r in rows:
                positions = r[variant]["positions"]
                assert set(r["clues"]) <= set(positions)
                coords = [divmod(i, n) for i in positions]
                legal = len(coords) == n and all(
                    len({f(i, j) for i, j in coords}) == n
                    for f in (
                        lambda i, j: i,
                        lambda i, j: j,
                        lambda i, j: i + j,
                        lambda i, j: i - j,
                    )
                )
                assert legal == r[variant]["valid"]
            out[variant] = sum(r[variant]["valid"] for r in rows)
        inst = board(n)
        x, y = describe(inst, "full")
        unknown = np.array([k not in net.counts[1] for _, k in relation_keys(x, y)])
        x, y = describe(inst, "evidence", net.counts)
        i, j = np.triu_indices(n * n, 1)
        dr, dc = np.abs(inst.coords[i] - inst.coords[j]).T
        expected = (dr == 0) | (dc == 0) | (dr == dc)

        def edges():
            return net(torch.from_numpy(x), torch.from_numpy(y)).numpy().astype(bool)

        baseline = edges()
        out.update(
            unseen=int(unknown.sum()),
            extra=int((baseline & ~expected).sum()),
            missing=int((~baseline & expected).sum()),
            extra_equals_unseen=bool(np.array_equal(baseline & ~expected, unknown)),
        )
        # Diagnostic only. No update to the checkpoint or to the benchmarked predictions.
        x[unknown, 33] = y[unknown, 33] = 1.0
        out["errors_after_test_substitution"] = int((edges() != expected).sum())
        summary[name] = out
    path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


def worker(job):
    n, variant, case = job
    matrix, bias = MODELS[n, variant]
    result = evaluate_case(n, case, matrix, bias, chains=20, sweeps=100)
    return {
        k: result[k]
        for k in (
            "positions",
            "valid",
            "first_valid",
            "clues_preserved",
            "valid_chains",
            "energy",
        )
    }


def main():
    global MODELS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/queens-paired.json")
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.verify_only:
        verify(args.output)
        return
    source = Path("../nqueens_cim/outputs/multi-G17")
    ref = source / "validation/best.pt"
    base, config, step = load_model(ref)
    assert step == 150 and config.seed == 17
    runs = {
        "full400": "first/queens-full-17",
        "full1200": "decay/queens-full-17",
        "stats1200": "evidence_decay/queens-evidence-17",
    }
    MODELS = {}
    jobs = []
    report = {"baseline_sha256": digest(ref), "cases": {}, "weights": {}}
    for n in (12, 16, 20, 30):
        d = source / f"test/n{n}"
        f = d / "puzzles.json"
        cases = json.loads(f.read_text())["cases"]
        old = json.loads((d / "best/results.json").read_text())
        proto = old["protocol"]
        assert (
            proto["puzzle_sha256"] == digest(f)
            and proto["checkpoint_sha256"] == digest(ref)
            and proto["schedule"] == list(TEMPERATURES)
            and proto["chains"] == 20
            and proto["sweeps"] == 100
        )
        selected = []
        for case, r in zip(cases, old["records"], strict=True):
            assert r["seed"] == case["seed"] and r["clues"] == case["clues"]
            if not case["clues"]:
                continue
            # Never pass the witness or the old solver's output to the new model.
            selected.append(
                dict(
                    seed=case["seed"],
                    clues=case["clues"],
                    old=r["valid"],
                    old_first=r["first_valid"],
                )
            )
        assert len(selected) == 400
        report["cases"][n] = selected
        original = base.energy(n).to_qubo().quadratic > 0
        for name, folder in runs.items():
            path = Path("outputs") / folder / "final.pt"
            model, cfg = load(path)
            assert cfg["task"] == "queens" and cfg["seed"] == 17
            gate = upper_to_matrix(
                n * n, predict(model, board(n), cfg["features"])
            ).astype(bool)
            a, rho = [z.detach().item() for z in model.scalars()]
            MODELS[n, name] = (gate * a, np.full(n * n, -a * rho))
            report["weights"][f"{n}-{name}"] = dict(
                sha256=digest(path),
                A=a,
                rho=rho,
                extra=int((gate & ~original).sum() // 2),
                missing=int((~gate & original).sum() // 2),
            )
            jobs.extend(
                (n, name, dict(seed=case["seed"], clues=case["clues"]))
                for case in selected
            )
    assert sweep_kernel() is not None
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        results = pool.map(worker, jobs, chunksize=4)
    for idx, ((n, name, case), r) in enumerate(zip(jobs, results, strict=True)):
        row = report["cases"][n][idx % 400]
        assert r["clues_preserved"] and row["seed"] == case["seed"]
        row[name] = r
    for n, rows in report["cases"].items():
        print(
            n,
            sum(r["old"] for r in rows),
            {name: sum(r[name]["valid"] for r in rows) for name in runs},
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report))
    verify(args.output)


if __name__ == "__main__":
    main()

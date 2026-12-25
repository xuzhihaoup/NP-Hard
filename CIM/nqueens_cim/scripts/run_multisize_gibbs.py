#!/usr/bin/env python3
"""Local shared-BM training, validation and frozen cross-size evaluation."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
from functools import lru_cache, partial
import json
import multiprocessing
from pathlib import Path
import resource

import numpy as np
import torch

from nqueens_cim.inference import sha256_file
from nqueens_cim.multisize_gibbs import sweep_kernel
from nqueens_cim.multisize_inference import TEMPERATURES, evaluate_case, puzzles, summarize
from nqueens_cim.multisize_metrics import exact_ordering_n8, structure
from nqueens_cim.multisize_training import Config, load_model, train
from nqueens_cim.training import _atomic_json, _atomic_torch_save, flatten_numeric_metrics


@contextmanager
def locked(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def train_run(config, out, *, wandb_mode, resume=False, limit=None):
    run = None
    if wandb_mode != "disabled":
        import wandb

        run = wandb.init(
            project="CIM-NP",
            name=out.name,
            id=out.name,
            resume="allow",
            dir=str(out),
            mode=wandb_mode,
            config=asdict(config),
        )
    print(f"output={out} sizes={config.sizes} kernel={'C' if sweep_kernel() else 'numpy'}")
    try:

        def log(record):
            if run is not None:
                run.log(flatten_numeric_metrics(record), step=record["step"])

        history = train(config, out, resume=resume, limit=limit, logger=log)
        print(
            json.dumps(
                dict(
                    completed_steps=len(history),
                    peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                    remote_tasks=0,
                    output=str(out),
                )
            )
        )
    except (FloatingPointError, RuntimeError, ValueError) as error:
        _atomic_json({"error": str(error), "config": asdict(config)}, out / "error.json")
        raise
    finally:
        if run is not None:
            run.finish()


@lru_cache(maxsize=12)
def frozen_suite(n, limit, empty_trials, seed, validation):
    # 各个种子复用同一份题面。12 阶六线索的去重集合生成开销较大。
    return puzzles(n, limit=limit, empty_trials=empty_trials, seed=seed, validation=validation)


def run_case(entry, *, n, matrix, unary, chains, sweeps, case_dir):
    i, case = entry
    item = case_dir / f"case_{i:04d}.json"
    if item.exists():
        row = json.loads(item.read_text())
        if row["clues"] != case["clues"] or row["seed"] != case["seed"]:
            raise ValueError(f"cached case differs: {item}")
    else:
        row = evaluate_case(n, case, matrix, unary, chains, sweeps)
        _atomic_json(row, item)
    return row


def evaluate(args, n, checkpoints, folder, validation):
    """先保存题单再加载权重。相同题目、预算、权重才能复用逐题结果。"""
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "puzzles.json"
    cases = frozen_suite(n, args.cases, args.empty_trials, args.puzzle_seed, validation)
    suite = dict(n=n, validation=validation, puzzle_seed=args.puzzle_seed, cases=cases)
    if manifest.exists():
        if json.loads(manifest.read_text()) != suite:
            raise ValueError(f"puzzle set differs, choose another output: {folder}")
    else:
        _atomic_json(suite, manifest)
    results = []
    for path in checkpoints:
        model, config, step = load_model(path)
        protocol = dict(
            checkpoint_sha256=sha256_file(path),
            puzzle_sha256=sha256_file(manifest),
            chains=args.eval_chains,
            sweeps=args.sweeps,
            schedule=list(TEMPERATURES),
        )
        case_dir = folder / path.stem
        case_dir.mkdir(exist_ok=True)
        header = case_dir / "protocol.json"
        if header.exists():
            if json.loads(header.read_text()) != protocol:
                raise ValueError(f"evaluation settings changed, choose another output: {folder}")
        elif any(case_dir.iterdir()):
            raise ValueError(f"missing evaluation protocol: {header}")
        else:
            _atomic_json(protocol, header)
        energy = model.energy(n)
        solve = partial(
            run_case,
            n=n,
            matrix=energy.to_qubo().quadratic,
            unary=energy.unary,
            chains=args.eval_chains,
            sweeps=args.sweeps,
            case_dir=case_dir,
        )
        # 每题有独立种子。并行只改变执行顺序，map 按原题单顺序返回。
        if args.workers > 1:
            sweep_kernel()
            with multiprocessing.Pool(min(args.workers, len(cases))) as pool:
                records = pool.map(solve, enumerate(cases))
        else:
            records = []
            for i, case in enumerate(cases):
                records.append(solve((i, case)))
                if (i + 1) % 20 == 0:
                    print(f"N={n} step={step} {i + 1}/{len(cases)}", flush=True)
        report = dict(
            n=n,
            step=step,
            config=asdict(config),
            checkpoint=str(path),
            protocol=protocol,
            summary=summarize(records),
            records=records,
            structure=structure(energy, n, max(config.sizes), cases),
        )
        if n == 8:
            report["ordering"] = exact_ordering_n8(energy)
        _atomic_json(report, case_dir / "results.json")
        print(f"N={n} step={step} {report['summary']['macro_1_to_3']:.4f}", flush=True)
        results.append(report)
    return results


def select(args):
    checkpoints = sorted(args.run.glob("step_*.pt"))
    if not checkpoints or not (args.run / "model.pt").is_file():
        raise ValueError("validation requires a complete run with step checkpoints")
    reports = evaluate(args, 10, checkpoints, args.output, True)
    best = max(reports, key=lambda r: (r["summary"]["macro_1_to_3"], -r["step"]))
    path = Path(best["checkpoint"])
    if sha256_file(path) != best["protocol"]["checkpoint_sha256"]:
        raise RuntimeError("selected checkpoint changed during validation")
    _atomic_torch_save(
        torch.load(path, weights_only=True, map_location="cpu"), args.output / "best.pt"
    )
    summary = dict(
        best_step=best["step"],
        best_score=best["summary"]["macro_1_to_3"],
        l1=best["config"]["l1"],
        scores={str(r["step"]): r["summary"] for r in reports},
    )
    _atomic_json(summary, args.output / "selection.json")
    print(json.dumps({k: summary[k] for k in ("best_step", "best_score", "l1")}))
    return summary


def tune(args):
    """用独立种子在 10 阶选 L1。每个系数分开保存，可直接续跑。"""
    candidates = []
    for weight in (0.001, 0.01, 0.1):
        run = args.output / f"tune-A-l1-{weight}"
        config = Config(seed=0, l1=weight, steps=args.steps, samples=args.samples)
        with locked(run):
            train_run(config, run, wandb_mode=args.wandb, resume=(run / "latest.pt").exists())
        validation = argparse.Namespace(**vars(args))
        validation.run = run
        validation.output = run / "validation"
        with locked(validation.output):
            candidates.append(select(validation))
    best = max(candidates, key=lambda c: (c["best_score"], c["l1"] == 0.01, -c["l1"]))
    result = dict(
        selected_l1=best["l1"],
        candidates=candidates,
        steps=args.steps,
        samples=args.samples,
        puzzle_seed=args.puzzle_seed,
        chains=args.eval_chains,
        sweeps=args.sweeps,
        validation_cases=args.cases,
    )
    _atomic_json(result, args.output / "tuning.json")
    print(f"selected L1 = {best['l1']}")


def test_run(args):
    reports = {}
    for n in args.sizes:
        (report,) = evaluate(args, n, [args.checkpoint], args.output / f"n{n}", False)
        reports[str(n)] = report["summary"]
    result = dict(sizes=reports, checkpoint_sha256=sha256_file(args.checkpoint))
    if "12" in reports and "16" in reports:
        result["primary_score"] = float(np.mean([reports[k]["macro_1_to_3"] for k in ("12", "16")]))
    _atomic_json(result, args.output / "summary.json")
    print(f"results: {args.output / 'summary.json'}")
    return result


def study_l1(group, tuned_weight):
    """连续模型使用 A 组调参结果，D、G 组关闭正则化。"""
    return 0.0 if group in ("D", "G") else tuned_weight


def study(args):
    """先在验证集固定 L1，再按相同题单和预算运行多个种子。"""
    tuning = json.loads(args.tuning.read_text())
    weight = tuning["selected_l1"]
    if weight not in (0.001, 0.01, 0.1):
        raise ValueError("unexpected tuning result")
    settings = dict(
        steps=args.steps,
        samples=args.samples,
        puzzle_seed=args.puzzle_seed,
        chains=args.eval_chains,
        sweeps=args.sweeps,
        validation_cases=min(20, args.cases),
    )
    if any(tuning.get(key) != value for key, value in settings.items()):
        raise ValueError("study and tuning budgets or seeds differ")
    protocol = dict(
        **settings,
        groups=args.groups,
        sizes=args.sizes,
        cases=args.cases,
        empty_trials=args.empty_trials,
        tuning_sha256=sha256_file(args.tuning),
    )
    manifest = args.output / "study_protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError("study settings changed, choose another output")
    _atomic_json(protocol, manifest)
    scores = {}
    for group in args.groups:
        rows = []
        for seed in (17, 29, 43):
            run = args.output / f"multisize-{group}-seed-{seed}"
            config = Config(
                group=group,
                seed=seed,
                l1=study_l1(group, weight),
                steps=args.steps,
                samples=args.samples,
            )
            with locked(run):
                train_run(config, run, wandb_mode=args.wandb, resume=(run / "latest.pt").exists())
            validation = argparse.Namespace(**vars(args))
            validation.run = run
            validation.output = run / "validation"
            validation.cases = min(20, args.cases)
            with locked(validation.output):
                select(validation)
            test = argparse.Namespace(**vars(args))
            test.checkpoint = validation.output / "best.pt"
            test.output = run / "test"
            with locked(test.output):
                rows.append(test_run(test))
        scores[group] = rows
    _atomic_json(study_summary(scores, weight), args.output / "study.json")


def study_summary(scores, weight):
    def stats(values):
        return dict(
            mean=float(np.mean(values)),
            std=float(np.std(values, ddof=1)),
            by_seed=dict(zip(("17", "29", "43"), values, strict=True)),
        )

    summary = {}
    for group, runs in scores.items():
        per_size = {}
        for size, table in runs[0]["sizes"].items():
            per_size[size] = {
                count: stats([r["sizes"][size]["by_clues"][count]["solve_rate"] for r in runs])
                for count in table["by_clues"]
            }
        summary[group] = dict(
            l1=study_l1(group, weight),
            by_size=per_size,
            primary=stats([r["primary_score"] for r in runs]),
        )
        if "A" in scores and group != "A":
            summary[group]["primary_A_minus_group"] = stats(
                [
                    a["primary_score"] - b["primary_score"]
                    for a, b in zip(scores["A"], runs, strict=True)
                ]
            )
    return dict(selected_l1=weight, groups=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    training = commands.add_parser("train", help="one run, A–E continuous or G binary STE gates")
    training.add_argument("--output", type=Path, required=True)
    defaults = Config()
    for key, value in asdict(defaults).items():
        if key == "l1":
            # 不把默认 A 组的 0.01 传给 G 组，交由 Config 按实际组别确定。
            training.add_argument("--l1", type=float, default=None, help="G/D 默认 0，其他组默认 0.01")
            continue
        training.add_argument("--" + key.replace("_", "-"), default=value, type=type(value))
    training.add_argument("--limit", type=int, help="maximum additional updates this invocation")
    training.add_argument("--resume", action="store_true")
    training.add_argument("--wandb", choices=["disabled", "offline", "online"], default="disabled")
    tuning = commands.add_parser("tune", help="compare L1 values using seed 0 and N=10")
    tuning.add_argument("--steps", type=int, default=200)
    tuning.add_argument("--samples", type=int, default=2000)
    tuning.add_argument("--wandb", choices=["disabled", "offline", "online"], default="disabled")
    validation = commands.add_parser("select", help="choose a checkpoint using N=10")
    validation.add_argument("--run", type=Path, required=True)
    test = commands.add_parser("evaluate")
    test.add_argument("--checkpoint", type=Path, required=True)
    test.add_argument("--sizes", type=int, nargs="+", default=[8, 12, 16])
    benchmark = commands.add_parser("study", help="three-seed train/select/evaluate with tuned L1")
    benchmark.add_argument("--groups", nargs="+", choices=list("ABCDEG"), default=list("ABCDE"))
    benchmark.add_argument("--tuning", type=Path, required=True)
    benchmark.add_argument("--steps", type=int, default=200)
    benchmark.add_argument("--samples", type=int, default=2000)
    benchmark.add_argument("--wandb", choices=["disabled", "offline", "online"], default="disabled")
    benchmark.add_argument("--extended", action="store_true", help="also evaluate 20 and 30")
    for sub in (validation, test, tuning, benchmark):
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--cases", type=int, default=100 if sub in (test, benchmark) else 20)
        sub.add_argument("--empty-trials", type=int, default=20)
        sub.add_argument("--puzzle-seed", type=int, default=20261217)
        sub.add_argument("--eval-chains", type=int, default=20)
        sub.add_argument("--sweeps", type=int, default=100)
        sub.add_argument("--workers", type=int, default=1, help="parallel evaluation processes")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "study":
        args.sizes = [8, 12, 16] + ([20, 30] if args.extended else [])
    with locked(args.output):
        if args.action == "train":
            config = Config(**{key: getattr(args, key) for key in asdict(Config())})
            train_run(
                config, args.output, wandb_mode=args.wandb, resume=args.resume, limit=args.limit
            )
        else:
            {"tune": tune, "select": select, "evaluate": test_run, "study": study}[args.action](
                args
            )


if __name__ == "__main__":
    main()

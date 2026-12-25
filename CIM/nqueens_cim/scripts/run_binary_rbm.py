#!/usr/bin/env python3
"""S5 compressed RBM: local persistent block Gibbs, exact audit and held-out evaluation."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
from pathlib import Path

import numpy as np
import torch

from nqueens_cim.inference import sha256_file
from nqueens_cim.rbm import ENCODINGS, VARIANTS
from nqueens_cim.rbm_exact import audit
from nqueens_cim.rbm_inference import evaluate, select, suite
from nqueens_cim.rbm_training import Config, load_model, train
from nqueens_cim.training import _atomic_json, flatten_numeric_metrics


def run_train(args):
    config = Config(**{key: getattr(args, key) for key in asdict(Config())})
    tracker = None
    if args.wandb != "disabled":
        import wandb

        tracker = wandb.init(
            project="CIM-NP",
            id=args.output.name,
            name=args.output.name,
            dir=str(args.output),
            mode=args.wandb,
            resume="allow",
            config=asdict(config),
        )
    try:

        def log(record):
            if tracker is not None:
                tracker.log(flatten_numeric_metrics(record), step=record["step"])

        history = train(
            config,
            args.output,
            resume=args.resume,
            limit=args.limit,
            logger=log,
            checkpoint_every=args.checkpoint_every,
        )
        print(f"completed {len(history)}/{config.steps} local steps in {args.output}")
    finally:
        if tracker is not None:
            tracker.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    training = sub.add_parser("train")
    for key, value in asdict(Config()).items():
        if key == "sizes":
            training.add_argument("--sizes", type=int, nargs="+", default=value)
        elif key == "variant":
            training.add_argument("--variant", choices=VARIANTS, default=value)
        elif key == "encoding":
            training.add_argument("--encoding", choices=ENCODINGS, default=value)
        else:
            training.add_argument(
                "--" + key.replace("_", "-"), type=type(value), default=value
            )
    training.add_argument("--resume", action="store_true")
    training.add_argument(
        "--checkpoint-every",
        type=int,
        default=1,
        help="latest.pt/metrics.json interval",
    )
    training.add_argument(
        "--limit", type=int, help="additional steps in this invocation"
    )
    training.add_argument(
        "--wandb", choices=["disabled", "offline", "online"], default="disabled"
    )
    exact = sub.add_parser("audit")
    exact.add_argument("--checkpoint", type=Path, required=True)
    exact.add_argument("--n", type=int, default=8)
    selection = sub.add_parser("select")
    selection.add_argument("--run", type=Path, required=True)
    test = sub.add_parser("evaluate")
    test.add_argument("--checkpoint", type=Path, required=True)
    test.add_argument("--sizes", type=int, nargs="+", default=(8, 12, 16, 20, 30, 32))
    test.add_argument("--empty-trials", type=int, default=20)
    for command in (selection, test):
        command.add_argument(
            "--cases", type=int, default=20 if command is selection else 100
        )
        command.add_argument("--puzzle-seed", type=int, default=20261217)
        command.add_argument("--chains", type=int, default=20)
        command.add_argument("--sweeps", type=int, default=100)
        command.add_argument("--workers", type=int, default=4)
    for command in (training, exact, selection, test):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "train":
            args.sizes = tuple(args.sizes)
            run_train(args)
            return
        if args.action == "audit":
            model, _, step = load_model(args.checkpoint)
            result = dict(
                checkpoint_sha256=sha256_file(args.checkpoint),
                step=step,
                **audit(model, args.n),
            )
            target = args.output / f"audit-n{args.n}.json"
            _atomic_json(result, target)
            print(target, result)
            return
        budget = dict(chains=args.chains, sweeps=args.sweeps, workers=args.workers)
        if min(*budget.values(), args.cases) <= 0:
            parser.error("evaluation budgets must be positive")
        if args.action == "select":
            select(
                args.run, args.output, count=args.cases, seed=args.puzzle_seed, **budget
            )
            return
        reports = {}
        for n in args.sizes:
            cases = suite(n, args.cases, args.empty_trials, args.puzzle_seed, False)
            reports[n] = evaluate(
                args.checkpoint, cases, args.output / f"n{n}", **budget
            )
        summary = dict(sizes=reports)
        if all(n in reports for n in (20, 30, 32)):
            summary["primary_score"] = float(
                np.mean([reports[n]["macro_1_to_3"] for n in (20, 30, 32)])
            )
        _atomic_json(summary, args.output / "summary.json")
        print(args.output / "summary.json")


if __name__ == "__main__":
    main()

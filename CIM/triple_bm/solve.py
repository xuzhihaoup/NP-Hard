"""Solve a single instance locally. Only the checkpoint and triples enter the sampler."""

import argparse
import json
from pathlib import Path

import numpy as np
from data import violations
from energy import read_model
from evaluate import solve


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument(
        "input",
        type=Path,
        help="JSON with n and zero-based triples, or a prepared NPZ with --key",
    )
    cli.add_argument("--key")
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--chains", type=int, default=80)
    cli.add_argument("--sweeps", type=int, default=3200)
    cli.add_argument("--export", type=Path)
    args = cli.parse_args()
    if args.chains < 1 or args.sweeps < 1:
        cli.error("positive budgets required")
    if args.key:
        with np.load(args.input, allow_pickle=False) as ds:
            t = ds[args.key]
        n = int(args.key.split("_")[1])
    else:
        problem = json.loads(args.input.read_text())
        n = int(problem["n"])
        t = np.asarray(problem["triples"])
    theta = read_model(args.checkpoint)
    x, e, _ = solve(n, t, theta, args.seed, args.chains, args.sweeps)
    task = json.loads(args.checkpoint.read_text())["task"]
    bad = int(violations(t, x, task)[0])
    result = dict(
        task=task, n=n, energy=e, violations=bad, valid=bad == 0, state=x.tolist()
    )
    if args.export:
        from device import compile_model

        if not np.array_equal(theta, np.rint(theta)):
            cli.error("exact integer export requires integer weights")
        m, scale, offset, refs = compile_model(n, t, theta)
        np.savez_compressed(
            args.export, matrix=m, scale=scale, offset=offset, refs=refs
        )
        result["physical_spins"] = len(m)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

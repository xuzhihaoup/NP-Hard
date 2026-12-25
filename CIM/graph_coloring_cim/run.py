"""Local experiment entry point. Does not connect to a hardware service."""

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
for pkg in (ROOT, ROOT.parent / "cram4x4_cim", ROOT.parent / "cram9x9_cim"):
    sys.path.insert(0, str(pkg / "src"))


def training(args):
    from graph_coloring_cim.graph import merge, planted
    from graph_coloring_cim.model import fit, project

    # 同一任务的不同训练种子复用数据，仅改变持久链的随机数。
    sizes = (10, 16, 24, 30)
    examples = [
        planted(args.task, n, d, [721, n, d, i])
        for n in sizes
        for d in (3, 4, 5)
        for i in range(8)
    ]
    g, x = merge(examples)
    theta = fit(g, x, args.seed, args.output, args.steps)
    np.savez(
        args.output / "train.npz",
        n=g.n,
        edges=g.edges,
        positive=x,
        sizes=np.repeat(sizes, 24),
    )
    print(args.output, "learned gates", project(theta)[1].astype(int).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    train = commands.add_parser("train")
    train.add_argument("--steps", type=int, default=400)
    train.add_argument("--seed", type=int, default=17)
    train.add_argument("--task", choices=["standard", "typed"], required=True)
    train.add_argument("--output", type=Path, required=True)
    train.set_defaults(func=training)
    from graph_coloring_cim.experiment import evaluate

    test = commands.add_parser("evaluate")
    test.add_argument("--task", choices=["standard", "typed"], required=True)
    test.add_argument("--run", type=Path, required=True)
    test.add_argument(
        "--output", type=Path, help="separate folder for a different evaluation budget"
    )
    test.add_argument("--sizes", nargs="+", type=int, default=[50, 100, 200, 250])
    test.add_argument("--degrees", nargs="+", type=int, default=[3, 4, 5])
    test.add_argument("--cases", type=int, default=20)
    test.add_argument("--chains", type=int, default=20)
    test.add_argument("--sweeps", type=int, default=100)
    test.add_argument("--test-seed", type=int, default=20261221)
    test.set_defaults(func=evaluate)
    from graph_coloring_cim.audit import audit

    exact = commands.add_parser("audit")
    exact.add_argument("--task", choices=["standard", "typed"], required=True)
    exact.add_argument("--run", type=Path, required=True)
    exact.set_defaults(func=audit)
    from graph_coloring_cim.verify import verify

    review = commands.add_parser("verify")
    review.add_argument("--root", type=Path, required=True)
    review.set_defaults(func=lambda x: verify(x.root))
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

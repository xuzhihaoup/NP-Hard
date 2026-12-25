"""Paired Sudoku experiments. Frozen BM, random initial bits, no solver correction."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import numpy as np
import torch

from bit_bm import ROOT, kernel, load, sudoku_layout
from bit_eval import check_sudoku, clues, solve
from cases import CONFIRM, judge
from train import DATA

FRESH = ROOT / "independent1000.npz"
DEST = ROOT / "multilevel"
VARIANTS = ("binary", "bin4-1000", "ml2-1000", "ml4-1000", "ml2-3000", "ml4-3000")


def folder(variant, seed):
    return ROOT / (("" if variant == "binary" else variant + "-") + f"sudoku-{seed}")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(net, layout):
    unit = torch.nn.functional.softplus(net.log_unit).item()
    b, k = net()
    codes = k.detach().numpy() / unit
    np.testing.assert_allclose(codes, np.rint(codes), atol=1e-9)
    codes = np.rint(codes).astype(int)
    bias = round(b.item() / unit)
    np.testing.assert_allclose(b.item() / unit, bias, atol=1e-9)
    return dict(
        unit=unit,
        bias=bias,
        groups=np.bincount(codes, minlength=9).tolist(),
        pairs=np.bincount(codes[layout.ids], minlength=9).tolist(),
        structure=check_sudoku(net, 9),
    )


def verify_split(path):
    with np.load(DATA / "frm/split/train-s0.npz") as z:
        seen = set(map(tuple, z["solutions"].astype(int) - 1))
    if path == FRESH:
        with np.load(CONFIRM) as z:
            seen.update(map(tuple, z["answers"]))
    with np.load(path) as z:
        given, answers = z["given"], z["answers"]
        if len(set(map(tuple, given))) != len(given) or seen.intersection(
            map(tuple, answers)
        ):
            raise ValueError("overlapping datasets or duplicate puzzles")
        if any(not judge(y, g, 9) for g, y in zip(given, answers, strict=True)):
            raise ValueError("invalid answer")


def evaluate(variant, seed, path, chains, sweeps, workers):
    root = folder(variant, seed)
    dest = DEST / root.name
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / f"{path.stem}-{chains}x{sweeps}.json"
    config = dict(
        model=root.name,
        checkpoint=fingerprint(root / "model.pt"),
        dataset=fingerprint(path),
        chains=chains,
        sweeps=sweeps,
        temperature_units=[8, 0.32],
        seed_offset=900000,
    )
    if file.exists():
        report = json.loads(file.read_text())
        if config != report["config"]:
            raise ValueError(f"stale output {file}")
    else:
        net = load(root)
        layout = sudoku_layout(9)
        meta = audit(net, layout)
        poly = net.build(layout)
        with np.load(path) as z:
            ids, given = z["indices"], z["given"]

        def trial(job):
            num, g = job
            return solve(
                poly, clues(g, 9), 9, meta["unit"], 900000 + int(num), chains, sweeps
            )

        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(trial, zip(ids, given, strict=True)))
        with np.load(path) as z:
            answers = z["answers"]
        for i, g, y, row in zip(ids, given, answers, rows, strict=True):
            x = np.array(row["solution"])
            row.update(
                index=int(i), valid=judge(x, g, 9), matched=bool(np.array_equal(x, y))
            )
        if variant == "binary" and path == CONFIRM:
            archive = root / f"local-{chains}x{sweeps}.json"
            if archive.exists():
                assert json.loads(archive.read_text())["cases"] == rows
        report = dict(
            config=config,
            audit=meta,
            solved=sum(r["valid"] for r in rows),
            missing=sum(r["missing"] > 0 for r in rows),
            multi=sum(r["multi"] > 0 for r in rows),
            cases=rows,
        )
        file.write_text(json.dumps(report, indent=1))
    print(
        root.name,
        file.stem,
        "solved",
        report["solved"],
        "missing",
        report["missing"],
        "multi",
        report["multi"],
        "B",
        report["audit"]["bias"],
        "K",
        report["audit"]["pairs"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS[:4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--chains", type=int, default=20)
    parser.add_argument("--sweeps", type=int, default=800)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if min(args.chains, args.sweeps, args.workers) < 1:
        parser.error("all budgets must be positive")
    torch.set_num_threads(1)
    dataset = FRESH if args.fresh else CONFIRM
    verify_split(dataset)
    kernel()
    for v in args.variants:
        for s in args.seeds:
            evaluate(v, s, dataset, args.chains, args.sweeps, args.workers)

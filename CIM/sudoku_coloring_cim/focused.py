"""Compare a focused categorical search against the same learned, frozen gated model."""

import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from evaluate import cases, data_for, is_valid
from graph_coloring_cim.sampling import Sampler, energy


def get_kernel():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "focused.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(path),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(path)).focused
    i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    fn.argtypes = [i, i, i, ctypes.c_uint64, ctypes.c_int, i, i]
    fn.restype = ctypes.c_int
    return fn


def evaluate(run, budget, matched=False, official=None):
    trial, _, _, _, g, gate = data_for(run)
    if not np.array_equal(gate[0], np.eye(9)) or budget <= 0:
        raise ValueError("expected learned same-digit repulsion and positive budget")
    compiled = Sampler(g)
    fn = get_kernel()
    records = []
    if official:
        from official import official_cases

        examples = official_cases(official)
    else:
        examples = cases()
    for index, given, answer in examples:
        per_chain = 20 * 800 * int((given < 0).sum()) // 4 if matched else budget
        rng = np.random.default_rng([20261221, index, trial])
        attempts = []
        tick = perf_counter()
        for _ in range(4):
            out = np.empty(81, dtype=np.int32)
            used = np.zeros(1, dtype=np.int32)
            e = fn(
                compiled.ptr,
                compiled.dst,
                np.ascontiguousarray(given, np.int32),
                int(rng.integers(2**63)),
                per_chain,
                out,
                used,
            )
            attempts.append((e, out, int(used[0])))
            if e == 0:
                break
        score, y, _ = min(attempts, key=lambda item: item[0])
        elapsed = perf_counter() - tick
        for e, x, _ in attempts:
            if e != energy(g, np.zeros((81, 9)), gate, x)[0] or not np.array_equal(
                given[given >= 0], x[given >= 0]
            ):
                raise RuntimeError("inconsistent incremental energy or changed clues")
        records.append(
            dict(
                index=index,
                per_chain=per_chain,
                valid=is_valid(y, given),
                first=is_valid(attempts[0][1], given),
                correct=bool(np.array_equal(y, answer)),
                energy=score,
                moves=[s for _, _, s in attempts],
                seconds=elapsed,
                digits="".join(map(str, y + 1)),
            )
        )
    tag = "matched" if matched else str(budget)
    if official:
        (run / f"official-{tag}.json").write_text(json.dumps(records, indent=2))
        print(run.name, "official", tag, sum(r["valid"] for r in records), len(records))
        return
    (run / f"focused-{tag}.json").write_text(json.dumps(records, indent=2))
    print(
        run.name,
        "history",
        sum(r["valid"] for r in records[:5]),
        "holdout",
        sum(r["valid"] for r in records[5:]),
        "time",
        sum(r["seconds"] for r in records),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--budget", type=int, default=524288)
    p.add_argument("--official", type=Path)
    p.add_argument(
        "--matched",
        action="store_true",
        help="same maximum individual cell updates as 20 chains x 800 sweeps",
    )
    args = p.parse_args()
    evaluate(args.run, args.budget, args.matched, args.official)

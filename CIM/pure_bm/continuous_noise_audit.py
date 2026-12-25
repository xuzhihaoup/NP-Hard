"""Post-hoc diagnostic on the precommitted noisy matrices. Does not read any device output."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json

import numpy as np

from continuous_noise import ROOT, TEN, load_jobs, read, sha, write_json
from continuous_optimum import minimize_block
from continuous_eval import FRESH, clues, occupancy
from cases import judge


def solve_matrix(key):
    job, block, reference, old, timeout = key
    folder = ROOT / job["key"]
    target = folder / f"offline-{block['index']}.json"
    with np.load(folder / "input.npz") as z:
        m = z["matrix"]
    assert sha(m) == job["sha"]
    sl = slice(block["start"], block["stop"])
    m = m[sl, sl].astype(np.int64)
    if target.exists():
        info = json.loads(target.read_text())
        if info["matrix"] != sha(m):
            raise ValueError("mismatched offline matrix")
        if info.get("optimal"):
            return info
    g, y = reference
    fixed = clues(g, 9)
    free = fixed < 0
    s = np.r_[2 * occupancy(y, 9)[0, free].astype(int) - 1, 1]
    ref = int(-s @ m @ s)
    original = np.r_[2 * old[free].astype(int) - 1, 1]
    delta = (4 * s * (m @ s))[:-1]
    old_delta = (4 * original * (m @ original))[:-1]
    info = dict(
        level=job["level"],
        repeat=job["repeat"],
        index=block["index"],
        matrix=sha(m),
        answer=ref,
        answer_min_flip=int(delta.min()),
        old_min_flip=int(old_delta.min()),
        old_down=int((old_delta < 0).sum()),
        optimal=False,
    )
    try:
        x, minimum, bound = minimize_block(m, timeout=timeout)
    except RuntimeError as e:
        info["status"] = str(e)[:90]
    else:
        assert minimum <= ref
        fixed[free] = x
        bits = fixed.reshape(81, 9)
        candidate = np.where(bits.sum(1) == 1, bits.argmax(1), -1)
        info.update(
            optimal=True,
            minimum=minimum,
            bound=bound,
            gap=ref - minimum,
            valid=judge(candidate, g, 9),
            active=np.flatnonzero(x).tolist(),
        )
    write_json(target, info)
    return info


def main(workers, timeout):
    before = json.loads((TEN / "review.json").read_text())
    previous = {
        r["index"]: np.asarray(
            [[int(i + 1 in values) for i in range(9)] for values in r["digits"]],
            dtype=np.int64,
        ).ravel()
        for r in before["cases"]
    }
    with np.load(FRESH) as z:
        ref = {
            int(i): (g, y)
            for i, g, y in zip(z["indices"], z["given"], z["answers"], strict=True)
        }
    tasks = []
    for j in load_jobs():
        if not j["level"]:
            continue
        plan, _ = read(j["slot"])
        for b in plan["blocks"]:
            i = b["index"]
            tasks.append((j, b, ref[i], previous[i], timeout))
    results = []
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(solve_matrix, tasks):
            results.append(r)
            if len(results) % 25 == 0:
                print(len(results), flush=True)
    write_json(ROOT / "offline.json", results)
    print(Counter((r["level"], r["optimal"], r.get("gap") == 0) for r in results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()
    main(args.workers, args.timeout)

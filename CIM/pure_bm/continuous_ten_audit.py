"""Offline checks only. No solver output is fed into the hardware results."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from continuous_eval import FRESH, clues, describe, fingerprint, occupancy, verify_split
from continuous_optimum import minimize_block
from continuous_ten import ROOT, SLOTS, read, location, prepare
from hardware import sha


def check(slot, which, timeout):
    plan, matrix = read(slot)
    b = plan["blocks"][which]
    index = b["index"]
    sl = slice(b["start"], b["stop"])
    m = matrix[sl, sl]
    target = location(slot) / f"optimum-{index}.json"
    if target.exists():
        previous = json.loads(target.read_text())
        if previous["sha"] != sha(m):
            raise ValueError("stale lower bound")
        return previous
    x, energy, bound = minimize_block(m, timeout=timeout)
    # Use reference and rules only after minimization.
    with np.load(FRESH) as z:
        j = np.flatnonzero(z["indices"] == index).item()
        given, answer = z["given"][j], z["answers"][j]
    bits = clues(given, 9)
    free = bits < 0
    bits[free] = x
    solution = describe(bits, given)
    s = np.r_[2 * occupancy(answer, 9)[0, free].astype(int) - 1, 1]
    reference = int(-s @ m @ s)
    assert energy <= reference
    result = dict(
        index=index,
        sha=sha(m),
        minimum=energy,
        lower_bound=bound,
        reference=reference,
        valid=solution["valid"],
        matched=bool(np.array_equal(solution["solution"], answer)),
        optimal_active=solution["active"],
    )
    target.write_text(json.dumps(result, indent=2))
    return result


def audit(workers, timeout):
    verify_split(FRESH)
    for slot, plan, m in prepare():
        frozen, raw = read(slot)
        assert frozen == plan and plan["data_sha"] == fingerprint(FRESH)
        np.testing.assert_array_equal(m, raw)
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(check, s, j, timeout) for s in SLOTS for j in range(2)]
        rows = []
        for job in jobs:
            r = job.result()
            print(r["index"], r["minimum"], r["reference"], r["matched"], flush=True)
            rows.append(r)
    (ROOT / "offline-optima.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    audit(args.workers, args.timeout)

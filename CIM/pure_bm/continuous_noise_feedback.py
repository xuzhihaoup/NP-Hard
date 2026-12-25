"""Exploratory local feedback control, never submitted as extra CIM requests."""

import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from bit_bm import kernel
from continuous_eval import FRESH, best_of_chains, clues, describe, from_int8
from continuous_noise import ROOT, TEN, LEVELS, read, write_json, SLOTS


def apply_feedback(m, freq):
    # Reweight all nine bits without forcing a digit. In the -s'Ms convention,
    # increasing the edge to the reference favors a one at that position.
    p = np.asarray(freq, dtype=float).reshape(-1, 9)
    adjustment = np.rint(4 * (p - p.mean(1, keepdims=True))).astype(int).ravel()
    out = m.astype(int)
    if len(out) != len(adjustment) + 1:
        raise ValueError("mismatched fields")
    headroom = np.minimum(127 - out[:-1, -1], 128 + out[:-1, -1])
    out[:-1, -1] += np.clip(adjustment, -headroom, headroom)
    out[-1, :-1] = out[:-1, -1]
    return out


def run():
    data = json.loads((ROOT / "review.json").read_text())
    if data["rounds"] != 10:
        raise ValueError("need full readouts")
    frequencies = {
        (r["index"], r["level"]): np.array(r["frequency"]) for r in data["cases"]
    }
    with np.load(FRESH) as z:
        givens = {int(j): g for j, g in zip(z["indices"], z["given"], strict=True)}
    jobs = []
    for slot in SLOTS:
        base, m = read(slot)
        for b in base["blocks"]:
            i = b["index"]
            sl = slice(b["start"], b["stop"])
            given = givens[i]
            fixed = clues(given, 9)
            free = fixed < 0
            for level in (None, *LEVELS):
                z = m[sl, sl]
                if level is not None:
                    z = apply_feedback(z, frequencies[i, level].ravel()[free])
                for chains, sweeps in ((20, 800), (80, 3200)):
                    jobs.append((i, given, z, b["scale"], level, chains, sweeps))

    def trial(job):
        i, given, m, scale, level, chains, sweeps = job
        seed = 900000 + i
        init = np.random.default_rng(seed).integers(
            2, size=(chains, len(m) - 1), dtype=np.uint8
        )
        best = best_of_chains(from_int8(m), init, scale, seed, sweeps)
        bits = clues(given, 9)
        bits[bits < 0] = best
        return dict(
            index=i, source=level, chains=chains, sweeps=sweeps, **describe(bits, given)
        )

    kernel()
    with ThreadPoolExecutor(10) as pool:
        rows = list(pool.map(trial, jobs))
    for chains, sweeps in ((20, 800), (80, 3200)):
        archived = json.loads(
            (TEN.parent / f"independent1000-{chains}x{sweeps}.json").read_text()
        )
        by_id = {r["index"]: r["int8"] for r in archived["cases"]}
        for r in rows:
            if r["source"] is None and r["chains"] == chains:
                assert r["active"] == by_id[r["index"]]["active"]
        counts = [
            sum(
                r["valid"]
                for r in rows
                if r["source"] == level and r["chains"] == chains
            )
            for level in (None, *LEVELS)
        ]
        print(chains, counts)
    write_json(ROOT / "local-feedback.json", rows)


if __name__ == "__main__":
    run()

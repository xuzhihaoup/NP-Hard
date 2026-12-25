"""Readout audit and three statistics for the continuous BM perturbation trial."""

import argparse
from collections import defaultdict
import json

import numpy as np

from bit_device_review import decode
from continuous_eval import (
    FRESH,
    clues,
    describe,
    fingerprint,
    from_int8,
    load_poly,
    occupancy,
)
from continuous_noise import (
    ROOT,
    LEVELS,
    REPEATS,
    TEN,
    load_jobs,
    matrix_for,
    read,
    write_json,
    sha,
)
from continuous_ten import MODEL
from cases import judge
from hardware_review import costs


def raw(job):
    folder = ROOT / job["key"]
    with np.load(folder / "raw.npz", allow_pickle=False) as f:
        spins = f["spins"]
        record = json.loads(f["record"].item())
    if (
        record["task_name"] != job["task_name"]
        or record["task_mode"] != "optimization"
        or record["matrix_sha256"] != job["sha"]
        or record["result_sha256"] != sha(spins)
        or record["returned_shape"] != list(spins.shape)
        or not len(spins)
        or spins.shape[1] != job["width"]
        or not np.isin(spins, [-1, 1]).all()
    ):
        raise ValueError(f"unverified readout {job['key']}")
    return record, spins


def vote(trials):
    # Each independent submission gets equal total weight, even if row counts vary.
    # Each 1 contributes, including duplicates and multiple selections in one cell.
    freq = np.mean([x.reshape(len(x), -1, 9).mean(axis=0) for x in trials], axis=0)
    maximum = freq.max(1, keepdims=True)
    top = np.isclose(freq, maximum, atol=1e-12, rtol=0)
    winner = top.argmax(1)  # deterministic smallest digit in a tie
    winner[maximum[:, 0] == 0] = -1  # never guess if no candidate was activated
    return freq, winner, top.sum(1)


def score_pool(records, given, poly, unit):
    trials = [q["bits"] for q in records]
    freq, winner, counts = vote(trials)
    bits = np.vstack(trials)
    e = np.concatenate([q["original"] for q in records])
    ef = poly.score(bits) / unit
    raw_k = int(e.argmin())
    float_k = int(ef.argmin())
    valid = np.array([describe(x, given)["valid"] for x in bits])
    origins = [(r["repeat"], k) for r in records for k in range(len(r["bits"]))]
    unique, mults = np.unique(bits, axis=0, return_counts=True)
    trial_hits = [
        bool(valid[np.array([k == r["repeat"] for k, _ in origins])].any())
        for r in records
    ]
    report = dict(
        raw_rows=len(bits),
        legal_rows=int(valid.sum()),
        distinct=len(unique),
        effective_states=float(len(bits) ** 2 / (mults @ mults)),
        hit_submissions=sum(trial_hits),
        int_valid=bool(valid[raw_k]),
        float_valid=bool(valid[float_k]),
        vote_valid=judge(winner, given, 9),
        vote=winner.tolist(),
        vote_ties=int(((counts > 1) & (winner >= 0)).sum()),
        abstain=int((winner < 0).sum()),
        int_pick=origins[raw_k],
        float_pick=origins[float_k],
        int_bits=np.flatnonzero(bits[raw_k]).tolist(),
        float_bits=np.flatnonzero(bits[float_k]).tolist(),
        min_original=int(e[raw_k]),
        float_min=float(ef[float_k]),
        first_hit=next(
            (r["repeat"] for r, h in zip(records, trial_hits, strict=True) if h), None
        ),
        origin_minima=[int(r["original"].min()) for r in records],
        original_scores=[r["original"].tolist() for r in records],
        noisy_scores=[r["noisy"].tolist() for r in records],
        frequency=freq.tolist(),
    )
    return report


def collect(jobs, boards, poly, unit):
    pools = defaultdict(list)
    seconds = []
    for j in jobs:
        plan, m = read(j["slot"])
        perturbed = matrix_for(j)
        with np.load(ROOT / j["key"] / "input.npz") as z:
            np.testing.assert_array_equal(z["matrix"], perturbed)
        meta, spins = raw(j)
        seconds.append(meta["received"] - meta["started"])
        packed = np.zeros(len(spins), dtype=np.int64)
        for block in plan["blocks"]:
            index = block["index"]
            given = boards[index]
            assert block["given_sha"] == sha(given)
            sl = slice(block["start"], block["stop"])
            z = spins[:, sl]
            bits, _, _ = decode(z, given)
            free = clues(given, 9) < 0
            original = costs(z, m[sl, sl])
            noisy = costs(z, perturbed[sl, sl])
            # Check both integer score conventions, including the reference gauge.
            np.testing.assert_array_equal(
                original, from_int8(m[sl, sl]).score(bits[:, free])
            )
            np.testing.assert_array_equal(
                noisy, from_int8(perturbed[sl, sl]).score(bits[:, free])
            )
            delta = (perturbed[sl, sl] - m[sl, sl])[:-1, -1].astype(np.int64)
            np.testing.assert_array_equal(
                noisy - original, -2 * z[:, -1] * (z[:, :-1] @ delta)
            )
            packed += noisy
            pools[index, j["level"]].append(
                dict(repeat=j["repeat"], bits=bits, original=original, noisy=noisy)
            )
        np.testing.assert_array_equal(packed, costs(spins, perturbed))
    scores = []
    for (i, a), records in sorted(pools.items()):
        records.sort(key=lambda r: r["repeat"])
        assert [r["repeat"] for r in records] == list(range(1, len(records) + 1))
        scores.append(
            dict(index=i, level=a, **score_pool(records, boards[i], poly, unit))
        )
    return scores, seconds


def summarize(rows):
    keys = [
        "int_valid",
        "float_valid",
        "vote_valid",
        "raw_rows",
        "legal_rows",
        "distinct",
        "hit_submissions",
        "unseen",
        "unseen_puzzles",
        "vote_correct_free",
        "abstain",
        "vote_ties",
        "free",
    ]
    stats = {k: sum(int(r[k]) for r in rows) for k in keys}
    stats.update(
        any_legal=sum(r["legal_rows"] > 0 for r in rows),
        ids=[r["index"] for r in rows if r["int_valid"]],
        vote_ids=[r["index"] for r in rows if r["vote_valid"]],
        mean_gap=float(np.mean([r["gap"] for r in rows])),
        mean_effective=float(np.mean([r["effective_states"] for r in rows])),
    )
    return stats


def review(partial=False):
    jobs = load_jobs()
    completed = 0
    for rep in range(1, REPEATS + 1):
        if not all(
            (ROOT / j["key"] / "raw.npz").exists() for j in jobs if j["repeat"] == rep
        ):
            break
        completed = rep
    if not completed or (not partial and completed != REPEATS):
        raise RuntimeError(f"only {completed} complete rounds")
    jobs = [j for j in jobs if j["repeat"] <= completed]
    assert len(jobs) == 15 * completed and all(
        j["checkpoint"] == fingerprint(MODEL / "model.pt") for j in jobs
    )
    with np.load(FRESH) as f:
        given = dict(zip(f["indices"].tolist(), f["given"], strict=True))
    _, poly, unit = load_poly(MODEL)
    rows, times = collect(jobs, given, poly, unit)
    # Votes and candidate ordering above are frozen before opening answer labels.
    with np.load(FRESH) as f:
        answers = dict(zip(f["indices"].tolist(), f["answers"], strict=True))
    opt = {v["index"]: v for v in json.loads((TEN / "offline-optima.json").read_text())}
    assert len(rows) == 30
    for r in rows:
        i = r["index"]
        ref = answers[i]
        assert judge(ref, given[i], 9)
        f = np.array(r["frequency"])
        r["free"] = int((given[i] < 0).sum())
        r["unseen"] = int((f[np.arange(81), ref] == 0).sum())
        r["unseen_puzzles"] = int(r["unseen"] > 0)
        r["vote_correct_free"] = int(
            ((np.array(r["vote"]) == ref) & (given[i] < 0)).sum()
        )
        r["gap"] = r["min_original"] - opt[i]["minimum"]
        r["float_gap"] = r["float_min"] - float(poly.score(occupancy(ref, 9))[0] / unit)
        assert r["gap"] >= 0 and r["float_gap"] >= -1e-7
    summary = {a: summarize([r for r in rows if r["level"] == a]) for a in LEVELS}
    result = dict(
        rounds=completed,
        tasks=len(jobs),
        rows=sum(r["raw_rows"] for r in rows) // 2,
        median_seconds=float(np.median(times)),
        summary=summary,
        cases=rows,
    )
    write_json(
        ROOT / ("review.json" if completed == REPEATS else "partial.json"), result
    )
    print("complete rounds", completed)
    for a, t in summary.items():
        print(
            a,
            {
                k: t[k]
                for k in (
                    "int_valid",
                    "float_valid",
                    "vote_valid",
                    "legal_rows",
                    "distinct",
                    "unseen",
                    "ids",
                )
            },
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    review(p.parse_args().partial)

"""Offline task-level stability audit. Never calls the SDK or chooses a row by validity."""

import argparse
import csv
from itertools import combinations
import json
import math
import numpy as np

from stability import COUNTS, MATRIX_SHA, OUT, frozen, jobs, sha
from signed_review import decode, score_block


def hit_probability(n, legal, draws=100):
    """Uniform subset of these n stored rows, without replacement; no iid assumption."""
    if not 0 <= legal <= n or draws < 1:
        raise ValueError("bad row count")
    if n < draws:
        return None
    return 1 - math.comb(n - legal, draws) / math.comb(n, draws)


def tv(p, q):
    return float(np.abs(p - q).sum() / 2)


def queen_histogram(counts):
    if not len(counts):
        raise ValueError("no aligned rows")
    return np.bincount(counts, minlength=901) / len(counts)


def readout(job, plan, matrix):
    folder = OUT / job["name"]
    with np.load(folder / "raw.npz", allow_pickle=False) as z:
        spins = z["spins"]
        meta = json.loads(z["record"].item())
    if (
        any(meta[k] != v for k, v in job.items())
        or meta["task_name"] != job["name"]
        or meta["task_mode"] != "sampling"
        or meta["matrix_sha256"] != MATRIX_SHA
        or meta["result_sha256"] != sha(spins)
        or meta["submitted_spins"] != 901
        or meta["requested_device_profile"] != "spqc-1000"
        or list(spins.shape) != meta["returned_shape"]
        or spins.ndim != 2
        or spins.shape[1] != 901
        or len(spins) == 0
        or not np.isin(spins, [-1, 1]).all()
    ):
        raise ValueError(f"wrong result for {job['name']}")
    block = plan["blocks"][0]
    # Cross-check integer energy by matrix and upper-triangle forms. Pick the first
    # minimum before the standalone validator counts legal solutions.
    verdict = score_block("queens", spins, matrix, block)
    x, aligned, _, _, _ = decode("queens", spins, block)
    boards = x[aligned]
    n = len(spins)
    if not len(boards):
        raise ValueError(f"No aligned spins for {job['name']}")
    counts = boards.sum(1)
    hist = queen_histogram(counts)
    # The exact integer encoding assigns unit -1 for one additional queen, +2
    # for an attack. Judge and integer minimum are independently checked above.
    pack = np.packbits(boards, axis=1)
    _, mult = np.unique(pack, axis=0, return_counts=True)
    distinct = len(mult)
    legal = verdict["legal"]
    out = dict(
        **job,
        started=meta["started"],
        finished=meta["finished"],
        returned=n,
        aligned=int(aligned.sum()),
        cache=meta["checkpoint_preexisting"],
        wall_seconds=meta["wall_seconds"],
        result_sha256=meta["result_sha256"],
        legal=legal,
        legal_rate=legal / n,
        distinct_legal=verdict["distinct_valid"],
        hit=int(verdict["selected_valid"]),
        p_hit_uniform_100=hit_probability(n, legal),
        min_energy=verdict["energy"],
        gap=verdict["energy_above_min"],
        selected_queens=verdict.get("queen_count"),
        selected_conflicts=verdict["conflicts"],
        mean_queens=float(counts.mean()),
        median_queens=float(np.median(counts)),
        q25=float(np.quantile(counts, 0.25)),
        q75=float(np.quantile(counts, 0.75)),
        clues_only_rate=float(hist[3]),
        near_30_rate=float(hist[28:31].sum()),
        distinct=distinct,
        duplicate_rate=1 - distinct / len(boards),
        effective_states=float(len(boards) ** 2 / np.square(mult).sum()),
        count_hist={
            int(k): int(round(hist[k] * len(boards))) for k in np.flatnonzero(hist)
        },
    )
    (folder / "review.json").write_text(
        json.dumps(dict(metrics=out, selection=verdict), indent=2, allow_nan=False)
    )
    return out, hist, counts


def compare_batches(groups):
    """TV among queen-count distributions, plus a finite-sample random relabeling benchmark."""
    output = {}
    for size, group in groups.items():
        if not group:
            continue
        rows = [r for r, _, _ in group]
        pairs = list(combinations(group, 2))
        distances = [tv(a[1], b[1]) for a, b in pairs]
        # Baseline for two batches of the same size: pool, permute the membership
        # labels, and recompute TV. This is a descriptive diagnostic, not a p-value.
        rng = np.random.default_rng([20261222, size])
        noise = []
        for a, b in pairs:
            pool = np.concatenate([a[2], b[2]])
            na = len(a[2])
            for _ in range(200):
                rng.shuffle(pool)
                noise.append(tv(queen_histogram(pool[:na]), queen_histogram(pool[na:])))
        stats = dict(
            tasks=len(group),
            hits=sum(r["hit"] for r in rows),
            legal=sum(r["legal"] for r in rows),
            returned=sum(r["returned"] for r in rows),
            aligned=sum(r["aligned"] for r in rows),
            pooled_legal_rate=sum(r["legal"] for r in rows)
            / sum(r["returned"] for r in rows),
            pairwise_tv=float(np.mean(distances)) if pairs else None,
            permuted_tv=float(np.mean(noise)) if pairs else None,
        )
        for col in (
            "legal_rate",
            "median_queens",
            "clues_only_rate",
            "near_30_rate",
            "mean_queens",
            "duplicate_rate",
            "effective_states",
            "p_hit_uniform_100",
            "wall_seconds",
            "gap",
        ):
            data = [r[col] for r in rows if r[col] is not None]
            if data:
                stats[col] = dict(
                    mean=float(np.mean(data)),
                    median=float(np.median(data)),
                    min=min(data),
                    max=max(data),
                    sd=float(np.std(data, ddof=1)) if len(data) > 1 else None,
                )
        output[size] = stats
    return output


def review(partial=False):
    plan, matrix = frozen()
    manifest = json.loads((OUT / "plan.json").read_text())
    if manifest["jobs"] != jobs() or manifest["matrix_sha256"] != sha(matrix):
        raise ValueError("schedule or matrix changed")
    groups = {n: [] for n in COUNTS}
    rows = []
    for job in jobs():
        if partial and not (OUT / job["name"] / "raw.npz").is_file():
            continue
        item = readout(job, plan, matrix)
        groups[job["requested_rows"]].append(item)
        rows.append(item[0])
    summary = compare_batches(groups)
    for n, g in groups.items():
        print(n, [(r["legal"], r["median_queens"], r["gap"]) for r, _, _ in g])
    if len(rows) == 20:
        result = dict(
            matrix_sha256=sha(matrix),
            unique_results=len({r["result_sha256"] for r in rows}),
            cached=sum(int(r["cache"]) for r in rows),
            groups=summary,
            jobs=rows,
        )
        (OUT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        fields = [k for k in rows[0] if k != "count_hist"]
        with (OUT / "runs.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    return rows, summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--partial", action="store_true")
    review(cli.parse_args().partial)

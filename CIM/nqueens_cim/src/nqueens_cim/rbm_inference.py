"""全列码空间上的分块退火，固定线索的 0/1 位，按能量选择后再判题。"""

from __future__ import annotations

from collections import Counter
from functools import partial
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import torch

from .inference import sha256_file
from .multisize_inference import TEMPERATURES, puzzles
from .rbm import clue_bits, decode, float_params, sample_bits
from .rbm_training import load_model
from .training import _atomic_json, _atomic_torch_save


def classify(cols):
    n = len(cols)
    if (cols >= n).any():
        return "out_of_range"
    if len(np.unique(cols)) < n:
        return "duplicate_column"
    rows = np.arange(n)
    if len(np.unique(cols - rows)) < n or len(np.unique(cols + rows)) < n:
        return "diagonal"
    return "legal"


def anneal(params, n, clues, seed, chains=20, sweeps=100, encoding="binary"):
    """按链保留实际联合最低分；在同一轨迹上另记最优隐藏态和自由能重排。"""
    if min(chains, sweeps) <= 0:
        raise ValueError("chains and sweeps must be positive")
    w, b, c = params
    fixed, values = clue_bits(n, clues, encoding)
    free = ~fixed
    offset = values @ b
    c = c + values @ w
    w = w[free]
    b = b[free]
    rng = np.random.default_rng(seed)
    v = rng.integers(2, size=(chains, len(b))).astype(float)
    h = rng.integers(2, size=(chains, len(c))).astype(float)
    field = v @ w + c
    best_scores = np.full((3, chains), np.inf)
    best_bits = np.zeros((3, chains, len(b)), dtype=np.float64)
    best_hidden = h.copy()
    best_step = np.zeros(chains, dtype=int)
    # 初始状态和每个完整 sweep 的末状态都参与比较。
    for step in range(1 + len(TEMPERATURES) * sweeps):
        if step:
            temp = TEMPERATURES[(step - 1) // sweeps]
            h = sample_bits(field, rng, temp)
            v = sample_bits(h @ w.T + b, rng, temp)
            field = v @ w + c
        base = offset + v @ b
        scores = np.stack(
            (
                base + (field * h).sum(1),
                base + np.minimum(field, 0).sum(1),
                base - np.logaddexp(0.0, -field).sum(1),
            )
        )
        improved = scores < best_scores
        best_scores[improved] = scores[improved]
        best_bits[improved] = v[np.nonzero(improved)[1]]
        best_hidden[improved[0]] = h[improved[0]]
        best_step[improved[0]] = step
    restored = np.broadcast_to(values, (3, chains, len(values))).copy()
    restored[:, :, free] = best_bits
    full_w, full_b, full_c = params
    check = restored[0] @ full_b + ((restored[0] @ full_w + full_c) * best_hidden).sum(1)
    if not np.allclose(check, best_scores[0], rtol=0.0, atol=1e-8):
        raise RuntimeError("conditional and full joint energy disagree")
    return decode(restored, n, encoding), best_scores, best_step, best_hidden


def evaluate_case(case, *, params, n, chains, sweeps, encoding="binary"):
    start = time.perf_counter()
    cols, scores, steps, hidden = anneal(
        params, n, case["clues"], case["seed"], chains, sweeps, encoding
    )
    selected = scores.argmin(axis=1)
    elapsed = time.perf_counter() - start
    for cell in case["clues"]:
        row, col = divmod(cell, n)
        if not (cols[:, :, row] == col).all():
            raise RuntimeError("clamp failed")
    reasons = [classify(x) for x in cols[0]]
    winners = cols[np.arange(3), selected]
    j = int(selected[0])
    return dict(
        clues=case["clues"],
        seed=case["seed"],
        columns=winners[0].tolist(),
        hidden=hidden[j].astype(int).tolist(),
        energy=float(scores[0, j]),
        selected_chain=j,
        selected_sweep=int(steps[j]),
        outcome=reasons[j],
        valid=reasons[j] == "legal",
        first_valid=reasons[0] == "legal",
        chain_errors=dict(Counter(reasons)),
        any_valid="legal" in reasons,
        unique_legal=len({tuple(x) for x, reason in zip(cols[0], reasons) if reason == "legal"}),
        best_hidden_outcome=classify(winners[1]),
        free_energy_outcome=classify(winners[2]),
        seconds=elapsed,
    )


def summarize(records):
    table = {}
    for k in sorted({len(row["clues"]) for row in records}):
        rows = [row for row in records if len(row["clues"]) == k]
        table[str(k)] = dict(
            total=len(rows),
            solved=sum(r["valid"] for r in rows),
            first_solved=sum(r["first_valid"] for r in rows),
            any_solved=sum(r["any_valid"] for r in rows),
            best_hidden_solved=sum(r["best_hidden_outcome"] == "legal" for r in rows),
            free_energy_solved=sum(r["free_energy_outcome"] == "legal" for r in rows),
            mean_unique_legal=float(np.mean([r["unique_legal"] for r in rows])),
            outcomes=dict(Counter(r["outcome"] for r in rows)),
        )
    macro = np.mean([table[k]["solved"] / table[k]["total"] for k in ("1", "2", "3")])
    return dict(
        by_clues=table,
        macro_1_to_3=float(macro),
        total=len(records),
        solved=sum(r["valid"] for r in records),
        outcomes=dict(Counter(r["outcome"] for r in records)),
    )


def suite(n, count, trials, seed, validation):
    cases = puzzles(n, limit=count, empty_trials=trials, seed=seed, validation=validation)
    return dict(n=n, validation=validation, puzzle_seed=seed, cases=cases)


def evaluate(checkpoint: Path, case_list, folder: Path, *, chains, sweeps, workers):
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "puzzles.json"
    if manifest.exists() and json.loads(manifest.read_text()) != case_list:
        raise ValueError("puzzle set changed, use another output")
    if not manifest.exists():
        _atomic_json(case_list, manifest)
    n = case_list["n"]
    target = folder / "results.json"
    protocol = dict(
        checkpoint_sha256=sha256_file(checkpoint),
        puzzle_sha256=sha256_file(manifest),
        chains=chains,
        sweeps=sweeps,
        schedule=list(TEMPERATURES),
    )
    if target.exists():
        cached = json.loads(target.read_text())
        if cached["protocol"] != protocol:
            raise ValueError("checkpoint or evaluation budget changed")
        return cached["summary"]
    model, config, step = load_model(checkpoint)
    with torch.no_grad():
        params = float_params(model(n))
    solve = partial(
        evaluate_case, params=params, n=n, chains=chains, sweeps=sweeps, encoding=config.encoding
    )
    cases = case_list["cases"]
    if workers > 1:
        with multiprocessing.Pool(min(len(cases), workers)) as pool:
            records = pool.map(solve, cases)
    else:
        records = list(map(solve, cases))
    summary = summarize(records)
    _atomic_json(
        dict(
            n=n,
            step=step,
            train_sizes=config.sizes,
            variant=config.variant,
            encoding=config.encoding,
            seed=config.seed,
            protocol=protocol,
            summary=summary,
            records=records,
        ),
        target,
    )
    print(f"N={n} step={step} {summary['solved']}/{len(records)} {summary['outcomes']}", flush=True)
    return summary


def select(run: Path, output: Path, *, count=20, seed=20261217, **budget):
    cases = suite(10, count, 0, seed, True)
    scores = {}
    paths = sorted(run.glob("step_*.pt"))
    if not paths or not (run / "model.pt").is_file():
        raise ValueError("expected a completed run")
    for path in paths:
        _, config, step = load_model(path)
        if 10 in config.sizes:
            raise ValueError("N=10 validation overlaps training")
        scores[step] = evaluate(path, cases, output / path.stem, **budget)
    best = max(scores, key=lambda step: (scores[step]["macro_1_to_3"], -step))
    payload = torch.load(run / f"step_{best:04d}.pt", map_location="cpu", weights_only=True)
    _atomic_torch_save(payload, output / "best.pt")
    _atomic_json(dict(best_step=best, scores=scores), output / "selection.json")
    print(f"selected {best}", flush=True)

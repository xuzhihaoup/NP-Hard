"""Offline replay only. Integer-energy ranking precedes domain checks and scoring."""

import argparse
import json
import numpy as np
from hardware import (
    ROOT,
    MODES,
    TASKS,
    ONEHOT,
    compile_onehot,
    instances,
    read,
    sha,
    task_name,
)
from audit import compile_check
from cases import CONFIRM, judge, peers
from train import OUT


def costs(rows, matrix):
    # float64 GEMM is exact for sums of these small integers. Never accumulate in int8.
    s = rows.astype(np.float64)
    return -np.sum((s @ matrix) * s, axis=1).astype(np.int64)


def encode(x, fixed, d, *, onehot=False):
    first = 0 if onehot else 1
    bits = np.eye(d, dtype=int)[x[fixed < 0], first:].reshape(-1)
    return np.r_[2 * bits - 1, [1] * 4]


def decode(rows, fixed, d, *, onehot=False):
    refs = rows[:, -4:]
    aligned = (refs == refs[:, :1]).all(1)
    first = 0 if onehot else 1
    width = d - first
    bits = ((rows[:, :-4] * refs[:, :1] + 1) // 2).reshape(
        len(rows), int((fixed < 0).sum()), width
    )
    active = bits.sum(2)
    invalid = ((active != 1) if onehot else (active > 1)).sum(1)
    good = aligned & (invalid == 0)
    x = np.broadcast_to(fixed, (len(rows), len(fixed))).copy()
    # An unselected block denotes zero only in the compact encoding.
    x[:, fixed < 0] = -1
    if good.any():
        x[np.ix_(good, fixed < 0)] = bits[good] @ np.arange(first, d)
    return x, aligned, invalid, good


def conflicts(task, pairs, x):
    if task == "color":
        i, j = pairs.T
    else:
        i, j = pairs[peers(9)].T
    return (x[:, i] == x[:, j]).sum(1)


def onehot_neighborhood(x, fixed, matrix):
    """Post-hoc diagnostics on a complete assignment. Never alter the selected row."""
    free = np.flatnonzero(fixed < 0)
    d = 9
    if np.any((x < 0) | (x >= d)) or np.any((fixed >= 0) & (x != fixed)):
        raise ValueError("expected a fully decoded Sudoku board matching the clues")
    s = encode(x, fixed, d, onehot=True)
    flip_delta = 4 * s * (matrix @ s)
    alternatives = np.repeat(x[None], len(free) * (d - 1), axis=0)
    for j, i in enumerate(free):
        alternatives[j * (d - 1) : (j + 1) * (d - 1), i] = np.delete(np.arange(d), x[i])
    bits = np.eye(d, dtype=int)[alternatives[:, free]].reshape(len(alternatives), -1)
    spins = np.column_stack([2 * bits - 1, np.ones((len(bits), 4), dtype=int)])
    diff = costs(spins, matrix) - costs(s[None], matrix)[0]
    return dict(
        min_single_spin_delta=int(flip_delta.min()),
        digit_changes=len(diff),
        lower=int((diff < 0).sum()),
        tied=int((diff == 0).sum()),
        min_digit_delta=int(diff.min()),
    )


def reference(task, name):
    if task in ("sudoku", ONEHOT):
        with np.load(CONFIRM) as z:
            return z["answers"][
                np.flatnonzero(z["indices"] == int(name.split("-")[1]))[0]
            ]
    # Stored local annealing result, used solely as an energy witness.
    path = OUT / "budget498-s3200-c5-20-80.json"
    if not path.exists():
        return None
    return next(
        np.array(r["solution"])
        for r in json.loads(path.read_text())
        if r["model"] == "graph-17"
        and r["task"] == "standard"
        and r["degree"] == 5
        and r["id"] == 0
        and r["chains"] == 80
    )


def summarize(task, info, matrix, rows, problem):
    name, pairs, k, fixed, ckpt = problem
    d = k.shape[1]
    if (
        name != info["name"]
        or ckpt != info["checkpoint_sha256"]
        or sha(matrix) != info["matrix_sha256"]
    ):
        raise ValueError("wrong block or weights")
    onehot = task == ONEHOT
    if onehot:
        _, expected = compile_onehot(pairs, k, fixed)
    else:
        _, expected = compile_check(pairs, k, fixed, export=True)
    if not np.array_equal(expected, matrix):
        raise ValueError("matrix differs from weights")
    scores = costs(rows, matrix)
    pick = int(scores.argmin())
    s = rows[pick].astype(np.int64)
    if -s @ matrix @ s != scores[pick]:
        raise ArithmeticError("energy mismatch")
    decoded, aligned, invalid, good = decode(rows, fixed, d, onehot=onehot)
    errs = np.full(len(rows), -1)
    errs[good] = conflicts(task, pairs, decoded[good])
    legal = good & (errs == 0)
    if task in ("sudoku", ONEHOT):
        for i in np.flatnonzero(good):
            if judge(decoded[i], fixed, 9) != legal[i]:
                raise ValueError("inconsistent Sudoku checks")
    result = dict(
        name=name,
        returned=len(rows),
        aligned=int(aligned.sum()),
        decodable=int(good.sum()),
        legal=int(legal.sum()),
        distinct_legal=len(np.unique(decoded[legal], axis=0)),
        distinct_decoded=len(np.unique(decoded[good], axis=0)),
        minimum_conflicts=int(errs[good].min()) if good.any() else None,
        selected_row=pick,
        selected_energy=int(scores[pick]),
        ties=int((scores == scores[pick]).sum()),
        selected_aligned=bool(aligned[pick]),
        selected_bad_codes=int(invalid[pick]) if aligned[pick] else None,
        selected_conflicts=int(errs[pick]) if good[pick] else None,
        selected_valid=bool(legal[pick]),
        selected_assignment=decoded[pick].tolist() if good[pick] else None,
    )
    if onehot:
        bits = (rows[:, :-4] == rows[:, -1:]).reshape(len(rows), -1, d)
        active = bits.sum(2)
        result.update(
            rows_with_missing=int((aligned & (active == 0).any(1)).sum()),
            rows_with_multiple=int((aligned & (active > 1).any(1)).sum()),
            selected_missing=int((active[pick] == 0).sum()) if aligned[pick] else None,
            selected_multiple=int((active[pick] > 1).sum()) if aligned[pick] else None,
            minimum_bad_codes=int(invalid[aligned].min()) if aligned.any() else None,
            best_decodable_energy=int(scores[good].min()) if good.any() else None,
        )
    ref = reference(task, name)
    if ref is not None:
        if conflicts(task, pairs, ref[None])[0] or np.any(
            (fixed >= 0) & (ref != fixed)
        ):
            raise ValueError("bad local reference")
        witness = encode(ref, fixed, d, onehot=onehot)
        result["reference_integer_energy"] = int(costs(witness[None], matrix)[0])
        result["gap_to_reference"] = (
            int(scores[pick]) - result["reference_integer_energy"]
        )
        if task in ("sudoku", ONEHOT):
            result["reference_matches"] = int(np.sum((decoded == ref).all(1)))
        if onehot and aligned[pick]:
            result["reference_neighborhood"] = onehot_neighborhood(ref, fixed, matrix)
            if good[pick]:
                result["selected_neighborhood"] = onehot_neighborhood(
                    decoded[pick], fixed, matrix
                )
            # Diagnostic only. A missing or multi-selected site is unknown,
            # never coerced to digit 1 and never counted as a complete solution.
            partial = fixed.copy()
            partial[fixed < 0] = np.where(active[pick] == 1, bits[pick].argmax(1), -1)
            i, j = pairs[peers(d)].T
            repeated = (partial[i] >= 0) & (partial[i] == partial[j])
            result.update(
                selected_partial_assignment=partial.tolist(),
                selected_filled_mismatches=int(
                    np.sum((partial >= 0) & (partial != ref))
                ),
                selected_conflicting_pairs=np.column_stack(
                    (i[repeated], j[repeated])
                ).tolist(),
                closest_decodable_mismatches=int((decoded[good] != ref).sum(1).min())
                if good.any()
                else None,
            )
    return result


def review(task, mode):
    plan, matrix = read(task)
    folder = ROOT / task / mode
    with np.load(folder / "raw.npz", allow_pickle=False) as z:
        rows = z["spins"]
        meta = json.loads(z["record"].item())
    if (
        meta["task_name"] != task_name(task, mode, matrix)
        or meta["task_mode"] != mode
        or meta["matrix_sha256"] != sha(matrix)
        or meta["result_sha256"] != sha(rows)
        or rows.shape[1] != len(matrix)
        or not np.isin(rows, [-1, 1]).all()
    ):
        raise ValueError("result identity or spin domain mismatch")
    blocks = []
    for info, problem in zip(plan["blocks"], instances(task), strict=True):
        region = slice(info["start"], info["stop"])
        blocks.append(
            summarize(task, info, matrix[region, region], rows[:, region], problem)
        )
    info = dict(
        task=task,
        mode=mode,
        task_name=meta["task_name"],
        matrix_sha256=sha(matrix),
        result_sha256=sha(rows),
        checkpoint_preexisting=meta["checkpoint_preexisting"],
        wall_seconds=meta["wall_seconds"],
        rows=len(rows),
        spins=len(matrix),
        blocks=blocks,
    )
    (folder / "review.json").write_text(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--partial", action="store_true")
    cli.add_argument(
        "--onehot",
        action="store_true",
        help="review only the two full one-hot Sudoku runs",
    )
    opt = cli.parse_args()
    for task in (ONEHOT,) if opt.onehot else TASKS:
        for mode in MODES:
            if opt.partial and not (ROOT / task / mode / "raw.npz").exists():
                continue
            record = review(task, mode)
            print(
                task,
                mode,
                round(record["wall_seconds"], 2),
                "seconds",
                "preexisting",
                record["checkpoint_preexisting"],
            )
            for result in record["blocks"]:
                print({k: v for k, v in result.items() if k != "selected_assignment"})

"""Read-only scoring of Kaiwu outputs, one independent minimum per puzzle block."""

import argparse
import json
from math import comb
import numpy as np

from bit_device_review import decode
from cases import judge, peers
from continuous_eval import FRESH, clues, from_int8, load_poly, occupancy
from continuous_ten import (
    ROOT,
    MODEL,
    SAMPLE_ROOT,
    SAMPLE_ROWS,
    location,
    prepare,
    read,
    task_inputs,
)
from hardware import sha
from hardware_review import costs


def selected(board_bits):
    a, b = np.triu_indices(81, 1)
    peer = peers(9)
    digits = [(np.flatnonzero(x) + 1).tolist() for x in board_bits.reshape(81, 9)]
    clashes = []
    for u, v in zip(a[peer], b[peer], strict=True):
        for d in sorted(set(digits[u]) & set(digits[v])):
            clashes.append([int(u), int(v), d])
    return digits, clashes


def subset_hit_probability(total, hits, draws):
    """Uniform subset of a recorded batch only, without replacement."""
    if not (0 <= hits <= total and 1 <= draws <= total):
        raise ValueError("invalid subset")
    return 1 - comb(total - hits, draws) / comb(total, draws)


def choose_row(rows, matrix, given, *, float_model=None):
    """Choose strictly by integer energy, with file order as tie breaker."""
    energy = costs(rows, matrix)
    k = int(energy.argmin())
    bits, boards, counts = decode(rows, given)
    free = clues(given, 9) < 0
    inv = from_int8(matrix)
    np.testing.assert_array_equal(inv.score(bits[:, free]), energy)
    assert np.all(boards[:, given >= 0] == given[given >= 0])
    legal = [judge(y, given, 9) for y in boards]
    digits, clashes = selected(bits[k])
    assert legal[k] == (not clashes and all(len(d) == 1 for d in digits))
    x = rows[k].astype(np.int64)
    delta = 4 * x * (matrix @ x)
    flipped = np.tile(x, (len(x), 1))
    flipped[np.diag_indices(len(x))] *= -1
    np.testing.assert_array_equal(costs(flipped, matrix) - energy[k], delta)
    result = dict(
        returned=len(rows),
        selected_row=k,
        tied_minima=int((energy == energy[k]).sum()),
        energy=int(energy[k]),
        energies=energy.tolist(),
        valid=legal[k],
        valid_rows=int(sum(legal)),
        distinct=len(np.unique(bits, axis=0)),
        missing=np.flatnonzero(counts[k] == 0).tolist(),
        multi=np.flatnonzero(counts[k] > 1).tolist(),
        digits=digits,
        givens=np.flatnonzero(given >= 0).tolist(),
        conflicts=clashes,
        min_flip=int(delta[:-1].min()),
        downhill=int((delta[:-1] < 0).sum()),
        flat=int((delta[:-1] == 0).sum()),
    )
    if float_model is not None:
        from continuous_noise_review import vote

        # Compare two additional rules on the same unmodified readouts.
        # Float scoring uses small batches to avoid allocating a full edge tensor.
        scores = np.concatenate(
            [float_model.score(bits[j : j + 128]) for j in range(0, len(bits), 128)]
        )
        float_k = int(scores.argmin())
        freq, winner, ties = vote([bits])
        result.update(
            float_pick=float_k,
            float_valid=legal[float_k],
            vote_valid=judge(winner, given, 9),
            vote=winner.tolist(),
            vote_ties=int(((ties > 1) & (winner >= 0)).sum()),
            never_filled=int((freq.max(1) == 0).sum()),
            onehot_rows=int((counts == 1).all(1).sum()),
            ties_legal=int(np.count_nonzero(np.asarray(legal) & (energy == energy[k]))),
            subset_hits={
                str(n): subset_hit_probability(len(rows), sum(legal), n)
                for n in (10, 100, 500, 1000, 2000)
                if n <= len(rows)
            },
        )
    return result, bits[k]


def evaluate(sampling=False):
    _, poly, unit = load_poly(MODEL)
    scored = []
    runtimes = []
    with np.load(FRESH) as ds:
        given = {int(i): g for i, g in zip(ds["indices"], ds["given"], strict=True)}
    for slot, rebuilt, expected in prepare():
        folder, plan, m = task_inputs(slot, sampling)
        assert read(slot)[0] == rebuilt and np.array_equal(expected, m)
        assert json.loads((folder / "plan.json").read_text()) == plan
        with np.load(folder / "raw.npz", allow_pickle=False) as z:
            rows = z["spins"]
            meta = json.loads(z["record"].item())
        if (
            meta["task_name"] != plan["task_name"]
            or meta["task_mode"] != plan["mode"]
            or meta["matrix_sha256"] != sha(m)
            or meta["result_sha256"] != sha(rows)
            or list(rows.shape) != meta["returned_shape"]
            or rows.shape[1] != len(m)
            or not len(rows)
            or not np.isin(rows, [-1, 1]).all()
            or (
                sampling
                and (
                    meta.get("requested_rows") != SAMPLE_ROWS
                    or meta.get("requested_device_profile") != "spqc-1000"
                    or meta.get("checkpoint_preexisting", False)
                )
            )
        ):
            raise ValueError(f"unverified readout at {slot}")
        total = np.zeros(len(rows), dtype=np.int64)
        runtimes.append(
            dict(
                slot=slot,
                name=plan["task_name"],
                spins=len(m),
                rows=len(rows),
                seconds=meta.get("wall_seconds"),
            )
        )
        for b in plan["blocks"]:
            i = b["index"]
            sl = slice(b["start"], b["stop"])
            assert sha(m[sl, sl]) == b["sha"] and sha(given[i]) == b["given_sha"]
            rec, bits = choose_row(
                rows[:, sl], m[sl, sl], given[i], float_model=poly if sampling else None
            )
            if sampling:
                # Keep the trial's activation support without reading any labels.
                gauge = rows[:, sl]
                active = (gauge[:, :-1] == gauge[:, [-1]]).any(axis=0)
                rec["ever_active"] = np.flatnonzero(active).tolist()
            total += rec["energies"]
            rec.update(
                index=i,
                slot=slot,
                clues=b["clues"],
                float_energy=float(poly.score(bits)[0] / unit),
            )
            scored.append((rec, bits, m[sl, sl], b))
        np.testing.assert_array_equal(costs(rows, m), total)
    assert len({r["index"] for r, *_ in scored}) == 10
    # Selection above does not see the answers, local trajectories or optimal states.
    with np.load(FRESH) as ds:
        answer = {int(i): a for i, a in zip(ds["indices"], ds["answers"], strict=True)}
    baseline = {}
    for budget in ("20x800", "80x3200"):
        data = json.loads((ROOT.parent / f"independent1000-{budget}.json").read_text())
        assert data["config"]["checkpoint"] == plan["checkpoint"]
        assert data["config"]["dataset"] == plan["data_sha"]
        baseline[budget] = {r["index"]: r for r in data["cases"]}
    for r, bits, m, b in scored:
        i = r["index"]
        correct = occupancy(answer[i], 9)[0].astype(int)
        if sampling:
            free = clues(given[i], 9) < 0
            target = np.flatnonzero(correct[free])
            r["unsupported_answer_digits"] = int(
                len(np.setdiff1d(target, r["ever_active"]))
            )
        s = np.r_[2 * correct[clues(given[i], 9) < 0] - 1, 1]
        e_ref = int(-s @ m @ s)
        r.update(
            reference=e_ref,
            matched=bool(np.array_equal(bits, correct)),
            float_gap=r["float_energy"] - float(poly.score(correct)[0] / unit),
        )
        r["local"] = {}
        for budget, cases in baseline.items():
            case = cases[i]
            assert case["answer_raw"] == e_ref and np.isclose(case["scale"], b["scale"])
            r["local"][budget] = {k: case[k]["valid"] for k in ("float", "int8")}
        path = location(r["slot"]) / f"optimum-{i}.json"
        if path.exists():
            cert = json.loads(path.read_text())
            assert cert["sha"] == sha(m) and cert["reference"] == e_ref
            assert abs(cert["minimum"] - cert["lower_bound"]) < 1e-5
            r.update(minimum=cert["minimum"], gap=r["energy"] - cert["minimum"])
            assert min(r["energies"]) >= cert["minimum"]
        print(
            i,
            r["valid"],
            r["valid_rows"],
            r["distinct"],
            r["energy"],
            r.get("gap"),
            len(r["missing"]),
            len(r["multi"]),
            len(r["conflicts"]),
            r["min_flip"],
        )
    cases = [r for r, *_ in scored]
    summary = dict(
        solved=sum(r["valid"] for r in cases),
        any_valid=sum(r["valid_rows"] > 0 for r in cases),
        matched=sum(r["matched"] for r in cases),
        valid_rows=sum(r["valid_rows"] for r in cases),
        puzzle_rows=sum(r["returned"] for r in cases),
        physical_rows=sum(t["rows"] for t in runtimes),
        local={
            budget: {
                mode: sum(r["local"][budget][mode] for r in cases)
                for mode in ("float", "int8")
            }
            for budget in baseline
        },
    )
    if sampling:
        summary.update(
            float_solved=sum(r["float_valid"] for r in cases),
            vote_solved=sum(r["vote_valid"] for r in cases),
            onehot_rows=sum(r["onehot_rows"] for r in cases),
            unsupported_answer_digits=sum(
                r["unsupported_answer_digits"] for r in cases
            ),
            free_cells=sum(81 - r["clues"] for r in cases),
            distinct_boards=sum(r["distinct"] for r in cases),
            expected_any_valid={
                k: sum(r["subset_hits"][k] for r in cases)
                for k in cases[0]["subset_hits"]
                if all(k in r["subset_hits"] for r in cases)
            },
        )
    print(summary)
    output = dict(summary=summary, tasks=runtimes, cases=cases)
    out = SAMPLE_ROOT if sampling else ROOT
    (out / "review.json").write_text(json.dumps(output, indent=2))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sampling-2000", action="store_true")
    evaluate(parser.parse_args().sampling_2000)

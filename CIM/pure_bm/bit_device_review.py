"""Score every returned binary vector before judging Sudoku validity. No SDK calls."""

import argparse
import json
import numpy as np
from bit_device import MODEL, MODES, ROOT, name, prepare, read, sha
from bit_bm import load, occupancy, sudoku_layout
from bit_eval import clues
from cases import CONFIRM, judge, peers
from hardware_review import costs


def decode(spins, given):
    # Each block has its own reference. 00...0 is missing, not digit 1.
    fixed = clues(given, 9)
    if spins.shape[1] != int((fixed < 0).sum()) + 1:
        raise ValueError("unexpected number of free bits")
    y = np.tile(fixed, (len(spins), 1))
    y[:, fixed < 0] = spins[:, :-1] == spins[:, [-1]]
    bits = y.reshape(len(y), len(given), 9)
    counts = bits.sum(2)
    x = np.where(counts == 1, bits.argmax(2), -1)
    return y, x, counts


def score_block(rows, matrix, item, poly, unit, given, answer):
    if sha(matrix) != item["matrix_sha256"] or sha(given) != item["given_sha256"]:
        raise ValueError("instance mismatch")
    energies = costs(rows, matrix)
    chosen = int(energies.argmin())
    y, x, counts = decode(rows, given)
    normalized = energies / item["scale"] + item["offset"]
    # Independent check, including all rows with zero or multiple active bits.
    np.testing.assert_allclose(poly.score(y) / unit, normalized, atol=1e-7, rtol=0)
    valid_code = (counts == 1).all(1)
    legal = np.array([judge(board, given, 9) for board in x])
    if not judge(answer, given, 9):
        raise ValueError("invalid held-out solution")
    target = float(poly.score(occupancy(answer, 9))[0] / unit)
    lower = int(round(target))
    ref_integer = int(round((lower - item["offset"]) * item["scale"]))
    bits = occupancy(answer, 9)[0, clues(given, 9) < 0].astype(int)
    np.testing.assert_equal(costs(np.r_[bits * 2 - 1, 1][None], matrix)[0], ref_integer)
    np.testing.assert_array_equal(legal, energies == ref_integer)
    if np.any(energies < ref_integer):
        raise ValueError("readout beats certified minimum")
    row = x[chosen]
    i, j = np.column_stack(np.triu_indices(81, 1))[peers(9)].T
    repeat = (row[i] >= 0) & (row[i] == row[j])
    s = rows[chosen].astype(np.int64)
    delta = 4 * s * (matrix @ s)
    neighbors = np.tile(s, (len(s), 1))
    neighbors[np.diag_indices(len(s))] *= -1
    np.testing.assert_array_equal(costs(neighbors, matrix) - energies[chosen], delta)
    fill_delta = delta[:-1].reshape(-1, 9)[counts[chosen, given < 0] == 0]
    missing = (counts == 0).sum(1)
    multi = (counts > 1).sum(1)
    return dict(
        name=item["name"],
        returned=len(rows),
        decoded=int(valid_code.sum()),
        missing_rows=int((missing > 0).sum()),
        median_missing=float(np.median(missing)),
        multiple_rows=int((multi > 0).sum()),
        legal=int(legal.sum()),
        distinct_legal=len(np.unique(x[legal], axis=0)),
        distinct_states=len(np.unique(y, axis=0)),
        selected_row=chosen,
        selected_energy=int(energies[chosen]),
        ties=int((energies == energies[chosen]).sum()),
        selected_energy_units=int(normalized[chosen]),
        reference_energy=ref_integer,
        gap_units=int(normalized[chosen]) - lower,
        selected_valid=bool(legal[chosen]),
        selected_missing=int(missing[chosen]),
        selected_multiple=int(multi[chosen]),
        filled_conflicts=int(repeat.sum()),
        selected_conflicting_pairs=np.column_stack((i[repeat], j[repeat])).tolist(),
        selected_partial_assignment=row.tolist(),
        selected_multiselect_cells=np.flatnonzero(counts[chosen] > 1).tolist(),
        wrong_filled=int(((row >= 0) & (row != answer)).sum()),
        matches_reference=bool(np.array_equal(row, answer)),
        min_data_spin_delta=int(delta[:-1].min()),
        min_fill_delta=int(fill_delta.min()) if fill_delta.size else None,
        reference_delta=int(delta[-1]),
        downhill_bits=int((delta[:-1] < 0).sum()),
    )


def review(mode):
    plan, matrix = read()
    rebuilt, m = prepare()
    if plan != rebuilt or not np.array_equal(matrix, m):
        raise ValueError("matrix no longer matches the model")
    folder = ROOT / mode
    with np.load(folder / "raw.npz", allow_pickle=False) as z:
        rows = z["spins"]
        meta = json.loads(z["record"].item())
    if (
        meta["task_name"] != name(mode, matrix)
        or meta["matrix_sha256"] != sha(matrix)
        or meta["task_mode"] != mode
        or meta["result_sha256"] != sha(rows)
        or meta["requested_device_profile"] != "spqc-1000"
        or meta["requested_rows"]
        != (plan["sampling_rows"] if mode == "sampling" else None)
        or list(rows.shape) != meta["returned_shape"]
        or rows.shape[1] != len(matrix)
        or not len(rows)
        or not np.isin(rows, (-1, 1)).all()
    ):
        raise ValueError("unexpected response")
    poly = load(MODEL).build(sudoku_layout(9))
    result = dict(
        mode=mode,
        task=meta["task_name"],
        matrix_sha256=sha(matrix),
        result_sha256=sha(rows),
        cache=meta["checkpoint_preexisting"],
        rows=len(rows),
        seconds=meta["wall_seconds"],
        blocks=[],
    )
    with np.load(CONFIRM) as z:
        for item in plan["blocks"]:
            row = np.flatnonzero(z["indices"] == int(item["name"].split("-")[1])).item()
            r = slice(item["start"], item["stop"])
            block = score_block(
                rows[:, r],
                matrix[r, r],
                item,
                poly,
                plan["unit"],
                z["given"][row],
                z["answers"][row],
            )
            result["blocks"].append(block)
    (folder / "review.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(mode, len(rows), round(result["seconds"], 2), result["cache"])
    for b in result["blocks"]:
        print({k: v for k, v in b.items() if not isinstance(v, list)})
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--partial", action="store_true")
    cli.add_argument("--plot", action="store_true")
    args = cli.parse_args()
    for mode in MODES:
        if not args.partial or (ROOT / mode / "raw.npz").is_file():
            review(mode)
    if args.plot:
        from onehot_boards import plot

        plot(ROOT, "全二值 BM  /  9×9 数独真机推理")

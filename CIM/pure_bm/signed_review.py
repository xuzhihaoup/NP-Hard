"""Local replay of saved raw spin rows. No training, submission or repairs."""

import argparse
from functools import lru_cache
import json
import numpy as np
from signed_compile import Frozen
from train import planted
from signed_device import SPINS, MODES, request, read, sha, run_label
from hardware_review import costs
from cases import CONFIRM, judge, peers
from nqueens_cim.problem import conflict_counts, is_valid_board
from signed_audit import audit


def decode(task, spins, info):
    ref = spins[:, -4:]
    aligned = np.all(ref == ref[:, :1], axis=1)
    bits = (spins[:, :-4] == ref[:, :1]).astype(np.int64)
    missing = np.zeros(len(bits), dtype=int)
    extra = np.zeros_like(missing)
    if task == "queens":
        x = np.ones((len(bits), 900), dtype=np.int8)
        x[:, np.setdiff1d(np.arange(900), info["clues"])] = bits
    elif task == "graph":
        a = bits.reshape(len(bits), 498, 2)
        extra = (a.sum(2) > 1).sum(1)
        x = a @ np.array([2, 1])
        x[x == 3] = -1
    else:
        with np.load(CONFIRM) as z:
            row = np.flatnonzero(z["indices"] == int(info["name"].split("-")[1]))[0]
            given = z["given"][row]
        x = np.broadcast_to(given, (len(bits), 81)).copy()
        a = bits.reshape(len(bits), -1, 9)
        active = a.sum(2)
        missing = (active == 0).sum(1)
        extra = (active > 1).sum(1)
        x[:, given < 0] = np.where(active == 1, a.argmax(2), -1)
    good = aligned & (missing == 0) & (extra == 0)
    return x, aligned, good, missing, extra


def grade(task, x, info):
    if task == "queens":
        valid = is_valid_board(x, 30) and x[info["clues"]].all()
        return bool(valid), conflict_counts(x, 30)["total_attack_pairs"]
    if task == "graph":
        # Reconstruct only after the integer minimum has been selected.
        i, j = standard_graph().edges[:, :2].T
        bad = int((x[i] == x[j]).sum())
        return not bad, bad
    given = board_data()[info["name"]]
    i, j = np.column_stack(np.triu_indices(81, 1))[peers(9)].T
    return judge(x, given, 9), int((x[i] == x[j]).sum())


@lru_cache(maxsize=1)
def standard_graph():
    return planted("standard", 498, 5, [20261226, 0, 498, 5, 0])[0]


@lru_cache(maxsize=1)
def board_data():
    with np.load(CONFIRM) as z:
        return {f"test-{i}": x for i, x in zip(z["indices"], z["given"], strict=True)}


def score_block(task, rows, matrix, info):
    if sha(matrix) != info["matrix_sha256"]:
        raise ValueError("inconsistent block")
    e = costs(rows, matrix)
    pick = int(np.argmin(e))
    u, v = np.nonzero(np.triu(matrix, 1))
    independent = np.zeros(len(e), dtype=np.int64)
    for part in np.array_split(np.arange(len(u)), 32):
        independent -= 2 * (
            (rows[:, u[part]] * rows[:, v[part]]).astype(np.int64)
            @ matrix[u[part], v[part]]
        )
    np.testing.assert_array_equal(independent, e)
    x, aligned, good, missing, multiple = decode(task, rows, info)
    valid = np.zeros(len(e), bool)
    errs = np.full(len(e), -1)
    for i in np.flatnonzero(good):
        valid[i], errs[i] = grade(task, x[i], info)
    # For these calibrated exports the normalized score equals conflict count,
    # except N queens which rewards each free queen with -1 and charges 2 per attack.
    logic = e / info["scale"] + info["offset"]
    expected = (
        errs[good]
        if task != "queens"
        else 2 * errs[good] - (x[good].sum(1) - len(info["clues"]))
    )
    np.testing.assert_array_equal(logic[good], expected)
    minimum = -27 if task == "queens" else 0
    if not np.array_equal(valid, logic == minimum) or np.any(logic < minimum):
        raise ValueError("logical minimum / judge mismatch")
    record = dict(
        name=info["name"],
        aligned=int(aligned.sum()),
        decoded=int(good.sum()),
        legal=int(valid.sum()),
        distinct_valid=len(np.unique(x[valid], axis=0)),
        minimum_conflicts=int(errs[good].min()) if good.any() else None,
        selected_row=pick,
        energy=int(e[pick]),
        energy_above_min=float(logic[pick] - minimum),
        ties=int((e == e[pick]).sum()),
        selected_valid=bool(valid[pick]),
        selected_aligned=bool(aligned[pick]),
        selected_missing=int(missing[pick]) if aligned[pick] else None,
        selected_multiple=int(multiple[pick]) if aligned[pick] else None,
        conflicts=int(errs[pick]) if good[pick] else None,
        selected_assignment=x[pick].tolist() if good[pick] else None,
    )
    if task == "queens" and good[pick]:
        record["queen_count"] = int(x[pick].sum())
    if task == "sudoku" and aligned[pick]:
        i, j = np.column_stack(np.triu_indices(81, 1))[peers(9)].T
        repeat = (x[pick, i] == x[pick, j]) & (x[pick, i] >= 0)
        record["filled_conflicts"] = int(repeat.sum())
        record["selected_conflicting_pairs"] = np.column_stack(
            [i[repeat], j[repeat]]
        ).tolist()
        record["selected_partial_assignment"] = x[pick].tolist()
        with np.load(CONFIRM) as z:
            ref = z["answers"][
                np.flatnonzero(z["indices"] == int(info["name"].split("-")[1]))[0]
            ]
        record["matches_reference"] = bool(np.array_equal(x[pick], ref))
        record["wrong_filled"] = int(((x[pick] != ref) & (x[pick] >= 0)).sum())
    return record


def review(task, mode, sampling_rows=None):
    base, info, matrix = read(task)
    net = Frozen(base.parent.parent / info["model"])
    if not audit(net)["all_certified"]:
        raise ValueError("expected certified export")
    dest = base / run_label(mode, sampling_rows)
    req = request(task, mode, matrix, sampling_rows)
    with np.load(dest / "raw.npz", allow_pickle=False) as data:
        rows = data["spins"]
        meta = json.loads(data["record"].item())
    if (
        meta["matrix_sha256"] != sha(matrix)
        or meta["result_sha256"] != sha(rows)
        or meta["task_mode"] != mode
        or meta["task_name"] != req.task_name
        or (
            mode == "sampling" and meta.get("requested_rows", 2000) != req.sample_number
        )
        or rows.shape[1] != len(matrix)
        or not np.isin(rows, [-1, 1]).all()
    ):
        raise ValueError("inconsistent readout")
    blocks = []
    for item in info["blocks"]:
        s = slice(item["start"], item["stop"])
        blocks.append(score_block(task, rows[:, s], matrix[s, s], item))
    report = dict(
        task=task,
        mode=mode,
        requested_rows=req.sample_number if mode == "sampling" else None,
        name=meta["task_name"],
        rows=len(rows),
        cache=meta["checkpoint_preexisting"],
        wall_seconds=meta["wall_seconds"],
        blocks=blocks,
    )
    (dest / "review.json").write_text(json.dumps(report, indent=1))
    print(
        task,
        mode,
        len(rows),
        round(meta["wall_seconds"], 2),
        meta["checkpoint_preexisting"],
        flush=True,
    )
    for record in blocks:
        print(
            {
                k: v
                for k, v in record.items()
                if k not in ("selected_assignment", "selected_partial_assignment")
            }
        )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--partial", action="store_true")
    cli.add_argument("--sampling-rows", type=int)
    args = cli.parse_args()
    for task in SPINS:
        for mode in MODES if args.sampling_rows is None else ("sampling",):
            label = run_label(mode, args.sampling_rows)
            if args.partial and not (read(task)[0] / label / "raw.npz").exists():
                continue
            review(task, mode, args.sampling_rows)

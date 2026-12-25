"""Post-hoc checks. No training, inference or remote execution in this script."""

from collections import Counter
import json

import numpy as np
import torch

from bit_bm import load, occupancy, sudoku_layout
from bit_eval import clues, compile_aligned, export_check
from bit_search import RepulsiveSearch, indices
from cases import CONFIRM
from multilevel_eval import DEST, VARIANTS, audit, folder, fingerprint


def bit_mask(row):
    return sum(1 << int(i) for i in np.flatnonzero(row))


def certify_barrier(poly, unit, start, fixed, answer):
    """Find a witness with known endpoints. Prove its peak using ALL free moves."""
    search = RepulsiveSearch(poly)
    assert np.ptp(poly.costs) == 0
    reward = round(-poly.b[0] / unit)
    penalty = round(poly.costs[0] / unit)
    src, dst, free = bit_mask(start), bit_mask(answer), bit_mask(fixed < 0)
    assert (src ^ dst) & ~free == 0
    assert src.bit_count() == 79 and dst.bit_count() == search.limit == 81
    assert all(not search.adj[i] & src for i in indices(src))
    assert all(not search.adj[i] & dst for i in indices(dst))

    def delta(x, i):
        change = penalty * (search.adj[i] & x).bit_count() - reward
        return -change if x & (1 << i) else change

    def find_path(cap):
        seen = set()

        def walk(x, above):
            if x == dst:
                return []
            if x in seen:
                return None
            seen.add(x)
            for i in indices(x ^ dst):
                new = above + delta(x, i)
                if new <= cap:
                    suffix = walk(x ^ (1 << i), new)
                    if suffix is not None:
                        return [(i, new)] + suffix
            return None

        return walk(src, 0)

    # Two removals suffice for the archived example in the conflict-free case.
    for ceiling in range(2 * reward + 1):
        path = find_path(ceiling)
        if path is not None:
            break
    else:
        raise ValueError("no witness within the tested upper bound")
    # Check path against the full learned polynomial including fixed bits.
    x = start.copy()
    e0 = poly.score(x)[0] / unit
    for i, rise in path:
        x[i] ^= 1
        np.testing.assert_allclose(poly.score(x)[0] / unit, e0 + rise)
    np.testing.assert_array_equal(x, answer)
    # A path with a smaller peak could leave the 20 differing coordinates.
    # Traverse its entire allowed component, with no row or answer constraints.
    moves = list(indices(free))
    queue = [(src, 0)]
    reached = {src}
    for state, rise in queue:
        for i in moves:
            new = rise + delta(state, i)
            if new >= ceiling:
                continue
            y = state ^ (1 << i)
            if y not in reached:
                reached.add(y)
                queue.append((y, new))
    if dst in reached:
        raise ArithmeticError("the proposed path does not certify the minimum")
    return dict(
        peak_above_start=ceiling,
        states_below_peak=len(reached),
        first_move_min=min(delta(src, i) for i in moves),
        activation_min=min(delta(src, i) for i in indices(free & ~src)),
        path=path,
    )


def export_all(poly, unit, dest, ids, boards, answers):
    """Check coefficient identities on the full cube for all 100 conditional models."""
    rows = []
    for index, board, correct in zip(ids, boards, answers, strict=True):
        reduced, free = poly.condition(clues(board, 9))
        if index in (76478, 407015, 238790):
            check = export_check(
                reduced, unit, correct[free], dest / f"exact-{index}.npz", max_refs=8
            )
            refs, spins = check["references"], check["spins"]
        else:
            matrix, _, _, refs = compile_aligned(reduced, unit)
            spins = len(matrix)
        if spins > 1000 or spins != len(free) + refs:
            raise ValueError("unexpected device budget")
        rows.append(dict(index=int(index), spins=spins, refs=refs))
    return dict(
        histogram=dict(Counter(t["refs"] for t in rows)),
        min_spins=min(t["spins"] for t in rows),
        max_spins=max(t["spins"] for t in rows),
        boards=rows,
    )


def compare_scores(poly, unit, results, boards, answers):
    # A missing bit string can be recovered only when there is no multi-hot cell.
    if any(t["multi"] for t in results):
        raise ValueError("need original states to grade multi-hot outputs")
    candidates = np.stack(
        [clues(np.array(t["solution"]), 9).clip(0, 1) for t in results]
    )
    given = np.stack([clues(board, 9) for board in boards])
    np.testing.assert_array_equal(candidates[given >= 0], given[given >= 0])
    energy = poly.score(candidates) / unit
    np.testing.assert_allclose(energy, [t["energy_units"] for t in results])
    target = poly.score(answers) / unit
    np.testing.assert_allclose(target, np.rint(target))
    gap = np.rint(energy - target).astype(int)
    wrong = ~np.array([t["valid"] for t in results])
    # These are witnesses of an ordering error, not a search for the global optimum.
    worst = int(gap.argmin())
    return dict(
        lower=int(((gap < 0) & wrong).sum()),
        tied=int(((gap == 0) & wrong).sum()),
        worst_index=results[worst]["index"],
        worst_gap=int(gap[worst]),
        target_energy=round(target[worst]),
        returned_energy=round(energy[worst]),
    )


def main():
    torch.set_num_threads(1)
    with np.load(CONFIRM) as z:
        ids, boards, answers = z["indices"], z["given"], occupancy(z["answers"], 9)
    j = np.flatnonzero(ids == 238790).item()
    archived = json.loads((folder("binary", 17) / "local-80x3200.json").read_text())
    entry = next(t for t in archived["cases"] if t["index"] == 238790)
    assert entry["multi"] == 0 and entry["missing"] == 2
    start = clues(np.array(entry["solution"]), 9).clip(0, 1)
    layout = sudoku_layout(9)
    summary = {}
    for variant in VARIANTS:
        for seed in (17, 29, 43):
            root = folder(variant, seed)
            dest = DEST / root.name
            report = json.loads((dest / "confirm100-20x800.json").read_text())
            assert fingerprint(root / "model.pt") == report["config"]["checkpoint"]
            assert fingerprint(CONFIRM) == report["config"]["dataset"]
            np.testing.assert_array_equal([r["index"] for r in report["cases"]], ids)
            net = load(root)
            poly = net.build(layout)
            meta = audit(net, layout)
            assert report["audit"] == meta
            unit = meta["unit"]
            item = summary[root.name] = dict(
                audit=meta,
                solved=report["solved"],
                ranking=compare_scores(poly, unit, report["cases"], boards, answers),
            )
            if seed == 17 and variant in VARIANTS[:4]:
                item["barrier"] = certify_barrier(
                    poly, unit, start, clues(boards[j], 9), answers[j]
                )
                item["export"] = export_all(poly, unit, dest, ids, boards, answers)
                print(
                    root.name,
                    item["barrier"]["peak_above_start"],
                    item["export"]["histogram"],
                    flush=True,
                )
            if variant.endswith("-3000"):
                original = folder(variant.replace("-3000", "-1000"), seed)
                short, long = (
                    json.loads((p / "history.json").read_text())
                    for p in (original, root)
                )
                assert short == long[: len(short)]
    (DEST / "audit.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

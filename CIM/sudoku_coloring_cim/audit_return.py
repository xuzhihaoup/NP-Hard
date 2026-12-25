"""Independent verification of every block, including joint success within a single SDK row."""

import json

import numpy as np

from hardware import OUT, MODEL, HISTORICAL, digest, write
from cram_sudoku.data import is_valid_solution
from evaluate import cases


def main():
    result = json.loads((OUT / "results.json").read_text())
    record = result["record"]
    plan = result["plan"]
    with np.load(OUT / "raw.npz") as f:
        raw = f["spins"]
    with np.load(OUT / "input.npz") as f:
        matrix = f["matrix"]
    assert record["source"] == "kaiwu.cim.CIMOptimizer.solve"
    assert digest(raw) == record["result_sha256"]
    assert digest(matrix) == record["matrix_sha256"] == plan["matrix_sha256"]
    assert plan["name"] == record["task_name"]
    assert len(raw) == result["returned"] and raw.shape[1] == 668
    solved = np.zeros((len(raw), 2, 5), bool)
    scores = np.zeros((len(raw), 2, 5), np.int64)
    items = {i: (given, answer) for i, given, answer in cases()}
    for j, (i, (lo, hi)) in enumerate(
        zip(plan["block_ids"], plan["intervals"], strict=True)
    ):
        copy, idx = divmod(j, 5)
        assert i == HISTORICAL[idx]
        g, y = items[i]
        block = matrix[lo:hi, lo:hi]
        x = raw[:, lo:hi].astype(np.int64)
        u, v = np.nonzero(np.triu(block, 1))
        e = -2 * ((x[:, u] * x[:, v]) * block[u, v]).sum(1)
        scores[:, copy, idx] = e
        with np.load(MODEL / "compact" / f"case-{i}.npz") as z:
            assert np.array_equal(z["matrix"], block) and np.array_equal(g, z["given"])
            bits = (x[:, :-4] * x[:, [-1]] + 1) // 2
            target = y[z["cell"]] == z["digit"]
            ok = np.all(x[:, -4:] == x[:, [-1]], axis=1) & np.all(
                bits == target, axis=1
            )
            assert is_valid_solution(y, g)
            assert np.array_equal(ok, z["offset"] + e / z["scale"] == 0)
            solved[:, copy, idx] = ok
    for idx, r in enumerate(result["records"]):
        assert r["index"] == HISTORICAL[idx]
        assert int(solved[:, :, idx].sum()) == r["valid_rows"]
        assert int(scores[:, :, idx].min()) == r["integer_energy"]
        assert solved[r["row"], r["copy"], idx] == r["exact"]
    x = raw.astype(float)
    full = -((x @ matrix) * x).sum(1)
    assert np.array_equal(full, scores.sum((1, 2)))
    per_row = solved.any(1).sum(1)
    report = dict(
        rows=len(raw),
        selected_exact=sum(r["exact"] for r in result["records"]),
        rows_by_success_count=np.bincount(per_row, minlength=6).tolist(),
        all_five_in_either_copy=int((per_row == 5).sum()),
        all_five_in_first_copy=int(solved[:, 0].all(1).sum()),
        all_ten_blocks=int(solved.all((1, 2)).sum()),
        whole_matrix_minimum_row=int(full.argmin()),
        solved_on_whole_minimum=int(per_row[full.argmin()]),
    )
    write(OUT / "verified.json", report)
    print(report)


if __name__ == "__main__":
    main()

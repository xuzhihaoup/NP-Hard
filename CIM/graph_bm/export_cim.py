"""Offline 1000-spin checks for learned graph energies. This file never calls Kaiwu."""

import json
from pathlib import Path
import sys

import numpy as np
from model import OUT, binary_energy, load_model, statistics
from instances import TASKS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pure_bm"))
from bit_bm import Polynomial  # noqa: E402
from bit_eval import compile_aligned  # noqa: E402


def compile_graph(a, theta, capacity=1000):
    """No task-dependent penalty. C is included in the returned offset."""
    c, b, k = binary_energy(a, theta)
    if not np.array_equal(theta, np.rint(theta)):
        raise ValueError("only exact integer checkpoints supported")
    n = len(b)
    if n > capacity:
        raise OverflowError("data spins alone exceed capacity")
    i, j = np.nonzero(np.triu(k, 1))
    p = Polynomial(b, np.column_stack((i, j)), k[i, j], c)
    if not len(i) and not b.any():
        return np.zeros((n, n), np.int8), 1, c, 0
    matrix, scale, offset, refs = compile_aligned(
        p, 1.0, max_refs=max(1, min(16, capacity - n))
    )
    # A vanished reference column has no role when the entire field is zero.
    if refs == 1 and not matrix[-1].any():
        refs = 0
        matrix = matrix[:-1, :-1]
    if len(matrix) > capacity:
        raise OverflowError("reference spins exceed remaining capacity")
    w = matrix[:n, :n].astype(np.int64)
    field = matrix[:n, n:].sum(1, dtype=np.int64)
    np.testing.assert_array_equal(-8 * w, k * scale)
    np.testing.assert_array_equal(4 * (w.sum(1) - field), b * scale)
    baseline = np.r_[-np.ones(n, dtype=int), np.ones(refs, dtype=int)]
    assert offset * scale - baseline @ matrix @ baseline == c * scale
    if matrix.min() < -128 or matrix.max() > 127:
        raise OverflowError("int8 overflow")
    return matrix.astype(np.int8), scale, offset, refs


def main():
    root = OUT / "cim"
    root.mkdir(exist_ok=True)
    parameters = {t: load_model(OUT / "seed-17" / t / "integer.json") for t in TASKS}
    records = []
    rng = np.random.default_rng(29341)
    with np.load(OUT / "heldout.npz") as graphs:
        for key in graphs.files:
            a = graphs[key]
            n = len(a)
            for t, theta in parameters.items():
                m, scale, offset, refs = compile_graph(a, theta)
                x = np.vstack(
                    (np.zeros(n, int), np.ones(n, int), rng.integers(2, size=(2, n)))
                )
                s = np.column_stack((2 * x - 1, np.ones((len(x), refs), int)))
                y = offset - ((s @ m) * s).sum(1) / scale
                np.testing.assert_array_equal(y, statistics(a, x) @ theta)
                rec = dict(
                    name=key,
                    task=t,
                    n=n,
                    refs=refs,
                    spins=len(m),
                    scale=scale,
                    offset=offset,
                    smallest=int(m.min()),
                    largest=int(m.max()),
                )
                if n == 960:
                    file = root / f"{key}-{t}.npz"
                    np.savez_compressed(
                        file, matrix=m, scale=scale, offset=offset, refs=refs
                    )
                    rec["file"] = file.name
                records.append(rec)
    (root / "audit.json").write_text(json.dumps(records, indent=1))
    for task in TASKS:
        rows = [r for r in records if r["task"] == task]
        print(
            task,
            len(rows),
            "exports, max spins",
            max(r["spins"] for r in rows),
            flush=True,
        )


if __name__ == "__main__":
    main()

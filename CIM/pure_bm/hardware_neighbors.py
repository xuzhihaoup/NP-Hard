"""Offline single-site energy checks. The extra one-hot control never contacts Kaiwu."""

import json
import numpy as np
from hardware import ROOT, TASKS, read, instances
from hardware_review import encode, reference, costs, conflicts
from cram4x4_cim.energy import CategoricalEnergy
from cram4x4_cim.encoding import categorical_to_qubo, qubo_to_ising
from cram9x9_cim.encoding import (
    compile_multi_reference_encoding,
    quantize_zero_preserving,
)


def metrics(energy, bad):
    delta = energy[bad] - energy[0]
    return dict(
        invalid_lower=int((delta < 0).sum()),
        invalid_tied=int((delta == 0).sum()),
        min_invalid_delta=float(delta.min()),
    )


def inspect(task, problem, matrix):
    name, pairs, k, fixed, _ = problem
    d = k.shape[1]
    x = reference(task, name)
    if x is None:
        raise FileNotFoundError(
            "graph witness requires the 80-chain budget_498.py output"
        )
    free = np.flatnonzero(fixed < 0)
    changed = np.repeat(free, d - 1)
    states = np.broadcast_to(x, (len(changed) + 1, len(x))).copy()
    for j, i in enumerate(free):
        states[1 + j * (d - 1) : 1 + (j + 1) * (d - 1), i] = np.delete(
            np.arange(d), x[i]
        )
    bad = conflicts(task, pairs, states) > 0
    if bad[0]:
        raise ValueError("reference is invalid")
    i, j = pairs.T
    raw = k[np.arange(len(pairs)), states[:, i], states[:, j]].sum(1)
    spins = np.stack([encode(row, fixed, d) for row in states])
    compact = costs(spins, matrix)
    result = dict(
        name=name,
        changes=len(changed),
        illegal=int(bad.sum()),
        native=metrics(raw, bad),
        submitted=metrics(compact, bad),
    )
    if task == "sudoku":
        base = CategoricalEnergy(k, np.zeros((len(x), d)), pairs)
        conditional, ids = base.reduce_clues(fixed)
        np.testing.assert_array_equal(ids, free)
        qubo = categorical_to_qubo(conditional, onehot_penalty=8.0)
        enc = compile_multi_reference_encoding(
            qubo_to_ising(qubo), reference_spins=4, synchronization_penalty=2.0
        )
        quantized = quantize_zero_preserving(enc.matrix)
        bits = np.eye(d, dtype=int)[states[:, free]].reshape(len(states), -1)
        full = np.column_stack([2 * bits - 1, np.ones((len(bits), 4), dtype=int)])
        np.testing.assert_allclose(enc.energy(full), raw, atol=1e-7, rtol=0)
        result["onehot_offline"] = dict(
            spins=full.shape[1], **metrics(costs(full, quantized.integer), bad)
        )
        row = int(np.argmin(np.where(bad, compact, np.inf)))
        pos = int(changed[row - 1])
        result["example"] = dict(
            row=pos // 9 + 1,
            column=pos % 9 + 1,
            before=int(x[pos] + 1),
            after=int(states[row, pos] + 1),
            native_delta=float(raw[row] - raw[0]),
            integer_delta=int(compact[row] - compact[0]),
        )
    return result


def main():
    diagnostics = []
    for task in TASKS:
        plan, full = read(task)
        for block, problem in zip(plan["blocks"], instances(task), strict=True):
            s = slice(block["start"], block["stop"])
            item = inspect(task, problem, full[s, s])
            print(item)
            diagnostics.append(item)
    (ROOT / "neighbors.json").write_text(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()

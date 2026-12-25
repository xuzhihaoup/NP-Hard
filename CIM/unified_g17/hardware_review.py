"""Offline verification and local comparison of the three Kaiwu measurements."""

import json
import numpy as np
from evaluation import target, grading
from hardware import BASE, OUT, JOBS, digest, read_input, example, write, prepare
from model import upper_to_matrix


def integer_scores(rows, matrix):
    # Symmetric, zero diagonal. Only read nonzero upper-triangular coefficients.
    u, v = np.nonzero(np.triu(matrix, 1))
    out = np.zeros(len(rows), np.int64)
    for i in range(0, len(u), 256):
        a, b = u[i : i + 256], v[i : i + 256]
        out -= 2 * ((rows[:, a] * rows[:, b]) * matrix[a, b].astype(np.int32)).sum(
            1, dtype=np.int64
        )
    return out


def grade(ex, states, w):
    q = 9 if ex.family == "sudoku" else 3
    counts = states.reshape(len(states), -1, q).sum(-1)
    missing = (counts == 0).sum(1)
    multiple = (counts > 1).sum(1)
    i, j = np.nonzero(np.triu(w, 1))
    conflicts = np.zeros(len(states), np.int64)
    for start in range(0, len(i), 256):
        conflicts += (
            states[:, i[start : start + 256]] * states[:, j[start : start + 256]]
        ).sum(1, dtype=np.int64)
    valid = grading(ex, states)
    if not np.array_equal(valid, (missing == 0) & (multiple == 0) & (conflicts == 0)):
        raise RuntimeError("rule check and pair counts disagree")
    return missing, multiple, conflicts, valid


def local(ex, w):
    d = BASE / f"{ex.family}-balanced_bm-17"
    result = {}
    for name, tag, key in [
        ("gibbs", "20x100", "positions"),
        ("exchange", "exchange", "selected"),
    ]:
        data = json.loads((d / f"final-confirm-{tag}.json").read_text())
        r = next(r for r in data["records"] if r["name"] == ex.name)
        state = np.zeros((1, ex.inst.width), np.uint8)
        state[0, r[key]] = 1
        miss, multi, conf, ok = grade(ex, state, w)
        if bool(ok[0]) != r["valid"]:
            raise ValueError("local benchmark mismatch")
        result[name] = dict(
            valid=bool(ok[0]),
            missing=int(miss[0]),
            multiple=int(multi[0]),
            conflicts=int(conf[0]),
        )
    return result


def block(ex, meta, raw, matrix):
    scores = integer_scores(raw, matrix)
    j = int(scores.argmin())  # before reference alignment, decoding or validation
    aligned = (raw[:, -4:] == raw[:, [-1]]).all(axis=1)
    states = np.tile(ex.fixed.astype(np.int8), (len(raw), 1))
    states[:, ex.fixed < 0] = raw[:, :-4] == raw[:, [-1]]
    w = upper_to_matrix(ex.inst.width, target(ex))
    miss, multi, conflicts, legal = grade(ex, states, w)
    valid = aligned & legal
    unit, ratio = meta["unit"], meta["effective_rho"]
    # Compare the raw integer Hamiltonian to the reference assignment, independently
    # rebuilt from the held-out graph. Only aligned states have a logical energy.
    witness = np.r_[2 * ex.witness[ex.fixed < 0].astype(float) - 1, np.ones(4)]
    optimum = int(-witness @ matrix @ witness)
    assert grading(ex, ex.witness[None])[0] and 0 < ratio < 1
    gap = (scores - optimum) / (8 * unit)
    expected = conflicts + ratio * (int(ex.witness.sum()) - states.sum(1))
    if not np.allclose(expected[aligned], gap[aligned], atol=1e-8, rtol=0):
        raise ValueError("matrix differs from learned constraint energy")
    if (
        not np.array_equal(valid, (scores == optimum) & aligned)
        or scores.min() < optimum
    ):
        raise ValueError("unexpected ground energy")
    out = dict(
        name=ex.name,
        rows=len(raw),
        spins=len(matrix),
        aligned=int(aligned.sum()),
        exactly_one=int((aligned & (miss == 0) & (multi == 0)).sum()),
        aligned_no_conflicts=int((aligned & (conflicts == 0)).sum()),
        valid_rows=int(valid.sum()),
        unique_valid=len(np.unique(states[valid], axis=0)),
        selected_row=j,
        minimum_score=int(scores[j]),
        target_score=optimum,
        minimum_rows=int((scores == scores[j]).sum()),
        solved=bool(valid[j]),
        selected_aligned=bool(aligned[j]),
        local=local(ex, w),
    )
    if aligned[j]:
        x = states[j].reshape(-1, 9 if ex.family == "sudoku" else 3)
        fields = (w @ states[j].astype(np.int64)).reshape(x.shape)
        unavailable = fields[x.sum(1) == 0]
        free_scores = (1 - 2 * states[j].astype(np.int64)) * (fields.ravel() - ratio)
        out.update(
            active=int(x.sum()),
            missing=int(miss[j]),
            multiple=int(multi[j]),
            conflicts=int(conflicts[j]),
            gap=float(gap[j]),
            missing_ids=np.flatnonzero(x.sum(1) == 0).tolist(),
            min_single_flip_delta=float(free_scores[ex.fixed < 0].min()),
            add_conflicts_by_missing_site=unavailable.tolist(),
            assignments=[np.flatnonzero(a).tolist() for a in x],
        )
        if ex.family == "sudoku":
            given = ex.given >= 0
            filled = (x.sum(1) == 1) & (~given)
            out["free_filled"] = int(filled.sum())
            out["matching_free_filled"] = int(
                np.sum((x.argmax(1) == ex.witness.reshape(-1, 9).argmax(1)) & filled)
            )
            if not np.array_equal(x[given].argmax(1), ex.given[given]):
                raise ValueError("fixed clues lost")
            out["given"] = "".join(str(d + 1) if d >= 0 else "." for d in ex.given)
            out["board"] = "".join(
                str(int(a.argmax()) + 1)
                if a.sum() == 1
                else ("." if a.sum() == 0 else "*")
                for a in x
            )
            out["equals_reference"] = bool(np.array_equal(states[j], ex.witness))
        else:
            out["edges"] = len(ex.graph.edges)
            out["vertices"] = ex.graph.n
    return out, scores, valid


def save_valid(ex, folder, spins, valid):
    states = np.tile(ex.fixed, (int(valid.sum()), 1))
    states[:, ex.fixed < 0] = spins[valid, :-4] == spins[valid, -1:]
    colors = states.reshape(len(states), ex.graph.n, 3).argmax(2)
    np.savez_compressed(
        folder / f"{ex.name}-solutions.npz",
        edges=ex.graph.edges,
        colors=colors,
        row_ids=np.flatnonzero(valid),
    )


def review():
    all_jobs = {}
    for job in JOBS:
        folder = OUT / job
        plan, matrix = read_input(job)
        if prepare(job) != plan:
            raise RuntimeError("recompiled plan differs")
        with np.load(folder / "raw.npz", allow_pickle=False) as z:
            raw = z["spins"]
            rec = json.loads(z["record"].item())
        if (
            rec["source"] != "kaiwu.cim.CIMOptimizer.solve"
            or rec["task_name"] != plan["name"]
            or digest(raw) != rec["result_sha256"]
            or digest(matrix) != rec["matrix_sha256"]
            or list(raw.shape) != rec["returned_shape"]
            or rec["submitted_spins"] != plan["spins"]
            or raw.shape[1] != len(matrix)
            or not np.all(np.abs(raw) == 1)
        ):
            raise ValueError("bad task provenance")
        whole = raw.astype(float)
        full_scores = -((whole @ matrix) * whole).sum(1)
        total = np.zeros(len(raw), np.int64)
        reports = []
        joint = np.ones(len(raw), bool)
        for meta in plan["blocks"]:
            span = slice(meta["start"], meta["stop"])
            ex = example(meta["name"])
            result, scores, valid = block(ex, meta, raw[:, span], matrix[span, span])
            if valid.any() and ex.family == "color":
                save_valid(ex, folder, raw[:, span], valid)
            total += scores
            joint &= valid
            result["solved_on_full_minimum"] = bool(valid[full_scores.argmin()])
            reports.append(result)
            print(
                ex.name,
                {
                    k: result.get(k)
                    for k in (
                        "rows",
                        "aligned",
                        "exactly_one",
                        "valid_rows",
                        "unique_valid",
                        "solved",
                        "selected_row",
                        "missing",
                        "multiple",
                        "conflicts",
                        "gap",
                    )
                },
            )
        if not np.array_equal(total, full_scores):
            raise RuntimeError("block scores do not sum to full score")
        info = dict(
            task_name=plan["name"],
            returned=len(raw),
            spins=len(matrix),
            mode=rec["task_mode"],
            wall_seconds=rec["wall_seconds"],
            cache=rec["checkpoint_preexisting"],
            whole_minimum_row=int(full_scores.argmin()),
            all_valid_rows=int(joint.sum()),
            blocks=reports,
        )
        all_jobs[job] = info
        write(folder / "results.json", info)
    write(OUT / "verified.json", all_jobs)


if __name__ == "__main__":
    review()

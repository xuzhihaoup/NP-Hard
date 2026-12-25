"""One named sampling task containing two independent copies of the five historical boards."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from cram4x4_cim.kaiwu_backend import (
    CIMRequest,
    KaiwuBackend,
    normalize_spin_result,
    pack_blocks,
)
from compact import compile_board, decode, compile_int8
from evaluate import HISTORICAL, cases, data_for, is_valid

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "outputs/sudoku9-v1/nonnegative-17"
OUT = ROOT / "outputs/cim1000-five-v1"


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def prepare():
    seed, _, _, _, g, gate = data_for(MODEL)
    if seed != 17:
        raise ValueError("wrong model")
    problems = {}
    matrices = []
    for i in HISTORICAL:
        with np.load(MODEL / "compact" / f"case-{i}.npz", allow_pickle=False) as z:
            given = z["given"]
            q, base, cell, digit = compile_board(given, g.edges[:, :2], gate[0])
            enc, m, scale = compile_int8(q)
            if (
                not np.array_equal(z["matrix"], m)
                or scale != z["scale"]
                or enc.offset != z["offset"]
            ):
                raise ValueError("stored compact matrix changed")
        problems[i] = given, q, base, cell, digit, enc.offset, scale
        matrices.append(m)
    packed, slices = pack_blocks(matrices * 2, max_spins=1000)
    key = digest(packed)
    plan = dict(
        name=f"sdk9gc_five_2x_v1_{key[:12]}",
        matrix_sha256=key,
        weights_sha256=hashlib.sha256((MODEL / "model.npz").read_bytes()).hexdigest(),
        model=MODEL.name,
        samples=2000,
        spins=len(packed),
        max_spins=1000,
        refs_per_block=4,
        block_ids=list(HISTORICAL) * 2,
        intervals=[[s.start, s.stop] for s in slices],
        mode="sampling",
        perturbation=0,
        selection="first minimum per puzzle across both copies",
    )
    return plan, packed, slices, problems


def assess(raw, packed, slices, problems):
    # 按每个子块的独立哈密顿量排序。并列先取第一个副本，再按行号。
    report = []
    total = np.zeros(len(raw))
    for k, i in enumerate(HISTORICAL):
        given, q, base, cell, digit, offset, scale = problems[i]
        blocks = [slices[k], slices[k + len(HISTORICAL)]]
        sub = packed[blocks[0], blocks[0]]
        rows = np.vstack([raw[:, s] for s in blocks])
        s = rows.astype(float)
        scores = -((s @ sub) * s).sum(1)
        total += scores.reshape(2, -1).sum(0)
        j = int(scores.argmin())
        aligned = (rows[:, -4:] == rows[:, [-1]]).all(1)
        bits = (rows[:, :-4] == rows[:, [-1]]).astype(np.int8)
        logical = offset + scores / scale
        if not np.allclose(
            q.energy(bits[aligned]), logical[aligned], atol=1e-9, rtol=0
        ):
            raise RuntimeError("logical energy mismatch")
        boards = [
            decode(x, base, cell, digit) if ok else None for x, ok in zip(bits, aligned)
        ]
        valid = [bool(b is not None and is_valid(b, given)) for b in boards]
        if not np.array_equal(valid, aligned & (logical == 0)):
            raise RuntimeError("independent Sudoku validation failed")
        board = boards[j]
        report.append(
            dict(
                index=i,
                spins=len(sub),
                aligned=int(aligned.sum()),
                decoded=sum(x is not None for x in boards),
                valid_rows=sum(valid),
                unique_valid=len({x.tobytes() for x, v in zip(boards, valid) if v}),
                valid_per_copy=np.sum(np.array(valid).reshape(2, -1), axis=1).tolist(),
                copy=j // len(raw),
                row=j % len(raw),
                integer_energy=int(scores[j]),
                energy=float(logical[j]) if aligned[j] else None,
                valid=valid[j],
                question="".join(str(x + 1) if x >= 0 else "." for x in given),
                output=None if board is None else "".join(map(str, board + 1)),
            )
        )
    spins = raw.astype(float)
    if not np.array_equal(-((spins @ packed) * spins).sum(1), total):
        raise RuntimeError("nonzero cross-block coupling")
    # 参考答案没有参与构造候选、采样或按能量选择。
    answers = {idx: answer for idx, _, answer in cases()}
    for row in report:
        row["exact"] = row["output"] == "".join(map(str, answers[row["index"]] + 1))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["preflight", "run", "replay"])
    action = p.parse_args().action
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, m, slices, problems = prepare()
        manifest = OUT / "plan.json"
        if manifest.exists() and json.loads(manifest.read_text()) != plan:
            raise ValueError("mismatched submission plan")
        if not manifest.exists():
            if action != "preflight":
                raise FileNotFoundError("prepare preflight first")
            write(manifest, plan)
            np.savez_compressed(OUT / "input.npz", matrix=m)
        request = CIMRequest(
            matrix=m,
            task_name=plan["name"],
            sample_number=plan["samples"],
            task_mode="sampling",
            max_spins=1000,
            requested_device_profile="spqc-1000",
            sort_solutions=False,
        )
        if action == "preflight":
            print(plan)
            return
        path = OUT / "raw.npz"
        if not path.exists():
            if action != "run":
                raise FileNotFoundError(path)
            backend = KaiwuBackend(
                checkpoint_dir=OUT / "kaiwu_checkpoints",
                poll_seconds=8,
                timeout_seconds=1800,
                max_attempts=5,
            )
            start = time.monotonic()
            raw = normalize_spin_result(backend.solve(request), len(m))
            record = backend.solve_records[-1]
            record["wall_seconds"] = time.monotonic() - start
            with (OUT / "raw.tmp").open("wb") as f:
                np.savez_compressed(f, spins=raw, record=json.dumps(record))
            (OUT / "raw.tmp").replace(path)
        with np.load(path, allow_pickle=False) as z:
            raw = z["spins"]
            record = json.loads(z["record"].item())
        if (
            record["matrix_sha256"] != digest(m)
            or record["result_sha256"] != digest(raw)
            or record["task_name"] != plan["name"]
            or raw.shape[1] != len(m)
        ):
            raise ValueError("wrong hardware evidence")
        records = assess(raw, m, slices, problems)
        result = dict(
            plan=plan,
            record=record,
            returned=len(raw),
            solved=sum(r["valid"] for r in records),
            records=records,
        )
        write(OUT / "results.json", result)
        print(
            "returned",
            len(raw),
            "solved",
            result["solved"],
            [(r["index"], r["valid_rows"], r["energy"]) for r in records],
        )


if __name__ == "__main__":
    main()

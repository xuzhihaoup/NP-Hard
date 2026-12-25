"""Frozen Sudoku weights. Only submit and fetch access Kaiwu, fetch never submits."""

import argparse
import json
from pathlib import Path

import numpy as np

from hardware import pack_blocks, sha, save, submit_matrix

BASE = Path(__file__).resolve().parent / "outputs/bit-bm-v1"
IDS = (76478, 407015)
MODE = "optimization"


def paths(steps):
    if steps not in (400, 1000):
        raise ValueError("unsupported checkpoint")
    model = BASE / f"float4-{steps}-sudoku-17"
    return model, BASE / "continuous" / model.name / "cim-pair"


def prepare(steps=1000):
    from continuous_eval import load_poly, clues, compile_int8, CONFIRM, fingerprint

    model, _ = paths(steps)
    _, poly, unit = load_poly(model)
    blocks, parts = [], []
    with np.load(CONFIRM, allow_pickle=False) as ds:
        for index in IDS:
            given = ds["given"][np.flatnonzero(ds["indices"] == index).item()]
            reduced, free = poly.condition(clues(given, 9))
            matrix, scale, offset = compile_int8(reduced, unit)
            if len(free) != 495 or matrix.shape != (496, 496):
                raise ValueError("expected 55 free cells and one reference")
            blocks.append(
                dict(
                    index=index,
                    scale=scale,
                    offset=offset,
                    sha=sha(matrix),
                    given_sha=sha(given),
                )
            )
            parts.append(matrix)
    packed, spans = pack_blocks(parts, max_spins=1000)
    for meta, span in zip(blocks, spans, strict=True):
        meta.update(start=span.start, stop=span.stop)
    plan = dict(
        checkpoint=fingerprint(model / "model.pt"),
        unit=unit,
        blocks=blocks,
        spins=len(packed),
        sha=sha(packed),
        task_name="bm_float4_opt_" + sha(packed)[:14],
        mode=MODE,
    )
    return plan, packed


def read(steps=1000):
    import hashlib

    model, root = paths(steps)
    plan = json.loads((root / "plan.json").read_text())
    with np.load(root / "input.npz") as ds:
        matrix = ds["matrix"]
    if (
        matrix.shape != (992, 992)
        or sha(matrix) != plan["sha"]
        or plan["checkpoint"]
        != hashlib.sha256((model / "model.pt").read_bytes()).hexdigest()
        or plan["task_name"] != "bm_float4_opt_" + sha(matrix)[:14]
        or plan["mode"] != MODE
    ):
        raise ValueError("unexpected matrix or checkpoint")
    return plan, matrix


def freeze(steps=1000):
    _, root = paths(steps)
    plan, matrix = prepare(steps)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "plan.json").exists():
        archived, old = read(steps)
        if archived != plan or not np.array_equal(old, matrix):
            raise ValueError("existing plan differs")
    else:
        save(root / "input.npz", matrix=matrix)
        (root / "plan.json").write_text(json.dumps(plan, indent=2))
    print(plan["task_name"], matrix.shape, int(matrix.min()), int(matrix.max()))


def fetch(steps=1000):
    """Read an existing task by its original name and matrix. Never submit."""
    _, root = paths(steps)
    plan, matrix = read(steps)
    fetch_existing(root / MODE, plan, matrix)


def fetch_existing(folder, plan, matrix):
    """Download an existing optimization or sampling task without calling solve."""
    import os
    import kaiwu as kw
    from kaiwu.cim import CIMOptimizer, TaskMode

    mode = plan["mode"]
    if plan["sha"] != sha(matrix) or mode not in (MODE, "sampling"):
        raise ValueError("inconsistent device request")
    (folder / "checkpoints").mkdir(parents=True, exist_ok=True)
    if (folder / "raw.npz").exists():
        return
    kw.license.init(os.environ["LICENSE_USER_ID"], os.environ["LICENSE_SDK_CODE"])
    kw.common.CheckpointManager.save_dir = str(folder / "checkpoints")
    options = {"sample_number": plan["sampling_rows"]} if mode == "sampling" else {}
    optimizer = CIMOptimizer(
        task_name=plan["task_name"],
        wait=False,
        task_mode=getattr(TaskMode, mode.upper()),
        **options,
    )
    result = optimizer.get_task_result(matrix)
    spins = decode_task_result(result, len(matrix))
    record = dict(
        task_name=plan["task_name"],
        task_mode=mode,
        requested_rows=options.get("sample_number"),
        requested_device_profile="spqc-1000",
        matrix_sha256=sha(matrix),
        result_sha256=sha(spins),
        returned_shape=list(spins.shape),
        retrieved_via="CIMOptimizer.get_task_result",
    )
    save(folder / "raw.npz", spins=spins, record=json.dumps(record))
    print("received", spins.shape)


def decode_task_result(result, width):
    """Load a completed SDK response, without initiating any new request to solve."""
    from cram4x4_cim.kaiwu_backend import normalize_spin_result

    if isinstance(result, dict):
        if str(result.get("code")) != "0" or not isinstance(result.get("data"), dict):
            raise RuntimeError(f"Kaiwu query returned code {result.get('code')}")
        data = result["data"]
        result = data.get("result")
        print(
            "task_status",
            data.get("task_status"),
            "format",
            type(result).__name__,
            flush=True,
        )
        if isinstance(result, str) and result.startswith("https://"):
            from urllib.parse import urlsplit
            from urllib.request import urlopen
            from io import BytesIO

            host = urlsplit(result).hostname or ""
            if not host.endswith((".aliyuncs.com", ".qboson.com", ".myqcloud.com")):
                raise ValueError(f"unrecognized Kaiwu response host {host}")
            with urlopen(result, timeout=60) as reader:
                raw = reader.read(32_000_001)
            if len(raw) > 32_000_000:
                raise ValueError("oversized spin response")
            first = raw.splitlines()[0]
            result = np.loadtxt(
                BytesIO(raw), delimiter="," if b"," in first else None, ndmin=2
            )
        elif isinstance(result, str) and result.startswith("["):
            result = json.loads(result)
    if not isinstance(result, (list, np.ndarray)):
        raise RuntimeError(f"no direct spin rows returned ({type(result).__name__})")
    return normalize_spin_result(result, width)


def review(steps=1000):
    from bit_device_review import decode
    from hardware_review import costs
    from continuous_eval import (
        CONFIRM,
        load_poly,
        describe,
        clues,
        occupancy,
        from_int8,
    )

    model, root = paths(steps)
    plan, matrix = read(steps)
    check, rebuilt = prepare(steps)
    if plan != check or not np.array_equal(matrix, rebuilt):
        raise ValueError("saved problem differs from recomputed problem")
    with np.load(root / MODE / "raw.npz") as ds:
        rows = ds["spins"]
        meta = json.loads(ds["record"].item())
    if (
        meta["task_name"] != plan["task_name"]
        or meta["matrix_sha256"] != plan["sha"]
        or meta["result_sha256"] != sha(rows)
        or meta["task_mode"] != MODE
        or not len(rows)
        or list(rows.shape) != meta["returned_shape"]
        or rows.shape[1] != len(matrix)
        or not np.isin(rows, [-1, 1]).all()
    ):
        raise ValueError("unexpected readout")
    _, poly, unit = load_poly(model)
    review = []
    with np.load(CONFIRM) as ds:
        for block in plan["blocks"]:
            sl = slice(block["start"], block["stop"])
            energy = costs(rows[:, sl], matrix[sl, sl])
            pick = int(energy.argmin())
            j = np.flatnonzero(ds["indices"] == block["index"]).item()
            given = ds["given"][j]
            bits, _, _ = decode(rows[:, sl], given)
            free = clues(given, 9) < 0
            inverse = from_int8(matrix[sl, sl])
            np.testing.assert_array_equal(inverse.score(bits[:, free]), energy)
            all_rows = [describe(b, given) for b in bits]
            answer = occupancy(ds["answers"][j], 9)[0].astype(int)
            ref = np.r_[2 * answer[clues(given, 9) < 0] - 1, 1]
            ref_energy = int(-ref @ matrix[sl, sl] @ ref)
            assert inverse.score(answer[free])[0] == ref_energy
            spins = rows[pick, sl].astype(np.int64)
            change = 4 * spins * (matrix[sl, sl] @ spins)
            review.append(
                dict(
                    index=block["index"],
                    returned=len(energy),
                    valid_rows=sum(r["valid"] for r in all_rows),
                    distinct_rows=len(np.unique(bits, axis=0)),
                    min_data_flip=int(change[:-1].min()),
                    downhill_bits=int((change[:-1] < 0).sum()),
                    selected_row=pick,
                    candidate=all_rows[pick],
                    energy=int(energy[pick]),
                    reference=ref_energy,
                    float_gap=float(
                        np.diff(poly.score(np.stack([answer, bits[pick]])))[0] / unit
                    ),
                )
            )
    (root / MODE / "review.json").write_text(json.dumps(review, indent=2))
    for row in review:
        print(
            row["index"],
            row["returned"],
            row["valid_rows"],
            row["candidate"]["valid"],
            row["candidate"]["missing"],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("prepare", "submit", "fetch", "review"))
    cli.add_argument("--steps", type=int, choices=(400, 1000), default=1000)
    args = cli.parse_args()
    steps, action = args.steps, args.action
    if action == "prepare":
        freeze(steps)
    elif action == "review":
        review(steps)
    elif action == "fetch":
        fetch(steps)
    else:
        _, root = paths(steps)
        plan, matrix = read(steps)
        submit_matrix(root / MODE, plan["task_name"], MODE, matrix, 500)

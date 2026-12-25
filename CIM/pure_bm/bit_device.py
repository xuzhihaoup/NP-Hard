"""Two fixed 9x9 instances for the binary-model Kaiwu comparison."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from hardware import MODES, pack_blocks, save, sha, submit_matrix

FOLDER = Path(__file__).resolve().parent / "outputs/bit-bm-v1"
MODEL = FOLDER / "long-sudoku-17"
ROOT = MODEL / "kaiwu-pair-v1"
IDS = (76478, 407015)
SAMPLES = 500


def name(mode, matrix):
    label = "sam500" if mode == "sampling" else "opt"
    return f"bbm1_9x9_{label}_{sha(matrix)[:14]}"


def prepare():
    import torch
    from bit_bm import load, sudoku_layout
    from bit_eval import clues, compile_exact
    from cases import CONFIRM

    torch.set_num_threads(1)
    net = load(MODEL)
    unit = float(torch.nn.functional.softplus(net.log_unit).detach())
    poly = net.build(sudoku_layout(9))
    parts, blocks = [], []
    with np.load(CONFIRM, allow_pickle=False) as dataset:
        for num in IDS:
            given = dataset["given"][np.flatnonzero(dataset["indices"] == num).item()]
            energy, free = poly.condition(clues(given, 9))
            matrix, scale, offset = compile_exact(energy, unit)
            if len(free) != 495 or matrix.shape != (496, 496):
                raise ValueError(
                    "expected 55 free cells at 9 bits each, plus a reference"
                )
            for folder in (MODEL, FOLDER / "sudoku-17"):
                with np.load(folder / f"test-{num}.npz") as saved:
                    np.testing.assert_array_equal(matrix, saved["matrix"])
                    np.testing.assert_equal(scale, saved["scale"].item())
                    np.testing.assert_equal(offset, saved["offset"].item())
            parts.append(matrix)
            blocks.append(
                dict(
                    name=f"test-{num}",
                    matrix_sha256=sha(matrix),
                    given_sha256=sha(given),
                    spins=len(matrix),
                    scale=scale,
                    offset=offset,
                )
            )
    packed, spans = pack_blocks(parts, max_spins=1000)
    for block, span in zip(blocks, spans, strict=True):
        block.update(start=span.start, stop=span.stop)
    plan = dict(
        model=MODEL.name,
        checkpoint=hashlib.sha256((MODEL / "model.pt").read_bytes()).hexdigest(),
        unit=unit,
        matrix_sha256=sha(packed),
        spins=len(packed),
        blocks=blocks,
        reference_per_block=1,
        perturbation=0,
        sampling_rows=SAMPLES,
    )
    return plan, packed


def read():
    plan = json.loads((ROOT / "plan.json").read_text())
    with np.load(ROOT / "input.npz", allow_pickle=False) as z:
        matrix = z["matrix"]
    if (
        matrix.shape != (992, 992)
        or sha(matrix) != plan["matrix_sha256"]
        or plan["sampling_rows"] != SAMPLES
        or plan["checkpoint"]
        != hashlib.sha256((MODEL / "model.pt").read_bytes()).hexdigest()
    ):
        raise ValueError("unexpected binary task plan")
    return plan, matrix


def preflight():
    plan, matrix = prepare()
    ROOT.mkdir(exist_ok=True)
    if (ROOT / "plan.json").exists():
        old, arr = read()
        if old != plan or not np.array_equal(arr, matrix):
            raise ValueError("existing experiment differs")
    else:
        save(ROOT / "input.npz", matrix=matrix)
        (ROOT / "plan.json").write_text(json.dumps(plan, indent=2))
    print(plan)
    for mode in MODES:
        print(name(mode, matrix))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("prepare", "submit"))
    cli.add_argument("--mode", choices=MODES)
    args = cli.parse_args()
    if args.action == "prepare":
        preflight()
    else:
        if not args.mode:
            cli.error("specify --mode")
        plan, matrix = read()
        submit_matrix(
            ROOT / args.mode,
            name(args.mode, matrix),
            args.mode,
            matrix,
            plan["sampling_rows"],
        )

"""Ten fixed 9x9 Sudoku tests on the continuous 400-step checkpoint."""

import argparse
import hashlib
import json

import numpy as np

from continuous_device import MODE, fetch_existing, paths
from hardware import pack_blocks, save, sha, submit_matrix

MODEL, PAIR_ROOT = paths(400)
ROOT = PAIR_ROOT.parent / "cim-ten-seed20261224"
SEED = 20261224
SLOTS = range(1, 6)
SAMPLE_ROWS = 2000
SAMPLE_ROOT = ROOT / "sampling-2000"


def choose(dataset):
    """Draw without replacement, then match smallest and largest spin counts."""
    idx, givens = dataset["indices"], dataset["given"]
    chosen = np.random.default_rng(SEED).choice(len(idx), 10, replace=False)
    rows = [(int(idx[i]), givens[i]) for i in chosen]
    if len({k for k, _ in rows}) != 10 or {k for k, _ in rows} & {76478, 407015}:
        raise ValueError("duplicate or previous device pair")
    ordered = sorted(rows, key=lambda pair: int((pair[1] < 0).sum()))
    return list(zip(ordered[:5], ordered[:4:-1], strict=True))


def location(slot):
    if slot not in SLOTS:
        raise ValueError("unknown slot")
    return ROOT / f"batch-{slot:02d}"


def task_name(slot, matrix):
    return f"bm4s400_ten_{slot:02d}_{sha(matrix)[:14]}"


def prepare():
    from continuous_eval import load_poly, clues, compile_int8, FRESH, fingerprint
    import torch

    cfg = torch.load(MODEL / "model.pt", map_location="cpu", weights_only=True)[
        "config"
    ]
    if (cfg["seed"], cfg["steps"], cfg["task"], cfg["bias_limit"]) != (
        17,
        400,
        "sudoku",
        4,
    ):
        raise ValueError("wrong checkpoint")
    _, poly, unit = load_poly(MODEL)
    with np.load(FRESH) as dataset:
        batches = choose(dataset)
    for slot, pair in zip(SLOTS, batches, strict=True):
        parts, blocks = [], []
        for number, given in pair:
            red, free = poly.condition(clues(given, 9))
            m, scale, offset = compile_int8(red, unit)
            count = int((given >= 0).sum())
            if len(m) != len(free) + 1 or len(free) != 9 * (81 - count):
                raise ValueError("inconsistent conditioning")
            parts.append(m)
            blocks.append(
                dict(
                    index=number,
                    given_sha=sha(given),
                    clues=count,
                    sha=sha(m),
                    scale=scale,
                    offset=offset,
                )
            )
        packed, spans = pack_blocks(parts, max_spins=1000)
        for block, span in zip(blocks, spans, strict=True):
            block.update(start=span.start, stop=span.stop)
        plan = dict(
            checkpoint=fingerprint(MODEL / "model.pt"),
            data_sha=fingerprint(FRESH),
            draw_seed=SEED,
            mode=MODE,
            unit=unit,
            blocks=blocks,
            spins=len(packed),
            sha=sha(packed),
            task_name=task_name(slot, packed),
        )
        yield slot, plan, packed


def read(slot):
    folder = location(slot)
    plan = json.loads((folder / "plan.json").read_text())
    with np.load(folder / "input.npz") as z:
        m = z["matrix"]
    if (
        sha(m) != plan["sha"]
        or plan["task_name"] != task_name(slot, m)
        or plan["mode"] != MODE
        or len(m) > 1000
        or m.shape != (plan["spins"],) * 2
        or plan["checkpoint"]
        != hashlib.sha256((MODEL / "model.pt").read_bytes()).hexdigest()
    ):
        raise ValueError("frozen inputs mismatch")
    return plan, m


def freeze():
    all_plans = []
    for slot, plan, m in prepare():
        folder = location(slot)
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "plan.json").exists():
            saved, arr = read(slot)
            if saved != plan or not np.array_equal(arr, m):
                raise ValueError("refusing to overwrite a different run")
        else:
            save(folder / "input.npz", matrix=m)
            (folder / "plan.json").write_text(json.dumps(plan, indent=2))
        print(
            slot,
            plan["task_name"],
            [b["index"] for b in plan["blocks"]],
            m.shape,
            flush=True,
        )
        all_plans.append(plan)
    (ROOT / "manifest.json").write_text(json.dumps(all_plans, indent=2))


def task_inputs(slot, sampling=False):
    """Both modes use the archived byte-identical integer matrix."""
    folder = location(slot)
    plan, m = read(slot)
    if sampling:
        folder = SAMPLE_ROOT / folder.name
        plan = dict(
            plan,
            mode="sampling",
            sampling_rows=SAMPLE_ROWS,
            task_name=f"bm4s400_s2000_{slot:02d}_{sha(m)[:14]}",
        )
    return folder, plan, m


def freeze_sampling():
    plans = []
    for slot, rebuilt, expected in prepare():
        old, original = read(slot)
        folder, plan, m = task_inputs(slot, True)
        if (
            old != rebuilt
            or not np.array_equal(expected, original)
            or not np.array_equal(m, original)
        ):
            raise ValueError("input differs from original experiment")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "plan.json"
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError("saved sampling plan differs")
        if not path.exists():
            path.write_text(json.dumps(plan, indent=2))
        plans.append(plan)
        print(plan["task_name"], plan["spins"], plan["sampling_rows"])
    (SAMPLE_ROOT / "manifest.json").write_text(json.dumps(plans, indent=2))


def execute(slot, action, sampling=False):
    folder, plan, m = task_inputs(slot, sampling)
    if sampling and json.loads((folder / "plan.json").read_text()) != plan:
        raise ValueError("frozen sampling task mismatch")
    if (folder / "raw.npz").exists():
        print("saved", slot)
        return
    if action == "fetch":
        fetch_existing(folder, plan, m)
    elif action == "submit":
        # If an earlier call was interrupted after reaching the SDK, only query.
        if (folder / "started").exists():
            fetch_existing(folder, plan, m)
            return
        with (folder / "started").open("x") as f:
            f.write(plan["task_name"])
        submit_matrix(
            folder,
            plan["task_name"],
            plan.get("mode", MODE),
            m,
            plan.get("sampling_rows", 500),
        )
    else:
        raise ValueError("unexpected action")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "submit", "fetch"])
    p.add_argument("--slot", type=int, choices=SLOTS)
    p.add_argument("--sampling-2000", action="store_true")
    args = p.parse_args()
    if args.action == "prepare":
        if args.sampling_2000:
            freeze_sampling()
        else:
            freeze()
    elif args.slot is None:
        p.error("specify --slot")
    else:
        execute(args.slot, args.action, args.sampling_2000)

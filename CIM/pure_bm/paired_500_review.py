"""Replay fixed 500-row batches and the previous 100- and 2,000-row measurements."""

import argparse
import csv
import json

import numpy as np

from signed_device import ROOT, request, run_label, sha
from signed_review import decode, score_block
from stability import PAIR_HASHES, PAIR_OUT, paired_input, paired_jobs


def load_batch(task, folder, name, count, plan, matrix, repeat):
    with np.load(folder / "raw.npz", allow_pickle=False) as archive:
        rows = archive["spins"]
        meta = json.loads(archive["record"].item())
    if (
        meta["task_name"] != name
        or meta["task_mode"] != "sampling"
        or meta.get("requested_rows", 2000) != count
        or meta["matrix_sha256"] != PAIR_HASHES[task]
        or meta["result_sha256"] != sha(rows)
        or meta["requested_device_profile"] != "spqc-1000"
        or list(rows.shape) != meta["returned_shape"]
        or rows.shape[1] != len(matrix)
        or not np.isin(rows, [-1, 1]).all()
        or not len(rows)
    ):
        raise ValueError(f"unmatched batch {name}")
    if repeat and (meta["repeat"] != repeat or meta["task"] != task):
        raise ValueError("unexpected repetition")
    batch = dict(
        name=name,
        task=task,
        repeat=repeat,
        requested=count,
        returned=len(rows),
        seconds=meta["wall_seconds"],
        cache=meta["checkpoint_preexisting"],
        result_sha256=meta["result_sha256"],
    )
    records = []
    for b in plan["blocks"]:
        s = slice(b["start"], b["stop"])
        # First minimize integer energy over all rows; no legality-aware tie breaking.
        item = score_block(task, rows[:, s], matrix[s, s], b)
        x, aligned, good, missing, multiple = decode(task, rows[:, s], b)
        item.update(
            missing_rows=int((aligned & (missing > 0)).sum()),
            multiple_rows=int((aligned & (multiple > 0)).sum()),
            unique_decoded=len(np.unique(x[good], axis=0)),
        )
        records.append(item)
    result = dict(**batch, blocks=records)
    if repeat:
        (folder / "review.json").write_text(json.dumps(result, indent=2))
    return result


def flat(batch, item):
    details = {
        k: v
        for k, v in item.items()
        if k
        not in (
            "name",
            "selected_assignment",
            "selected_partial_assignment",
            "selected_conflicting_pairs",
        )
    }
    return {
        **{k: v for k, v in batch.items() if k != "blocks"},
        "problem": item["name"],
        **details,
    }


def summarize(records):
    report = []
    for problem in sorted({r["problem"] for r in records}):
        for count in (100, 500, 2000):
            group = [
                r
                for r in records
                if r["problem"] == problem and r["requested"] == count
            ]
            if not group:
                continue
            totals = {
                k: sum(r[k] for r in group)
                for k in ("returned", "aligned", "decoded", "legal")
            }
            report.append(
                dict(
                    problem=problem,
                    requested=count,
                    runs=len(group),
                    **totals,
                    solved=sum(int(r["selected_valid"]) for r in group),
                    gaps=[r["energy_above_min"] for r in group],
                    median_gap=float(np.median([r["energy_above_min"] for r in group])),
                )
            )
    return report


def review(partial=False):
    plan = json.loads((PAIR_OUT / "plan.json").read_text())
    if plan["jobs"] != paired_jobs() or plan["matrix_sha256"] != PAIR_HASHES:
        raise ValueError("experiment schedule mismatch")
    inputs = {t: paired_input(t) for t in PAIR_HASHES}
    new = []
    prior = []
    for j in paired_jobs():
        folder = PAIR_OUT / j["name"]
        if partial and not (folder / "raw.npz").is_file():
            continue
        group = load_batch(
            j["task"], folder, j["name"], 500, *inputs[j["task"]], j["repeat"]
        )
        new.append(group)
        print(
            j["index"],
            j["task"],
            group["returned"],
            [
                (b["decoded"], b["legal"], b["energy_above_min"])
                for b in group["blocks"]
            ],
        )
    if len(new) < len(paired_jobs()):
        return
    for task, (config, matrix) in inputs.items():
        for count in (100, 2000):
            folder = ROOT / config["model"] / run_label("sampling", count)
            req = request(task, "sampling", matrix, count)
            prior.append(
                load_batch(task, folder, req.task_name, count, config, matrix, 0)
            )
    records = [flat(batch, item) for batch in new + prior for item in batch["blocks"]]
    output = dict(
        summary=summarize(records),
        new_batches=new,
        history=prior,
        distinct_readouts=len({r["result_sha256"] for r in new}),
        cached=sum(bool(r["cache"]) for r in new),
    )
    (PAIR_OUT / "summary.json").write_text(
        json.dumps(output, indent=2, allow_nan=False)
    )
    with (PAIR_OUT / "runs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, list(dict.fromkeys(k for r in records for k in r)))
        out.writeheader()
        out.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    review(parser.parse_args().partial)

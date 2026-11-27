"""Evaluate a local W/B checkpoint with the paper's optimized Sudoku kernel."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", type=int, default=0)
    parser.add_argument("--data", choices=("dev10k", "full-all", "test-csv"), default="dev10k")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--test-row", type=int, help="0-based official test.csv row; requires --data test-csv")
    parser.add_argument("--selection-seed", type=int, help="optional RNG seed used to choose --test-row")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.data == "test-csv" and args.test_row is None:
        parser.error("--test-row is required with --data test-csv")
    if args.data != "test-csv" and args.test_row is not None:
        parser.error("--test-row requires --data test-csv")

    upstream = args.upstream.resolve()
    data_root = args.data_root.resolve()
    os.environ["CRAM_DATA"] = str(data_root)
    sys.path[:0] = [str(upstream / "experiments"), str(upstream)]

    import sudoku as experiment  # type: ignore
    from checkpoints.load import MANIFEST  # type: ignore
    from cram import cram_sudoku_general as general  # type: ignore
    from cram import cram_sudoku_search as search_tools  # type: ignore

    expected = MANIFEST["sudoku-extreme"]["models"][args.split]["expected"]
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    weights, bias = payload["W"].cuda(), payload["B"].cuda()
    training_solutions, _, _ = search_tools.load_puzzles(f"train-s{args.split}")
    ready = experiment.prepare(
        weights,
        bias,
        torch.as_tensor(training_solutions, device="cuda"),
    )
    sample = None
    if args.data == "test-csv":
        csv_path = data_root / "sudoku-extreme" / "test.csv"
        with csv_path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            row = next((item for index, item in enumerate(reader) if index == args.test_row), None)
        if row is None:
            raise IndexError(f"test.csv has no 0-based row {args.test_row}")
        question, answer = row["question"], row["answer"]
        if len(question) != 81 or len(answer) != 81:
            raise ValueError(f"Malformed test.csv row {args.test_row}")
        solution = np.frombuffer(answer.encode("ascii"), dtype=np.uint8).astype(np.int64) - ord("1")
        free_row = np.frombuffer(question.encode("ascii"), dtype=np.uint8) == ord(".")
        if np.any((solution < 0) | (solution >= 9)):
            raise ValueError(f"Invalid answer digits at test.csv row {args.test_row}")
        for position, char in enumerate(question):
            if char != "." and (char not in "123456789" or int(char) - 1 != solution[position]):
                raise ValueError(f"Question/answer mismatch at test.csv row {args.test_row}, cell {position}")
        solutions, free = solution[None, :], free_row[None, :]
        indices = np.asarray([args.test_row], dtype=np.int64)
        split_manifest = json.loads((upstream / "scripts" / "sudoku_extreme_splits.json").read_text())
        development_rows = set(split_manifest["files"]["frm/dev10k/dev.npz"]["rows"])
        sample = {
            "selection_seed": args.selection_seed,
            "official_test_csv_row": args.test_row,
            "paper_test_set": args.test_row not in development_rows,
            "source": row["source"],
            "rating": int(row["rating"]),
            "clues": int((~free_row).sum()),
            "question": question,
            "answer": answer,
        }
    else:
        solutions, free, indices = search_tools.load_puzzles(args.data, args.offset, args.n)
    high, low, focus = expected["rel"]
    unit, frozen = ready["hbar"], experiment.FROZEN
    runner = general.GeneralSearch(
        ready["S"],
        bias,
        solutions,
        free,
        temp=high * unit,
        theta=focus * unit,
        focused=True,
        C=frozen["C"],
        tau=ready["tau_train"],
        tol=frozen["tol"],
        ebar=ready["ebar"],
        cap=frozen["cap"],
        check=frozen["check"],
        seed=args.split,
        anneal=(high * unit, low * unit, frozen["anneal"][2]),
    )
    started = time.perf_counter()
    summary = search_tools.summarize(runner.run(lambda _: None))
    elapsed = time.perf_counter() - started
    try:
        commit = subprocess.run(
            ["git", "-C", str(upstream), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except subprocess.CalledProcessError:
        commit = None
    report = {
        "scope": "paper Triton search kernel with supplied checkpoint",
        "upstream": str(upstream),
        "upstream_commit": commit,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "training_split": args.split,
        "data": args.data,
        "offset": args.offset,
        "requested_n": args.n,
        "actual_indices": [int(indices[0]), int(indices[-1])] if len(indices) else [],
        "sample": sample,
        "search_seconds": elapsed,
        "summary": summary,
        "environment": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "cuda": None if torch.version.cuda is None else str(torch.version.cuda),
            "gpu": torch.cuda.get_device_name(),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps(report, indent=2))
    return 0 if summary["wrong_stops"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())


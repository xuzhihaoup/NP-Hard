"""Render a checkpoint-sampled Triton trajectory for one official Sudoku test row."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from cram_sudoku import is_valid_solution, parse_puzzle, sudoku_peer_mask
from render_sudoku_inference_gif import render_frame, sha256


def load_test_row(csv_path: Path, row_index: int) -> dict[str, object]:
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        row = next((item for index, item in enumerate(reader) if index == row_index), None)
    if row is None:
        raise IndexError(f"test.csv has no 0-based row {row_index}")

    question, answer = row["question"], row["answer"]
    puzzle = parse_puzzle(question)
    solution = np.frombuffer(answer.encode("ascii"), dtype=np.uint8).astype(np.int64) - ord("1")
    if solution.shape != (81,) or not is_valid_solution(solution, puzzle):
        raise ValueError(f"Invalid question/answer pair at test.csv row {row_index}")
    return {
        "row": row_index,
        "source": row["source"],
        "rating": int(row["rating"]),
        "clues": int((puzzle >= 0).sum()),
        "question": question,
        "answer": answer,
        "puzzle": puzzle,
        "solution": solution,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path("/tmp/CRAM-main"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/sudoku-official-s0/model.pt"))
    parser.add_argument("--split", type=int, default=0)
    parser.add_argument("--test-row", type=int, required=True)
    parser.add_argument("--selection-seed", type=int, help="optional RNG seed used to choose --test-row")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=8)
    args = parser.parse_args()
    if args.fps < 1:
        parser.error("--fps must be at least 1")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to encode the GIF")

    upstream = args.upstream.resolve()
    data_root = args.data_root.resolve()
    os.environ["CRAM_DATA"] = str(data_root)
    sys.path[:0] = [str(upstream / "experiments"), str(upstream)]

    import sudoku as experiment  # type: ignore
    from checkpoints.load import MANIFEST  # type: ignore
    from cram import cram_sudoku_general as general  # type: ignore
    from cram import cram_sudoku_search as search_tools  # type: ignore

    sample = load_test_row(data_root / "sudoku-extreme" / "test.csv", args.test_row)
    split_manifest = json.loads((upstream / "scripts" / "sudoku_extreme_splits.json").read_text())
    development_rows = set(split_manifest["files"]["frm/dev10k/dev.npz"]["rows"])
    sample["selection_seed"] = args.selection_seed
    sample["paper_test_set"] = args.test_row not in development_rows
    solution = np.asarray(sample.pop("solution"), dtype=np.int64)
    puzzle = np.asarray(sample.pop("puzzle"), dtype=np.int64)
    free = puzzle < 0

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    weights, bias = payload["W"].cuda(), payload["B"].cuda()
    training_solutions, _, _ = search_tools.load_puzzles(f"train-s{args.split}")
    ready = experiment.prepare(
        weights,
        bias,
        torch.as_tensor(training_solutions, device="cuda"),
    )
    expected = MANIFEST["sudoku-extreme"]["models"][args.split]["expected"]
    high, low, focus = expected["rel"]
    frozen = experiment.FROZEN
    unit = ready["hbar"]
    runner = general.GeneralSearch(
        ready["S"],
        bias,
        solution[None, :],
        free[None, :],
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

    snapshots: list[dict[str, object]] = []

    def capture() -> None:
        if len(runner.y) == 0:
            return
        snapshots.append(
            {
                "check_step": int(runner.t),
                "boards": runner.y.detach().cpu().numpy().copy(),
                "energies": runner.P.detach().cpu().numpy().astype(np.float64, copy=True),
                "found": runner.found.detach().cpu().numpy().astype(np.int64, copy=True),
            }
        )

    capture()
    original_compact = runner._compact

    def capture_then_compact() -> None:
        capture()
        original_compact()

    runner._compact = capture_then_compact

    def on_check(_: object) -> None:
        if len(runner.y) and int(snapshots[-1]["check_step"]) != int(runner.t):
            capture()

    started = time.perf_counter()
    search_result = runner.run(on_check, log_every=1 << 60)
    search_seconds = time.perf_counter() - started
    summary = search_tools.summarize(search_result)
    if summary["solved"] != 1 or summary["stopped"] != 1 or summary["wrong_stops"]:
        raise RuntimeError(f"Triton inference did not return one valid certified solution: {summary}")

    final_found = np.asarray(snapshots[-1]["found"], dtype=np.int64)
    found_order = np.where(final_found >= 0, final_found, np.iinfo(np.int64).max)
    selected = int(found_order.argmin())
    found_move = int(final_found[selected])
    if found_move < 0:
        raise RuntimeError("Search stopped without a recorded winning chain")

    boards = np.stack([np.asarray(item["boards"])[selected] for item in snapshots])
    energies = np.asarray([np.asarray(item["energies"])[selected] for item in snapshots], dtype=np.float64)
    check_steps = np.asarray([int(item["check_step"]) for item in snapshots], dtype=np.int64)
    display_steps = check_steps.copy()
    display_steps[-1] = found_move
    if not np.array_equal(boards[-1], solution) or not is_valid_solution(boards[-1], puzzle):
        raise RuntimeError("Recorded winning-chain board does not match the official solution")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    peers = sudoku_peer_mask()
    threshold = float(runner.tau + runner.tol)
    with tempfile.TemporaryDirectory(prefix="cram-sudoku-test-gif-") as directory:
        frames = Path(directory)
        for index, (board, step) in enumerate(zip(boards, display_steps)):
            image = render_frame(
                board,
                puzzle,
                int(step),
                found_move,
                display_steps,
                energies,
                index,
                threshold,
                None,
                peers,
            )
            image.save(frames / f"frame-{index:05d}.png", optimize=True)

        final_png = args.output.with_suffix(".png")
        shutil.copyfile(frames / f"frame-{len(boards) - 1:05d}.png", final_png)
        concat = frames / "frames.txt"
        with concat.open("w") as handle:
            for index in range(len(boards)):
                path = frames / f"frame-{index:05d}.png"
                handle.write(f"file '{path}'\n")
                duration = 1.0 if index == 0 else (2.0 if index == len(boards) - 1 else 1 / args.fps)
                handle.write(f"duration {duration:.8f}\n")
            handle.write(f"file '{frames / f'frame-{len(boards) - 1:05d}.png'}'\n")

        palette = frames / "palette.png"
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "concat", "-safe", "0", "-i", str(concat),
                "-vf", f"fps={args.fps},palettegen=max_colors=160:stats_mode=diff",
                str(palette),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "concat", "-safe", "0", "-i", str(concat),
                "-i", str(palette),
                "-lavfi", f"fps={args.fps}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
                "-loop", "0", str(args.output),
            ],
            check=True,
        )

    trace_path = args.output.with_suffix(".json")
    report = {
        "scope": "paper Triton GeneralSearch, checkpoint-sampled trajectory",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "training_split": args.split,
        "sample": sample,
        "search": {
            "selected_chain": selected,
            "chains": frozen["C"],
            "found_move": found_move,
            "check_interval": frozen["check"],
            "frames": len(boards),
            "check_steps": check_steps.tolist(),
            "display_steps": display_steps.tolist(),
            "energies": energies.tolist(),
            "stop_threshold": threshold,
            "seconds": search_seconds,
            "summary": summary,
        },
        "solution": (boards[-1] + 1).tolist(),
        "gif": str(args.output),
        "final_png": str(args.output.with_suffix(".png")),
    }
    trace_path.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "gif": str(args.output),
                "trace": str(trace_path),
                "test_row": args.test_row,
                "frames": len(boards),
                "found_move": found_move,
                "selected_chain": selected,
                "initial_energy": float(energies[0]),
                "final_energy": float(energies[-1]),
                "valid": True,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

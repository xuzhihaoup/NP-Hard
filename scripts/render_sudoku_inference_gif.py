"""Render every move of one CRAM Sudoku inference trajectory as a GIF."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cram_sudoku import (
    DEFAULT_PUZZLE,
    DiscreteEnergy,
    SearchConfig,
    focused_gibbs,
    is_valid_solution,
    load_checkpoint,
    parse_puzzle,
    sudoku_peer_mask,
)


WIDTH, HEIGHT = 640, 730
BOARD_X, BOARD_Y, CELL = 50, 125, 60


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    return ImageFont.truetype(str(path), size=size)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def conflict_mask(board: np.ndarray, peers: np.ndarray) -> np.ndarray:
    return np.asarray(
        [bool(np.any(board[peers[cell]] == board[cell])) for cell in range(81)],
        dtype=bool,
    )


def render_frame(
    board: np.ndarray,
    puzzle: np.ndarray,
    step: int,
    final_step: int,
    step_trace: np.ndarray,
    energy_trace: np.ndarray,
    frame_index: int,
    threshold: float,
    changed_cell: int | None,
    peers: np.ndarray,
) -> Image.Image:
    colors = {
        "background": (247, 248, 250),
        "ink": (31, 41, 55),
        "muted": (100, 116, 139),
        "grid": (71, 85, 105),
        "grid_light": (184, 194, 208),
        "free": (255, 255, 255),
        "clue": (45, 105, 170),
        "clue_text": (255, 255, 255),
        "changed": (255, 239, 177),
        "changed_border": (202, 124, 20),
        "conflict": (255, 228, 230),
        "conflict_dot": (198, 48, 64),
        "energy": (45, 105, 170),
        "threshold": (198, 48, 64),
        "solved": (31, 138, 89),
    }
    image = Image.new("RGB", (WIDTH, HEIGHT), colors["background"])
    draw = ImageDraw.Draw(image)
    solved = is_valid_solution(board, puzzle)
    current_energy = float(energy_trace[frame_index])
    best_energy = float(energy_trace[: frame_index + 1].min())

    draw.text((34, 15), f"Move  {step:04d} / {final_step:04d}", fill=colors["muted"], font=font(17))
    energy_color = colors["solved"] if current_energy <= threshold else colors["ink"]
    draw.text((34, 42), f"Energy  {current_energy:+.6f}", fill=energy_color, font=font(25, bold=True))
    draw.text(
        (34, 79),
        f"Best {best_energy:+.6f}   •   stop ≤ {threshold:+.6f}",
        fill=colors["muted"],
        font=font(14),
    )

    # Energy history at the top right.
    chart = (375, 18, 608, 92)
    draw.rounded_rectangle(chart, radius=6, fill=(238, 241, 245))
    all_min = min(float(energy_trace.min()), threshold)
    all_max = max(float(energy_trace.max()), threshold)
    span = max(all_max - all_min, 1e-9)

    def chart_y(value: float) -> float:
        return chart[3] - 7 - (value - all_min) / span * (chart[3] - chart[1] - 14)

    threshold_y = chart_y(threshold)
    for x in range(chart[0] + 5, chart[2] - 5, 10):
        draw.line((x, threshold_y, min(x + 5, chart[2] - 5), threshold_y), fill=colors["threshold"], width=1)
    history = energy_trace[: frame_index + 1]
    history_steps = step_trace[: frame_index + 1]
    if len(history) == 1:
        points = [(chart[0] + 7, chart_y(float(history[0])))]
    else:
        points = [
            (
                chart[0] + 7 + int(history_steps[index]) / (final_step or 1) * (chart[2] - chart[0] - 14),
                chart_y(float(value)),
            )
            for index, value in enumerate(history)
        ]
    if len(points) > 1:
        draw.line(points, fill=colors["energy"], width=2, joint="curve")
    x, y = points[-1]
    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=colors["energy"])

    conflicts = conflict_mask(board, peers)
    for cell_index, value in enumerate(board):
        row, col = divmod(cell_index, 9)
        x0, y0 = BOARD_X + col * CELL, BOARD_Y + row * CELL
        x1, y1 = x0 + CELL, y0 + CELL
        clue = puzzle[cell_index] >= 0
        fill = colors["clue"] if clue else colors["free"]
        if not clue and conflicts[cell_index]:
            fill = colors["conflict"]
        if changed_cell == cell_index and not clue:
            fill = colors["changed"]
        draw.rectangle((x0, y0, x1, y1), fill=fill)
        text = str(int(value) + 1)
        digit_font = font(28, bold=clue)
        box = draw.textbbox((0, 0), text, font=digit_font)
        draw.text(
            (x0 + (CELL - (box[2] - box[0])) / 2, y0 + (CELL - (box[3] - box[1])) / 2 - 3),
            text,
            fill=colors["clue_text"] if clue else colors["ink"],
            font=digit_font,
        )
        if conflicts[cell_index]:
            draw.ellipse((x1 - 10, y0 + 5, x1 - 4, y0 + 11), fill=colors["conflict_dot"])
        if changed_cell == cell_index:
            draw.rectangle((x0 + 2, y0 + 2, x1 - 2, y1 - 2), outline=colors["changed_border"], width=4)

    for index in range(10):
        width = 4 if index % 3 == 0 else 1
        color = colors["grid"] if width == 4 else colors["grid_light"]
        x = BOARD_X + index * CELL
        y = BOARD_Y + index * CELL
        draw.line((x, BOARD_Y, x, BOARD_Y + 9 * CELL), fill=color, width=width)
        draw.line((BOARD_X, y, BOARD_X + 9 * CELL, y), fill=color, width=width)

    if not solved:
        draw.rectangle((61, 691, 77, 707), fill=colors["clue"])
        draw.text((83, 690), "clue", fill=colors["muted"], font=font(13))
        draw.rectangle((143, 691, 159, 707), fill=colors["changed"])
        draw.text((165, 690), "resampled", fill=colors["muted"], font=font(13))
        draw.ellipse((278, 695, 286, 703), fill=colors["conflict_dot"])
        draw.text((292, 690), "conflict", fill=colors["muted"], font=font(13))
        draw.text((410, 690), "line: energy", fill=colors["energy"], font=font(13))
    return image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/sudoku-official-s0/model.pt"))
    parser.add_argument("--puzzle", default=DEFAULT_PUZZLE)
    parser.add_argument("--output", type=Path, default=Path("artifacts/sudoku-inference-energy.gif"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--max-moves", type=int, default=10_000)
    parser.add_argument("--fps", type=int, default=24)
    args = parser.parse_args()
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to encode the GIF")

    model, statistics, _ = load_checkpoint(args.checkpoint)
    if statistics is None:
        raise ValueError("Checkpoint must include fitted training statistics")
    energy_model = DiscreteEnergy.from_model(model, statistics)
    puzzle = parse_puzzle(args.puzzle)
    traced_boards: list[np.ndarray] = []
    traced_energies: list[np.ndarray] = []
    traced_steps: list[int] = []

    def record(step: int, boards: np.ndarray, energies: np.ndarray) -> None:
        traced_steps.append(step)
        traced_boards.append(boards)
        traced_energies.append(energies)

    config = SearchConfig(chains=args.chains, max_moves=args.max_moves, seed=args.seed)
    result = focused_gibbs(energy_model, puzzle, config, trace_callback=record)
    if not result.stopped or not result.valid or result.wrong_stop:
        raise RuntimeError(f"Inference did not finish with a valid certified board: {result}")

    selected = result.selected_chain
    boards = np.stack([batch[selected] for batch in traced_boards])
    energies = np.asarray([batch[selected] for batch in traced_energies], dtype=np.float64)
    steps = np.asarray(traced_steps, dtype=np.int64)
    if not np.array_equal(boards[-1], result.board):
        raise RuntimeError("Recorded final board does not match the returned solution")
    changed: list[int | None] = [None]
    for previous, current in zip(boards[:-1], boards[1:]):
        cells = np.flatnonzero(previous != current)
        changed.append(int(cells[0]) if len(cells) else None)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    peers = sudoku_peer_mask()
    threshold = energy_model.energy_threshold + config.energy_tolerance
    with tempfile.TemporaryDirectory(prefix="cram-sudoku-gif-") as directory:
        frames = Path(directory)
        for index, (board, step, changed_cell) in enumerate(zip(boards, steps, changed)):
            image = render_frame(
                board,
                puzzle,
                int(step),
                int(steps[-1]),
                steps,
                energies,
                index,
                threshold,
                changed_cell,
                peers,
            )
            image.save(frames / f"frame-{index:05d}.png", optimize=True)
        final_png = args.output.with_suffix(".png")
        shutil.copyfile(frames / f"frame-{len(boards) - 1:05d}.png", final_png)

        concat = frames / "frames.txt"
        seconds_per_move = 1 / args.fps
        with concat.open("w") as handle:
            for index in range(len(boards)):
                path = frames / f"frame-{index:05d}.png"
                handle.write(f"file '{path}'\n")
                duration = 1.0 if index == 0 else (2.0 if index == len(boards) - 1 else seconds_per_move)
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
    trace_path.write_text(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint),
                "checkpoint_sha256": sha256(args.checkpoint),
                "puzzle": args.puzzle,
                "solution": (result.board + 1).tolist(),
                "selected_chain": selected,
                "chains": args.chains,
                "moves": int(steps[-1]),
                "initial_energy": float(energies[0]),
                "final_energy": float(energies[-1]),
                "stop_threshold": threshold,
                "energies": energies.tolist(),
                "gif": str(args.output),
                "final_png": str(args.output.with_suffix(".png")),
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "gif": str(args.output),
                "frames": len(boards),
                "moves": int(steps[-1]),
                "selected_chain": selected,
                "initial_energy": float(energies[0]),
                "final_energy": float(energies[-1]),
                "valid": result.valid,
                "trace": str(trace_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


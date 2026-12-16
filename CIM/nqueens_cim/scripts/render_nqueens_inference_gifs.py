#!/usr/bin/env python3
"""Render real Gibbs-step versus one-shot real-CIM N-Queens inference GIFs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from nqueens_cim.energy import BinaryEnergy
from nqueens_cim.inference import load_trained_model
from nqueens_cim.problem import conflict_counts, is_valid_board


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "outputs" / "n8-rawfreq-p50-r2000-x80-1000-real-20261215" / "model.pt"
EMPTY = ROOT / "outputs" / "n8-rawfreq-x80-zero104-r2000-1000-real-20261215"
CLUES = ROOT / "outputs" / "n8-x80-two-clue-zero104-r2000-1000-real-20261215"
OUTPUT = ROOT / "outputs" / "n8-inference-gifs-20261215"
WIDTH, HEIGHT, CELL, BOARD_Y = 1200, 700, 52, 132
LEFT_X, RIGHT_X, BOARD_SIZE = 79, 705, 8 * CELL
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
SYMBOL = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
COLORS = {
    "background": (244, 247, 251), "panel": (255, 255, 255),
    "ink": (35, 47, 62), "muted": (105, 117, 132), "grid": (50, 65, 79),
    "light": (236, 224, 201), "dark": (126, 155, 160),
    "gibbs": (42, 105, 165), "cim": (112, 73, 172),
    "success": (25, 139, 92), "clue": (244, 188, 66),
    "clue_outline": (135, 91, 10), "conflict": (205, 64, 73),
    "waiting": (218, 224, 232), "chart": (238, 242, 247),
}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(BOLD if bold else FONT, size)


def symbol(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(SYMBOL, size)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_cim_result(root: Path) -> tuple[dict[str, Any], np.ndarray]:
    path = root / "results.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    selected = np.asarray(payload["selection"]["selected_state"], dtype=np.int8)
    if payload.get("status") != "complete" or selected.shape != (64,) or not is_valid_board(selected, 8):
        raise ValueError(f"invalid CIM result: {path}")
    return payload, selected


def coupling(energy: BinaryEnergy) -> np.ndarray:
    result = np.zeros((energy.n_bits, energy.n_bits), dtype=np.float64)
    left, right = energy.pairs.T
    result[left, right] = energy.pair_costs
    result[right, left] = energy.pair_costs
    return result


def run_gibbs_trace(
    energy: BinaryEnergy,
    clues: set[int],
    seed: int = 0,
    maximum_moves: int = 30_000,
    high_temperature: float = 1.2,
    low_temperature: float = 0.03,
) -> dict[str, np.ndarray | int | float]:
    """Run one actual random-scan chain and retain the board after each sweep."""
    rng = np.random.default_rng(seed)
    board = np.zeros(64, dtype=np.int8)
    board[list(clues)] = 1
    free = np.asarray([index for index in range(64) if index not in clues], dtype=np.int64)
    matrix = coupling(energy)
    boards, energies, temperatures, moves = [board.copy()], [float(energy.evaluate(board))], [high_temperature], [0]
    for move in range(1, maximum_moves + 1):
        fraction = (move - 1) / max(maximum_moves - 1, 1)
        temperature = high_temperature * (low_temperature / high_temperature) ** fraction
        cell = int(rng.choice(free))
        delta = float(energy.unary[cell] + matrix[cell] @ board)
        probability_one = 1.0 / (1.0 + np.exp(np.clip(delta / temperature, -700.0, 700.0)))
        board[cell] = np.int8(rng.random() < probability_one)
        if move % len(free) == 0:
            boards.append(board.copy())
            energies.append(float(energy.evaluate(board)))
            temperatures.append(float(temperature))
            moves.append(move)
            if is_valid_board(board, 8):
                break
    else:
        raise RuntimeError("Gibbs trajectory did not reach a valid board")
    return {
        "boards": np.stack(boards), "energies": np.asarray(energies),
        "temperatures": np.asarray(temperatures), "moves": np.asarray(moves),
        "seed": seed, "maximum_moves": maximum_moves,
        "high_temperature": high_temperature, "low_temperature": low_temperature,
    }


def conflicting_cells(board: np.ndarray) -> set[int]:
    occupied = np.argwhere(np.asarray(board).reshape(8, 8) == 1)
    result: set[int] = set()
    for first in range(len(occupied)):
        r1, c1 = map(int, occupied[first])
        for second in range(first + 1, len(occupied)):
            r2, c2 = map(int, occupied[second])
            if r1 == r2 or c1 == c2 or abs(r1 - r2) == abs(c1 - c2):
                result.update((r1 * 8 + c1, r2 * 8 + c2))
    return result


def centered(draw: ImageDraw.ImageDraw, center_x: float, y: float, text: str, fill: tuple[int, int, int], text_font: ImageFont.FreeTypeFont) -> None:
    box = draw.textbbox((0, 0), text, font=text_font)
    draw.text((center_x - (box[2] - box[0]) / 2, y), text, fill=fill, font=text_font)


def draw_board(draw: ImageDraw.ImageDraw, board: np.ndarray, x: int, clues: set[int], final: bool) -> None:
    conflicts = conflicting_cells(board)
    values = np.asarray(board, dtype=np.int8).reshape(8, 8)
    for row in range(8):
        for column in range(8):
            index = row * 8 + column
            x0, y0 = x + column * CELL, BOARD_Y + row * CELL
            draw.rectangle((x0, y0, x0 + CELL, y0 + CELL), fill=COLORS["light"] if (row + column) % 2 == 0 else COLORS["dark"])
            if not values[row, column]:
                continue
            if index in clues:
                draw.ellipse((x0 + 5, y0 + 5, x0 + CELL - 5, y0 + CELL - 5), fill=COLORS["clue"], outline=COLORS["clue_outline"], width=2)
                queen_color = (63, 48, 17)
            elif index in conflicts:
                queen_color = COLORS["conflict"]
            else:
                queen_color = COLORS["success"] if final else COLORS["gibbs"]
            glyph, queen_font = "♛", symbol(34)
            box = draw.textbbox((0, 0), glyph, font=queen_font)
            draw.text((x0 + (CELL - (box[2] - box[0])) / 2, y0 + (CELL - (box[3] - box[1])) / 2 - 4), glyph, font=queen_font, fill=queen_color)
            if index in conflicts:
                draw.ellipse((x0 + CELL - 10, y0 + 4, x0 + CELL - 4, y0 + 10), fill=COLORS["conflict"])
    border = COLORS["success"] if final else COLORS["grid"]
    draw.rectangle((x - 2, BOARD_Y - 2, x + BOARD_SIZE + 2, BOARD_Y + BOARD_SIZE + 2), outline=border, width=4)
    for index in range(9):
        draw.line((x + index * CELL, BOARD_Y, x + index * CELL, BOARD_Y + BOARD_SIZE), fill=COLORS["grid"], width=1)
        draw.line((x, BOARD_Y + index * CELL, x + BOARD_SIZE, BOARD_Y + index * CELL), fill=COLORS["grid"], width=1)


def draw_energy_chart(draw: ImageDraw.ImageDraw, energies: np.ndarray, current: int, x: int) -> None:
    y, width, height = 579, BOARD_SIZE, 75
    draw.rounded_rectangle((x, y, x + width, y + height), radius=8, fill=COLORS["chart"])
    low, high = float(energies.min()), float(energies.max())
    span = max(high - low, 1e-9)
    points = []
    for index in range(current + 1):
        px = x + 10 + index / max(len(energies) - 1, 1) * (width - 20)
        py = y + height - 10 - (float(energies[index]) - low) / span * (height - 20)
        points.append((px, py))
    if len(points) > 1:
        draw.line(points, fill=COLORS["gibbs"], width=3, joint="curve")
    px, py = points[-1]
    draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=COLORS["gibbs"])
    draw.text((x + 10, y + 4), "Gibbs energy", fill=COLORS["muted"], font=font(13))


def render_frame(
    gibbs_board: np.ndarray, gibbs_energy: float, gibbs_temperature: float,
    sweep: int, total_sweeps: int, energies: np.ndarray, frame_index: int,
    cim_initial: np.ndarray, cim_final: np.ndarray, cim_energy: float,
    cim_revealed: bool, clues: set[int],
) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), COLORS["background"])
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((38, 15, 587, 678), radius=14, fill=COLORS["panel"])
    draw.rounded_rectangle((613, 15, 1162, 678), radius=14, fill=COLORS["panel"])
    centered(draw, 287, 28, "Gibbs（逐格采样）", COLORS["gibbs"], font(23, True))
    centered(draw, 913, 28, "CIM（一次求解）", COLORS["cim"], font(23, True))
    counts = conflict_counts(gibbs_board, 8)
    valid = is_valid_board(gibbs_board, 8)
    draw.text((LEFT_X, 76), f"Sweep {sweep:03d}/{total_sweeps:03d}", fill=COLORS["success"] if valid else COLORS["ink"], font=font(17, True))
    draw.text((LEFT_X + 198, 76), f"E {gibbs_energy:+.4f}", fill=COLORS["ink"], font=font(17))
    draw.text((LEFT_X, 103), f"T {gibbs_temperature:.3f}   queens {counts['queen_count']}   conflicts {counts['total_attack_pairs']}", fill=COLORS["muted"], font=font(15))
    if cim_revealed:
        counts = conflict_counts(cim_final, 8)
        draw.text((RIGHT_X, 76), "一次返回完整棋盘", fill=COLORS["success"], font=font(17, True))
        draw.text((RIGHT_X + 220, 76), f"E {cim_energy:+.4f}", fill=COLORS["ink"], font=font(17))
        draw.text((RIGHT_X, 103), f"104 replicas   queens {counts['queen_count']}   conflicts {counts['total_attack_pairs']}", fill=COLORS["muted"], font=font(15))
    else:
        draw.text((RIGHT_X, 76), "提交一次真实 CIM 任务批次", fill=COLORS["cim"], font=font(17, True))
        draw.text((RIGHT_X, 103), "硬件内部轨迹不可见，等待批次返回", fill=COLORS["muted"], font=font(15))
    draw_board(draw, gibbs_board, LEFT_X, clues, valid)
    draw_board(draw, cim_final if cim_revealed else cim_initial, RIGHT_X, clues, cim_revealed)
    draw_energy_chart(draw, energies, frame_index, LEFT_X)
    if cim_revealed:
        draw.rounded_rectangle((RIGHT_X, 579, RIGHT_X + BOARD_SIZE, 654), radius=8, fill=(235, 247, 241))
        centered(draw, RIGHT_X + BOARD_SIZE / 2, 592, "一次状态跳变：输入 → 完整终局", COLORS["success"], font(17, True))
        centered(draw, RIGHT_X + BOARD_SIZE / 2, 621, "无 Gibbs 后处理 · 无局部搜索", COLORS["muted"], font(14))
    else:
        draw.rounded_rectangle((RIGHT_X, 579, RIGHT_X + BOARD_SIZE, 654), radius=8, fill=COLORS["chart"])
        for dot in range(12):
            x0 = RIGHT_X + 67 + dot * 25
            draw.ellipse((x0, 606, x0 + 11, 617), fill=COLORS["cim"] if dot <= frame_index % 12 else COLORS["waiting"])
        centered(draw, RIGHT_X + BOARD_SIZE / 2, 627, "等待返回", COLORS["muted"], font(14))
    return image


def save_gif(frames: list[Image.Image], durations: list[int], path: Path) -> None:
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False, disposal=2)
    frames[-1].save(path.with_suffix(".png"))


def build_one(name: str, source: Path, energy: BinaryEnergy, clues: set[int]) -> dict[str, Any]:
    result, cim_board = load_cim_result(source)
    initial = np.zeros(64, dtype=np.int8)
    initial[list(clues)] = 1
    trace = run_gibbs_trace(energy, clues)
    boards = np.asarray(trace["boards"], dtype=np.int8)
    energies = np.asarray(trace["energies"], dtype=np.float64)
    temperatures = np.asarray(trace["temperatures"], dtype=np.float64)
    moves = np.asarray(trace["moves"], dtype=np.int64)
    total_sweeps = len(boards) - 1
    reveal_frame = min(6, max(2, total_sweeps // 5))
    cim_energy = float(result["selection"]["selected_float_energy"])
    frames, durations = [], []
    for index, board in enumerate(boards):
        frames.append(render_frame(board, float(energies[index]), float(temperatures[index]), index, total_sweeps, energies, index, initial, cim_board, cim_energy, index >= reveal_frame, clues))
        durations.append(650 if index == 0 else (1800 if index == total_sweeps else 80))
    gif = OUTPUT / f"n8-{name}-gibbs-vs-real-cim.gif"
    save_gif(frames, durations, gif)
    trace_path = gif.with_name(gif.stem + "-gibbs-trace.npz")
    np.savez_compressed(trace_path, boards=boards, energies=energies, temperatures=temperatures, moves=moves, clues=np.asarray(sorted(clues)), cim_selected_state=cim_board)
    metadata = {
        "schema": "nqueens-gibbs-vs-real-cim-gif-v1", "name": name,
        "comparison_is_update_pattern_not_wall_clock": True,
        "gibbs": {"method": "single-chain random-scan single-site annealed Gibbs", "seed": int(trace["seed"]), "sweeps": total_sweeps, "moves": int(moves[-1]), "final_energy": float(energies[-1]), "final_valid": bool(is_valid_board(boards[-1], 8)), "temperature_start": float(trace["high_temperature"]), "temperature_end_at_solution": float(temperatures[-1])},
        "cim": {"source_results": str((source / "results.json").resolve()), "source_results_sha256": sha256(source / "results.json"), "visible_state_transitions": 1, "internal_hardware_trajectory_available": False, "replicas": 104, "selected_energy": cim_energy, "selected_valid": True, "post_cim_gibbs_sweeps": 0, "post_cim_local_moves": 0},
        "clue_indices_zero_based": sorted(clues), "gif": str(gif.resolve()), "gif_sha256": sha256(gif), "png": str(gif.with_suffix('.png').resolve()), "png_sha256": sha256(gif.with_suffix('.png')), "gibbs_trace": str(trace_path.resolve()), "gibbs_trace_sha256": sha256(trace_path), "frame_count": len(frames), "duration_ms": int(sum(durations)), "cim_reveal_frame": reveal_frame,
    }
    gif.with_suffix(".json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata


def main() -> int:
    model, payload = load_trained_model(CHECKPOINT, require_complete=True)
    if model.n != 8 or int(payload.get("step", -1)) != 79:
        raise ValueError("renderer requires the completed 80-round N=8 model")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    energy = model.to_binary_energy()
    records = [build_one("empty-board", EMPTY, energy, set()), build_one("two-clue-board", CLUES, energy, {4, 10})]
    print(json.dumps(records, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

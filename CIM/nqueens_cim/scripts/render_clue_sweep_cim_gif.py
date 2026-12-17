#!/usr/bin/env python3
"""Render the packed real-CIM 0..7 clue sweep as a 2x4 GIF."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from nqueens_cim.problem import is_valid_board


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs" / "n8-clues0to7-packed-1000-real-20261215"
OUTPUT = ROOT / "outputs" / "n8-inference-gifs-20261215"
GIF = OUTPUT / "n8-clues-0-to-7-real-cim.gif"
WIDTH, HEIGHT = 1260, 750
CELL, BOARD = 31, 248
X_POSITIONS = (36, 346, 656, 966)
Y_POSITIONS = (54, 405)
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
SYMBOL = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
COLORS = {
    "background": (244, 247, 251), "panel": (255, 255, 255),
    "ink": (35, 47, 62), "muted": (107, 119, 134),
    "light": (236, 224, 201), "dark": (126, 155, 160),
    "grid": (51, 65, 79), "clue": (244, 188, 66),
    "clue_outline": (135, 91, 10), "inferred": (24, 137, 91),
    "cim": (112, 73, 172), "waiting": (215, 221, 229),
    "success_fill": (235, 247, 241),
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


def load_results() -> tuple[dict[str, Any], list[np.ndarray], list[set[int]]]:
    path = SOURCE / "results.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "complete" or payload.get("all_eight_valid") is not True:
        raise ValueError("the packed real-CIM clue sweep is incomplete")
    blocks = payload.get("blocks")
    if not isinstance(blocks, list) or len(blocks) != 8:
        raise ValueError("the clue sweep must contain eight blocks")
    boards: list[np.ndarray] = []
    clues: list[set[int]] = []
    for block_index, record in enumerate(blocks):
        board = np.asarray(record["selected_state"], dtype=np.int8)
        clue_set = set(map(int, record["clue_indices_zero_based"]))
        clue_count = int(record.get("clue_count", -1))
        if (
            clue_count < 0
            or len(clue_set) != clue_count
            or board.shape != (64,)
            or not is_valid_board(board, 8)
            or not all(board[index] for index in clue_set)
        ):
            raise ValueError(f"invalid clue-sweep block {block_index}")
        boards.append(board)
        clues.append(clue_set)
    return payload, boards, clues


def centered(draw: ImageDraw.ImageDraw, center_x: float, y: float, text: str, fill: tuple[int, int, int], text_font: ImageFont.FreeTypeFont) -> None:
    box = draw.textbbox((0, 0), text, font=text_font)
    draw.text((center_x - (box[2] - box[0]) / 2, y), text, fill=fill, font=text_font)


def draw_board(draw: ImageDraw.ImageDraw, x: int, y: int, board: np.ndarray, clues: set[int], solved: bool, pulse: int) -> None:
    values = np.asarray(board, dtype=np.int8).reshape(8, 8)
    for row in range(8):
        for column in range(8):
            index = row * 8 + column
            x0, y0 = x + column * CELL, y + row * CELL
            draw.rectangle((x0, y0, x0 + CELL, y0 + CELL), fill=COLORS["light"] if (row + column) % 2 == 0 else COLORS["dark"])
            if not values[row, column]:
                continue
            if index in clues:
                draw.ellipse((x0 + 3, y0 + 3, x0 + CELL - 3, y0 + CELL - 3), fill=COLORS["clue"], outline=COLORS["clue_outline"], width=1)
                color = (63, 48, 17)
            else:
                color = COLORS["inferred"]
            glyph, queen_font = "♛", symbol(20)
            box = draw.textbbox((0, 0), glyph, font=queen_font)
            draw.text((x0 + (CELL - (box[2] - box[0])) / 2, y0 + (CELL - (box[3] - box[1])) / 2 - 2), glyph, font=queen_font, fill=color)
    if solved:
        border, width = COLORS["inferred"], 3
    else:
        intensity = 55 + pulse * 12
        border, width = (min(160, intensity), 99, min(210, intensity + 50)), 2
    draw.rectangle((x - 2, y - 2, x + BOARD + 2, y + BOARD + 2), outline=border, width=width)
    for index in range(9):
        draw.line((x + index * CELL, y, x + index * CELL, y + BOARD), fill=COLORS["grid"], width=1)
        draw.line((x, y + index * CELL, x + BOARD, y + index * CELL), fill=COLORS["grid"], width=1)


def render_frame(payload: dict[str, Any], boards: list[np.ndarray], clues: list[set[int]], solved: bool, pulse: int) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), COLORS["background"])
    draw = ImageDraw.Draw(image)
    for index in range(8):
        row, column = divmod(index, 4)
        x, y = X_POSITIONS[column], Y_POSITIONS[row]
        draw.rounded_rectangle((x - 15, y - 42, x + BOARD + 15, y + BOARD + 43), radius=12, fill=COLORS["panel"])
        if payload.get("clue_schedule") == "seven-clues-eight-distinct-first-row-columns-v1":
            first_row = sorted(cell for cell in clues[index] if cell < 8)
            if len(first_row) != 1:
                raise ValueError("distinct seven-clue board must fix exactly one row-1 queen")
            label = f"7个线索 · 首行第 {first_row[0] + 1} 列"
        else:
            label = f"固定 {len(clues[index])} 个线索"
        centered(draw, x + BOARD / 2, y - 35, label, COLORS["ink"], font(17, True))
        if solved:
            displayed = boards[index]
        else:
            displayed = np.zeros(64, dtype=np.int8)
            if clues[index]:
                displayed[np.asarray(sorted(clues[index]), dtype=np.int64)] = 1
        draw_board(draw, x, y, displayed, clues[index], solved, pulse)
        if solved:
            energy = float(payload["blocks"][index]["selected_float_energy"])
            draw.rounded_rectangle((x, y + BOARD + 8, x + BOARD, y + BOARD + 34), radius=7, fill=COLORS["success_fill"])
            centered(draw, x + BOARD / 2, y + BOARD + 10, f"合法  ✓    E {energy:+.4f}", COLORS["inferred"], font(14, True))
        else:
            for dot in range(8):
                x0 = x + 57 + dot * 20
                color = COLORS["cim"] if dot <= pulse % 8 else COLORS["waiting"]
                draw.ellipse((x0, y + BOARD + 16, x0 + 8, y + BOARD + 24), fill=color)
    if solved:
        if payload.get("single_packed_remote_task") is False:
            status = "零线索正式推理 + 条件打包任务：8 / 8 合法且终局各不相同"
        else:
            status = f"一次 {int(payload['packed_spins'])}-spin 真实 CIM 返回：8 / 8 全部合法"
        centered(draw, WIDTH / 2, 721, status, COLORS["inferred"], font(17, True))
    else:
        if payload.get("single_packed_remote_task") is False:
            status = "真实 CIM：零线索104 replicas + 1～7线索并行条件推理"
        else:
            status = "同一次 1000-spin CIM 提交 · 8 个条件问题并行求解"
        centered(draw, WIDTH / 2, 721, status, COLORS["cim"], font(16, True))
    return image


def main() -> int:
    payload, boards, clues = load_results()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frames = [render_frame(payload, boards, clues, False, pulse) for pulse in range(10)]
    frames.append(render_frame(payload, boards, clues, True, 0))
    durations = [900] + [120] * 9 + [3000]
    frames[0].save(GIF, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False, disposal=2)
    frames[-1].save(GIF.with_suffix(".png"))
    metadata = {
        "schema": "nqueens-n8-clues0to7-packed-real-cim-gif-v1",
        "source_results": str((SOURCE / "results.json").resolve()),
        "source_results_sha256": sha256(SOURCE / "results.json"),
        "single_packed_remote_task": bool(payload.get("single_packed_remote_task")),
        "packed_spins": int(payload["packed_spins"]),
        "returned_rows": int(payload["returned_rows"]),
        "clue_counts": [len(value) for value in clues],
        "all_eight_valid": True,
        "unique_solution_count": int(len(np.unique(np.stack(boards), axis=0))),
        "all_eight_distinct": bool(len(np.unique(np.stack(boards), axis=0)) == 8),
        "visible_cim_state_transitions": 1,
        "post_cim_gibbs_sweeps": 0,
        "post_cim_local_moves": 0,
        "gif": str(GIF.resolve()),
        "gif_sha256": sha256(GIF),
        "png": str(GIF.with_suffix('.png').resolve()),
        "png_sha256": sha256(GIF.with_suffix('.png')),
        "frame_count": len(frames),
        "duration_ms": sum(durations),
    }
    GIF.with_suffix(".json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

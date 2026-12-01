#!/usr/bin/env python3
"""Render the section-9 zero-perturbation real-CIM inference flow.

The animation is an offline, fail-closed visualization of one completed real
Kaiwu task.  It reads the recorded test artifact and the corresponding raw
``(100, 990)`` checkpoint, validates both, and never calls the network or SDK.

The Kaiwu interface exposes one completed Sampling batch rather than its
internal dynamics.  Accordingly, the board remains at the clue state while
the task is running and is revealed only after the entire batch returns.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import pickle
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from cram4x4_cim.energy import CRAM4x4
from cram4x4_cim.kaiwu_backend import normalize_spin_result


WIDTH, HEIGHT = 1280, 800
CELL = 58
BOARD_SIZE = CELL * 4

REGULAR_FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc")
BOLD_FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")

COLORS = {
    "background": (246, 248, 252),
    "panel": (255, 255, 255),
    "ink": (31, 41, 55),
    "muted": (101, 116, 139),
    "line": (203, 213, 225),
    "grid": (55, 70, 93),
    "grid_light": (184, 194, 208),
    "clue": (55, 108, 166),
    "clue_text": (255, 255, 255),
    "free": (248, 250, 253),
    "result": (230, 247, 238),
    "purple": (111, 78, 170),
    "purple_soft": (235, 229, 248),
    "blue_soft": (228, 239, 251),
    "green": (36, 139, 91),
    "green_soft": (226, 246, 236),
    "orange": (199, 126, 28),
    "orange_soft": (255, 239, 207),
    "red": (194, 57, 68),
    "waiting": (226, 232, 241),
}


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = BOLD_FONT if bold else REGULAR_FONT
    return ImageFont.truetype(str(path), size=size)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compact_board(values: np.ndarray, *, blanks: bool = False) -> str:
    board = np.asarray(values, dtype=np.int64).reshape(16)
    if blanks:
        return "".join("." if value < 0 else str(int(value) + 1) for value in board)
    return "".join(str(int(value) + 1) for value in board)


class RestrictedNumpyUnpickler(pickle.Unpickler):
    """Load only ndarray-related globals from a Kaiwu result checkpoint."""

    _ALLOWED = {
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
    }

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(
                f"checkpoint references forbidden global {module}.{name}"
            )
        return super().find_class(module, name)


@dataclass(frozen=True)
class Evidence:
    case_index: int
    puzzle: np.ndarray
    target: np.ndarray
    output: np.ndarray
    candidates: np.ndarray
    energies: np.ndarray
    valid_mask: np.ndarray
    selected_index: int
    wall_seconds: float
    remote_seconds: float
    raw_shape: tuple[int, int]
    raw_result_sha256: str
    matrix_sha256: str
    raw_checkpoint: Path
    raw_checkpoint_sha256: str
    model_checkpoint: Path
    model_checkpoint_sha256: str
    task_name: str
    onehot_penalty: float
    matrix_scale: float
    unary_scale: float
    pairwise_scale: float

    @property
    def target_hits(self) -> int:
        return int(np.all(self.candidates == self.target, axis=1).sum())

    @property
    def unique_candidates(self) -> int:
        return int(len(np.unique(self.candidates, axis=0)))

    @property
    def selected_energy(self) -> float:
        return float(self.energies[self.selected_index])

    @property
    def most_common_wrong_count(self) -> int:
        wrong = self.candidates[~np.all(self.candidates == self.target, axis=1)]
        if not len(wrong):
            return 0
        return int(np.unique(wrong, axis=0, return_counts=True)[1].max())


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_evidence(results_path: Path, case_index: int) -> Evidence:
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    _require(payload.get("status") == "complete", "inference artifact is not complete")
    configuration = payload.get("configuration")
    _require(isinstance(configuration, dict), "missing inference configuration")
    records = payload.get("results")
    _require(isinstance(records, list), "missing inference records")
    matches = [record for record in records if record.get("case_index") == case_index]
    _require(len(matches) == 1, f"expected exactly one case {case_index}")
    record = matches[0]

    _require(float(configuration.get("unary_scale", -1.0)) == 0.0, "unary scale is not zero")
    _require(float(configuration.get("pairwise_scale", -1.0)) == 0.0, "pairwise scale is not zero")
    _require(int(configuration.get("samples_per_puzzle", -1)) == 30, "expected 30 candidates")
    _require(int(configuration.get("cim_sample_number", -1)) == 100, "expected 100 Sampling rows")
    _require(int(configuration.get("physical_spins_per_block", -1)) == 33, "expected 33 spins per block")
    _require(int(configuration.get("blocks_per_task", -1)) == 30, "expected 30 blocks per task")
    _require(int(configuration.get("cim_max_spins", -1)) == 1000, "expected the 1000-spin profile")
    _require(configuration.get("selection_policy") == "energy_only", "selection is not energy-only")

    diagnostics = record.get("conditional_diagnostics")
    _require(isinstance(diagnostics, dict), "missing conditional diagnostics")
    sampler = diagnostics.get("sampler")
    _require(isinstance(sampler, dict), "missing sampler diagnostics")
    _require(sampler.get("evidence") == "real-cim", "artifact is not real-CIM evidence")
    _require(sampler.get("hardware_generated") is True, "hardware-generated flag is absent")
    _require(sampler.get("candidate_policy") == "blockwise_map", "candidate policy is not blockwise_map")
    _require(int(sampler.get("tasks", -1)) == 1, "case did not use exactly one CIM task")
    _require(sampler.get("returned_rows_per_task") == [100], "raw batch is not 100 rows")
    _require(sampler.get("submitted_blocks_per_task") == [30], "task did not pack 30 blocks")
    _require(int(sampler.get("onehot_valid_candidates", -1)) == 30, "not all block winners are one-hot valid")
    _require(int(sampler.get("onehot_invalid_candidates", -1)) == 0, "artifact contains invalid one-hot winners")
    _require(int(sampler.get("physical_spins_per_block", -1)) == 33, "sampler block width differs")

    candidates = np.asarray(diagnostics.get("candidate_boards"), dtype=np.int64)
    energies = np.asarray(diagnostics.get("candidate_energies"), dtype=np.float64)
    valid_mask = np.asarray(diagnostics.get("candidate_valid_mask"), dtype=bool)
    selected_index = int(diagnostics.get("selected_index", -1))
    _require(candidates.shape == (30, 16), "candidate boards must have shape (30,16)")
    _require(energies.shape == (30,), "candidate energies must have shape (30,)")
    _require(valid_mask.shape == (30,), "candidate valid mask must have shape (30,)")
    _require(np.isfinite(energies).all(), "candidate energies are non-finite")
    _require(0 <= selected_index < 30, "selected candidate index is out of range")
    _require(energies[selected_index] == energies.min(), "selected candidate is not a floating-energy minimum")

    puzzle = np.asarray(record.get("puzzle_internal"), dtype=np.int64)
    target = np.asarray(record.get("target_internal"), dtype=np.int64)
    output = np.asarray(record.get("output_internal"), dtype=np.int64)
    _require(puzzle.shape == target.shape == output.shape == (16,), "board evidence has a wrong shape")
    _require(int((puzzle >= 0).sum()) == 8, "expected exactly eight clues")
    _require(np.array_equal(candidates[selected_index], output), "selected candidate differs from output")
    _require(bool(record.get("exact")) and np.array_equal(output, target), "chosen example is not exact")
    _require(bool(record.get("valid")), "chosen example is not Sudoku-valid")

    task_records = sampler.get("backend_task_records")
    _require(isinstance(task_records, list) and len(task_records) == 1, "expected one backend record")
    task_record = task_records[0]
    _require(task_record.get("returned_shape") == [100, 990], "backend shape is not (100,990)")
    _require(int(task_record.get("submitted_spins", -1)) == 990, "backend did not receive 990 spins")
    result_files = task_record.get("checkpoint_result_files")
    _require(isinstance(result_files, list) and len(result_files) == 1, "expected one raw checkpoint")
    raw_checkpoint = results_path.parent / "kaiwu_checkpoints" / result_files[0]
    _require(raw_checkpoint.is_file(), f"missing raw checkpoint: {raw_checkpoint}")
    with raw_checkpoint.open("rb") as handle:
        raw = normalize_spin_result(RestrictedNumpyUnpickler(handle).load(), 990)
    _require(raw.shape == (100, 990), f"raw checkpoint shape is {raw.shape}, expected (100,990)")
    raw = np.ascontiguousarray(raw)
    raw_result_sha256 = hashlib.sha256(raw.tobytes(order="C")).hexdigest()
    _require(raw_result_sha256 == task_record.get("result_sha256"), "raw result hash mismatch")

    model_checkpoint = Path(str(configuration.get("checkpoint", "")))
    _require(model_checkpoint.is_file(), f"missing model checkpoint: {model_checkpoint}")
    model_checkpoint_sha256 = sha256_file(model_checkpoint)
    _require(model_checkpoint_sha256 == configuration.get("checkpoint_sha256"), "model hash mismatch")
    checkpoint = torch.load(model_checkpoint, map_location="cpu", weights_only=True)
    model = CRAM4x4(dtype=checkpoint["K"].dtype)
    with torch.no_grad():
        model.K.copy_(checkpoint["K"])
        model.B.copy_(checkpoint["B"])
    recomputed = np.asarray(model.to_categorical().evaluate(candidates), dtype=np.float64)
    _require(np.allclose(recomputed, energies, rtol=0.0, atol=1e-10), "floating CRAM energies do not reproduce")

    return Evidence(
        case_index=case_index,
        puzzle=puzzle,
        target=target,
        output=output,
        candidates=candidates,
        energies=energies,
        valid_mask=valid_mask,
        selected_index=selected_index,
        wall_seconds=float(record["wall_seconds"]),
        remote_seconds=float(record["remote_task_seconds"]),
        raw_shape=(100, 990),
        raw_result_sha256=raw_result_sha256,
        matrix_sha256=str(task_record["matrix_sha256"]),
        raw_checkpoint=raw_checkpoint,
        raw_checkpoint_sha256=sha256_file(raw_checkpoint),
        model_checkpoint=model_checkpoint,
        model_checkpoint_sha256=model_checkpoint_sha256,
        task_name=str(task_record["task_name"]),
        onehot_penalty=float(configuration["onehot_penalty"]),
        matrix_scale=float(configuration["matrix_scale"]),
        unary_scale=float(configuration["unary_scale"]),
        pairwise_scale=float(configuration["pairwise_scale"]),
    )


def draw_centered(
    draw: ImageDraw.ImageDraw,
    center_x: float,
    y: float,
    text: str,
    *,
    fill: tuple[int, int, int],
    text_font: ImageFont.FreeTypeFont,
) -> None:
    box = draw.textbbox((0, 0), text, font=text_font)
    draw.text((center_x - (box[2] - box[0]) / 2, y), text, fill=fill, font=text_font)


def draw_board(
    draw: ImageDraw.ImageDraw,
    board: np.ndarray,
    puzzle: np.ndarray,
    *,
    x: int,
    y: int,
    reveal_free: bool,
    final: bool = False,
) -> None:
    for cell in range(16):
        row, col = divmod(cell, 4)
        x0, y0 = x + col * CELL, y + row * CELL
        x1, y1 = x0 + CELL, y0 + CELL
        clue = bool(puzzle[cell] >= 0)
        fill = COLORS["clue"] if clue else (COLORS["result"] if final else COLORS["free"])
        draw.rectangle((x0, y0, x1, y1), fill=fill)
        value = int(board[cell])
        if clue or (reveal_free and value >= 0):
            digit = str(value + 1)
            digit_font = font(30, bold=clue)
            box = draw.textbbox((0, 0), digit, font=digit_font)
            draw.text(
                (
                    x0 + (CELL - (box[2] - box[0])) / 2,
                    y0 + (CELL - (box[3] - box[1])) / 2 - 4,
                ),
                digit,
                fill=COLORS["clue_text"] if clue else COLORS["ink"],
                font=digit_font,
            )
    for index in range(5):
        width = 4 if index % 2 == 0 else 1
        color = COLORS["grid"] if width == 4 else COLORS["grid_light"]
        gx, gy = x + index * CELL, y + index * CELL
        draw.line((gx, y, gx, y + BOARD_SIZE), fill=color, width=width)
        draw.line((x, gy, x + BOARD_SIZE, gy), fill=color, width=width)


STAGES = ("题面", "条件化", "33 spins", "打包 990", "真机批量", "30 winners", "输出")


def draw_stage_track(draw: ImageDraw.ImageDraw, active: int) -> None:
    x0, x1, y = 76, WIDTH - 76, 78
    step = (x1 - x0) / (len(STAGES) - 1)
    draw.line((x0, y, x1, y), fill=COLORS["line"], width=3)
    if active > 0:
        draw.line((x0, y, x0 + active * step, y), fill=COLORS["purple"], width=4)
    for index, label in enumerate(STAGES):
        x = x0 + index * step
        fill = COLORS["purple"] if index <= active else COLORS["waiting"]
        draw.ellipse((x - 9, y - 9, x + 9, y + 9), fill=fill)
        if index == active:
            draw.ellipse((x - 13, y - 13, x + 13, y + 13), outline=COLORS["purple"], width=3)
        draw_centered(
            draw,
            x,
            91,
            label,
            fill=COLORS["ink"] if index == active else COLORS["muted"],
            text_font=font(13, bold=index == active),
        )


def draw_panel(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    draw.rounded_rectangle(box, radius=14, fill=COLORS["panel"])


def draw_static_sides(draw: ImageDraw.ImageDraw, evidence: Evidence, *, reveal: bool) -> None:
    draw_panel(draw, (35, 125, 330, 610))
    draw_panel(draw, (950, 125, 1245, 610))

    draw_centered(draw, 182, 145, "输入题面", fill=COLORS["clue"], text_font=font(21, bold=True))
    draw_centered(draw, 182, 177, "8 clues · 8 free cells", fill=COLORS["muted"], text_font=font(14))
    draw_board(
        draw,
        evidence.puzzle,
        evidence.puzzle,
        x=66,
        y=218,
        reveal_free=False,
    )
    draw.rounded_rectangle((69, 480, 296, 558), radius=9, fill=COLORS["blue_soft"])
    draw.text((84, 491), "冻结的浮点 CRAM", fill=COLORS["ink"], font=font(15, bold=True))
    draw.text((84, 520), "K: 120×4×4", fill=COLORS["clue"], font=font(14))
    draw.text((195, 520), "B: 16×4", fill=COLORS["clue"], font=font(14))

    title_color = COLORS["green"] if reveal else COLORS["muted"]
    draw_centered(draw, 1097, 145, "完整棋盘输出", fill=title_color, text_font=font(21, bold=True))
    draw_centered(
        draw,
        1097,
        177,
        "整批返回后一次显现" if not reveal else "浮点 CRAM argmin",
        fill=COLORS["muted"],
        text_font=font(14),
    )
    draw_board(
        draw,
        evidence.output if reveal else evidence.puzzle,
        evidence.puzzle,
        x=981,
        y=218,
        reveal_free=reveal,
        final=reveal,
    )
    if reveal:
        draw.rounded_rectangle((982, 480, 1212, 558), radius=9, fill=COLORS["green_soft"])
        draw.text((997, 490), f"Energy  {evidence.selected_energy:+.6f}", fill=COLORS["green"], font=font(16, bold=True))
        draw.text((997, 523), "事后 validator：合法且正确", fill=COLORS["green"], font=font(14))
    else:
        draw.rounded_rectangle((982, 480, 1212, 558), radius=9, fill=COLORS["waiting"])
        draw_centered(draw, 1097, 498, "等待 CIM 整批返回", fill=COLORS["muted"], text_font=font(15, bold=True))
        draw_centered(draw, 1097, 528, "没有可见的内部棋盘轨迹", fill=COLORS["muted"], text_font=font(13))


def draw_model_intro(draw: ImageDraw.ImageDraw) -> None:
    draw_centered(draw, 640, 151, "输入新题面，不更新参数", fill=COLORS["ink"], text_font=font(22, bold=True))
    draw.rounded_rectangle((476, 222, 804, 329), radius=14, fill=COLORS["blue_soft"])
    draw_centered(draw, 640, 239, "训练完成的能量函数", fill=COLORS["clue"], text_font=font(19, bold=True))
    draw_centered(draw, 640, 276, "Eθ(x) = Σ B_i(x_i) + Σ K_ij(x_i,x_j)", fill=COLORS["ink"], text_font=font(17))
    draw_centered(draw, 640, 372, "推理只搜索自由格", fill=COLORS["muted"], text_font=font(18))


def draw_conditioning(draw: ImageDraw.ImageDraw, evidence: Evidence) -> None:
    draw_centered(draw, 640, 151, "精确代入 8 个固定 clues", fill=COLORS["ink"], text_font=font(22, bold=True))
    free = np.flatnonzero(evidence.puzzle < 0)
    for index, cell in enumerate(free):
        row, col = divmod(index, 4)
        x, y = 456 + col * 92, 225 + row * 92
        draw.rounded_rectangle((x, y, x + 72, y + 64), radius=10, fill=COLORS["purple_soft"])
        draw_centered(draw, x + 36, y + 7, f"格 {cell}", fill=COLORS["purple"], text_font=font(15, bold=True))
        draw_centered(draw, x + 36, y + 34, "1·2·3·4", fill=COLORS["ink"], text_font=font(13))
    draw_centered(draw, 640, 444, "16 格问题  →  只保留 8 个自由变量", fill=COLORS["purple"], text_font=font(18, bold=True))
    draw_centered(draw, 640, 481, "clue 与 free 的耦合已经折叠进新的单格代价 B′", fill=COLORS["muted"], text_font=font(14))


def draw_encoding(draw: ImageDraw.ImageDraw) -> None:
    draw_centered(draw, 640, 151, "每个自由格展开为 4 个 one-hot bit", fill=COLORS["ink"], text_font=font(22, bold=True))
    for index in range(8):
        row, col = divmod(index, 4)
        x, y = 438 + col * 101, 220 + row * 98
        draw.text((x, y), f"free {index}", fill=COLORS["muted"], font=font(12))
        for bit in range(4):
            bx = x + bit * 20
            draw.rounded_rectangle((bx, y + 28, bx + 14, y + 42), radius=3, fill=COLORS["purple"])
    draw.rounded_rectangle((522, 420, 758, 468), radius=10, fill=COLORS["orange_soft"])
    draw_centered(draw, 640, 429, "+ 1 个参考自旋", fill=COLORS["orange"], text_font=font(17, bold=True))
    draw_centered(draw, 640, 494, "8×4 logical bits + 1 reference = 33 spins", fill=COLORS["purple"], text_font=font(18, bold=True))
    draw_centered(draw, 640, 531, "unary_scale=0 · pairwise_scale=0 · 无显式 Gumbel 扰动", fill=COLORS["muted"], text_font=font(14))


def draw_packing(draw: ImageDraw.ImageDraw, filled: int) -> None:
    draw_centered(draw, 640, 151, "把同一个 33-spin 条件问题并行复制 30 份", fill=COLORS["ink"], text_font=font(21, bold=True))
    for index in range(30):
        row, col = divmod(index, 6)
        x, y = 424 + col * 72, 208 + row * 59
        active = index < filled
        fill = COLORS["purple"] if active else COLORS["waiting"]
        text_fill = (255, 255, 255) if active else COLORS["muted"]
        draw.rounded_rectangle((x, y, x + 54, y + 42), radius=7, fill=fill)
        draw_centered(draw, x + 27, y + 8, "33", fill=text_fill, text_font=font(14, bold=True))
    draw_centered(draw, 640, 521, f"{filled:02d}/30 blocks", fill=COLORS["purple"], text_font=font(16, bold=True))
    draw.rounded_rectangle((444, 558, 836, 575), radius=8, fill=COLORS["waiting"])
    if filled:
        draw.rounded_rectangle((444, 558, 444 + int(392 * filled / 30), 575), radius=8, fill=COLORS["purple"])


def draw_remote_task(draw: ImageDraw.ImageDraw, evidence: Evidence, progress: float) -> None:
    draw_centered(draw, 640, 151, "一次提交给真实 Kaiwu CIM", fill=COLORS["ink"], text_font=font(22, bold=True))
    draw.rounded_rectangle((472, 214, 808, 393), radius=24, fill=COLORS["purple_soft"])
    draw_centered(draw, 640, 236, "CIM Sampling", fill=COLORS["purple"], text_font=font(25, bold=True))
    draw_centered(draw, 640, 286, "990-spin block-diagonal matrix", fill=COLORS["ink"], text_font=font(16))
    draw_centered(draw, 640, 323, "30 个副本并行搜索", fill=COLORS["purple"], text_font=font(18, bold=True))
    draw_centered(draw, 640, 361, "内部连续动力学不由接口返回", fill=COLORS["muted"], text_font=font(13))
    elapsed = evidence.remote_seconds * progress
    draw.text((466, 437), f"远程任务 {elapsed:05.1f} / {evidence.remote_seconds:.1f} s", fill=COLORS["muted"], font=font(14))
    draw.rounded_rectangle((466, 470, 814, 490), radius=9, fill=COLORS["waiting"])
    if progress:
        draw.rounded_rectangle((466, 470, 466 + int(348 * progress), 490), radius=9, fill=COLORS["purple"])
    draw_centered(draw, 640, 523, "等待期间棋盘不逐格变化；完成后整批返回", fill=COLORS["ink"], text_font=font(15, bold=True))


def draw_raw_batch(draw: ImageDraw.ImageDraw) -> None:
    draw_centered(draw, 640, 151, "一次返回完整批次：(100, 990)", fill=COLORS["ink"], text_font=font(22, bold=True))
    x0, y0 = 419, 205
    dx, dy = 14, 3
    for row in range(100):
        for block in range(30):
            shade = COLORS["purple"] if (row * 17 + block * 7) % 19 == 0 else COLORS["line"]
            x, y = x0 + block * dx, y0 + row * dy
            draw.rectangle((x, y, x + 3, y + 2), fill=shade)
    draw.text((419, 514), "30 blocks →", fill=COLORS["muted"], font=font(13))
    draw.text((821, 514), "← 100 rows", fill=COLORS["muted"], font=font(13))
    draw_centered(draw, 640, 548, "100 rows × 30 blocks = 3000 个原始 block 状态", fill=COLORS["purple"], text_font=font(17, bold=True))
    draw_centered(draw, 640, 578, "这些行是同一次批量返回，不是 100 个时间步", fill=COLORS["muted"], text_font=font(13))


def draw_energy_rerank(draw: ImageDraw.ImageDraw, evidence: Evidence, reveal_count: int) -> None:
    draw_centered(draw, 640, 143, "每个 block 先留 1 个整数能量 winner：3000 → 30", fill=COLORS["ink"], text_font=font(19, bold=True))
    draw_centered(draw, 640, 173, f"30 个 winner 共 {evidence.unique_candidates} 种棋盘，再用原始浮点 K、B 重评分", fill=COLORS["muted"], text_font=font(14))

    left, top, right, bottom = 416, 225, 858, 472
    draw.rectangle((left, top, right, bottom), outline=COLORS["line"], width=2)
    lo, hi = float(evidence.energies.min()), float(evidence.energies.max())
    pad = max((hi - lo) * 0.08, 1e-3)
    lo -= pad
    hi += pad
    draw.text((376, top - 7), f"{hi:+.2f}", fill=COLORS["muted"], font=font(11))
    draw.text((376, bottom - 11), f"{lo:+.2f}", fill=COLORS["muted"], font=font(11))
    draw.text((424, 482), "candidate index 0 … 29", fill=COLORS["muted"], font=font(12))
    draw.text((744, 482), "能量越低越好 ↓", fill=COLORS["purple"], font=font(12, bold=True))

    minimum = float(evidence.energies.min())
    count = min(max(reveal_count, 0), 30)
    for index in range(count):
        energy = float(evidence.energies[index])
        x = left + 12 + index / 29 * (right - left - 24)
        y = top + 10 + (hi - energy) / (hi - lo) * (bottom - top - 20)
        tied_minimum = np.isclose(energy, minimum, rtol=0.0, atol=1e-12)
        color = COLORS["purple"] if tied_minimum else COLORS["muted"]
        radius = 6 if index == evidence.selected_index else 4
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        if index == evidence.selected_index:
            draw.ellipse((x - 10, y - 10, x + 10, y + 10), outline=COLORS["orange"], width=3)
            draw.text(
                (x + 12, y - 18),
                f"argmin #{evidence.selected_index}",
                fill=COLORS["orange"],
                font=font(12, bold=True),
            )

    draw.rounded_rectangle((420, 519, 860, 584), radius=10, fill=COLORS["purple_soft"])
    if count == 30:
        unique, counts = np.unique(evidence.candidates, axis=0, return_counts=True)
        most_common = unique[int(np.argmax(counts))]
        most_common_count = int(counts.max())
        most_common_energy = float(
            evidence.energies[np.flatnonzero(np.all(evidence.candidates == most_common, axis=1))[0]]
        )
        draw.text((438, 528), f"最低能量棋盘：×{evidence.target_hits}  E={minimum:+.6f}", fill=COLORS["purple"], font=font(14, bold=True))
        draw.text((438, 555), f"最常见棋盘：×{most_common_count}  E={most_common_energy:+.6f}  · 不是多数投票", fill=COLORS["ink"], font=font(13))
    else:
        draw_centered(draw, 640, 539, f"正在重评分 {count:02d}/30", fill=COLORS["purple"], text_font=font(15, bold=True))


def draw_final_selection(draw: ImageDraw.ImageDraw, evidence: Evidence) -> None:
    draw_centered(draw, 640, 151, "浮点 CRAM 能量最低者成为最终输出", fill=COLORS["ink"], text_font=font(22, bold=True))
    draw.rounded_rectangle((454, 225, 826, 330), radius=14, fill=COLORS["purple_soft"])
    draw_centered(draw, 640, 242, "x* = argmin Eθ(x)", fill=COLORS["purple"], text_font=font(25, bold=True))
    draw_centered(draw, 640, 285, f"candidate #{evidence.selected_index} · {evidence.selected_energy:+.6f}", fill=COLORS["ink"], text_font=font(17))
    draw.rounded_rectangle((490, 374, 790, 440), radius=12, fill=COLORS["green_soft"])
    draw_centered(draw, 640, 386, "一次提交 · 一批返回", fill=COLORS["green"], text_font=font(18, bold=True))
    draw_centered(draw, 640, 414, "→ 一个完整棋盘", fill=COLORS["green"], text_font=font(18, bold=True))
    draw_centered(draw, 640, 491, "Sudoku validator 只在选择完成后做结果审计", fill=COLORS["muted"], text_font=font(14))


def render_frame(
    evidence: Evidence,
    *,
    stage: int,
    packing_count: int = 30,
    remote_progress: float = 0.0,
    rerank_count: int = 30,
) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), COLORS["background"])
    draw = ImageDraw.Draw(image)
    draw_centered(
        draw,
        WIDTH / 2,
        18,
        "零扰动 CIM 单批推理：一次真机任务得到完整棋盘",
        fill=COLORS["ink"],
        text_font=font(24, bold=True),
    )
    draw_centered(
        draw,
        WIDTH / 2,
        48,
        f"真实 test case {evidence.case_index} · unary/pairwise scale = 0/0",
        fill=COLORS["muted"],
        text_font=font(13),
    )
    draw_stage_track(draw, stage)
    draw_static_sides(draw, evidence, reveal=stage == 6)
    draw_panel(draw, (350, 125, 930, 610))

    if stage == 0:
        draw_model_intro(draw)
    elif stage == 1:
        draw_conditioning(draw, evidence)
    elif stage == 2:
        draw_encoding(draw)
    elif stage == 3:
        draw_packing(draw, packing_count)
    elif stage == 4:
        if remote_progress < 1.0:
            draw_remote_task(draw, evidence, remote_progress)
        else:
            draw_raw_batch(draw)
    elif stage == 5:
        draw_energy_rerank(draw, evidence, rerank_count)
    elif stage == 6:
        draw_final_selection(draw, evidence)
    else:
        raise ValueError(f"unknown stage {stage}")

    draw.rounded_rectangle((35, 630, 1245, 762), radius=13, fill=(237, 241, 247))
    facts = (
        f"33 spins/block  ·  30 blocks = 990/1000 spins  ·  1 real task  ·  "
        f"returned (100,990)  ·  remote {evidence.remote_seconds:.3f} s"
    )
    draw_centered(draw, WIDTH / 2, 647, facts, fill=COLORS["ink"], text_font=font(15, bold=True))
    if stage < 4:
        footer = "同一条件能量的 30 个并行副本；差异来自 CIM Sampling，而不是显式 Gumbel 扰动。"
    elif stage == 4:
        footer = "真机只返回完成后的整批样本；GIF 没有伪造 CIM 内部连续动力学。"
    elif stage == 5:
        footer = "3000 个原始 block 状态 → 每 block 一个整数能量 winner → 30 个浮点能量候选。"
    else:
        footer = (
            f"本例中最常见错误棋盘有 {evidence.most_common_wrong_count} 票，"
            f"正确棋盘有 {evidence.target_hits} 票；能量排序而非多数票选出了正确解。"
        )
    draw_centered(draw, WIDTH / 2, 688, footer, fill=COLORS["muted"], text_font=font(14))
    draw_centered(
        draw,
        WIDTH / 2,
        724,
        f"播放时间已压缩；显示的 {evidence.remote_seconds:.3f} s 是 SDK 记录的真实远程任务耗时。",
        fill=COLORS["muted"],
        text_font=font(13),
    )
    return image


def encode_gif(frames: list[tuple[Image.Image, float]], output: Path, fps: int) -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to encode the GIF")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pure-cim-inference-flow-") as directory:
        root = Path(directory)
        concat = root / "frames.txt"
        lines: list[str] = []
        for index, (image, duration) in enumerate(frames):
            path = root / f"frame-{index:04d}.png"
            image.save(path, optimize=True)
            lines.append(f"file '{path}'\n")
            lines.append(f"duration {duration:.8f}\n")
        lines.append(f"file '{root / f'frame-{len(frames) - 1:04d}.png'}'\n")
        concat.write_text("".join(lines), encoding="utf-8")
        palette = root / "palette.png"
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "concat", "-safe", "0", "-i", str(concat),
                "-vf", f"fps={fps},palettegen=max_colors=256:stats_mode=full",
                str(palette),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "concat", "-safe", "0", "-i", str(concat),
                "-i", str(palette),
                "-lavfi", f"fps={fps}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
                "-loop", "0", str(output),
            ],
            check=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("outputs/pure-cim-allrows-test16-20261130a/results.json"),
    )
    parser.add_argument("--case-index", type=int, default=8)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/pure-cim-zero-perturbation-inference-flow.gif"),
    )
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()
    if args.case_index < 0 or args.fps < 1:
        parser.error("case-index must be nonnegative and fps must be positive")

    evidence = load_evidence(args.results.resolve(), args.case_index)
    frames: list[tuple[Image.Image, float]] = [
        (render_frame(evidence, stage=0), 1.30),
        (render_frame(evidence, stage=1), 1.35),
        (render_frame(evidence, stage=2), 1.45),
    ]
    for count in (0, 5, 10, 15, 20, 25, 30):
        frames.append((render_frame(evidence, stage=3, packing_count=count), 0.13 if count < 30 else 0.85))
    for progress in np.linspace(0.0, 1.0, 25, endpoint=False):
        frames.append((render_frame(evidence, stage=4, remote_progress=float(progress)), 0.09))
    frames.append((render_frame(evidence, stage=4, remote_progress=1.0), 1.55))
    for count in (5, 10, 15, 20, 25, 30):
        frames.append((render_frame(evidence, stage=5, rerank_count=count), 0.15 if count < 30 else 1.85))
    final_frame = render_frame(evidence, stage=6)
    frames.append((final_frame, 3.0))

    output = args.output.resolve()
    encode_gif(frames, output, args.fps)
    final_png = output.with_suffix(".png")
    final_frame.save(final_png, optimize=True)
    trace_path = output.with_suffix(".json")
    trace = {
        "scope": "offline visualization of section-9 zero-perturbation real-CIM inference",
        "network_used": False,
        "case_index": evidence.case_index,
        "puzzle": compact_board(evidence.puzzle, blanks=True),
        "target": compact_board(evidence.target),
        "output": compact_board(evidence.output),
        "exact": bool(np.array_equal(evidence.output, evidence.target)),
        "configuration": {
            "clues": int((evidence.puzzle >= 0).sum()),
            "free_cells": int((evidence.puzzle < 0).sum()),
            "logical_spins_per_block": 32,
            "physical_spins_per_block": 33,
            "blocks": 30,
            "packed_spins": 990,
            "device_capacity": 1000,
            "returned_rows": 100,
            "raw_block_states": 3000,
            "candidate_policy": "blockwise_map",
            "onehot_penalty": evidence.onehot_penalty,
            "matrix_scale": evidence.matrix_scale,
            "unary_scale": evidence.unary_scale,
            "pairwise_scale": evidence.pairwise_scale,
        },
        "real_cim": {
            "task_name": evidence.task_name,
            "returned_shape": list(evidence.raw_shape),
            "remote_seconds": evidence.remote_seconds,
            "case_wall_seconds": evidence.wall_seconds,
            "matrix_sha256": evidence.matrix_sha256,
            "raw_result_sha256": evidence.raw_result_sha256,
            "raw_checkpoint": str(evidence.raw_checkpoint),
            "raw_checkpoint_file_sha256": evidence.raw_checkpoint_sha256,
        },
        "floating_cram": {
            "model_checkpoint": str(evidence.model_checkpoint),
            "model_checkpoint_sha256": evidence.model_checkpoint_sha256,
            "candidate_count": len(evidence.candidates),
            "unique_candidates": evidence.unique_candidates,
            "candidate_boards": [compact_board(board) for board in evidence.candidates],
            "candidate_energies": evidence.energies.tolist(),
            "selected_index": evidence.selected_index,
            "selected_energy": evidence.selected_energy,
            "target_hits": evidence.target_hits,
            "valid_after_selection_audit": int(evidence.valid_mask.sum()),
        },
        "animation": {
            "gif": str(output),
            "final_png": str(final_png),
            "frames": len(frames),
            "fps": args.fps,
            "time_compressed": True,
            "cim_internal_trajectory_available": False,
        },
    }
    trace_path.write_text(
        json.dumps(trace, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "gif": str(output),
                "final_png": str(final_png),
                "trace": str(trace_path),
                "frames": len(frames),
                "case_index": evidence.case_index,
                "remote_seconds": evidence.remote_seconds,
                "selected_energy": evidence.selected_energy,
                "network_used": False,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

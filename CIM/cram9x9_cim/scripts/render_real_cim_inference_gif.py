#!/usr/bin/env python3
"""Render an evidence-backed one-shot 9x9 real-CIM inference GIF.

This is deliberately not a fake iterative trajectory.  The candidate frames
are alternative replica MAP winners returned by the same inference batch;
their order is the learned floating-point CRAM energy ranking recorded in the
real inference result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cram9x9_cim.sudoku import is_valid_solution, parse_puzzle


WIDTH, HEIGHT = 1040, 680
BOARD_X, BOARD_Y, CELL = 42, 105, 56
PANEL_X = 590
EXPECTED_EXPERIMENT = "9x9 frozen CRAM real-CIM conditional inference"
EXPECTED_PUZZLES = 5
EXPECTED_REMOTE_TASKS = 75
EXPECTED_REPLICAS_PER_PUZZLE = 30
EXPECTED_REMOTE_TASKS_PER_PUZZLE = 15
PROVENANCE_HASH_FIELDS = (
    "checkpoint_sha256",
    "checkpoint_parameter_sha256",
    "training_manifest_sha256",
    "training_subset_sha256",
    "preflight_contract_sha256",
    "reviewed_preflight_plan_sha256",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_sha256(value: Any, *, label: str) -> str:
    """Return a canonical-looking SHA-256 or fail closed."""

    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{label} must be a 64-character SHA-256")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{label} must be hexadecimal") from error
    return value


def _parse_complete_board(text: Any, *, label: str) -> np.ndarray:
    """Parse a complete board without assuming that it is Sudoku-valid."""

    if not isinstance(text, str):
        raise ValueError(f"{label} must be an 81-digit string")
    compact = "".join(text.split())
    if len(compact) != 81 or any(char not in "123456789" for char in compact):
        raise ValueError(f"{label} must contain exactly 81 digits in 1..9")
    return np.asarray([int(char) - 1 for char in compact], dtype=np.int64)


def _record_verification(
    record: dict[str, Any], *, expected_order: int, preflight_hash: str
) -> dict[str, Any]:
    """Recompute all candidate facts used by the visualization.

    Candidate validity is reporting-only. It is checked only after the
    recorded selection is proved to be a learned-energy global minimum, so
    this audit cannot turn the Sudoku rule checker into a selector.
    """

    if int(record.get("order", -1)) != expected_order:
        raise ValueError("record order is not the contiguous formal order")
    puzzle = parse_puzzle(record.get("puzzle", ""))
    prediction = _parse_complete_board(
        record.get("prediction"), label=f"record {expected_order} prediction"
    )
    if int(record.get("clues", -1)) != int(np.sum(puzzle >= 0)):
        raise ValueError("record clue count differs from its puzzle")
    if int(record.get("free_cells", -1)) != int(np.sum(puzzle < 0)):
        raise ValueError("record free-cell count differs from its puzzle")

    recomputed_prediction_valid = bool(is_valid_solution(prediction, puzzle))
    if not isinstance(record.get("valid"), bool):
        raise ValueError("record valid must be a JSON boolean")
    if bool(record["valid"]) != recomputed_prediction_valid:
        raise ValueError("record valid differs from a fresh Sudoku validation")

    diagnostics = record.get("diagnostics")
    if not isinstance(diagnostics, dict):
        raise ValueError("record diagnostics must be one object")
    sampler = diagnostics.get("sampler")
    if not isinstance(sampler, dict):
        raise ValueError("record sampler diagnostics are missing")
    if (
        sampler.get("hardware_generated") is not True
        or sampler.get("evidence") != "real-cim"
    ):
        raise ValueError("GIF source is not marked as real-CIM hardware evidence")
    if diagnostics.get("solution_oracle_used_for_selection") is not False:
        raise ValueError("GIF source used a Sudoku oracle for candidate selection")
    if diagnostics.get("selection_policy") != "learned_float_energy_only":
        raise ValueError("candidate selection is not learned float CRAM energy only")
    if diagnostics.get("candidate_generation_policy") != (
        "at_most_one_strictly_decoded_integer_MAP_winner_per_"
        "zero_perturbation_replica"
    ):
        raise ValueError("candidate generation is not zero-perturbation replica MAP")
    if (
        sampler.get("unary_scale") != 0.0
        or sampler.get("pairwise_scale") != 0.0
        or sampler.get("candidate_policy") != "blockwise_map"
        or sampler.get("sudoku_oracle_filtering") is not False
        or int(sampler.get("post_cim_gibbs_sweeps", -1)) != 0
        or int(sampler.get("post_cim_local_moves", -1)) != 0
    ):
        raise ValueError("runtime sampler used perturbation, repair, or oracle filtering")

    try:
        candidate_source = np.asarray(diagnostics["candidate_boards"])
        energies = np.asarray(
            diagnostics["candidate_float_energies"], dtype=np.float64
        )
        multiplicity_source = np.asarray(diagnostics["candidate_multiplicities"])
        valid_source = diagnostics["candidate_valid_reporting_only"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("candidate evidence is missing or malformed") from error
    if not np.issubdtype(candidate_source.dtype, np.integer):
        raise ValueError("candidate boards must be integer-valued evidence")
    candidates = candidate_source.astype(np.int64, copy=False)
    if candidates.ndim != 2 or candidates.shape[1] != 81 or len(candidates) < 1:
        raise ValueError("candidate board evidence must have shape (N,81), N>=1")
    if np.any((candidates < 0) | (candidates >= 9)):
        raise ValueError("candidate boards must contain only values 0..8")
    if (
        energies.ndim != 1
        or len(energies) != len(candidates)
        or not np.isfinite(energies).all()
    ):
        raise ValueError("candidate energies must be one finite value per board")
    if (
        multiplicity_source.ndim != 1
        or len(multiplicity_source) != len(candidates)
        or not np.issubdtype(multiplicity_source.dtype, np.integer)
    ):
        raise ValueError("candidate multiplicities must be one integer per board")
    multiplicities = multiplicity_source.astype(np.int64, copy=False)
    if np.any(multiplicities <= 0):
        raise ValueError("candidate multiplicities must all be positive")
    if (
        not isinstance(valid_source, list)
        or len(valid_source) != len(candidates)
        or any(not isinstance(value, bool) for value in valid_source)
    ):
        raise ValueError("candidate validity evidence must be one boolean per board")
    valid = np.asarray(valid_source, dtype=bool)

    clue_mask = puzzle >= 0
    if not np.all(candidates[:, clue_mask] == puzzle[None, clue_mask]):
        raise ValueError("a candidate board does not preserve all puzzle clues")
    if len(np.unique(candidates, axis=0)) != len(candidates):
        raise ValueError("candidate_boards are not the recorded unique candidates")
    recomputed_valid = np.asarray(
        [is_valid_solution(candidate, puzzle) for candidate in candidates],
        dtype=bool,
    )
    if not np.array_equal(valid, recomputed_valid):
        raise ValueError("candidate validity array differs from fresh Sudoku validation")

    requested = int(diagnostics.get("requested_replicas", -1))
    retained = int(diagnostics.get("retained_replica_candidates", -1))
    rejected = int(diagnostics.get("rejected_replica_candidates", -1))
    if requested != EXPECTED_REPLICAS_PER_PUZZLE or retained + rejected != requested:
        raise ValueError("replica accounting differs from the formal 30-replica plan")
    if int(multiplicities.sum()) != retained:
        raise ValueError("candidate multiplicities do not sum to retained replicas")
    if int(diagnostics.get("candidate_count", -1)) != retained:
        raise ValueError("candidate_count differs from retained replica candidates")
    if int(diagnostics.get("unique_candidate_count", -1)) != len(candidates):
        raise ValueError("unique_candidate_count differs from candidate evidence")

    selected = int(diagnostics.get("selected_unique_index", -1))
    if not 0 <= selected < len(candidates):
        raise ValueError("selected candidate index is out of range")
    minimum = float(energies.min())
    minimum_mask = energies == minimum
    if not bool(minimum_mask[selected]):
        raise ValueError("selected candidate is not a global minimum float-energy candidate")
    if not np.array_equal(candidates[selected], prediction):
        raise ValueError("recorded prediction differs from selected candidate")
    prediction_energy = float(record.get("prediction_energy", np.nan))
    if not np.isfinite(prediction_energy) or not np.isclose(
        energies[selected], prediction_energy, rtol=1e-12, atol=1e-12
    ):
        raise ValueError("recorded prediction energy differs from selected candidate")
    if diagnostics.get("selected_valid_reporting_only") is not bool(valid[selected]):
        raise ValueError("selected candidate validity diagnostic is inconsistent")
    if not np.isclose(
        float(diagnostics.get("minimum_energy", np.nan)),
        minimum,
        rtol=1e-12,
        atol=1e-12,
    ):
        raise ValueError("recorded minimum energy differs from candidate evidence")
    if int(diagnostics.get("selected_multiplicity", -1)) != int(
        multiplicities[selected]
    ):
        raise ValueError("selected multiplicity differs from candidate evidence")

    remote_tasks = int(record.get("remote_tasks", -1))
    if remote_tasks != EXPECTED_REMOTE_TASKS_PER_PUZZLE:
        raise ValueError("record remote-task count differs from the formal plan")
    if int(sampler.get("tasks", -1)) != remote_tasks:
        raise ValueError("sampler task count differs from the record")
    dataset_solution = _parse_complete_board(
        record.get("dataset_solution"),
        label=f"record {expected_order} dataset solution",
    )
    if not is_valid_solution(dataset_solution, puzzle):
        raise ValueError("dataset solution is not a valid completion of the puzzle")
    if not isinstance(record.get("equals_dataset_solution"), bool) or bool(
        record["equals_dataset_solution"]
    ) != bool(np.array_equal(prediction, dataset_solution)):
        raise ValueError("equals_dataset_solution differs from the recorded boards")

    matrix_evidence = record.get("matrix_hash_evidence")
    nested_matrix_evidence = diagnostics.get("matrix_hash_evidence")
    if not isinstance(matrix_evidence, dict) or matrix_evidence != nested_matrix_evidence:
        raise ValueError("record and diagnostic matrix-hash evidence differ")
    if (
        matrix_evidence.get("offline_preflight_match") is not True
        or matrix_evidence.get("preflight_contract_sha256") != preflight_hash
    ):
        raise ValueError("submitted matrices are not bound to the preflight contract")

    return {
        "record_order": expected_order,
        "dataset_index": int(record["dataset_index"]),
        "prediction_validity_recomputed": True,
        "all_candidates_preserve_clues": True,
        "candidate_validity_array_recomputed": True,
        "multiplicities_positive_and_sum_to_retained": True,
        "selected_is_global_minimum_float_energy": True,
        "minimum_tie_count": int(minimum_mask.sum()),
        "prediction_and_energy_match_selected_candidate": True,
        "submitted_matrices_match_preflight": True,
    }


def _validate_formal_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Fail closed unless this is the complete five-puzzle formal result."""

    if (
        not isinstance(summary, dict)
        or summary.get("experiment") != EXPECTED_EXPERIMENT
    ):
        raise ValueError("results are not the formal 9x9 real-CIM inference experiment")
    records = summary.get("records")
    if not isinstance(records, list) or len(records) != EXPECTED_PUZZLES:
        raise ValueError("formal GIF requires exactly five puzzle records")
    if int(summary.get("puzzles", -1)) != EXPECTED_PUZZLES:
        raise ValueError("summary puzzle count is not five")
    if (
        int(summary.get("planned_remote_tasks", -1)) != EXPECTED_REMOTE_TASKS
        or int(summary.get("actual_remote_tasks", -1)) != EXPECTED_REMOTE_TASKS
    ):
        raise ValueError("formal GIF requires planned/actual remote tasks of 75/75")
    if int(summary.get("replicas_per_puzzle", -1)) != EXPECTED_REPLICAS_PER_PUZZLE:
        raise ValueError("formal GIF requires 30 replicas per puzzle")

    provenance_hashes = {
        field: _require_sha256(summary.get(field), label=field)
        for field in PROVENANCE_HASH_FIELDS
    }
    if summary.get("formal_recompilation_matches_reviewed_preflight") is not True:
        raise ValueError("formal recompilation is not bound to the reviewed preflight")
    if summary.get("all_submitted_matrices_match_preflight") is not True:
        raise ValueError("not every submitted matrix matches the preflight")
    if summary.get("solution_oracle_used_for_selection") is not False:
        raise ValueError("formal results used a Sudoku oracle for selection")
    if summary.get("perturbation_during_inference") is not False:
        raise ValueError("formal results used perturbation during inference")
    if int(summary.get("training_evaluation_solution_overlap", -1)) != 0:
        raise ValueError("formal inference records training/evaluation solution overlap")
    sampler = summary.get("sampler")
    if not isinstance(sampler, dict):
        raise ValueError("formal summary sampler configuration is missing")
    if (
        sampler.get("unary_scale") != 0.0
        or sampler.get("pairwise_scale") != 0.0
        or sampler.get("candidate_policy") != "blockwise_map"
    ):
        raise ValueError("formal inference sampler is not zero-perturbation blockwise MAP")
    if summary.get("selection_policy") != (
        "minimum learned float CRAM energy among replica winners"
    ):
        raise ValueError("formal summary selection policy is not learned energy only")

    indices = [int(record.get("dataset_index", -1)) for record in records]
    puzzles = [record.get("puzzle") for record in records]
    if len(set(indices)) != EXPECTED_PUZZLES or len(set(puzzles)) != EXPECTED_PUZZLES:
        raise ValueError("formal GIF requires five unique puzzles and dataset indices")
    selected_indices = summary.get("selected_dataset_indices")
    if (
        not isinstance(selected_indices, list)
        or [int(value) for value in selected_indices] != indices
    ):
        raise ValueError("selected dataset indices differ from the record order")

    record_checks = [
        _record_verification(
            record,
            expected_order=order,
            preflight_hash=provenance_hashes["preflight_contract_sha256"],
        )
        for order, record in enumerate(records)
    ]
    if sum(int(record["remote_tasks"]) for record in records) != EXPECTED_REMOTE_TASKS:
        raise ValueError("record remote-task counts do not sum to 75")

    return {
        "formal_summary_validated": True,
        "five_unique_puzzles_validated": True,
        "planned_and_actual_remote_tasks_75": True,
        "provenance_hashes_present": True,
        "reviewed_preflight_recompiled_and_submissions_matched": True,
        "no_solution_oracle_used_for_selection": True,
        "no_inference_perturbation": True,
        "all_records_recomputed": True,
        "record_checks": record_checks,
    }


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
        if bold
        else Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
        if bold
        else Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    path = next((item for item in candidates if item.is_file()), None)
    if path is None:
        raise RuntimeError("no usable CJK/DejaVu font was found")
    return ImageFont.truetype(str(path), size=size)


def _conflict_mask(board: np.ndarray) -> np.ndarray:
    values = np.asarray(board, dtype=np.int64).reshape(9, 9)
    conflicts = np.zeros((9, 9), dtype=bool)
    for row in range(9):
        for col in range(9):
            value = values[row, col]
            if value < 0:
                continue
            row_hits = np.sum(values[row] == value)
            col_hits = np.sum(values[:, col] == value)
            box = values[(row // 3) * 3 : (row // 3 + 1) * 3, (col // 3) * 3 : (col // 3 + 1) * 3]
            if row_hits > 1 or col_hits > 1 or np.sum(box == value) > 1:
                conflicts[row, col] = True
    return conflicts.reshape(-1)


def _draw_board(
    image: Image.Image,
    board: np.ndarray,
    puzzle: np.ndarray,
    *,
    selected: bool = False,
) -> None:
    draw = ImageDraw.Draw(image)
    colors = {
        "grid": (52, 63, 82),
        "light": (174, 184, 199),
        "clue": (42, 99, 164),
        "clue_text": (255, 255, 255),
        "free": (255, 255, 255),
        "candidate": (235, 244, 255),
        "selected": (226, 247, 237),
        "conflict": (255, 225, 228),
        "ink": (30, 40, 56),
        "conflict_dot": (198, 48, 64),
    }
    values = np.asarray(board, dtype=np.int64).reshape(-1)
    clues = np.asarray(puzzle, dtype=np.int64).reshape(-1)
    conflicts = _conflict_mask(values)
    for cell, value in enumerate(values):
        row, col = divmod(cell, 9)
        x0, y0 = BOARD_X + col * CELL, BOARD_Y + row * CELL
        x1, y1 = x0 + CELL, y0 + CELL
        clue = clues[cell] >= 0
        fill = colors["clue"] if clue else colors["free"]
        if not clue and value >= 0:
            fill = colors["selected"] if selected else colors["candidate"]
        if not clue and conflicts[cell]:
            fill = colors["conflict"]
        draw.rectangle((x0, y0, x1, y1), fill=fill)
        if value >= 0:
            text = str(int(value) + 1)
            digit_font = _font(27, bold=clue)
            box = draw.textbbox((0, 0), text, font=digit_font)
            draw.text(
                (
                    x0 + (CELL - (box[2] - box[0])) / 2,
                    y0 + (CELL - (box[3] - box[1])) / 2 - 4,
                ),
                text,
                fill=colors["clue_text"] if clue else colors["ink"],
                font=digit_font,
            )
        if conflicts[cell]:
            draw.ellipse((x1 - 11, y0 + 5, x1 - 4, y0 + 12), fill=colors["conflict_dot"])
    for index in range(10):
        width = 4 if index % 3 == 0 else 1
        color = colors["grid"] if width == 4 else colors["light"]
        x = BOARD_X + index * CELL
        y = BOARD_Y + index * CELL
        draw.line((x, BOARD_Y, x, BOARD_Y + 9 * CELL), fill=color, width=width)
        draw.line((BOARD_X, y, BOARD_X + 9 * CELL, y), fill=color, width=width)


def _base_frame(phase: str, subtitle: str) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), (247, 249, 252))
    draw = ImageDraw.Draw(image)
    draw.text((42, 22), phase, fill=(28, 39, 56), font=_font(29, bold=True))
    draw.text((42, 64), subtitle, fill=(91, 105, 125), font=_font(16))
    return image


def _draw_metric(draw: ImageDraw.ImageDraw, y: int, label: str, value: str) -> int:
    draw.text((PANEL_X, y), label, fill=(96, 109, 129), font=_font(15))
    draw.text((PANEL_X, y + 24), value, fill=(30, 40, 56), font=_font(21, bold=True))
    return y + 65


def _draw_energy_ranking(
    image: Image.Image,
    energies: np.ndarray,
    valid: np.ndarray,
    selected_index: int,
    *,
    limit: int = 12,
) -> None:
    draw = ImageDraw.Draw(image)
    order = np.argsort(energies, kind="stable")[:limit]
    draw.text((PANEL_X, 335), "浮点 CRAM 能量排序", fill=(30, 40, 56), font=_font(18, bold=True))
    minimum = float(energies.min())
    maximum = float(energies.max())
    span = max(maximum - minimum, 1e-12)
    for row, index in enumerate(order):
        y = 374 + row * 22
        normalized = (float(energies[index]) - minimum) / span
        width = 45 + int(255 * normalized)
        color = (35, 143, 91) if int(index) == selected_index else (75, 121, 177)
        draw.rectangle((PANEL_X + 84, y + 3, PANEL_X + 84 + width, y + 15), fill=color)
        marker = "✓" if bool(valid[index]) else "×"
        draw.text(
            (PANEL_X, y - 2),
            f"{int(index):02d} {marker}",
            fill=(69, 83, 103),
            font=_font(13),
        )
        draw.text(
            (PANEL_X + 398, y - 2),
            f"{float(energies[index]):+.3f}",
            fill=(30, 40, 56),
            font=_font(13),
        )


def build_frames(
    summary: dict[str, Any], record: dict[str, Any], *, max_candidates: int
) -> tuple[list[Image.Image], dict[str, Any]]:
    try:
        verification = _validate_formal_summary(summary)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        if isinstance(error, ValueError):
            raise
        raise ValueError("formal results contain malformed evidence") from error
    record_order = int(record.get("order", -1))
    if (
        not 0 <= record_order < len(summary["records"])
        or summary["records"][record_order] != record
    ):
        raise ValueError("selected GIF record is not bound to the formal summary")
    diagnostics = record["diagnostics"]
    sampler = diagnostics.get("sampler", {})
    if (
        sampler.get("hardware_generated") is not True
        or sampler.get("evidence") != "real-cim"
    ):
        raise ValueError("GIF source is not marked as real-CIM hardware evidence")
    if diagnostics.get("solution_oracle_used_for_selection") is not False:
        raise ValueError("GIF source used a Sudoku oracle for candidate selection")
    puzzle = parse_puzzle(record["puzzle"])
    prediction = _parse_complete_board(record["prediction"], label="prediction")
    candidates = np.asarray(diagnostics["candidate_boards"], dtype=np.int64)
    energies = np.asarray(diagnostics["candidate_float_energies"], dtype=np.float64)
    multiplicities = np.asarray(
        diagnostics["candidate_multiplicities"], dtype=np.int64
    )
    valid = np.asarray(diagnostics["candidate_valid_reporting_only"], dtype=bool)
    selected = int(diagnostics["selected_unique_index"])
    if candidates.ndim != 2 or candidates.shape[1] != 81:
        raise ValueError("candidate board evidence must have shape (N,81)")
    if not (len(candidates) == len(energies) == len(multiplicities) == len(valid)):
        raise ValueError("candidate evidence arrays have inconsistent lengths")
    if not 0 <= selected < len(candidates):
        raise ValueError("selected candidate index is out of range")
    if not np.array_equal(candidates[selected], prediction):
        raise ValueError("recorded prediction differs from selected candidate")
    if not np.isclose(energies[selected], float(record["prediction_energy"])):
        raise ValueError("recorded prediction energy differs from candidate evidence")

    frames: list[Image.Image] = []
    first = _base_frame("题面", "蓝色格子是固定 clues；空格在提交前被条件消元")
    _draw_board(first, puzzle, puzzle)
    draw = ImageDraw.Draw(first)
    y = 125
    y = _draw_metric(draw, y, "数据集行", str(record["dataset_index"]))
    y = _draw_metric(
        draw, y, "线索 / 自由格", f"{record['clues']} / {record['free_cells']}"
    )
    _draw_metric(
        draw,
        y,
        "训练集重叠",
        str(summary.get("training_evaluation_solution_overlap", 0)),
    )
    frames.append(first)

    compiled = _base_frame(
        "条件能量 → Ising → CIM",
        "clues 精确并入自由格偏置；推理阶段扰动尺度为 0",
    )
    _draw_board(compiled, puzzle, puzzle)
    draw = ImageDraw.Draw(compiled)
    y = 125
    y = _draw_metric(draw, y, "自由逻辑 spins", str(diagnostics["logical_spins"]))
    y = _draw_metric(
        draw,
        y,
        "参考 / 物理 spins",
        f"{diagnostics.get('reference_spins', 1)} / {diagnostics['physical_spins']}",
    )
    y = _draw_metric(
        draw, y, "请求 replicas", str(diagnostics["requested_replicas"])
    )
    _draw_metric(
        draw,
        y,
        "真实远端任务",
        str(record.get("remote_tasks", sampler.get("tasks", 0))),
    )
    frames.append(compiled)

    order = np.argsort(energies, kind="stable")[: max(1, max_candidates)]
    for rank, index in enumerate(order, start=1):
        candidate = _base_frame(
            "同一批次的并行候选",
            f"候选能量排名 {rank}/{len(candidates)}；这些帧不是迭代搜索轨迹",
        )
        _draw_board(
            candidate, candidates[index], puzzle, selected=int(index) == selected
        )
        draw = ImageDraw.Draw(candidate)
        y = 125
        y = _draw_metric(draw, y, "候选 ID", str(int(index)))
        y = _draw_metric(
            draw, y, "浮点 CRAM 能量", f"{float(energies[index]):+.6f}"
        )
        y = _draw_metric(draw, y, "replica 重数", str(int(multiplicities[index])))
        _draw_metric(
            draw,
            y,
            "Sudoku 检查（仅报告）",
            "合法" if valid[index] else "不合法",
        )
        frames.append(candidate)

    rerank = _base_frame(
        "一次性返回后重排",
        "只按训练得到的浮点 CRAM 能量选择；Sudoku 规则不参与选择",
    )
    _draw_board(rerank, prediction, puzzle, selected=True)
    draw = ImageDraw.Draw(rerank)
    draw.text(
        (PANEL_X, 120),
        f"{diagnostics['requested_replicas']} replicas → "
        f"{diagnostics['retained_replica_candidates']} 保留 → "
        f"{diagnostics['unique_candidate_count']} 唯一",
        fill=(30, 40, 56),
        font=_font(17, bold=True),
    )
    draw.text(
        (PANEL_X, 162),
        f"选择 candidate {selected}，E = {float(energies[selected]):+.6f}",
        fill=(35, 143, 91),
        font=_font(18, bold=True),
    )
    _draw_energy_ranking(rerank, energies, valid, selected)
    frames.append(rerank)

    final = _base_frame(
        "输出棋盘",
        f"真实 CIM 推理墙钟 {float(record['seconds']):.3f} s（含提交与轮询）",
    )
    _draw_board(final, prediction, puzzle, selected=True)
    draw = ImageDraw.Draw(final)
    y = 125
    y = _draw_metric(
        draw,
        y,
        "最终浮点 CRAM 能量",
        f"{float(record['prediction_energy']):+.6f}",
    )
    y = _draw_metric(
        draw, y, "行 / 列 / 宫验证", "通过" if record["valid"] else "未通过"
    )
    _draw_metric(
        draw,
        y,
        "与数据集答案一致",
        "是" if record["equals_dataset_solution"] else "否",
    )
    frames.append(final)

    trace = {
        "dataset_index": int(record["dataset_index"]),
        "record_order": int(record["order"]),
        "candidate_frames_are_parallel_not_iterative": True,
        "requested_replicas": int(diagnostics["requested_replicas"]),
        "retained_replica_candidates": int(diagnostics["retained_replica_candidates"]),
        "unique_candidate_count": int(len(candidates)),
        "displayed_candidate_indices_in_energy_order": [int(index) for index in order],
        "selected_unique_index": selected,
        "selected_energy": float(energies[selected]),
        "selected_valid_reporting_only": bool(valid[selected]),
        "candidate_energies": energies.tolist(),
        "candidate_multiplicities": multiplicities.tolist(),
        "candidate_valid_reporting_only": valid.tolist(),
        "prediction_is_valid": bool(is_valid_solution(prediction, puzzle)),
        "verification_conclusions": verification,
    }
    return frames, trace


def _select_record(
    summary: dict[str, Any], record_order: int | None, dataset_index: int | None
) -> dict[str, Any]:
    records = list(summary.get("records", []))
    if not records:
        raise ValueError("results contain no puzzle records")
    if dataset_index is not None:
        matches = [
            record
            for record in records
            if int(record["dataset_index"]) == dataset_index
        ]
        if len(matches) != 1:
            raise ValueError("dataset index does not identify exactly one record")
        return matches[0]
    if record_order is not None:
        if not 0 <= record_order < len(records):
            raise ValueError("record order is out of range")
        return records[record_order]
    valid = [record for record in records if record.get("valid") is True]
    if not valid:
        raise ValueError("results contain no solved record to use as the default demo")
    return valid[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--record-order", type=int)
    parser.add_argument("--dataset-index", type=int)
    parser.add_argument("--max-candidates", type=int, default=8)
    parser.add_argument("--allow-invalid", action="store_true")
    args = parser.parse_args()
    if args.record_order is not None and args.dataset_index is not None:
        parser.error("choose either --record-order or --dataset-index")
    if args.max_candidates < 1:
        parser.error("max-candidates must be positive")
    if not args.results.is_file():
        parser.error("results file does not exist")
    final_png = args.output.with_suffix(".png")
    trace_path = args.output.with_suffix(".json")
    existing_outputs = [
        str(path) for path in (args.output, final_png, trace_path) if path.exists()
    ]
    if existing_outputs:
        parser.error(
            "refusing to overwrite existing GIF/PNG/JSON output: "
            + ", ".join(existing_outputs)
        )
    try:
        summary = json.loads(args.results.read_text(encoding="utf-8"))
        _validate_formal_summary(summary)
        record = _select_record(summary, args.record_order, args.dataset_index)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        parser.error(f"invalid formal results: {error}")
    if not args.allow_invalid and record.get("valid") is not True:
        parser.error("selected record is not solved; pass --allow-invalid for debugging")
    try:
        frames, trace = build_frames(
            summary, record, max_candidates=args.max_candidates
        )
    except ValueError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    durations = [1200, 1400] + [650] * (len(frames) - 4) + [1800, 2600]
    frames[0].save(
        args.output,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=False,
        disposal=2,
    )
    frames[-1].save(final_png, optimize=True)
    trace.update(
        {
            "scope": "evidence-backed one-shot real-CIM inference visualization",
            "results": str(args.results.resolve()),
            "results_sha256": _sha256(args.results),
            "checkpoint_sha256": summary["checkpoint_sha256"],
            "model_parameter_sha256": summary["checkpoint_parameter_sha256"],
            "training_manifest_sha256": summary["training_manifest_sha256"],
            "training_subset_sha256": summary["training_subset_sha256"],
            "preflight_contract_sha256": summary["preflight_contract_sha256"],
            "reviewed_preflight_plan_sha256": summary[
                "reviewed_preflight_plan_sha256"
            ],
            "gif": str(args.output.resolve()),
            "gif_sha256": _sha256(args.output),
            "final_png": str(final_png.resolve()),
            "final_png_sha256": _sha256(final_png),
            "frames": len(frames),
            "durations_ms": durations,
        }
    )
    trace_path.write_text(
        json.dumps(trace, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(trace, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

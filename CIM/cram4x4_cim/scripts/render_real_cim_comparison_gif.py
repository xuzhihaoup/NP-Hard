#!/usr/bin/env python3
"""Render honest Focused-Gibbs versus real-Kaiwu inference GIFs.

The Kaiwu API exposes only a completed batch, not the machine's internal
continuous dynamics.  Consequently the right panel stays at the clue board
while the remote task is running and changes only when the whole batch returns.
The raw spins are replayed from an existing SDK checkpoint; this script has no
network fallback and cannot create a remote task.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from cram4x4_cim.energy import CRAM4x4
from cram4x4_cim.evaluation import compact_board, generate_unique_puzzle_suite
from cram4x4_cim.focused_search import (
    FocusedGibbsConfig,
    calibrate_focused_gibbs,
    focused_gibbs_solve,
)
from cram4x4_cim.kaiwu_backend import (
    CIMRequest,
    KaiwuPerturbAndMapSampler,
    normalize_spin_result,
)
from cram4x4_cim.sudoku import enumerate_solutions, is_valid_solution


WIDTH, HEIGHT = 1200, 760
BOARD_Y = 158
CELL = 76
LEFT_X = 142
RIGHT_X = 752

COLORS = {
    "background": (247, 249, 252),
    "panel": (255, 255, 255),
    "ink": (30, 41, 59),
    "muted": (99, 115, 137),
    "grid": (60, 75, 96),
    "grid_light": (183, 193, 207),
    "clue": (52, 105, 159),
    "clue_text": (255, 255, 255),
    "free": (255, 255, 255),
    "free_final": (232, 247, 239),
    "changed": (255, 237, 176),
    "conflict": (255, 228, 230),
    "danger": (197, 55, 69),
    "success": (34, 139, 91),
    "focused": (45, 105, 170),
    "cim": (111, 78, 170),
    "waiting": (226, 231, 239),
}

REGULAR_FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc")
BOLD_FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = BOLD_FONT if bold else REGULAR_FONT
    return ImageFont.truetype(str(path), size=size)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class RestrictedNumpyUnpickler(pickle.Unpickler):
    """Load only the NumPy ndarray objects written by the Kaiwu checkpoint."""

    _ALLOWED = {
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
    }

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(f"checkpoint references forbidden global {module}.{name}")
        return super().find_class(module, name)


class CheckpointReplayBackend:
    """Fail-closed offline replay; never imports or calls the Kaiwu SDK."""

    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.requests: list[CIMRequest] = []
        self.files: list[Path] = []

    def solve(self, request: CIMRequest) -> np.ndarray:
        matrix_hash = hashlib.sha256(request.matrix.tobytes(order="C")).hexdigest()[:12]
        if not request.task_name.endswith(matrix_hash):
            raise RuntimeError("reconstructed task name does not match the submitted matrix hash")
        matches = sorted(self.checkpoint_dir.glob(f"{request.task_name}_*_results.pkl"))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"expected exactly one offline checkpoint for {request.task_name!r}; "
                f"found {len(matches)}. Network fallback is deliberately disabled."
            )
        with matches[0].open("rb") as handle:
            raw = RestrictedNumpyUnpickler(handle).load()
        self.requests.append(request)
        self.files.append(matches[0])
        return normalize_spin_result(raw, request.matrix.shape[0])


def find_record(payload: dict[str, Any], method_id: str, case_id: str) -> dict[str, Any]:
    for run in payload["runs"]:
        if run["solver"]["method_id"] == method_id:
            for record in run["records"]:
                if record["case_id"] == case_id:
                    return record
    raise KeyError(f"missing evaluation record {method_id}/{case_id}")


def conflict_mask(board: np.ndarray) -> np.ndarray:
    values = np.asarray(board, dtype=np.int64)
    result = np.zeros(16, dtype=bool)
    for cell, value in enumerate(values):
        if value < 0:
            continue
        row, col = divmod(cell, 4)
        peers: set[int] = set(row * 4 + c for c in range(4) if c != col)
        peers.update(r * 4 + col for r in range(4) if r != row)
        box_row, box_col = (row // 2) * 2, (col // 2) * 2
        peers.update(
            r * 4 + c
            for r in range(box_row, box_row + 2)
            for c in range(box_col, box_col + 2)
            if r * 4 + c != cell
        )
        result[cell] = any(values[peer] == value for peer in peers)
    return result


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
    changed_cell: int | None = None,
    reveal_free: bool = True,
    final: bool = False,
) -> None:
    conflicts = conflict_mask(board) if reveal_free else np.zeros(16, dtype=bool)
    for cell in range(16):
        row, col = divmod(cell, 4)
        x0, y0 = x + col * CELL, y + row * CELL
        x1, y1 = x0 + CELL, y0 + CELL
        clue = puzzle[cell] >= 0
        fill = COLORS["clue"] if clue else (COLORS["free_final"] if final else COLORS["free"])
        if reveal_free and not clue and conflicts[cell]:
            fill = COLORS["conflict"]
        if changed_cell == cell and not clue:
            fill = COLORS["changed"]
        draw.rectangle((x0, y0, x1, y1), fill=fill)
        value = int(board[cell])
        if clue or (reveal_free and value >= 0):
            digit = str(value + 1)
            digit_font = font(34, bold=clue)
            box = draw.textbbox((0, 0), digit, font=digit_font)
            draw.text(
                (
                    x0 + (CELL - (box[2] - box[0])) / 2,
                    y0 + (CELL - (box[3] - box[1])) / 2 - 5,
                ),
                digit,
                fill=COLORS["clue_text"] if clue else COLORS["ink"],
                font=digit_font,
            )
        if reveal_free and conflicts[cell]:
            draw.ellipse((x1 - 12, y0 + 6, x1 - 5, y0 + 13), fill=COLORS["danger"])
        if changed_cell == cell:
            draw.rectangle(
                (x0 + 2, y0 + 2, x1 - 2, y1 - 2),
                outline=(204, 132, 22),
                width=4,
            )
    for index in range(5):
        width = 4 if index % 2 == 0 else 1
        color = COLORS["grid"] if width == 4 else COLORS["grid_light"]
        gx, gy = x + index * CELL, y + index * CELL
        draw.line((gx, y, gx, y + 4 * CELL), fill=color, width=width)
        draw.line((x, gy, x + 4 * CELL, gy), fill=color, width=width)


def draw_energy_chart(
    draw: ImageDraw.ImageDraw,
    energies: np.ndarray,
    current_index: int,
    *,
    x0: int,
    y0: int,
    width: int,
    height: int,
) -> None:
    draw.rounded_rectangle((x0, y0, x0 + width, y0 + height), radius=8, fill=(238, 242, 247))
    lo, hi = float(energies.min()), float(energies.max())
    span = max(hi - lo, 1e-9)
    points = []
    for index in range(current_index + 1):
        px = x0 + 10 + index / max(len(energies) - 1, 1) * (width - 20)
        py = y0 + height - 10 - (float(energies[index]) - lo) / span * (height - 20)
        points.append((px, py))
    if len(points) > 1:
        draw.line(points, fill=COLORS["focused"], width=3, joint="curve")
    px, py = points[-1]
    draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=COLORS["focused"])
    draw.text((x0 + 10, y0 + 4), "winning-chain energy", fill=COLORS["muted"], font=font(13))


def draw_timing_summary(
    draw: ImageDraw.ImageDraw,
    focused_seconds: float,
    cim_seconds: float,
    median_focused: float,
    median_cim: float,
) -> None:
    y = 615
    draw.rounded_rectangle((70, y, 1130, y + 79), radius=10, fill=(238, 242, 247))
    draw.text((92, y + 10), "同题端到端墙钟", fill=COLORS["ink"], font=font(16, bold=True))
    draw.rounded_rectangle((285, y + 15, 289, y + 28), radius=2, fill=COLORS["focused"])
    draw.text((300, y + 7), f"Focused  {focused_seconds:.6f} s", fill=COLORS["focused"], font=font(17, bold=True))
    draw.rounded_rectangle((515, y + 15, 875, y + 28), radius=6, fill=COLORS["cim"])
    draw.text((890, y + 7), f"CIM  {cim_seconds:.3f} s", fill=COLORS["cim"], font=font(17, bold=True))
    ratio = cim_seconds / focused_seconds
    median_ratio = median_cim / median_focused
    draw.text(
        (92, y + 42),
        f"本题约 {ratio:,.0f}×   ·   4题中位数 {median_focused:.6f} s vs {median_cim:.3f} s（约 {median_ratio:,.0f}×）",
        fill=COLORS["muted"],
        font=font(15),
    )


def render_frame(
    *,
    phase: str,
    focused_board: np.ndarray,
    puzzle: np.ndarray,
    focused_energy: float,
    focused_step: int,
    focused_steps: int,
    focused_changed: int | None,
    focused_energies: np.ndarray,
    focused_index: int,
    cim_board: np.ndarray,
    cim_energy: float,
    cim_elapsed: float,
    cim_total: float,
    batch_checked: int,
    focused_seconds: float,
    median_focused: float,
    median_cim: float,
) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), COLORS["background"])
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((42, 13, 570, 594), radius=14, fill=COLORS["panel"])
    draw.rounded_rectangle((630, 13, 1158, 594), radius=14, fill=COLORS["panel"])

    draw_centered(draw, 306, 24, "A  Focused Gibbs", fill=COLORS["focused"], text_font=font(24, bold=True))
    draw_centered(draw, 894, 24, "B  Kaiwu CIM（真实硬件）", fill=COLORS["cim"], text_font=font(24, bold=True))
    draw_centered(
        draw,
        306,
        61,
        f"实测端到端  {focused_seconds:.6f} s",
        fill=COLORS["muted"],
        text_font=font(16),
    )
    draw_centered(
        draw,
        894,
        61,
        f"实测端到端  {cim_total:.3f} s",
        fill=COLORS["muted"],
        text_font=font(16),
    )

    focused_valid = is_valid_solution(focused_board, puzzle)
    draw.text(
        (76, 95),
        f"Move {focused_step:02d}/{focused_steps:02d}    Energy {focused_energy:+.6f}",
        fill=COLORS["success"] if focused_valid else COLORS["ink"],
        font=font(17, bold=True),
    )
    if phase == "focused":
        cim_status = "任务已提交 · 接口没有可见中间棋盘"
    elif phase == "waiting":
        cim_status = f"远端处理中  {cim_elapsed:05.1f}/{cim_total:.1f} s"
    elif phase == "batch":
        cim_status = f"整批返回 · 检查并行样本 {batch_checked:02d}/16"
    else:
        cim_status = "16/16 合法 · unique=1 · 选择最低能量解"
    draw.text((664, 95), cim_status, fill=COLORS["cim"] if phase in {"batch", "final"} else COLORS["muted"], font=font(17, bold=True))
    if phase in {"batch", "final"}:
        draw.text((664, 122), f"Energy {cim_energy:+.6f}", fill=COLORS["success"], font=font(16, bold=True))
    else:
        draw.text((664, 122), "Energy —（结果尚未返回）", fill=COLORS["muted"], font=font(16))

    draw_board(
        draw,
        focused_board,
        puzzle,
        x=LEFT_X,
        y=BOARD_Y,
        changed_cell=focused_changed,
        reveal_free=True,
        final=focused_valid,
    )
    cim_visible = phase in {"batch", "final"}
    draw_board(
        draw,
        cim_board if cim_visible else puzzle,
        puzzle,
        x=RIGHT_X,
        y=BOARD_Y,
        reveal_free=cim_visible,
        final=cim_visible,
    )

    draw_energy_chart(
        draw,
        focused_energies,
        focused_index,
        x0=92,
        y0=486,
        width=428,
        height=82,
    )
    if not cim_visible:
        draw.rounded_rectangle((680, 486, 1108, 568), radius=8, fill=(238, 242, 247))
        progress = min(max(cim_elapsed / max(cim_total, 1e-9), 0.0), 1.0)
        draw.text((700, 497), "remote wall-clock progress", fill=COLORS["muted"], font=font(13))
        draw.rounded_rectangle((700, 529, 1088, 548), radius=8, fill=COLORS["waiting"])
        if progress > 0:
            draw.rounded_rectangle((700, 529, 700 + int(388 * progress), 548), radius=8, fill=COLORS["cim"])
    else:
        draw.rounded_rectangle((680, 486, 1108, 568), radius=8, fill=(238, 242, 247))
        draw.text((700, 497), "一次任务打包 16 个扰动块", fill=COLORS["muted"], font=font(14))
        draw.text((700, 528), "32 logical + 1 reference spin / block", fill=COLORS["cim"], font=font(15, bold=True))

    draw_timing_summary(draw, focused_seconds, cim_total, median_focused, median_cim)
    if phase == "focused":
        footer = "Focused 轨迹慢放，仅用于观察逐格更新。"
    elif phase == "waiting":
        footer = "远端等待按加速时间轴回放；棋盘保持题面，因为接口不返回内部动力学。"
    else:
        footer = "CIM 的 16 个扰动是并行全局样本，不是连续的逐格轨迹。"
    draw_centered(draw, WIDTH / 2, 704, footer, fill=COLORS["ink"], text_font=font(15))
    draw_centered(
        draw,
        WIDTH / 2,
        729,
        "CIM 时间包含 SDK、网络、服务排队、轮询、解码与选择，不代表纯光学核心计算时间。",
        fill=COLORS["muted"],
        text_font=font(13),
    )
    return image


def encode_gif(frames: list[tuple[Image.Image, float]], output: Path, fps: int) -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to encode the GIF")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cram4x4-comparison-gif-") as directory:
        root = Path(directory)
        concat = root / "frames.txt"
        with concat.open("w", encoding="utf-8") as handle:
            for index, (image, duration) in enumerate(frames):
                path = root / f"frame-{index:04d}.png"
                image.save(path, optimize=True)
                handle.write(f"file '{path}'\n")
                handle.write(f"duration {duration:.8f}\n")
            handle.write(f"file '{root / f'frame-{len(frames) - 1:04d}.png'}'\n")
        palette = root / "palette.png"
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "concat", "-safe", "0", "-i", str(concat),
                "-vf", f"fps={fps},palettegen=max_colors=192:stats_mode=diff",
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
    parser.add_argument("--case-index", type=int, default=1)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/train-cim-real-finetune-smoke/model.pt"),
    )
    parser.add_argument(
        "--evaluation",
        type=Path,
        default=Path("outputs/final_ab_real_smoke/evaluation.json"),
    )
    parser.add_argument(
        "--kaiwu-checkpoints",
        type=Path,
        default=Path("outputs/final_ab_real_smoke/kaiwu_checkpoints"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/puzzle-001-focused-vs-real-cim.gif"),
    )
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()
    if not 0 <= args.case_index < 4 or args.fps < 1:
        parser.error("case-index must be in 0..3 and fps must be positive")

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = CRAM4x4()
    with torch.no_grad():
        model.K.copy_(payload["K"])
        model.B.copy_(payload["B"])
    energy = model.to_categorical()
    suite = generate_unique_puzzle_suite(count=4, target_clues=8, seed=20261127)
    case = suite.cases[args.case_index]
    case_seed = 1200 + args.case_index
    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    case_id = f"puzzle-{args.case_index:03d}"
    focused_record = find_record(evaluation, "a_focused_gibbs", case_id)
    cim_record = find_record(evaluation, "b_global_sampling", case_id)
    if focused_record["puzzle"] != compact_board(case.puzzle) or cim_record["puzzle"] != compact_board(case.puzzle):
        raise RuntimeError("evaluation puzzle does not match the deterministic suite")

    focused_boards_raw: list[np.ndarray] = []
    focused_energies_raw: list[np.ndarray] = []
    focused_steps: list[int] = []
    focused_times: list[float] = []
    trace_started = time.perf_counter()

    def capture(step: int, boards: np.ndarray, energies: np.ndarray) -> None:
        focused_steps.append(int(step))
        focused_boards_raw.append(boards.copy())
        focused_energies_raw.append(energies.copy())
        focused_times.append(time.perf_counter() - trace_started)

    calibration = calibrate_focused_gibbs(energy, enumerate_solutions())
    focused_result = focused_gibbs_solve(
        energy,
        case.puzzle,
        calibration,
        FocusedGibbsConfig(chains=8, max_moves=20_000, seed=case_seed),
        trace_callback=capture,
    )
    if not focused_result.valid:
        raise RuntimeError("Focused Gibbs replay did not solve the puzzle")
    selected = focused_result.selected_chain
    focused_boards = np.stack([boards[selected] for boards in focused_boards_raw])
    focused_energies = np.asarray(
        [energies[selected] for energies in focused_energies_raw], dtype=np.float64
    )
    changed: list[int | None] = [None]
    for previous, current in zip(focused_boards[:-1], focused_boards[1:]):
        cells = np.flatnonzero(previous != current)
        changed.append(None if len(cells) == 0 else int(cells[0]))

    replay = CheckpointReplayBackend(args.kaiwu_checkpoints)
    sampler = KaiwuPerturbAndMapSampler(
        backend=replay,
        onehot_penalty=4.0,
        matrix_scale=16.0,
        unary_scale=0.2,
        pairwise_scale=0.9,
        inner_sample_number=10,
        maximum_submission_factor=3,
        maximum_remote_tasks=1,
        task_prefix="cram4x4_real_ab_smoke",
    )
    reduced, free_cells = energy.reduce_clues(case.puzzle)
    batch = sampler.sample(
        reduced,
        16,
        0.2,
        np.random.default_rng(case_seed),
    )
    cim_boards = np.broadcast_to(case.puzzle, (16, 16)).copy()
    cim_boards[:, free_cells] = batch.states
    cim_energies = np.asarray(energy.evaluate(cim_boards), dtype=np.float64)
    cim_valid = np.asarray(
        [is_valid_solution(board, case.puzzle) for board in cim_boards], dtype=bool
    )
    if not cim_valid.all() or not np.all(cim_boards == case.solution):
        raise RuntimeError("offline CIM replay does not match the recorded valid solution batch")

    focused_seconds = float(focused_record["elapsed_seconds"])
    cim_seconds = float(cim_record["elapsed_seconds"])
    focused_summary = next(
        run["summary"] for run in evaluation["runs"] if run["solver"]["method_id"] == "a_focused_gibbs"
    )
    cim_summary = next(
        run["summary"] for run in evaluation["runs"] if run["solver"]["method_id"] == "b_global_sampling"
    )
    median_focused = float(focused_summary["elapsed_seconds_median"])
    median_cim = float(cim_summary["elapsed_seconds_median"])

    frames: list[tuple[Image.Image, float]] = []
    # Slow down the 6 ms winning-chain trajectory so its local updates are visible.
    for index in range(len(focused_boards)):
        frames.append(
            (
                render_frame(
                    phase="focused",
                    focused_board=focused_boards[index],
                    puzzle=case.puzzle,
                    focused_energy=float(focused_energies[index]),
                    focused_step=focused_steps[index],
                    focused_steps=focused_steps[-1],
                    focused_changed=changed[index],
                    focused_energies=focused_energies,
                    focused_index=index,
                    cim_board=cim_boards[0],
                    cim_energy=float(cim_energies[0]),
                    cim_elapsed=0.0,
                    cim_total=cim_seconds,
                    batch_checked=0,
                    focused_seconds=focused_seconds,
                    median_focused=median_focused,
                    median_cim=median_cim,
                ),
                0.20 if index else 0.65,
            )
        )
    # Compress the long remote wait while retaining its measured numeric clock.
    for elapsed in np.linspace(0.0, cim_seconds, 36, endpoint=False)[1:]:
        frames.append(
            (
                render_frame(
                    phase="waiting",
                    focused_board=focused_boards[-1],
                    puzzle=case.puzzle,
                    focused_energy=float(focused_energies[-1]),
                    focused_step=focused_steps[-1],
                    focused_steps=focused_steps[-1],
                    focused_changed=None,
                    focused_energies=focused_energies,
                    focused_index=len(focused_energies) - 1,
                    cim_board=cim_boards[0],
                    cim_energy=float(cim_energies[0]),
                    cim_elapsed=float(elapsed),
                    cim_total=cim_seconds,
                    batch_checked=0,
                    focused_seconds=focused_seconds,
                    median_focused=median_focused,
                    median_cim=median_cim,
                ),
                0.13,
            )
        )
    for checked in (1, 4, 8, 12, 16):
        frames.append(
            (
                render_frame(
                    phase="batch",
                    focused_board=focused_boards[-1],
                    puzzle=case.puzzle,
                    focused_energy=float(focused_energies[-1]),
                    focused_step=focused_steps[-1],
                    focused_steps=focused_steps[-1],
                    focused_changed=None,
                    focused_energies=focused_energies,
                    focused_index=len(focused_energies) - 1,
                    cim_board=cim_boards[checked - 1],
                    cim_energy=float(cim_energies[checked - 1]),
                    cim_elapsed=cim_seconds,
                    cim_total=cim_seconds,
                    batch_checked=checked,
                    focused_seconds=focused_seconds,
                    median_focused=median_focused,
                    median_cim=median_cim,
                ),
                0.18,
            )
        )
    final_frame = render_frame(
        phase="final",
        focused_board=focused_boards[-1],
        puzzle=case.puzzle,
        focused_energy=float(focused_energies[-1]),
        focused_step=focused_steps[-1],
        focused_steps=focused_steps[-1],
        focused_changed=None,
        focused_energies=focused_energies,
        focused_index=len(focused_energies) - 1,
        cim_board=cim_boards[0],
        cim_energy=float(cim_energies[0]),
        cim_elapsed=cim_seconds,
        cim_total=cim_seconds,
        batch_checked=16,
        focused_seconds=focused_seconds,
        median_focused=median_focused,
        median_cim=median_cim,
    )
    frames.append((final_frame, 2.5))

    focus_frame_count = len(focused_boards)
    wait_frame_count = 35
    batch_frame_count = 5
    encode_gif(frames, args.output, args.fps)
    mechanism_output = args.output.with_name(args.output.stem + "-mechanism" + args.output.suffix)
    wallclock_output = args.output.with_name(args.output.stem + "-wallclock" + args.output.suffix)
    mechanism_frames = (
        frames[:focus_frame_count]
        + frames[focus_frame_count + wait_frame_count : focus_frame_count + wait_frame_count + batch_frame_count]
        + [frames[-1]]
    )
    wallclock_frames = [frames[0]] + frames[
        focus_frame_count : focus_frame_count + wait_frame_count
    ] + [frames[-1]]
    encode_gif(mechanism_frames, mechanism_output, args.fps)
    encode_gif(wallclock_frames, wallclock_output, args.fps)
    final_png = args.output.with_suffix(".png")
    final_frame.save(final_png, optimize=True)
    trace_path = args.output.with_suffix(".json")
    trace = {
        "scope": "Focused Gibbs trajectory and fail-closed replay of a real Kaiwu batch",
        "case_id": case_id,
        "puzzle": compact_board(case.puzzle),
        "solution": compact_board(case.solution),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "focused": {
            "recorded_wall_seconds": focused_seconds,
            "replay_wall_seconds": focused_times[-1],
            "selected_chain": selected,
            "steps": focused_steps,
            "boards": [compact_board(board) for board in focused_boards],
            "energies": focused_energies.tolist(),
        },
        "real_cim": {
            "recorded_wall_seconds": cim_seconds,
            "task_name": replay.requests[0].task_name,
            "checkpoint_file": str(replay.files[0]),
            "checkpoint_sha256": sha256(replay.files[0]),
            "raw_shape": [10, 528],
            "samples": len(cim_boards),
            "unique_states": int(len(np.unique(cim_boards, axis=0))),
            "valid_samples": int(cim_valid.sum()),
            "boards": [compact_board(board) for board in cim_boards],
            "energies": cim_energies.tolist(),
            "intermediate_states_available": False,
        },
        "timing": {
            "same_case_ratio": cim_seconds / focused_seconds,
            "four_case_median_focused_seconds": median_focused,
            "four_case_median_cim_seconds": median_cim,
            "four_case_median_ratio": median_cim / median_focused,
            "definition": (
                "end-to-end wall clock within the same inference-call boundary; "
                "CIM includes SDK, network, queue, polling, decoding, and selection"
            ),
            "animation_is_time_compressed": True,
        },
        "gif": str(args.output),
        "mechanism_gif": str(mechanism_output),
        "wallclock_gif": str(wallclock_output),
        "final_png": str(final_png),
        "network_used": False,
    }
    trace_path.write_text(
        json.dumps(trace, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "gif": str(args.output),
                "mechanism_gif": str(mechanism_output),
                "wallclock_gif": str(wallclock_output),
                "final_png": str(final_png),
                "trace": str(trace_path),
                "frames": len(frames),
                "focused_seconds": focused_seconds,
                "cim_seconds": cim_seconds,
                "ratio": cim_seconds / focused_seconds,
                "cim_checkpoint_replayed": str(replay.files[0]),
                "network_used": False,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

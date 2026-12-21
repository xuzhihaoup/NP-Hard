#!/usr/bin/env python3
"""从 G17 的正式测试记录，重放 5 种尺寸 × 5 个线索档的退火 Gibbs 推理。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from nqueens_cim.inference import sha256_file
from nqueens_cim.multisize_inference import TEMPERATURES, anneal
from nqueens_cim.multisize_training import load_model
from nqueens_cim.problem import is_valid_board


ROOT = Path(__file__).resolve().parents[1] / "outputs" / "multi-G17"
CHECKPOINT = ROOT / "validation" / "best.pt"
GIF = ROOT / "demo" / "nqueens-gibbs-5x5.gif"
SIZES = (8, 12, 16, 20, 30)
BOARD, GAP = 300, 20
X, Y = 124, 168
WIDTH, HEIGHT = X + 5 * BOARD + 4 * GAP + 32, Y + 5 * BOARD + 4 * GAP + 28
INK, MUTED, PAPER = "#142C43", "#50667D", "#FAFBFE"
GOLD, BLUE, TEAL = "#FFBC3F", "#2655B7", "#007761"
LIGHT, DARK = "#F5F8FC", "#D6E1EE"
FONT_DIR = Path("/usr/share/fonts/opentype/noto")


@dataclass
class Replay:
    n: int
    clues: list[int]
    trace: np.ndarray
    solved_at: int
    details: dict


def replay_all():
    # 每个分组固定取题单第一条。以选中链的历史最优状态重放，逐步核对原输出。
    model, config, step = load_model(CHECKPOINT)
    digest = sha256_file(CHECKPOINT)
    if config.group != "G" or step != 150:
        raise ValueError("expected the selected G17 step-150 model")
    traces = []
    for n in SIZES:
        folder = ROOT / "test" / f"n{n}"
        source = folder / "best" / "results.json"
        result = json.loads(source.read_text())
        cases = json.loads((folder / "puzzles.json").read_text())["cases"]
        protocol = result["protocol"]
        if (
            protocol["checkpoint_sha256"] != digest
            or protocol["puzzle_sha256"] != sha256_file(folder / "puzzles.json")
            or protocol["schedule"] != list(TEMPERATURES)
            or protocol["chains"] != 20
            or protocol["sweeps"] != 100
        ):
            raise ValueError(f"unexpected evaluation settings for N={n}")
        energy = model.energy(n)
        matrix = energy.to_qubo().quadratic
        for count in (0, 1, 2, 3, n // 2):
            index = next(i for i, case in enumerate(cases) if len(case["clues"]) == count)
            case, row = cases[index], result["records"][index]
            clues, chain = case["clues"], row["selected_chain"]
            if row["seed"] != case["seed"] or row["clues"] != clues:
                raise ValueError("case and recorded inference disagree")
            snapshots = []

            def record(free, best):
                state = np.ones(n * n, dtype=np.int8)
                state[free] = best[chain]
                snapshots.append(state)

            boards, scores = anneal(
                matrix,
                energy.unary,
                clues,
                case["seed"],
                chains=protocol["chains"],
                sweeps=protocol["sweeps"],
                on_best=record,
            )
            trace = np.stack(snapshots)
            if (
                len(trace) != 800
                or int(scores.argmin()) != chain
                or np.flatnonzero(boards[chain]).tolist() != row["positions"]
                or not np.isclose(scores[chain], row["energy"], rtol=0, atol=1e-9)
                or not np.array_equal(boards[chain], trace[-1])
                or not trace[:, clues].all()
                or not is_valid_board(trace[-1], n)
            ):
                raise RuntimeError(f"replay mismatch for N={n}, case={index}")
            solved_at = int(np.flatnonzero(np.all(trace == trace[-1], axis=1))[0] + 1)
            details = dict(
                n=n,
                case_index=index,
                clues=clues,
                seed=case["seed"],
                selected_chain=chain,
                positions=row["positions"],
                energy=row["energy"],
                reached_selected_board_at_sweep=solved_at,
                results=str(source.relative_to(ROOT)),
            )
            traces.append(Replay(n, clues, trace, solved_at, details))
    return traces


@lru_cache(maxsize=None)
def font(size, bold=False):
    name = "Bold" if bold else "Medium"
    return ImageFont.truetype(str(FONT_DIR / f"NotoSansCJK-{name}.ttc"), size, index=2)


@lru_cache(maxsize=None)
def queen(side, fixed, solved):
    """小棋盘使用实心皇冠，固定线索保留金色底，确保缩放后仍可辨认。"""
    scale = 5
    icon = Image.new("RGBA", (side * scale, side * scale))
    draw = ImageDraw.Draw(icon)

    def box(x0, y0, x1, y1):
        return tuple(round(v * side * scale / 100) for v in (x0, y0, x1, y1))

    if fixed:
        draw.rounded_rectangle(box(1, 1, 99, 99), radius=side * scale // 5, fill=GOLD)
    color = "#472B05" if fixed else (TEAL if solved else BLUE)
    pts = [(9, 25), (31, 44), (50, 13), (69, 44), (91, 25), (81, 70), (19, 70)]
    draw.polygon(
        [(round(x * side * scale / 100), round(y * side * scale / 100)) for x, y in pts], fill=color
    )
    draw.rounded_rectangle(box(17, 76, 83, 86), radius=scale, fill=color)
    for x, y in ((10, 24), (50, 14), (90, 24)):
        draw.ellipse(box(x - 6, y - 6, x + 6, y + 6), fill=color)
    return icon.resize((side, side), Image.Resampling.LANCZOS)


@lru_cache(maxsize=220)
def board_image(n, clues, occupied, solved):
    image = Image.new("RGB", (BOARD + 6, BOARD + 6), PAPER)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(
        (0, 0, BOARD + 5, BOARD + 5), radius=5, fill=TEAL if solved else "#ACBED1"
    )
    edges = [round(i * BOARD / n) + 3 for i in range(n + 1)]
    for row in range(n):
        for col in range(n):
            draw.rectangle(
                (edges[col], edges[row], edges[col + 1] - 1, edges[row + 1] - 1),
                fill=DARK if (row + col) % 2 else LIGHT,
            )
    for cell in occupied:
        row, col = divmod(cell, n)
        fixed = cell in clues
        side = round(BOARD / n * (0.90 if n <= 12 else 1.0))
        icon = queen(side, fixed, solved)
        x = (edges[col] + edges[col + 1] - side) // 2
        y = (edges[row] + edges[row + 1] - side) // 2
        image.paste(icon, (x, y), icon)
    return image


def frame(traces, sweep):
    image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(image)
    draw.text((32, 42), "N 皇后跨尺寸推理", font=font(40, True), anchor="lm", fill=INK)
    draw.text(
        (34, 87),
        "6–9 阶联合训练   /   退火 Gibbs   /   每组首题",
        font=font(22),
        anchor="lm",
        fill=MUTED,
    )
    for x, fixed, solved, label in (
        (570, True, False, "固定线索"),
        (775, False, False, "当前最优"),
        (980, False, True, "合法终局"),
    ):
        piece = queen(35, fixed, solved)
        image.paste(piece, (x, 42), piece)
        draw.text((x + 45, 58), label, font=font(24), anchor="lm", fill=INK)
    done = sum(sweep >= item.solved_at for item in traces)
    title = "输入棋盘" if sweep == 0 else f"已解出  {done} / 25"
    draw.text((WIDTH - 32, 38), title, font=font(31, True), fill=TEAL if done else INK, anchor="rm")
    draw.text(
        (WIDTH - 32, 84), f"Sweep   {sweep:03d} / 800", font=font(23), fill=MUTED, anchor="rm"
    )
    draw.rectangle((32, 110, WIDTH - 32, 115), fill="#DCE5EF")
    if sweep:
        draw.rectangle((32, 110, 32 + round((WIDTH - 64) * sweep / 800), 115), fill=TEAL)
    for col, label in enumerate(("0 线索", "1 线索", "2 线索", "3 线索", "固定一半")):
        center = X + col * (BOARD + GAP) + BOARD // 2
        draw.text((center, 140), label, anchor="mm", font=font(26, True), fill=INK)
    for i, item in enumerate(traces):
        row, col = divmod(i, 5)
        x, y = X + col * (BOARD + GAP), Y + row * (BOARD + GAP)
        if col == 0:
            draw.text(
                (59, y + BOARD // 2 - 14),
                f"{item.n}×{item.n}",
                font=font(29, True),
                fill=INK,
                anchor="mm",
            )
            draw.text(
                (59, y + BOARD // 2 + 22),
                "训练尺寸" if row == 0 else "未见尺寸",
                font=font(19),
                fill=MUTED,
                anchor="mm",
            )
        positions = tuple(np.flatnonzero(item.trace[sweep - 1])) if sweep else tuple(item.clues)
        image.paste(
            board_image(item.n, tuple(item.clues), positions, sweep >= item.solved_at),
            (x - 3, y - 3),
        )
    return image


def main():
    torch.set_num_threads(1)
    traces = replay_all()
    GIF.parent.mkdir(parents=True, exist_ok=True)
    # 先展示输入题面，随后重放第 1 帧与每 10 个 sweep 的快照。
    steps = [0, 1, *range(10, 801, 10)]
    durations = [1850, 230] + [120] * (len(steps) - 3) + [3600]
    end = frame(traces, 800)
    palette_source = Image.new("RGB", (2 * WIDTH, HEIGHT))
    palette_source.paste(end)
    palette_source.paste(frame(traces, 1), (WIDTH, 0))
    palette = palette_source.quantize(colors=256)

    def indexed(step):
        return frame(traces, step).quantize(palette=palette, dither=Image.Dither.NONE)

    temp = GIF.with_suffix(".tmp.gif")
    indexed(0).save(
        temp,
        save_all=True,
        append_images=(indexed(s) for s in steps[1:]),
        loop=0,
        duration=durations,
        disposal=1,
        optimize=False,
    )
    with Image.open(temp) as check:
        if check.n_frames != len(steps):
            raise ValueError("incomplete animation")
        for i, duration in enumerate(durations):
            check.seek(i)
            check.load()
            if check.info["duration"] != duration:
                raise ValueError("unexpected frame timing")
    temp.replace(GIF)
    end.save(GIF.with_suffix(".png"))
    meta = dict(
        checkpoint_sha256=sha256_file(CHECKPOINT),
        source="multi-G17",
        sweeps=steps,
        duration_ms=sum(durations),
        examples=[t.details for t in traces],
    )
    GIF.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(GIF, GIF.stat().st_size, len(steps), sum(durations))


if __name__ == "__main__":
    main()

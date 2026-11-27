"""Command-line entry points for training, solving, and the local smoke run."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any

import numpy as np
import torch

from .counting import fit_never_equal
from .data import (
    DEFAULT_PUZZLE,
    format_board,
    load_npz,
    parse_puzzle,
    sudoku_peer_mask,
    synthetic_training_set,
)
from .energy import SudokuCRAM
from .search import DiscreteEnergy, SearchConfig, SearchResult, focused_gibbs
from .training import (
    FitConfig,
    fit_pseudolikelihood,
    fit_statistics,
    load_checkpoint,
    pseudolikelihood,
    rule_diagnostics,
    save_checkpoint,
)


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return device


def _environment(device: torch.device) -> dict[str, Any]:
    result: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch_cuda": None if torch.version.cuda is None else str(torch.version.cuda),
        "numpy": str(np.__version__),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
    }
    if device.type == "cuda":
        result["gpu"] = torch.cuda.get_device_name(device)
        result["gpu_capability"] = list(torch.cuda.get_device_capability(device))
    return result


def _search_dict(result: SearchResult) -> dict[str, Any]:
    return {
        "board": result.board.tolist(),
        "energy": result.energy,
        "stopped": result.stopped,
        "valid": result.valid,
        "wrong_stop": result.wrong_stop,
        "selected_chain": result.selected_chain,
        "moves_per_chain": result.moves_per_chain,
        "best_energies": result.best_energies,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _search_config(args: argparse.Namespace) -> SearchConfig:
    return SearchConfig(
        chains=args.chains,
        max_moves=args.max_moves,
        seed=args.search_seed,
    )


def command_smoke(args: argparse.Namespace) -> int:
    device = _device(args.device)
    labels_np, free_np = synthetic_training_set(
        args.training_boards,
        args.clues,
        seed=args.train_seed,
        mask_seed=args.mask_seed,
    )
    puzzle = parse_puzzle(args.puzzle)
    expected_graph = sudoku_peer_mask()
    report: dict[str, Any] = {
        "scope": "synthetic Sudoku symmetry-orbit smoke; not Sudoku-Extreme accuracy",
        "environment": _environment(device),
        "training_boards": args.training_boards,
        "clues_per_training_board": args.clues,
        "search_backend": "NumPy CPU incremental fields",
        "search_config": asdict(_search_config(args)),
    }
    failed = False

    if args.mode in {"count", "both"}:
        count_fit = fit_never_equal(labels_np)
        count_search = focused_gibbs(
            DiscreteEnergy.from_count_fit(count_fit), puzzle, _search_config(args)
        )
        false_positive = int((count_fit.adjacency & ~expected_graph).sum() // 2)
        false_negative = int((~count_fit.adjacency & expected_graph).sum() // 2)
        report["count"] = {
            "learned_edges": count_fit.edge_count,
            "expected_edges": int(expected_graph.sum() // 2),
            "false_positive_edges": false_positive,
            "false_negative_edges": false_negative,
            "search": _search_dict(count_search),
        }
        failed |= false_positive != 0 or false_negative != 0 or not count_search.valid

    if args.mode in {"learned", "both"}:
        labels = torch.as_tensor(labels_np, dtype=torch.long, device=device)
        free = torch.as_tensor(free_np, dtype=torch.bool, device=device)
        model = SudokuCRAM().to(device)
        initial_loss = float(pseudolikelihood(model, labels, free).detach())
        fit_config = FitConfig(seed=args.train_seed)
        fit_result = fit_pseudolikelihood(model, labels, free, fit_config)
        statistics = fit_statistics(model, labels)
        diagnostics = rule_diagnostics(model)
        learned_search = focused_gibbs(
            DiscreteEnergy.from_model(model, statistics), puzzle, _search_config(args)
        )
        checkpoint = Path(args.output_dir) / "model.pt"
        save_checkpoint(
            checkpoint,
            model,
            fit_config,
            fit_result,
            statistics,
            metadata={
                "scope": "synthetic smoke",
                "training_boards": args.training_boards,
                "clues": args.clues,
            },
        )
        report["learned"] = {
            "parameter_count": model.parameter_count,
            "initial_loss": initial_loss,
            "final_observed_loss": fit_result.losses[-1],
            "fit_seconds": fit_result.seconds,
            "statistics": asdict(statistics),
            "diagnostics": diagnostics,
            "checkpoint": str(checkpoint),
            "search": _search_dict(learned_search),
        }
        failed |= (
            model.parameter_count != 263_169
            or diagnostics["true_positive_pairs"] != 810
            or diagnostics["false_positive_pairs"] != 0
            or diagnostics["false_negative_pairs"] != 0
            or not learned_search.valid
            or learned_search.wrong_stop
        )

    report["passed"] = not failed
    destination = Path(args.output_dir) / "report.json"
    _write_json(destination, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    for name in ("count", "learned"):
        if name in report:
            print(f"\n{name} solution:\n{format_board(np.asarray(report[name]['search']['board']))}")
    print(f"\nreport: {destination}")
    return 1 if failed else 0


def command_train(args: argparse.Namespace) -> int:
    """串联数据加载、伪似然拟合、搜索标定、诊断和 checkpoint 保存。"""

    # auto 会在 PyTorch 确认可用时选择 CUDA，否则回退 CPU。
    device = _device(args.device)

    # 官方复现从 NPZ 读取完整答案与 free mask；未给 --data 时只生成 smoke 数据。
    if args.data:
        labels_np, free_np = load_npz(args.data)
        data_scope = str(Path(args.data))
    else:
        labels_np, free_np = synthetic_training_set(
            args.training_boards, args.clues, seed=args.seed, mask_seed=args.mask_seed
        )
        data_scope = "synthetic symmetry orbit"

    # labels: long(N,81)，每格为 0..8；free: bool(N,81)，True 表示计入训练损失。
    # 两者和模型必须位于同一设备，避免训练循环中的隐式搬运。
    labels = torch.as_tensor(labels_np, dtype=torch.long, device=device)
    free = torch.as_tensor(free_np, dtype=torch.bool, device=device)

    # SudokuCRAM 创建时 W/B 全零；FitConfig 除 seed 外采用论文默认训练配方。
    model = SudokuCRAM().to(device)
    config = FitConfig(seed=args.seed)

    # 记录训练前基线；零参数时九个候选等概率，理想值为 log(9)。
    initial_loss = float(pseudolikelihood(model, labels, free).detach())

    # 核心拟合：full-batch PL -> backward -> heavy-ball -> proximal L1，共 32 updates。
    result = fit_pseudolikelihood(model, labels, free, config)

    # 拟合结束后，在原始完整训练解上标定搜索门限/尺度，并检查学出的规则结构。
    statistics = fit_statistics(model, labels)
    diagnostics = rule_diagnostics(model)

    # checkpoint 同时保存 W/B、训练配方、逐步损失、标定统计和环境元数据。
    output = Path(args.output)
    save_checkpoint(
        output,
        model,
        config,
        result,
        statistics,
        metadata={"data": data_scope, "rows": len(labels_np), "environment": _environment(device)},
    )

    # 生成独立 JSON 报告。final_observed_loss 是最后一次参数更新前观测到的增强
    # 批次损失，并不是更新完成后在原始训练集上重新前向得到的“最终损失”。
    summary = {
        "output": str(output),
        "checkpoint_sha256": _sha256(output),
        "data": data_scope,
        "rows": len(labels_np),
        "initial_loss": initial_loss,
        "final_observed_loss": result.losses[-1],
        "fit_seconds": result.seconds,
        "statistics": asdict(statistics),
        "diagnostics": diagnostics,
        "environment": _environment(device),
    }
    if args.reference_checkpoint:
        # 参考 checkpoint 只在本地训练完成后做逐元素比较，绝不参与损失或更新。
        reference_path = Path(args.reference_checkpoint)
        reference = torch.load(reference_path, map_location="cpu", weights_only=True)
        local_w, local_b = model.W.detach().cpu(), model.B.detach().cpu()
        delta_w, delta_b = (local_w - reference["W"]).abs(), (local_b - reference["B"]).abs()
        summary["reference"] = {
            "path": str(reference_path),
            "sha256": _sha256(reference_path),
            "W_equal": torch.equal(local_w, reference["W"]),
            "B_equal": torch.equal(local_b, reference["B"]),
            "W_max_abs_diff": float(delta_w.max()),
            "B_max_abs_diff": float(delta_b.max()),
            "W_different_entries": int(torch.count_nonzero(delta_w)),
            "B_different_entries": int(torch.count_nonzero(delta_b)),
        }

    # 报告也先写临时文件再原子替换，随后把同一摘要打印到标准输出。
    report_path = output.with_suffix(".json")
    summary["report"] = str(report_path)
    _write_json(report_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def command_solve(args: argparse.Namespace) -> int:
    device = _device(args.device)
    model, statistics, _ = load_checkpoint(args.checkpoint, device)
    if statistics is None:
        if not args.train_data:
            raise ValueError("Checkpoint has no fitted statistics; pass --train-data")
        labels_np, _ = load_npz(args.train_data)
        labels = torch.as_tensor(labels_np, dtype=torch.long, device=device)
        statistics = fit_statistics(model, labels)
    puzzle = parse_puzzle(args.puzzle)
    result = focused_gibbs(
        DiscreteEnergy.from_model(model, statistics), puzzle, _search_config(args)
    )
    payload = {"search": _search_dict(result), "board_text": format_board(result.board)}
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print("\n" + format_board(result.board))
    return 0 if result.valid and not result.wrong_stop else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)

    smoke = subcommands.add_parser("smoke", help="train and solve a local deterministic example")
    smoke.add_argument("--mode", choices=("learned", "count", "both"), default="both")
    smoke.add_argument("--device", default="auto")
    smoke.add_argument("--training-boards", type=int, default=1_000)
    smoke.add_argument("--clues", type=int, default=30)
    smoke.add_argument("--train-seed", type=int, default=0)
    smoke.add_argument("--mask-seed", type=int, default=123)
    smoke.add_argument("--puzzle", default=DEFAULT_PUZZLE)
    smoke.add_argument("--output-dir", default="runs/sudoku-smoke")
    _add_search_arguments(smoke)
    smoke.set_defaults(function=command_smoke)

    train = subcommands.add_parser("train", help="fit the dense CRAM energy")
    train.add_argument("--data", help="NPZ with solutions and clue_mask")
    train.add_argument("--device", default="auto")
    train.add_argument("--output", default="runs/sudoku/model.pt")
    train.add_argument("--reference-checkpoint", help="optional upstream W/B checkpoint to compare")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--training-boards", type=int, default=1_000)
    train.add_argument("--clues", type=int, default=30)
    train.add_argument("--mask-seed", type=int, default=123)
    train.set_defaults(function=command_train)

    solve = subcommands.add_parser("solve", help="solve one puzzle with a fitted checkpoint")
    solve.add_argument("--checkpoint", required=True)
    solve.add_argument("--train-data", help="needed for an official W/B-only checkpoint")
    solve.add_argument("--device", default="auto")
    solve.add_argument("--puzzle", default=DEFAULT_PUZZLE)
    _add_search_arguments(solve)
    solve.set_defaults(function=command_solve)
    return parser


def _add_search_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--max-moves", type=int, default=50_000)
    parser.add_argument("--search-seed", type=int, default=0)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.function(args))
    except (ValueError, RuntimeError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())


#!/usr/bin/env python3
"""Audit one-vote-per-perturbation CIM inference against exact probabilities."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cram4x4_cim.energy import CRAM4x4
from cram4x4_cim.probability_estimation import analyze_perturbed_probability
from cram4x4_cim.sudoku import N_CELLS, is_valid_solution
from cram4x4_cim.toy_calibration import exact_boltzmann_distribution


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _compact(board: np.ndarray) -> str:
    values = np.asarray(board, dtype=np.int64).reshape(-1)
    return "".join("." if value < 0 else str(int(value) + 1) for value in values)


def _load_model(checkpoint: Path) -> CRAM4x4:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "K" not in payload or "B" not in payload:
        raise RuntimeError("checkpoint does not contain K/B tensors")
    model = CRAM4x4()
    with torch.no_grad():
        model.K.copy_(payload["K"])
        model.B.copy_(payload["B"])
    return model


def _validate_sampler_evidence(
    result: dict[str, Any], configuration: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    diagnostics = result.get("conditional_diagnostics")
    evidence = result.get("real_cim_evidence")
    if not isinstance(diagnostics, dict) or not isinstance(evidence, dict):
        raise RuntimeError("result lacks conditional or real-CIM evidence")
    required = {
        "sampler": "kaiwu_factor_perturb_and_map",
        "evidence": "real-cim",
        "hardware_generated": True,
        "candidate_policy": "blockwise_map",
        "invalid_encoding_policy": "reject_and_resubmit",
        "post_cim_gibbs_sweeps": 0,
        "post_cim_local_moves": 0,
    }
    for key, expected in required.items():
        if evidence.get(key) != expected:
            raise RuntimeError(f"real-CIM evidence has unexpected {key!r}")
    if evidence.get("fallback_backend") not in (None, "", False):
        raise RuntimeError("fallback backend is forbidden")
    if float(configuration["unary_scale"]) == 0.0 and float(
        configuration["pairwise_scale"]
    ) == 0.0:
        raise RuntimeError("probability analysis requires a nonzero perturbation scale")

    boards = np.asarray(diagnostics.get("candidate_boards"), dtype=np.int64)
    requested = int(configuration["samples_per_puzzle"])
    if boards.shape != (requested, N_CELLS):
        raise RuntimeError("candidate_boards is not one winner per requested block")
    submitted = int(evidence.get("submitted_perturbations", -1))
    before_onehot = int(evidence.get("candidate_states_before_onehot", -1))
    valid = int(evidence.get("onehot_valid_candidates", -1))
    invalid = int(evidence.get("onehot_invalid_candidates", -1))
    returned = int(evidence.get("returned_samples", -1))
    if before_onehot != submitted or valid + invalid != submitted:
        raise RuntimeError("block winner counts do not conserve submitted perturbations")
    if returned != requested or valid < returned:
        raise RuntimeError("returned block winner count differs from requested samples")

    task_indices = np.asarray(evidence.get("returned_sample_task_indices"))
    task_names = evidence.get("task_names")
    block_counts = np.asarray(evidence.get("submitted_blocks_per_task"), dtype=np.int64)
    if (
        task_indices.shape != (requested,)
        or not isinstance(task_names, list)
        or block_counts.shape != (len(task_names),)
    ):
        raise RuntimeError("winner/task-cluster journal is missing or misaligned")
    task_indices = task_indices.astype(np.int64)
    if np.any((task_indices < 0) | (task_indices >= len(task_names))):
        raise RuntimeError("winner task index is outside the task journal")
    contributed = np.bincount(task_indices, minlength=len(task_names))
    if np.any(contributed > block_counts):
        raise RuntimeError("one task contributed more winners than submitted blocks")
    return boards, task_indices


def _state_ranks(probabilities: np.ndarray) -> np.ndarray:
    order = np.argsort(-np.asarray(probabilities), kind="stable")
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks


def _analyse_case(
    result: dict[str, Any],
    configuration: dict[str, Any],
    model: CRAM4x4,
    *,
    seed: int,
    baseline_replicates: int,
    cluster_replicates: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    boards, task_indices = _validate_sampler_evidence(result, configuration)
    puzzle = np.asarray(result["puzzle_internal"], dtype=np.int64)
    target = np.asarray(result["target_internal"], dtype=np.int64)
    if puzzle.shape != (N_CELLS,) or target.shape != (N_CELLS,):
        raise RuntimeError("puzzle/target has the wrong shape")
    fixed = puzzle >= 0
    if np.any(boards[:, fixed] != puzzle[fixed]):
        raise RuntimeError("a block winner changed a fixed clue")

    full_energy = model.to_categorical()
    reduced, free_cells = full_energy.reduce_clues(puzzle)
    exact = exact_boltzmann_distribution(
        reduced,
        float(configuration["temperature"]),
        maximum_states=1_000_000,
    )
    observed = boards[:, free_cells]
    reported_energies = np.asarray(
        result["conditional_diagnostics"]["candidate_energies"], dtype=np.float64
    )
    direct_energies = np.asarray(full_energy.evaluate(boards), dtype=np.float64)
    if not np.allclose(reported_energies, direct_energies, rtol=0.0, atol=1e-10):
        raise RuntimeError("candidate energies fail direct K/B recomputation")

    exact_boards = np.broadcast_to(puzzle, (len(exact.states), N_CELLS)).copy()
    exact_boards[:, free_cells] = exact.states
    valid_mask = np.asarray(
        [is_valid_solution(board, puzzle) for board in exact_boards], dtype=bool
    )
    recomputed_candidate_valid = np.asarray(
        [is_valid_solution(board, puzzle) for board in boards], dtype=bool
    )
    stored_candidate_valid = np.asarray(
        result["conditional_diagnostics"]["candidate_valid_mask"], dtype=bool
    )
    if not np.array_equal(recomputed_candidate_valid, stored_candidate_valid):
        raise RuntimeError("candidate Sudoku-valid mask fails recomputation")

    analysis = analyze_perturbed_probability(
        reduced,
        exact.probabilities,
        observed,
        target_state=target[free_cells],
        valid_state_mask=valid_mask,
        task_indices=task_indices,
        seed=seed,
        baseline_replicates=baseline_replicates,
        cluster_bootstrap_replicates=cluster_replicates,
    )
    if analysis.target_count != int(result["candidate_audit"]["target_candidate_hit_count"]):
        raise RuntimeError("target hit count differs from the original candidate audit")
    if analysis.valid_count != int(recomputed_candidate_valid.sum()):
        raise RuntimeError("valid winner count differs from the original candidates")

    exact_entropy = float(
        -np.sum(exact.probabilities[exact.probabilities > 0] * np.log(
            exact.probabilities[exact.probabilities > 0]
        ))
    )
    exact_inverse_simpson = float(1.0 / np.square(exact.probabilities).sum())
    exact_ranks = _state_ranks(exact.probabilities)
    target_rank = int(exact_ranks[int(analysis.target_state_index)])

    histogram = analysis.histogram
    dense_counts = histogram.dense_counts(len(exact.states))
    dense_empirical = dense_counts.astype(np.float64) / len(observed)
    state_indices = np.arange(len(exact.states), dtype=np.int64)
    order = np.lexsort((state_indices, -dense_counts))
    rows: list[dict[str, Any]] = []
    for empirical_rank, state_index in enumerate(order, 1):
        free_state = exact.states[state_index]
        full_board = puzzle.copy()
        full_board[free_cells] = free_state
        rows.append(
            {
                "case_index": int(result["case_index"]),
                "empirical_rank": empirical_rank,
                "state_index": int(state_index),
                "board": _compact(full_board),
                "free_state": "".join(str(int(value) + 1) for value in free_state),
                "count": int(dense_counts[state_index]),
                "empirical_probability": float(dense_empirical[state_index]),
                "exact_probability": float(exact.probabilities[state_index]),
                "exact_rank": int(exact_ranks[state_index]),
                "energy": float(exact.energies[state_index]),
                "is_target": bool(state_index == analysis.target_state_index),
                "is_sudoku_valid": bool(valid_mask[state_index]),
            }
        )

    evidence = result["real_cim_evidence"]
    case_payload = {
        "case_index": int(result["case_index"]),
        "puzzle": result["puzzle"],
        "target": result["target"],
        "free_cells": free_cells.tolist(),
        "sampling_evidence": {
            "requested_winners": int(configuration["samples_per_puzzle"]),
            "returned_winners": int(evidence["returned_samples"]),
            "submitted_perturbations": int(evidence["submitted_perturbations"]),
            "onehot_valid_winners": int(evidence["onehot_valid_candidates"]),
            "onehot_invalid_winners": int(evidence["onehot_invalid_candidates"]),
            "discarded_valid_winners": int(evidence["discarded_valid_candidates"]),
            "remote_tasks": int(evidence["tasks"]),
            "task_clusters_represented": int(len(np.unique(task_indices))),
            "inner_rows_per_task": int(configuration["cim_sample_number"]),
            "blocks_per_task": int(configuration["blocks_per_task"]),
            "maximum_quantization_error": float(evidence["maximum_quantization_error"]),
        },
        "exact_distribution": {
            "state_count": int(len(exact.states)),
            "temperature": float(configuration["temperature"]),
            "entropy_nats": exact_entropy,
            "inverse_simpson": exact_inverse_simpson,
            "target_rank": target_rank,
            "sudoku_valid_state_count": int(valid_mask.sum()),
        },
        "analysis": analysis.to_dict(),
        "top_observed_states": [row for row in rows if row["count"] > 0][:20],
    }
    return case_payload, rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _interval(summary: dict[str, Any]) -> str:
    return f"{summary['median']:.6f} [{summary['lower']:.6f}, {summary['upper']:.6f}]"


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    config = payload["configuration"]
    lines = [
        "# 真实 CIM 扰动推理概率估计",
        "",
        f"- 原始结果：`{payload['source_results']}`",
        f"- 原始结果 SHA-256：`{payload['source_results_sha256']}`",
        f"- 模型 SHA-256：`{payload['checkpoint_sha256']}`",
        f"- 扰动尺度（unary / pairwise）：`{config['unary_scale']}` / `{config['pairwise_scale']}`",
        "",
        "每个独立扰动 block 只贡献一个整数能量最低 winner。每个 block 内的 100 条",
        "CIM Sampling 行只是 MAP 搜索预算，不是 100 个概率样本。概率直方图没有使用",
        "runner 的最终 energy-only 二次选择。one-hot 非法 winner 会被拒绝并补采，因此",
        "估计对象是 `q_perturb-MAP(x | winner one-hot valid)`，不是已证明精确的",
        "Boltzmann 分布。并列最低整数能量行会随机择一，重复行会影响并列时的权重。",
        "",
    ]
    for case in payload["cases"]:
        analysis = case["analysis"]
        evidence = case["sampling_evidence"]
        exact = case["exact_distribution"]
        baseline = analysis["finite_sample_baseline"]["metrics"]
        cluster = analysis["target_task_cluster_bootstrap"]
        lines.extend(
            [
                f"## Case {case['case_index']}",
                "",
                f"- puzzle / target：`{case['puzzle']}` / `{case['target']}`",
                f"- winner：`{evidence['returned_winners']}`；远程任务：`{evidence['remote_tasks']}`",
                f"- one-hot 合法 / 非法：`{evidence['onehot_valid_winners']}` / `{evidence['onehot_invalid_winners']}`",
                f"- 精确枚举：`{exact['state_count']}` 个状态",
                "",
                "| 指标 | CIM winner | 精确值或理想有限样本基线 |",
                "|---|---:|---:|",
                f"| target probability | {analysis['target_probability']:.6f} | exact {analysis['target_exact_probability']:.6f} |",
                f"| task-cluster 95% CI | [{cluster['lower']:.6f}, {cluster['upper']:.6f}] | {cluster['task_count']} tasks |",
                f"| valid Sudoku mass | {analysis['valid_probability']:.6f} | exact {analysis['valid_exact_probability']:.6f} |",
                f"| unique states | {analysis['unique_states']} | {_interval(baseline['unique_states'])} |",
                f"| inverse-Simpson | {analysis['inverse_simpson']:.6f} | {_interval(baseline['inverse_simpson'])} |",
                f"| entropy (nats) | {analysis['entropy_nats']:.6f} | {_interval(baseline['entropy_nats'])} |",
                f"| total variation | {analysis['total_variation']:.6f} | {_interval(baseline['total_variation'])} |",
                f"| Jensen-Shannon (nats) | {analysis['jensen_shannon_nats']:.6f} | {_interval(baseline['jensen_shannon_nats'])} |",
                f"| unary marginal MAE | {analysis['unary_marginal_mae']:.6f} | {_interval(baseline['unary_marginal_mae'])} |",
                f"| pair marginal MAE | {analysis['pair_marginal_mae']:.6f} | {_interval(baseline['pair_marginal_mae'])} |",
                f"| mean energy | {analysis['empirical_energy_mean']:.6f} | exact {analysis['exact_energy_mean']:.6f} |",
                "",
                f"目标命中 `{analysis['target_count']}/{analysis['sample_count']}`，精确概率排名",
                f"为 `{exact['target_rank']}/{exact['state_count']}`。经验众数与精确众数",
                f"分别为 `{analysis['empirical_mode']['state']}` 和 `{analysis['exact_mode']['state']}`。",
                "",
                "### 观测频率最高的状态",
                "",
                "| rank | board | count | q_hat | exact p | energy | target | valid |",
                "|---:|---|---:|---:|---:|---:|---|---|",
            ]
        )
        for row in case["top_observed_states"][:10]:
            lines.append(
                f"| {row['empirical_rank']} | `{row['board']}` | {row['count']} | "
                f"{row['empirical_probability']:.6f} | {row['exact_probability']:.6f} | "
                f"{row['energy']:.6f} | {row['is_target']} | {row['is_sudoku_valid']} |"
            )
        lines.append("")
    lines.extend(
        [
            "## 解释边界",
            "",
            "factorized Gumbel perturb-and-MAP、整数矩阵量化和 CIM 的近似 MAP 都可能",
            "造成经验分布与精确条件 Boltzmann 分布的差异。同一远程任务内的 block 也",
            "可能相关，所以 target 区间按任务 cluster bootstrap。完整逐状态表见",
            "`probabilities.csv`，完整统计和稀疏直方图见 `probability_estimate.json`。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--baseline-replicates", type=int, default=500)
    parser.add_argument("--cluster-replicates", type=int, default=10_000)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    results_path = args.results.resolve()
    source = _read_json(results_path)
    if source.get("status") != "complete":
        raise RuntimeError("inference results are not complete")
    configuration = source.get("configuration")
    results = source.get("results")
    if not isinstance(configuration, dict) or not isinstance(results, list) or not results:
        raise RuntimeError("inference results lack configuration or cases")
    checkpoint = (
        args.checkpoint.resolve()
        if args.checkpoint is not None
        else Path(configuration["checkpoint"]).resolve()
    )
    checkpoint_hash = _sha256(checkpoint)
    if checkpoint_hash != configuration.get("checkpoint_sha256"):
        raise RuntimeError("checkpoint SHA-256 differs from the inference manifest")
    output = args.output.resolve() if args.output is not None else results_path.parent
    output.mkdir(parents=True, exist_ok=True)
    model = _load_model(checkpoint)

    cases: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    for result in results:
        case, rows = _analyse_case(
            result,
            configuration,
            model,
            seed=args.seed + int(result["case_index"]),
            baseline_replicates=args.baseline_replicates,
            cluster_replicates=args.cluster_replicates,
        )
        cases.append(case)
        csv_rows.extend(rows)
    if not csv_rows:
        raise RuntimeError("probability analysis produced no observed states")

    payload = {
        "status": "complete",
        "protocol": "one-winner-one-vote-per-independent-perturbation-block",
        "conditioning": "onehot-valid-winner",
        "source_results": str(results_path),
        "source_results_sha256": _sha256(results_path),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "configuration": configuration,
        "analysis_configuration": {
            "seed": args.seed,
            "baseline_replicates": args.baseline_replicates,
            "cluster_bootstrap_replicates": args.cluster_replicates,
        },
        "cases": cases,
    }
    json_path = output / "probability_estimate.json"
    csv_path = output / "probabilities.csv"
    report_path = output / "PROBABILITY_REPORT.md"
    _write_json(json_path, payload)
    _write_csv(csv_path, csv_rows)
    _write_markdown(report_path, payload)
    print(
        json.dumps(
            {
                "probability_estimate": str(json_path),
                "probabilities": str(csv_path),
                "report": str(report_path),
                "cases": len(cases),
                "state_rows": len(csv_rows),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

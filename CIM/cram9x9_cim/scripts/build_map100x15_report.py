#!/usr/bin/env python3
"""Build the final Chinese report for the 10-board MAP100x15 experiment.

The builder is intentionally read-only with respect to training and inference
artifacts.  It recomputes aggregate counts from per-task evidence instead of
trusting headline metrics, and writes a separate Markdown report plus a JSON
summary suitable for plotting winner-frequency histograms.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _state_key(state: list[int]) -> str:
    _require(len(state) == 81, "MAP winner does not contain 81 cells")
    _require(all(isinstance(value, int) and 0 <= value < 9 for value in state),
             "MAP winner contains an invalid categorical value")
    return "".join(str(value + 1) for value in state)


def summarize_training_tasks(
    training_dir: Path,
    *,
    expected_rounds: int,
    expected_perturbations: int,
    expected_rows_per_task: int,
    quantization_scale_ceiling: float | None = None,
    onehot_penalty: float | None = None,
) -> dict[str, Any]:
    record_paths = sorted((training_dir / "task_records").glob("*.json"))
    expected_tasks = expected_rounds * expected_perturbations
    _require(len(record_paths) == expected_tasks,
             f"expected {expected_tasks} task records, found {len(record_paths)}")

    step_blocks: dict[int, list[dict[str, Any]]] = defaultdict(list)
    state_counts: Counter[str] = Counter()
    matrix_hashes: list[str] = []
    raw_rows = aligned_rows = onehot_rows = retained = 0
    minimum_tie_rows = 0.0
    effective_scales: list[float] = []
    onehot_integer_levels: set[int] = set()

    for path in record_paths:
        record = _load_json(path)
        step = int(record.get("step", -1))
        blocks = record.get("blocks")
        _require(isinstance(blocks, list) and len(blocks) == 1,
                 f"{path.name} must contain exactly one perturbation block")
        block = blocks[0]
        _require(record.get("repeat_id") == 0 and block.get("repeat_id") == 0,
                 f"{path.name} is not a single-submission perturbation")
        _require(int(block.get("returned_rows", -1)) == expected_rows_per_task,
                 f"{path.name} returned-row count differs from the protocol")
        _require(int(block.get("retained_states", -1)) == 1,
                 f"{path.name} did not retain exactly one MAP winner")
        _require(block.get("selected_reference_aligned") is True,
                 f"{path.name} MAP winner has unaligned references")
        _require(block.get("selected_onehot_valid") is True,
                 f"{path.name} MAP winner is not one-hot valid")
        _require(float(block.get("selected_integer_energy"))
                 == float(block.get("integer_energy_minimum")),
                 f"{path.name} retained row is not the integer-energy minimum")
        state = block.get("selected_categorical_state")
        _require(isinstance(state, list), f"{path.name} omits the categorical winner")
        key = _state_key(state)
        state_counts[key] += 1
        matrix_hash = str(block.get("integer_matrix_sha256", ""))
        _require(len(matrix_hash) == 64, f"{path.name} omits its integer matrix hash")
        matrix_hashes.append(matrix_hash)
        raw_rows += int(block["returned_rows"])
        aligned_rows += int(block["reference_aligned_rows"])
        onehot_rows += int(block["onehot_valid_rows"])
        retained += 1
        minimum_tie_rows += (
            float(block.get("returned_batch_minimum_frequency", 0.0))
            * int(block["returned_rows"])
        )
        if quantization_scale_ceiling is not None:
            ceiling = float(quantization_scale_ceiling)
            effective = float(block.get("common_step_scale", float("nan")))
            configured = float(
                block.get("configured_quantization_scale", float("nan"))
            )
            policy = str(block.get("quantization_scale_policy", ""))
            _require(
                math.isfinite(effective) and 0.0 < effective <= ceiling,
                f"{path.name} effective quantization scale exceeds its ceiling",
            )
            _require(
                configured == ceiling,
                f"{path.name} configured quantization ceiling differs from protocol",
            )
            _require(
                int(block.get("exact_zero_to_nonzero", -1)) == 0,
                f"{path.name} quantization changed an exact zero",
            )
            _require(
                int(block.get("integer_minimum", -129)) >= -128
                and int(block.get("integer_maximum", 128)) <= 127,
                f"{path.name} integer matrix exceeds signed int8",
            )
            if policy == "fixed-across-training":
                _require(
                    step == 0 and effective == ceiling,
                    f"{path.name} has an unauthorized legacy fixed scale",
                )
            else:
                _require(
                    policy == "adaptive-under-fixed-ceiling",
                    f"{path.name} has an unknown quantization policy",
                )
                safe = float(
                    block.get(
                        "maximum_safe_zero_preserving_scale", float("nan")
                    )
                )
                _require(
                    math.isfinite(safe)
                    and safe > 0.0
                    and effective == min(ceiling, safe),
                    f"{path.name} effective scale is not its audited safe ceiling",
                )
            _require(
                onehot_penalty is not None,
                "one-hot penalty is required for quantization auditing",
            )
            expected_onehot = int(
                round(-float(onehot_penalty) * effective / 4.0)
            )
            _require(
                int(
                    block.get(
                        "expected_onehot_same_variable_integer_edge", 999
                    )
                )
                == expected_onehot,
                f"{path.name} one-hot integer edge does not match effective scale",
            )
            effective_scales.append(effective)
            onehot_integer_levels.add(expected_onehot)
        step_blocks[step].append(block)

    _require(sorted(step_blocks) == list(range(expected_rounds)),
             "training steps are not contiguous")
    step_records: list[dict[str, Any]] = []
    for step in range(expected_rounds):
        blocks = step_blocks[step]
        _require(len(blocks) == expected_perturbations,
                 f"step {step} does not have {expected_perturbations} perturbations")
        perturbation_ids = sorted(int(block["perturbation_id"]) for block in blocks)
        _require(perturbation_ids == list(range(expected_perturbations)),
                 f"step {step} perturbation IDs are incomplete")
        hashes = [str(block["integer_matrix_sha256"]) for block in blocks]
        winners = [_state_key(block["selected_categorical_state"]) for block in blocks]
        winner_counts = Counter(winners)
        step_scales = {
            float(block["common_step_scale"])
            for block in blocks
            if quantization_scale_ceiling is not None
        }
        step_policies = {
            str(block["quantization_scale_policy"])
            for block in blocks
            if quantization_scale_ceiling is not None
        }
        if quantization_scale_ceiling is not None:
            _require(
                len(step_scales) == 1,
                f"step {step} did not use one common effective scale",
            )
            _require(
                len(step_policies) == 1,
                f"step {step} mixed quantization policies",
            )
        step_records.append(
            {
                "step": step,
                "tasks": len(blocks),
                "raw_rows": sum(int(block["returned_rows"]) for block in blocks),
                "reference_alignment_rate": (
                    sum(int(block["reference_aligned_rows"]) for block in blocks)
                    / sum(int(block["returned_rows"]) for block in blocks)
                ),
                "onehot_valid_rate": (
                    sum(int(block["onehot_valid_rows"]) for block in blocks)
                    / sum(int(block["returned_rows"]) for block in blocks)
                ),
                "unique_integer_matrices": len(set(hashes)),
                "unique_winners": len(set(winners)),
                "maximum_winner_frequency": max(winner_counts.values()),
                "winner_state_distribution": [
                    {
                        "state_id": hashlib.sha256(state.encode("ascii")).hexdigest()[:12],
                        "board": state,
                        "count": count,
                        "frequency": count / expected_perturbations,
                    }
                    for state, count in winner_counts.most_common()
                ],
                "mean_returned_minimum_multiplicity": sum(
                    float(block.get("returned_batch_minimum_frequency", 0.0))
                    * int(block["returned_rows"])
                    for block in blocks
                ) / len(blocks),
                "effective_quantization_scale": (
                    next(iter(step_scales))
                    if quantization_scale_ceiling is not None
                    else None
                ),
                "quantization_scale_policy": (
                    next(iter(step_policies))
                    if quantization_scale_ceiling is not None
                    else None
                ),
            }
        )

    probabilities = [count / retained for count in state_counts.values()]
    entropy = -sum(probability * math.log(probability) for probability in probabilities)
    inverse_simpson = 1.0 / sum(probability * probability for probability in probabilities)
    state_distribution = [
        {
            "state_id": hashlib.sha256(state.encode("ascii")).hexdigest()[:12],
            "board": state,
            "count": count,
            "frequency": count / retained,
        }
        for state, count in state_counts.most_common()
    ]
    return {
        "rounds": expected_rounds,
        "perturbations_per_round": expected_perturbations,
        "tasks": len(record_paths),
        "raw_rows": raw_rows,
        "retained_map_winners": retained,
        "reference_alignment_rate": aligned_rows / raw_rows,
        "onehot_valid_rate": onehot_rows / raw_rows,
        "unique_integer_matrices": len(set(matrix_hashes)),
        "unique_winner_states": len(state_counts),
        "maximum_winner_frequency": max(state_counts.values()),
        "winner_entropy_nats": entropy,
        "winner_inverse_simpson_states": inverse_simpson,
        "mean_returned_minimum_multiplicity": minimum_tie_rows / retained,
        "winner_state_distribution": state_distribution,
        "top_winner_states": state_distribution[:20],
        "steps": step_records,
        "quantization": (
            {
                "scale_ceiling": float(quantization_scale_ceiling),
                "minimum_effective_scale": min(effective_scales),
                "maximum_effective_scale": max(effective_scales),
                "distinct_effective_scales": sorted(set(effective_scales)),
                "observed_onehot_integer_levels": sorted(
                    onehot_integer_levels
                ),
                "policy": "adaptive-under-fixed-ceiling",
                "legacy_fixed_step0_compatible": any(
                    row["step"] == 0
                    and row["quantization_scale_policy"]
                    == "fixed-across-training"
                    for row in step_records
                ),
            }
            if quantization_scale_ceiling is not None
            else None
        ),
    }


def summarize_history(metrics: dict[str, Any], expected_rounds: int) -> list[dict[str, Any]]:
    history = metrics.get("history")
    _require(isinstance(history, list) and len(history) == expected_rounds,
             "metrics do not contain all accepted training rounds")
    result: list[dict[str, Any]] = []
    for expected_step, row in enumerate(history):
        _require(int(row.get("step", -1)) == expected_step,
                 "metrics history is not contiguous")
        sampler = row.get("sampler")
        _require(isinstance(sampler, dict), "history row omits sampler evidence")
        _require(sampler.get("candidate_policy") == "blockwise_map",
                 "history row does not use blockwise_map")
        _require(sampler.get("all_returned_samples_used") is False,
                 "history row claims to use all returned states")
        result.append(
            {
                "step": expected_step,
                "negative_samples": int(row["negative_samples"]),
                "negative_unique_states": int(row["negative_unique_states"]),
                "gradient_norm_before_clip": float(row["gradient_norm_before_clip"]),
                "parameter_norm_after_update": float(row["parameter_norm_after_update"]),
                "pair_moment_mae": float(row["pair_moment_mae"]),
                "unary_moment_mae": float(row["unary_moment_mae"]),
                "learned_k_survival": float(
                    row["minimum_learned_k_cross_variable_logical_edge_survival_rate"]
                ),
                "nonzero_to_zero_rate": float(row["maximum_nonzero_to_zero_rate"]),
                "reference_alignment_rate": float(row["whole_step_reference_alignment_rate"]),
                "raw_onehot_valid_rate": float(sampler["onehot_valid_rate"]),
                "effective_quantization_scale": float(
                    row["common_quantization_scale"]
                ),
                "quantization_scale_policy": str(
                    row["quantization_scale_policy"]
                ),
            }
        )
    return result


def summarize_overflow_recovery(
    training_dir: Path, manifest: dict[str, Any]
) -> dict[str, Any]:
    """Verify and summarize the audited pre-submit overflow migration."""

    migrations = manifest.get("policy_migrations")
    _require(
        isinstance(migrations, list) and len(migrations) == 1,
        "manifest must contain exactly one quantization-policy migration",
    )
    migration = migrations[0]
    _require(
        isinstance(migration, dict)
        and migration.get("type")
        == "pre-submit-overflow-to-zero-preserving-ceiling"
        and int(migration.get("step", -1)) == 1,
        "manifest contains an unexpected policy migration",
    )
    authorization_path = Path(str(migration["authorization_path"]))
    _require(
        authorization_path.resolve().is_relative_to(training_dir.resolve()),
        "overflow authorization is outside the training directory",
    )
    _require(
        authorization_path.is_file(),
        "overflow authorization record is missing",
    )
    _require(
        migration.get("authorization_sha256")
        == _sha256_file(authorization_path),
        "overflow authorization hash differs from the manifest",
    )
    authorization = _load_json(authorization_path)
    _require(
        authorization.get("status")
        == "authorized-pre-submit-overflow-replay"
        and authorization.get("quantization_scale_policy")
        == "adaptive-under-fixed-ceiling",
        "overflow recovery was not explicitly authorized",
    )
    rejection_path = Path(str(authorization["rejected_step_path"]))
    _require(
        rejection_path.is_file()
        and authorization.get("rejected_step_sha256")
        == _sha256_file(rejection_path),
        "original overflow rejection is missing or changed",
    )
    rejection = _load_json(rejection_path)
    _require(
        rejection.get("reason_type") == "OverflowError"
        and rejection.get("task_names") == []
        and rejection.get("blocks") == []
        and rejection.get("parameters_updated") is False
        and rejection.get("optimizer_updated") is False
        and rejection.get("latest_checkpoint_advanced") is False,
        "overflow attempt was not a compile-only no-update failure",
    )
    ceiling = float(authorization["configured_quantization_scale_ceiling"])
    effective = float(authorization["verified_effective_scale"])
    _require(
        ceiling == 48.0 and 0.0 < effective <= ceiling,
        "overflow recovery scale evidence is invalid",
    )
    _require(
        int(authorization["verified_integer_minimum"]) >= -128
        and int(authorization["verified_integer_maximum"]) <= 127
        and int(authorization["verified_exact_zero_to_nonzero"]) == 0,
        "overflow recovery compile-only replay failed int8/zero checks",
    )
    return {
        "step": int(authorization["step"]),
        "configured_scale_ceiling": ceiling,
        "verified_effective_scale": effective,
        "verified_blocks": int(authorization["verified_blocks"]),
        "integer_minimum": int(authorization["verified_integer_minimum"]),
        "integer_maximum": int(authorization["verified_integer_maximum"]),
        "exact_zero_to_nonzero": int(
            authorization["verified_exact_zero_to_nonzero"]
        ),
        "remote_tasks_added_by_failed_attempt": int(
            authorization["remote_tasks_added_by_failed_attempt"]
        ),
        "parameters_updated_by_failed_attempt": bool(
            authorization["parameters_updated_by_failed_attempt"]
        ),
        "authorization_path": str(authorization_path),
        "authorization_sha256": _sha256_file(authorization_path),
        "rejection_path": str(rejection_path),
        "rejection_sha256": _sha256_file(rejection_path),
    }


def summarize_inference(results: dict[str, Any]) -> dict[str, Any]:
    records = results.get("records")
    _require(isinstance(records, list) and len(records) == 10,
             "inference must contain the same ten training puzzles")
    free_total = free_correct = all_correct = 0
    candidate_count = unique_candidates = valid_candidates = 0
    rows: list[dict[str, Any]] = []
    for record in records:
        puzzle = str(record["puzzle"])
        truth = str(record["dataset_solution"])
        prediction = str(record["prediction"])
        _require(len(puzzle) == len(truth) == len(prediction) == 81,
                 "inference record has malformed Sudoku strings")
        free = [index for index, value in enumerate(puzzle) if value == "."]
        correct = sum(prediction[index] == truth[index] for index in free)
        diagnostics = record["diagnostics"]
        free_total += len(free)
        free_correct += correct
        all_correct += sum(left == right for left, right in zip(prediction, truth))
        candidate_count += int(diagnostics["candidate_count"])
        unique_candidates += int(diagnostics["unique_candidate_count"])
        valid_candidates += int(diagnostics["unique_valid_candidates_reporting_only"])
        rows.append(
            {
                "dataset_index": int(record["dataset_index"]),
                "free_cells": len(free),
                "free_correct": correct,
                "all_correct": sum(left == right for left, right in zip(prediction, truth)),
                "valid": bool(record["valid"]),
                "equals_truth": bool(record["equals_dataset_solution"]),
                "candidate_count": int(diagnostics["candidate_count"]),
                "unique_candidates": int(diagnostics["unique_candidate_count"]),
            }
        )
    return {
        "puzzles": len(records),
        "solved": sum(bool(record["valid"]) for record in records),
        "exact_truth": sum(bool(record["equals_dataset_solution"]) for record in records),
        "free_cells": free_total,
        "free_correct": free_correct,
        "free_accuracy": free_correct / free_total,
        "all_cells": 810,
        "all_correct": all_correct,
        "all_accuracy": all_correct / 810,
        "candidate_count": candidate_count,
        "unique_candidates": unique_candidates,
        "valid_unique_candidates": valid_candidates,
        "remote_tasks": int(results["actual_remote_tasks"]),
        "seconds": float(results["seconds"]),
        "records": rows,
    }


def _format_percent(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def _render_report(summary: dict[str, Any]) -> str:
    training = summary["training"]
    history = summary["history"]
    audit = summary["checkpoint_audit"]
    inference = summary["inference"]
    quantization = training["quantization"]
    recovery = summary["overflow_recovery"]
    float_gate = audit["float_overfit_readiness_gate"]
    quantized_gate = audit["quantized_overfit_readiness_gate"]

    lines = [
        "# 9×9 真实 CIM：十题 MAP100×15 训练与推理报告",
        "",
        "> 本报告由冻结证据自动重算。训练与推理使用同一批 10 道题，属于过拟合链路诊断，不代表泛化性能。",
        "",
        "## 1. 结论摘要",
        "",
        "| 层级 | 结果 |",
        "|---|---:|",
        f"| 已接受训练轮次 | `{training['rounds']}` |",
        f"| 独立扰动 / MAP winner | `{training['retained_map_winners']}` |",
        f"| 浮点十题门 | `{'通过' if float_gate['passed'] else '失败'}` |",
        f"| int8 十题门 | `{'通过' if quantized_gate['passed'] else '失败'}` |",
        f"| 真实 CIM 同题合法解 | `{inference['solved']}/10` |",
        f"| 真实 CIM 同题精确真值 | `{inference['exact_truth']}/10` |",
        f"| 推理自由格正确率 | `{inference['free_correct']}/{inference['free_cells']} = {_format_percent(inference['free_accuracy'])}` |",
        "",
        "## 2. 正式协议",
        "",
        f"- `{training['rounds']}` 个优化轮次；",
        f"- 每轮 `{training['perturbations_per_round']}` 个全新独立 Gumbel 扰动；",
        "- 每个扰动只提交一次；",
        f"- 共 `{training['tasks']}` 个真实 CIM 任务、`{training['raw_rows']}` 个 raw 返回行；",
        "- 每个扰动只保留返回批次内的绝对最低整数能量行；",
        "- 最低行 reference 或 one-hot 无效时不使用次低合法行替换；",
        "- 不做 Gibbs、局部搜索或 Sudoku oracle 修正；",
        "- 每轮 100 个 winner 各占负相质量 `1/100`，跨扰动重复状态保留频次。",
        (
            f"- scale=48 是零点保持量化的上限，不是强制固定值；每轮 100 "
            f"个扰动共享一个有效尺度。本实验实际范围为 "
            f"[{quantization['minimum_effective_scale']:.9f}, "
            f"{quantization['maximum_effective_scale']:.9f}]。"
        ),
        (
            f"- 第 {recovery['step']} 轮提交前曾检测到固定尺度越界；失败尝试新增 "
            f"{recovery['remote_tasks_added_by_failed_attempt']} 个真机任务、未更新参数。"
            f"经哈希绑定恢复后，该轮预检尺度为 "
            f"{recovery['verified_effective_scale']:.9f}。"
        ),
        "",
        "## 3. 训练负相分布",
        "",
        "| 指标 | 数值 |",
        "|---|---:|",
        f"| 唯一整数扰动矩阵 | `{training['unique_integer_matrices']}` |",
        f"| 唯一 winner 棋盘 | `{training['unique_winner_states']}` |",
        f"| 最大 winner 状态频数 | `{training['maximum_winner_frequency']}` |",
        f"| winner entropy（nats） | `{training['winner_entropy_nats']:.6f}` |",
        f"| inverse-Simpson 状态数 | `{training['winner_inverse_simpson_states']:.3f}` |",
        f"| raw reference 对齐率 | `{_format_percent(training['reference_alignment_rate'])}` |",
        f"| raw one-hot 合法率 | `{_format_percent(training['onehot_valid_rate'])}` |",
        f"| 每扰动返回最低能量并列行均值 | `{training['mean_returned_minimum_multiplicity']:.3f}` |",
        "",
        "### 3.1 训练轮次",
        "",
        "| step | effective scale | policy | winners | unique | raw one-hot | reference | learned-K survival | nonzero→zero | gradient norm |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in history:
        lines.append(
            f"| {row['step']} | {row['effective_quantization_scale']:.9f} | "
            f"{row['quantization_scale_policy']} | "
            f"{row['negative_samples']} | {row['negative_unique_states']} | "
            f"{_format_percent(row['raw_onehot_valid_rate'])} | "
            f"{_format_percent(row['reference_alignment_rate'])} | "
            f"{_format_percent(row['learned_k_survival'])} | "
            f"{_format_percent(row['nonzero_to_zero_rate'])} | "
            f"{row['gradient_norm_before_clip']:.6f} |"
        )
    lines.extend([
        "",
        "### 3.2 高频 winner 状态",
        "",
        "| state id | 频数 | 频率 |",
        "|---|---:|---:|",
    ])
    for row in training["top_winner_states"][:10]:
        lines.append(
            f"| `{row['state_id']}` | {row['count']} | {_format_percent(row['frequency'])} |"
        )
    lines.extend([
        "",
        "完整 state-id、棋盘和频数保存在伴随 JSON 的 `training.winner_state_distribution` 中，可直接用于绘制直方图。",
        "",
        "## 4. 最终 checkpoint 的浮点与 int8 精确审计",
        "",
        "| 指标 | 数值 |",
        "|---|---:|",
        f"| 浮点自由格 top-1 | `{audit['summary']['free_teacher_forced_top1_correct']}/{audit['summary']['free_cells']}` |",
        f"| 浮点自由格严格局部极小 | `{audit['summary']['free_strict_single_flip_local_minimum_boards']}/10` |",
        f"| 浮点最小错误移动间隔 | `{audit['summary']['free_minimum_wrong_move_energy_margin']:.6f}` |",
        f"| int8 严格局部极小 | `{quantized_gate['quantized_strict_single_flip_local_minimum_boards']}/10` |",
        f"| int8 非正错误单格移动 | `{quantized_gate['quantized_nonpositive_wrong_moves']}/{quantized_gate['wrong_one_cell_moves']}` |",
        f"| int8 最小错误移动能量差 | `{quantized_gate['quantized_minimum_wrong_move_energy_delta']}` |",
        "",
        "## 5. 相同十题的真实 CIM 推理",
        "",
        "| 题号 | 自由格正确 | 全格正确 | 合法 | 等于真值 | 唯一候选 |",
        "|---:|---:|---:|---|---|---:|",
    ])
    for row in inference["records"]:
        lines.append(
            f"| {row['dataset_index']} | {row['free_correct']}/{row['free_cells']} | "
            f"{row['all_correct']}/81 | {'是' if row['valid'] else '否'} | "
            f"{'是' if row['equals_truth'] else '否'} | {row['unique_candidates']} |"
        )
    lines.extend([
        "",
        "## 6. 证据绑定",
        "",
        "| 证据 | SHA-256 |",
        "|---|---|",
    ])
    for label, digest in summary["sha256"].items():
        lines.append(f"| `{label}` | `{digest}` |")
    lines.extend([
        "",
        "## 7. 结论判定规则",
        "",
        "- 浮点门失败：表示十题在浮点 CRAM 中尚未被记住；",
        "- 浮点门通过、int8 门失败：故障位于量化可见性；",
        "- int8 门通过、真实 CIM 同题失败：继续检查真机搜索/候选覆盖；",
        "- 三层都通过：才说明十题端到端过拟合链路通过，仍不能声称对未见题泛化。",
        "",
    ])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-audit", type=Path, required=True)
    parser.add_argument("--inference-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--expected-rounds", type=int, default=15)
    parser.add_argument("--expected-perturbations", type=int, default=100)
    parser.add_argument("--expected-rows-per-task", type=int, default=1000)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    training_dir = args.training_dir.resolve()
    metrics_path = training_dir / "metrics.json"
    manifest_path = training_dir / "run_manifest.json"
    model_path = training_dir / "model.pt"
    for path in (metrics_path, manifest_path, model_path, args.checkpoint_audit, args.inference_results):
        _require(path.is_file(), f"missing required evidence: {path}")
    metrics = _load_json(metrics_path)
    manifest = _load_json(manifest_path)
    _require(metrics.get("status") == "complete", "training is not complete")
    config = metrics.get("config")
    _require(isinstance(config, dict), "metrics omit the training config")
    _require(int(config.get("steps", -1)) == args.expected_rounds,
             "configured training-round count differs from the report protocol")
    _require(int(config.get("perturbations_per_step", -1)) == args.expected_perturbations,
             "configured perturbation count differs from the report protocol")
    _require(int(config.get("hardware_repeats_per_perturbation", -1)) == 1,
             "report protocol requires one submission per perturbation")
    _require(config.get("candidate_policy") == "blockwise_map",
             "report protocol requires blockwise_map")
    hardware = manifest.get("hardware")
    _require(isinstance(hardware, dict), "manifest omits hardware protocol")
    _require(int(hardware.get("sample_number_per_task", -1)) == args.expected_rows_per_task,
             "sample_number differs from the report protocol")
    sampler_manifest = manifest.get("sampler")
    negative_phase = manifest.get("negative_phase")
    _require(
        isinstance(sampler_manifest, dict)
        and isinstance(negative_phase, dict),
        "manifest omits sampler or negative-phase configuration",
    )
    scale_ceiling = float(sampler_manifest.get("quantization_scale", float("nan")))
    onehot_penalty = float(sampler_manifest.get("onehot_penalty", float("nan")))
    _require(
        scale_ceiling == 48.0
        and sampler_manifest.get("quantization_scale_semantics")
        == "adaptive-under-fixed-ceiling"
        and negative_phase.get("quantization_scale_policy")
        == "adaptive-under-fixed-ceiling",
        "manifest does not bind the zero-preserving scale-ceiling policy",
    )

    task_summary = summarize_training_tasks(
        training_dir,
        expected_rounds=args.expected_rounds,
        expected_perturbations=args.expected_perturbations,
        expected_rows_per_task=args.expected_rows_per_task,
        quantization_scale_ceiling=scale_ceiling,
        onehot_penalty=onehot_penalty,
    )
    history_summary = summarize_history(metrics, args.expected_rounds)
    _require(
        all(
            row["effective_quantization_scale"]
            == task_summary["steps"][row["step"]][
                "effective_quantization_scale"
            ]
            and row["quantization_scale_policy"]
            == task_summary["steps"][row["step"]][
                "quantization_scale_policy"
            ]
            for row in history_summary
        ),
        "metrics history quantization evidence differs from task records",
    )
    overflow_recovery = summarize_overflow_recovery(training_dir, manifest)
    checkpoint_audit = _load_json(args.checkpoint_audit)
    inference_results = _load_json(args.inference_results)
    inference_summary = summarize_inference(inference_results)
    summary = {
        "schema": "cram9x9-map100x15-final-report-v2",
        "training_dir": str(training_dir),
        "training": task_summary,
        "history": history_summary,
        "overflow_recovery": overflow_recovery,
        "checkpoint_audit": checkpoint_audit,
        "inference": inference_summary,
        "sha256": {
            "run_manifest.json": _sha256_file(manifest_path),
            "metrics.json": _sha256_file(metrics_path),
            "model.pt": _sha256_file(model_path),
            "checkpoint_audit": _sha256_file(args.checkpoint_audit),
            "inference_results": _sha256_file(args.inference_results),
            "overflow_recovery_authorization": overflow_recovery[
                "authorization_sha256"
            ],
            "original_overflow_rejection": overflow_recovery[
                "rejection_sha256"
            ],
        },
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(_render_report(summary), encoding="utf-8")
    print(json.dumps({
        "status": "complete",
        "report": str(args.output.resolve()),
        "summary": str(args.summary_output.resolve()),
        "training_winners": task_summary["retained_map_winners"],
        "inference_solved": inference_summary["solved"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

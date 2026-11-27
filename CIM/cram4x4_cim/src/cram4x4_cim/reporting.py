"""JSON/CSV/Markdown artifact writers for a same-suite A/B evaluation."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from .evaluation import EvaluationBundle


_CSV_FIELDS = (
    "method_id",
    "display_name",
    "backend",
    "evidence",
    "case_id",
    "seed",
    "puzzle",
    "expected_solution",
    "clues",
    "success",
    "sudoku_valid",
    "clues_preserved",
    "exact_solution",
    "reported_valid",
    "returned_board",
    "energy",
    "elapsed_seconds",
    "samples",
    "valid_samples",
    "work_count",
    "work_unit",
    "stopped",
    "error",
    "metadata_json",
)


def _format_rate(value: float | None) -> str:
    return "—" if value is None else f"{100.0 * value:.2f}%"


def _format_number(value: float | int | None, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def bundle_csv(bundle: EvaluationBundle) -> str:
    """Flatten all per-case records into a stable CSV schema."""

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=_CSV_FIELDS)
    writer.writeheader()
    for run in bundle.runs:
        for record in run.records:
            row = record.to_dict()
            row.update(
                {
                    "display_name": run.spec.display_name,
                    "backend": run.spec.backend,
                    "evidence": run.spec.evidence,
                    "metadata_json": json.dumps(
                        row.pop("metadata"), ensure_ascii=False, sort_keys=True
                    ),
                }
            )
            writer.writerow({field: row.get(field) for field in _CSV_FIELDS})
    return stream.getvalue()


def render_markdown_report(
    bundle: EvaluationBundle,
    *,
    title: str = "4×4 CRAM 推理 A/B 实验报告",
) -> str:
    """Render a claim-safe report; simulated/mock CIM is visibly labeled."""

    suite = bundle.suite
    lines = [
        f"# {title}",
        "",
        "## 实验口径",
        "",
        (
            f"本次使用固定题集 `{suite.suite_id}`：共 {len(suite.cases)} 道题，"
            f"每题 {suite.target_clues} 个线索，生成种子为 {suite.seed}。"
            "所有题目的唯一性均通过穷举 288 个标准 4×4 数独终局精确验证。"
        ),
        "",
        (
            "成功判据由评测器独立计算：返回棋盘必须保留全部线索、满足行/列/2×2 宫约束，"
            "并等于该题唯一解。solver 自报的 `valid` 只作诊断，不参与成功判定。"
        ),
        "",
    ]
    non_hardware = [run for run in bundle.runs if run.spec.evidence in {"mock", "cim-simulator"}]
    if non_hardware:
        labels = "、".join(f"`{run.spec.display_name}`" for run in non_hardware)
        lines.extend(
            [
                "> [!WARNING]",
                f"> {labels} 使用模拟器或 mock，不能作为真实 CIM 硬件效果、速度或成功率证据。",
                "",
            ]
        )
    real_cim = [run for run in bundle.runs if run.spec.evidence == "real-cim"]
    if not real_cim:
        lines.extend(
            [
                "> [!NOTE]",
                "> 本报告没有 `real-cim` 证据标签，因此不声称完成了真机 CIM 验证。",
                "",
            ]
        )

    lines.extend(
        [
            "## 方法与证据来源",
            "",
            "| 方法 | 后端 | 证据标签 | 真机 CIM | 关键参数 |",
            "|---|---|---|---:|---|",
        ]
    )
    for run in bundle.runs:
        parameters = json.dumps(
            run.spec.to_dict()["parameters"], ensure_ascii=False, sort_keys=True
        )
        lines.append(
            f"| {run.spec.display_name} | `{run.spec.backend}` | `{run.spec.evidence}` | "
            f"{'是' if run.spec.is_real_cim else '否'} | `{parameters}` |"
        )

    lines.extend(
        [
            "",
            "## 汇总结果",
            "",
            "| 方法 | 成功数 | 成功率 | 数独合法率 | 线索保留率 | 错误数 | 总耗时/s | 中位耗时/s | 工作量 | 有效样本率 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for run in bundle.runs:
        summary = run.summary()
        work = "—"
        if summary["work_count_total"] is not None:
            work = f"{_format_number(summary['work_count_total'])} {summary['work_unit']}"
        lines.append(
            f"| {run.spec.display_name} | {summary['successes']}/{summary['attempted']} | "
            f"{_format_rate(summary['success_rate'])} | "
            f"{_format_rate(summary['sudoku_valid_rate'])} | "
            f"{_format_rate(summary['clue_preservation_rate'])} | {summary['errors']} | "
            f"{summary['elapsed_seconds_total']:.4f} | "
            f"{summary['elapsed_seconds_median']:.4f} | {work} | "
            f"{_format_rate(summary['valid_sample_rate'])} |"
        )

    lines.extend(
        [
            "",
            "## 逐题结果",
            "",
            "| 方法 | 题目 | puzzle | 成功 | 合法 | 保留线索 | 能量 | 耗时/s | 样本/移动 | 错误 |",
            "|---|---|---|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for run in bundle.runs:
        for record in run.records:
            work = "—"
            if record.work_count is not None:
                work = f"{_format_number(record.work_count)} {record.work_unit or ''}".strip()
            error = "—" if record.error is None else record.error.replace("|", "\\|")
            lines.append(
                f"| {run.spec.display_name} | {record.case_id} | `{record.puzzle}` | "
                f"{'✓' if record.success else '✗'} | {'✓' if record.sudoku_valid else '✗'} | "
                f"{'✓' if record.clues_preserved else '✗'} | {_format_number(record.energy, 6)} | "
                f"{record.elapsed_seconds:.4f} | {work} | {error} |"
            )

    if bundle.context:
        context = json.dumps(
            bundle.to_dict()["context"], indent=2, ensure_ascii=False, sort_keys=True
        )
        lines.extend(["", "## 实验上下文", "", "```json", context, "```"])
    if bundle.notes:
        lines.extend(["", "## 备注与限制", ""])
        lines.extend(f"- {note}" for note in bundle.notes)
    lines.extend(
        [
            "",
            "## 可复核产物",
            "",
            "同目录中的 `evaluation.json` 保存完整题集、方法参数、汇总和逐题记录；"
            "`evaluation.csv` 提供每个方法/题目的扁平数据。",
            "",
        ]
    )
    return "\n".join(lines)


def write_evaluation_artifacts(
    bundle: EvaluationBundle,
    output_dir: str | Path,
    *,
    title: str = "4×4 CRAM 推理 A/B 实验报告",
) -> dict[str, Path]:
    """Atomically write JSON, CSV, and Markdown representations of one bundle."""

    destination = Path(output_dir)
    json_path = destination / "evaluation.json"
    csv_path = destination / "evaluation.csv"
    markdown_path = destination / "EXPERIMENT_REPORT.md"
    json_text = json.dumps(
        bundle.to_dict(), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n"
    _atomic_write_text(json_path, json_text)
    _atomic_write_text(csv_path, bundle_csv(bundle))
    _atomic_write_text(markdown_path, render_markdown_report(bundle, title=title))
    return {"json": json_path, "csv": csv_path, "markdown": markdown_path}

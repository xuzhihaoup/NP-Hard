#!/usr/bin/env python3
"""Plot exact and real-CIM distributions from the zero-preserving audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/cram4x4-matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CONDITION = "dense_adaptive_global_zero_preserving"
FLOAT_COLOR = "#526D78"
INTEGER_COLOR = "#8D79B6"
CIM_COLOR = "#EE5677"
ONEHOT_COLOR = "#2878B5"
INVALID_COLOR = "#E28E2C"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _softmax(energies: np.ndarray, temperature: float) -> np.ndarray:
    logits = -np.asarray(energies, dtype=np.float64) / float(temperature)
    logits -= logits.max()
    weights = np.exp(logits)
    return weights / weights.sum()


def _tv(first: np.ndarray, second: np.ndarray) -> float:
    return float(0.5 * np.abs(first - second).sum())


def _js(first: np.ndarray, second: np.ndarray) -> float:
    p = np.asarray(first, dtype=np.float64)
    q = np.asarray(second, dtype=np.float64)
    midpoint = 0.5 * (p + q)
    p_mask = p > 0
    q_mask = q > 0
    result = 0.5 * float(np.sum(p[p_mask] * np.log(p[p_mask] / midpoint[p_mask])))
    result += 0.5 * float(np.sum(q[q_mask] * np.log(q[q_mask] / midpoint[q_mask])))
    return result


def _state_description(binary: np.ndarray) -> tuple[str, str]:
    bits = "".join(str(int(value)) for value in binary)
    grouped = binary.reshape(3, 4)
    if np.all(grouped.sum(axis=1) == 1):
        digits = "-".join(str(int(np.argmax(row)) + 1) for row in grouped)
    else:
        digits = "invalid"
    return bits, digits


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _save_figure(figure: plt.Figure, output: Path, stem: str) -> dict[str, str]:
    svg = output / f"{stem}.svg"
    png = output / f"{stem}.png"
    figure.savefig(svg, bbox_inches="tight", metadata={"Creator": Path(__file__).name})
    figure.savefig(png, dpi=220, bbox_inches="tight", metadata={"Software": Path(__file__).name})
    plt.close(figure)
    return {
        "svg": str(svg),
        "svg_sha256": _sha256(svg),
        "png": str(png),
        "png_sha256": _sha256(png),
    }


def _top_state_plot(
    *,
    binary: np.ndarray,
    exact_float: np.ndarray,
    exact_integer: np.ndarray,
    empirical: np.ndarray,
    onehot: np.ndarray,
    output: Path,
    top_n: int,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    selected = np.argsort(-exact_float, kind="stable")[:top_n]
    if not np.all(onehot[selected]):
        raise RuntimeError("top float states unexpectedly include an invalid one-hot state")
    labels = [f"M{rank:02d}" for rank in range(1, top_n + 1)] + [
        "other\nvalid",
        "invalid",
    ]

    def compressed(probabilities: np.ndarray) -> np.ndarray:
        return np.concatenate(
            (
                probabilities[selected],
                [
                    probabilities[onehot].sum() - probabilities[selected].sum(),
                    probabilities[~onehot].sum(),
                ],
            )
        )

    float_values = compressed(exact_float)
    integer_values = compressed(exact_integer)
    empirical_values = compressed(empirical)

    figure, axis = plt.subplots(figsize=(15.5, 9.2))
    x = np.arange(top_n + 2)
    width = 0.25
    axis.bar(
        x - width,
        float_values,
        width,
        color=FLOAT_COLOR,
        label="exact float Boltzmann (T=1)",
        zorder=3,
    )
    axis.bar(
        x,
        integer_values,
        width,
        color=INTEGER_COLOR,
        label="exact int8 Boltzmann (T=S)",
        zorder=3,
    )
    axis.bar(
        x + width,
        empirical_values,
        width,
        color=CIM_COLOR,
        label="real CIM empirical (144,000 samples)",
        zorder=3,
    )
    axis.set_xticks(x, labels)
    axis.set_ylabel("probability / empirical frequency")
    axis.set_title(
        "Dense trained CRAM: exact distributions vs real CIM\n"
        f"top {top_n} float-target states + remaining valid states + invalid encodings"
    )
    axis.grid(axis="y", alpha=0.28, zorder=0)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="upper right", frameon=False, ncol=1)
    axis.set_ylim(0.0, float(max(float_values.max(), integer_values.max(), empirical_values.max()) * 1.14))
    metrics = (
        f"TV(float, exact-int) = {_tv(exact_float, exact_integer):.4f}\n"
        f"TV(float, real-CIM) = {_tv(exact_float, empirical):.4f}\n"
        f"one-hot mass: float={exact_float[onehot].sum():.4f}, "
        f"CIM={empirical[onehot].sum():.4f}"
    )
    axis.text(
        0.012,
        0.965,
        metrics,
        transform=axis.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.9},
    )

    records: list[dict[str, Any]] = []
    key_lines: list[str] = []
    for rank, state_id in enumerate(selected, start=1):
        bits, digits = _state_description(binary[state_id])
        records.append(
            {
                "label": f"M{rank:02d}",
                "state_id": int(state_id),
                "bits": bits,
                "decoded_three_cells": digits,
                "exact_float": float(exact_float[state_id]),
                "exact_integer": float(exact_integer[state_id]),
                "real_cim": float(empirical[state_id]),
            }
        )
        key_lines.append(f"M{rank:02d}={bits} ({digits})")
    key_lines.append("other valid = remaining legal one-hot states")
    key_lines.append("invalid = all zero-hot / multi-hot states")
    rows = []
    columns = 4
    for start in range(0, len(key_lines), columns):
        rows.append("    ".join(f"{item:<31}" for item in key_lines[start : start + columns]))
    figure.subplots_adjust(bottom=0.24)
    figure.text(
        0.08,
        0.025,
        "state key (three decoded free-cell digits in parentheses):\n" + "\n".join(rows),
        family="monospace",
        fontsize=8.1,
        va="bottom",
    )
    files = _save_figure(figure, output, "dense_adaptive_top16_distribution")
    return files, records


def _conditional_top_state_plot(
    *,
    binary: np.ndarray,
    exact_float: np.ndarray,
    exact_integer: np.ndarray,
    empirical: np.ndarray,
    onehot: np.ndarray,
    sample_count: int,
    output: Path,
    top_n: int,
) -> dict[str, str]:
    """Reproduce the historical top-state chart on the legal one-hot support."""

    selected = np.argsort(-exact_float, kind="stable")[:top_n]
    if not np.all(onehot[selected]):
        raise RuntimeError("top float states unexpectedly include an invalid one-hot state")
    float_mass = float(exact_float[onehot].sum())
    integer_mass = float(exact_integer[onehot].sum())
    empirical_mass = float(empirical[onehot].sum())
    float_conditional = exact_float / float_mass
    integer_conditional = exact_integer / integer_mass
    empirical_conditional = empirical / empirical_mass
    labels = [f"M{rank:02d}" for rank in range(1, top_n + 1)] + ["other"]

    def compressed(probabilities: np.ndarray) -> np.ndarray:
        return np.append(
            probabilities[selected],
            1.0 - probabilities[selected].sum(),
        )

    float_values = compressed(float_conditional)
    integer_values = compressed(integer_conditional)
    empirical_values = compressed(empirical_conditional)
    figure, (axis, mass_axis) = plt.subplots(
        1,
        2,
        figsize=(17.8, 9.2),
        gridspec_kw={"width_ratios": [5.3, 1]},
    )
    x = np.arange(top_n + 1)
    width = 0.25
    axis.bar(x - width, float_values, width, color=FLOAT_COLOR, label="exact float Boltzmann (T=1)", zorder=3)
    axis.bar(x, integer_values, width, color=INTEGER_COLOR, label="exact int8 Boltzmann (T=S)", zorder=3)
    axis.bar(x + width, empirical_values, width, color=CIM_COLOR, label="real CIM | valid one-hot", zorder=3)
    axis.set_xticks(x, labels)
    axis.set_ylabel("conditional probability / empirical frequency")
    axis.set_title(
        "Distribution on valid one-hot states\n"
        f"top {top_n} float-target states + all remaining valid states"
    )
    axis.grid(axis="y", alpha=0.28, zorder=0)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="upper right", frameon=False)
    axis.set_ylim(0.0, float(max(float_values.max(), integer_values.max(), empirical_values.max()) * 1.14))
    conditional_tv_float_int = _tv(
        exact_float[onehot] / float_mass,
        exact_integer[onehot] / integer_mass,
    )
    conditional_tv_float_cim = _tv(
        exact_float[onehot] / float_mass,
        empirical[onehot] / empirical_mass,
    )
    conditional_tv_int_cim = _tv(
        exact_integer[onehot] / integer_mass,
        empirical[onehot] / empirical_mass,
    )
    axis.text(
        0.012,
        0.965,
        f"conditional TV(float, exact-int) = {conditional_tv_float_int:.4f}\n"
        f"conditional TV(float, real-CIM) = {conditional_tv_float_cim:.4f}\n"
        f"conditional TV(exact-int, real-CIM) = {conditional_tv_int_cim:.4f}",
        transform=axis.transAxes,
        va="top",
        ha="left",
        fontsize=9.5,
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.9},
    )

    method_labels = ["float", "int8", "real\nCIM"]
    valid_masses = np.asarray([float_mass, integer_mass, empirical_mass])
    invalid_masses = 1.0 - valid_masses
    positions = np.arange(3)
    mass_axis.bar(positions, valid_masses, color="#61DDAA", label="valid one-hot")
    mass_axis.bar(
        positions,
        invalid_masses,
        bottom=valid_masses,
        color=INVALID_COLOR,
        label="invalid",
    )
    for position, valid_mass in zip(positions, valid_masses):
        mass_axis.text(position, valid_mass - 0.035, f"{valid_mass:.3%}", ha="center", va="top", fontsize=9)
    mass_axis.set_xticks(positions, method_labels)
    mass_axis.set_ylim(0, 1.02)
    mass_axis.set_ylabel("unconditional mass")
    mass_axis.set_title("Validity is not hidden")
    mass_axis.grid(axis="y", alpha=0.22)
    mass_axis.spines[["top", "right"]].set_visible(False)
    mass_axis.legend(loc="lower left", frameon=False, fontsize=8)
    mass_axis.text(
        0.5,
        0.11,
        f"CIM invalid rows\n{sample_count - round(empirical_mass * sample_count):,} / {sample_count:,}",
        transform=mass_axis.transAxes,
        ha="center",
        va="center",
        fontsize=9,
    )

    key_lines: list[str] = []
    for rank, state_id in enumerate(selected, start=1):
        bits, digits = _state_description(binary[state_id])
        key_lines.append(f"M{rank:02d}={bits} ({digits})")
    key_lines.append("other = all remaining valid one-hot states")
    rows = []
    columns = 4
    for start in range(0, len(key_lines), columns):
        rows.append("    ".join(f"{item:<31}" for item in key_lines[start : start + columns]))
    figure.subplots_adjust(bottom=0.24, wspace=0.18)
    figure.text(
        0.06,
        0.025,
        "state key (three decoded free-cell digits in parentheses):\n" + "\n".join(rows),
        family="monospace",
        fontsize=8.1,
        va="bottom",
    )
    return _save_figure(figure, output, "dense_adaptive_conditional_top16_distribution")


def _all_state_plot(
    *,
    exact_float: np.ndarray,
    exact_integer: np.ndarray,
    empirical: np.ndarray,
    onehot: np.ndarray,
    sample_count: int,
    output: Path,
) -> dict[str, str]:
    floor = 0.5 / sample_count
    empirical_for_log = np.maximum(empirical, floor)
    minimum = min(float(exact_float.min()), float(exact_integer.min()), floor)
    maximum = max(float(exact_float.max()), float(exact_integer.max()), float(empirical.max()))
    bounds = (minimum * 0.55, maximum * 1.8)

    figure, axes = plt.subplots(1, 3, figsize=(18, 5.4))
    valid = onehot
    invalid = ~onehot

    for mask, color, label, size in (
        (invalid, INVALID_COLOR, "invalid one-hot", 9),
        (valid, ONEHOT_COLOR, "valid one-hot", 18),
    ):
        axes[0].scatter(
            exact_float[mask],
            exact_integer[mask],
            s=size,
            alpha=0.48,
            color=color,
            edgecolors="none",
            label=label,
        )
        axes[1].scatter(
            exact_float[mask],
            empirical_for_log[mask],
            s=size,
            alpha=0.48,
            color=color,
            edgecolors="none",
            label=label,
        )
    for axis in axes[:2]:
        axis.plot(bounds, bounds, color="#333333", linestyle="--", linewidth=1.0, label="y=x")
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(bounds)
        axis.set_ylim(bounds)
        axis.grid(which="both", alpha=0.16)
        axis.set_xlabel("exact float probability")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("exact int8 probability")
    axes[0].set_title(f"Quantization only\nTV = {_tv(exact_float, exact_integer):.4f}")
    axes[1].set_ylabel("real CIM empirical frequency")
    axes[1].set_title(
        f"Hardware end-to-end\nTV = {_tv(exact_float, empirical):.4f}; "
        f"zero-count states = {int(np.count_nonzero(empirical == 0))}"
    )
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    axes[1].text(
        0.02,
        0.02,
        f"zero empirical frequencies shown at 0.5/N = {floor:.2e}",
        transform=axes[1].transAxes,
        fontsize=8,
        va="bottom",
    )

    order = np.argsort(-exact_float, kind="stable")
    ranks = np.arange(1, len(order) + 1)
    axes[2].plot(
        ranks,
        np.cumsum(exact_float[order]),
        color=FLOAT_COLOR,
        linewidth=2.2,
        label="exact float",
    )
    axes[2].plot(
        ranks,
        np.cumsum(exact_integer[order]),
        color=INTEGER_COLOR,
        linewidth=2.0,
        label="exact int8",
    )
    axes[2].plot(
        ranks,
        np.cumsum(empirical[order]),
        color=CIM_COLOR,
        linewidth=2.0,
        label="real CIM",
    )
    axes[2].set_xscale("log")
    axes[2].set_xlim(1, len(order))
    axes[2].set_ylim(0, 1.01)
    axes[2].set_xlabel("number of states, ordered by exact float probability")
    axes[2].set_ylabel("cumulative probability / frequency")
    axes[2].set_title("All 4,096 states on the same target ranking")
    axes[2].grid(alpha=0.22)
    axes[2].spines[["top", "right"]].set_visible(False)
    axes[2].legend(loc="lower right", frameon=False)
    figure.suptitle(
        "Zero-preserving adaptive mapping: exact model and real Kaiwu CIM",
        fontsize=15,
        y=1.015,
    )
    figure.tight_layout()
    return _save_figure(figure, output, "dense_adaptive_all4096_distribution")


def _task_variability_plot(
    *,
    binary: np.ndarray,
    exact_float: np.ndarray,
    exact_integer: np.ndarray,
    task_probabilities: np.ndarray,
    onehot: np.ndarray,
    output: Path,
) -> dict[str, str]:
    selected = np.argsort(-exact_float, kind="stable")[:8]
    pooled = task_probabilities.mean(axis=0)
    x = np.arange(len(selected))
    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=(15.5, 5.4),
        gridspec_kw={"width_ratios": [2.2, 1]},
    )
    left.plot(x, exact_float[selected], color=FLOAT_COLOR, marker="D", label="exact float")
    left.plot(x, exact_integer[selected], color=INTEGER_COLOR, marker="s", label="exact int8")
    left.plot(x, pooled[selected], color=CIM_COLOR, marker="o", linewidth=2.2, label="pooled CIM")
    offsets = np.linspace(-0.12, 0.12, len(task_probabilities))
    for task, offset in enumerate(offsets):
        left.scatter(
            x + offset,
            task_probabilities[task, selected],
            color="#777777",
            alpha=0.55,
            s=22,
            label="individual real-CIM task" if task == 0 else None,
        )
    tick_labels = []
    for rank, state_id in enumerate(selected, start=1):
        _, digits = _state_description(binary[state_id])
        tick_labels.append(f"M{rank:02d}\n{digits}")
    left.set_xticks(x, tick_labels)
    left.set_ylabel("probability / empirical frequency")
    left.set_title("Top 8 states: six hardware tasks are not interchangeable")
    left.grid(axis="y", alpha=0.25)
    left.spines[["top", "right"]].set_visible(False)
    left.legend(frameon=False, fontsize=8)

    task_tv = np.asarray([_tv(probabilities, exact_float) for probabilities in task_probabilities])
    task_onehot = task_probabilities[:, onehot].sum(axis=1)
    positions = np.arange(len(task_probabilities))
    width = 0.36
    right.bar(positions - width / 2, task_tv, width, color="#5B8FF9", label="TV to float target")
    right.bar(positions + width / 2, task_onehot, width, color="#61DDAA", label="one-hot mass")
    right.set_xticks(positions, [f"task {task}" for task in positions], rotation=35, ha="right")
    right.set_ylim(0, 1.04)
    right.set_title("Task-level drift")
    right.grid(axis="y", alpha=0.25)
    right.spines[["top", "right"]].set_visible(False)
    right.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    return _save_figure(figure, output, "dense_adaptive_task_variability")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        type=Path,
        default=Path("outputs/real-zero-preserving-quantization-20261202a"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("figures/real_zero_preserving"),
    )
    parser.add_argument("--top", type=int, default=16)
    args = parser.parse_args()
    if not 1 <= args.top <= 64:
        parser.error("--top must be in [1,64]")

    results_path = args.experiment / "results.json"
    arrays_path = args.experiment / "analysis_arrays.npz"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    if results.get("status") != "complete":
        raise RuntimeError("experiment is not complete")
    if _sha256(arrays_path) != results["analysis_arrays"]["sha256"]:
        raise RuntimeError("analysis array SHA-256 does not match results.json")
    condition_names = [condition["name"] for condition in results["conditions"]]
    condition_id = condition_names.index(CONDITION)
    condition = results["conditions"][condition_id]
    scale = condition["nominal_scale"]
    if scale is None:
        raise RuntimeError("selected condition has no natural integer temperature")

    with np.load(arrays_path, allow_pickle=False) as arrays:
        binary = arrays["binary_states"]
        onehot = arrays["onehot_mask"].astype(bool)
        exact_float = arrays["dense_float_probabilities"].astype(np.float64)
        integer_energies = arrays["integer_energies"][condition_id].astype(np.float64)
        counts = arrays["counts"][:, condition_id].astype(np.float64)
        totals = arrays["totals"][:, condition_id].astype(np.float64)
    exact_integer = _softmax(integer_energies, scale)
    task_probabilities = counts / totals[:, None]
    empirical = task_probabilities.mean(axis=0)
    sample_count = int(totals.sum())
    if binary.shape != (4096, 12) or len(empirical) != 4096:
        raise RuntimeError("unexpected finite-state space")
    if not np.isclose(empirical.sum(), 1.0):
        raise RuntimeError("empirical probabilities are not normalized")

    args.output.mkdir(parents=True, exist_ok=True)
    top_files, top_records = _top_state_plot(
        binary=binary,
        exact_float=exact_float,
        exact_integer=exact_integer,
        empirical=empirical,
        onehot=onehot,
        output=args.output,
        top_n=args.top,
    )
    conditional_files = _conditional_top_state_plot(
        binary=binary,
        exact_float=exact_float,
        exact_integer=exact_integer,
        empirical=empirical,
        onehot=onehot,
        sample_count=sample_count,
        output=args.output,
        top_n=args.top,
    )
    all_files = _all_state_plot(
        exact_float=exact_float,
        exact_integer=exact_integer,
        empirical=empirical,
        onehot=onehot,
        sample_count=sample_count,
        output=args.output,
    )
    task_files = _task_variability_plot(
        binary=binary,
        exact_float=exact_float,
        exact_integer=exact_integer,
        task_probabilities=task_probabilities,
        onehot=onehot,
        output=args.output,
    )
    summary = {
        "source": {
            "results": str(results_path),
            "results_sha256": _sha256(results_path),
            "analysis_arrays": str(arrays_path),
            "analysis_arrays_sha256": _sha256(arrays_path),
            "condition": CONDITION,
            "samples": sample_count,
            "tasks": len(task_probabilities),
        },
        "metrics": {
            "tv_float_to_exact_integer": _tv(exact_float, exact_integer),
            "js_float_to_exact_integer_nats": _js(exact_float, exact_integer),
            "tv_float_to_real_cim": _tv(exact_float, empirical),
            "js_float_to_real_cim_nats": _js(exact_float, empirical),
            "tv_exact_integer_to_real_cim": _tv(exact_integer, empirical),
            "float_onehot_mass": float(exact_float[onehot].sum()),
            "exact_integer_onehot_mass": float(exact_integer[onehot].sum()),
            "real_cim_onehot_mass": float(empirical[onehot].sum()),
            "conditional_tv_float_to_exact_integer": _tv(
                exact_float[onehot] / exact_float[onehot].sum(),
                exact_integer[onehot] / exact_integer[onehot].sum(),
            ),
            "conditional_tv_float_to_real_cim": _tv(
                exact_float[onehot] / exact_float[onehot].sum(),
                empirical[onehot] / empirical[onehot].sum(),
            ),
            "conditional_tv_exact_integer_to_real_cim": _tv(
                exact_integer[onehot] / exact_integer[onehot].sum(),
                empirical[onehot] / empirical[onehot].sum(),
            ),
            "real_cim_valid_rows": int(round(empirical[onehot].sum() * sample_count)),
            "real_cim_invalid_rows": int(sample_count - round(empirical[onehot].sum() * sample_count)),
            "top16_float_mass": float(exact_float[np.argsort(-exact_float)[: args.top]].sum()),
            "top16_exact_integer_mass": float(exact_integer[np.argsort(-exact_float)[: args.top]].sum()),
            "top16_real_cim_mass": float(empirical[np.argsort(-exact_float)[: args.top]].sum()),
        },
        "top_states": top_records,
        "figures": {
            "conditional_top16": conditional_files,
            "top16": top_files,
            "all4096": all_files,
            "task_variability": task_files,
        },
    }
    summary_path = args.output / "distribution_figure_data.json"
    _write_json(summary_path, summary)
    print(json.dumps({"status": "complete", "summary": str(summary_path), **summary["metrics"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

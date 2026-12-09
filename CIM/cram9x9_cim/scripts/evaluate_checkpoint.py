#!/usr/bin/env python3
"""Offline diagnostics for a frozen 9x9 CIM-trained checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cram9x9_cim.encoding import (
    categorical_to_qubo,
    compile_reference_matrix,
    quantize_zero_preserving,
    qubo_to_ising,
)
from cram9x9_cim.energy import CRAM9x9, rule_diagnostics
from cram9x9_cim.inference import evaluate_states_chunked
from cram9x9_cim.sudoku import load_official_npz


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def conditional_metrics(
    model: CRAM9x9,
    labels: np.ndarray,
    free: np.ndarray,
    *,
    batch_size: int = 8,
) -> dict[str, float | int]:
    nll_sum = 0.0
    correct = 0
    margins: list[np.ndarray] = []
    count = int(free.sum())
    with torch.no_grad():
        for start in range(0, len(labels), batch_size):
            stop = min(start + batch_size, len(labels))
            target = torch.as_tensor(labels[start:stop], dtype=torch.long)
            mask = torch.as_tensor(free[start:stop], dtype=torch.bool)
            logits = -model.fields(model.one_hot(target))
            losses = F.cross_entropy(
                logits.transpose(1, 2), target, reduction="none"
            )
            nll_sum += float(losses[mask].sum())
            prediction = logits.argmax(dim=2)
            correct += int((prediction[mask] == target[mask]).sum())
            correct_logits = logits.gather(2, target[..., None]).squeeze(2)
            competitors = logits.clone()
            competitors.scatter_(2, target[..., None], -torch.inf)
            margin = correct_logits - competitors.max(dim=2).values
            margins.append(margin[mask].cpu().numpy())
    all_margins = np.concatenate(margins)
    return {
        "boards": int(len(labels)),
        "free_cells": count,
        "conditional_nll": nll_sum / count,
        "conditional_top1_accuracy": correct / count,
        "conditional_margin_mean": float(all_margins.mean()),
        "conditional_margin_median": float(np.median(all_margins)),
        "conditional_margin_positive_rate": float(np.mean(all_margins > 0)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--onehot-penalty", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = CRAM9x9()
    with torch.no_grad():
        model.K.copy_(payload["K"])
        model.B.copy_(payload["B"])
    solutions, clues = load_official_npz(args.data)
    labels = solutions[: args.count]
    free = ~clues[: args.count]
    metrics = conditional_metrics(model, labels, free)

    rng = np.random.default_rng(args.seed)
    corrupted = labels.copy()
    changed_cells = rng.integers(0, 81, size=len(labels))
    changes = rng.integers(1, 9, size=len(labels))
    rows = np.arange(len(labels))
    corrupted[rows, changed_cells] = (
        corrupted[rows, changed_cells] + changes
    ) % 9
    energy = model.to_categorical()
    valid_energy = evaluate_states_chunked(energy, labels)
    corrupted_energy = evaluate_states_chunked(energy, corrupted)
    increases = corrupted_energy - valid_energy

    base = compile_reference_matrix(
        qubo_to_ising(
            categorical_to_qubo(energy.canonicalized(), args.onehot_penalty)
        )
    )
    quantized = quantize_zero_preserving(base)
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_step": int(payload.get("step", len(payload.get("history", [])) - 1)),
        "data": str(args.data.resolve()),
        "conditional": metrics,
        "one_cell_corruption": {
            "mean_energy_increase": float(increases.mean()),
            "median_energy_increase": float(np.median(increases)),
            "energy_increase_positive_rate": float(np.mean(increases > 0)),
            "minimum_energy_increase": float(increases.min()),
        },
        "rules": rule_diagnostics(model),
        "parameters": {
            "K_minimum": float(model.K.detach().min()),
            "K_maximum": float(model.K.detach().max()),
            "B_minimum": float(model.B.detach().min()),
            "B_maximum": float(model.B.detach().max()),
            "K_nonzero": int(torch.count_nonzero(model.K.detach())),
            "B_nonzero": int(torch.count_nonzero(model.B.detach())),
        },
        "unperturbed_hardware_compilation": {
            "physical_spins": int(len(base)),
            "zero_preserving_scale": quantized.scale,
            "integer_minimum": int(quantized.integer.min()),
            "integer_maximum": int(quantized.integer.max()),
            "nonzero_to_zero": quantized.nonzero_to_zero,
            "nonzero_coefficients": quantized.nonzero_coefficients,
            "nonzero_to_zero_rate": (
                quantized.nonzero_to_zero / quantized.nonzero_coefficients
                if quantized.nonzero_coefficients
                else 0.0
            ),
            "exact_zero_to_nonzero": 0,
        },
    }
    _write_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

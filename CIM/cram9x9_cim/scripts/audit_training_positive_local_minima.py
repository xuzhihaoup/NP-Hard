#!/usr/bin/env python3
"""Audit whether training-positive boards are local minima of a frozen CRAM."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cram9x9_cim.energy import CRAM9x9
from cram9x9_cim.sudoku import N_CELLS


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parameter_sha256(payload: dict[str, object]) -> str:
    digest = hashlib.sha256()
    for name in ("K", "B"):
        tensor = payload.get(name)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"checkpoint omits tensor {name}")
        values = np.ascontiguousarray(tensor.detach().cpu().numpy())
        digest.update(name.encode("utf-8"))
        digest.update(str(values.dtype).encode("ascii"))
        digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
        digest.update(values.tobytes())
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-subset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-minimum-tolerance", type=float, default=1e-12)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.checkpoint.is_file() or not args.training_subset.is_file():
        raise SystemExit("checkpoint and training subset must exist")
    if args.local_minimum_tolerance < 0:
        raise SystemExit("local-minimum tolerance must be nonnegative")

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise SystemExit("checkpoint must contain one dictionary")
    with np.load(args.training_subset) as subset:
        labels_np = np.asarray(subset["solutions"], dtype=np.int64)
        indices = np.asarray(subset["indices"], dtype=np.int64)
    if labels_np.ndim != 2 or labels_np.shape[1:] != (N_CELLS,):
        raise SystemExit("training solutions must have shape (N,81)")
    if indices.shape != (len(labels_np),):
        raise SystemExit("training indices must match training solutions")
    if np.any((labels_np < 0) | (labels_np >= 9)):
        raise SystemExit("training solutions must contain 0..8")

    model = CRAM9x9()
    with torch.no_grad():
        model.K.copy_(payload["K"])
        model.B.copy_(payload["B"])
        labels = torch.as_tensor(labels_np, dtype=torch.long)
        fields = model.fields(model.one_hot(labels))
        logits = -fields
        predictions = logits.argmax(dim=-1)
        correct = predictions.eq(labels)
        nll = F.cross_entropy(
            logits.transpose(1, 2), labels, reduction="mean"
        )
        true_cost = fields.gather(2, labels.unsqueeze(-1)).squeeze(-1)
        best_delta = fields.min(dim=-1).values - true_cost
        wrong_per_board = (~correct).sum(dim=1)
        local_minimum = (
            best_delta >= -float(args.local_minimum_tolerance)
        ).all(dim=1)
        best_board_delta = best_delta.min(dim=1).values

    summary = {
        "schema": "cram9x9-training-positive-local-minimum-audit-v1",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": _sha256_file(args.checkpoint),
        "checkpoint_parameter_sha256": _parameter_sha256(payload),
        "checkpoint_step": int(payload.get("step", -1)),
        "training_subset": str(args.training_subset.resolve()),
        "training_subset_sha256": _sha256_file(args.training_subset),
        "training_boards": int(len(labels_np)),
        "training_cells": int(labels_np.size),
        "conditional_top1_correct": int(correct.sum()),
        "conditional_top1_accuracy": float(correct.double().mean()),
        "conditional_nll": float(nll),
        "all_81_top1_correct_boards": int(correct.all(dim=1).sum()),
        "single_flip_local_minimum_boards": int(local_minimum.sum()),
        "local_minimum_tolerance": float(args.local_minimum_tolerance),
        "wrong_cells_per_board": {
            "minimum": int(wrong_per_board.min()),
            "median": float(wrong_per_board.double().median()),
            "maximum": int(wrong_per_board.max()),
        },
        "best_single_flip_energy_delta": {
            "definition": "min_a E(x_i=a)-E(x) minimized over all cells",
            "minimum_over_boards": float(best_board_delta.min()),
            "maximum_over_boards": float(best_board_delta.max()),
        },
        "interpretation": (
            "negative best-single-flip delta means at least one one-cell move "
            "has lower learned floating CRAM energy"
        ),
        "uses_quantization": False,
        "uses_cim_backend": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

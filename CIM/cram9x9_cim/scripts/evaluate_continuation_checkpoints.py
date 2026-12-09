#!/usr/bin/env python3
"""Select a continuation checkpoint using a frozen held-out positive split."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cram9x9_cim.energy import CRAM9x9, rule_diagnostics
from cram9x9_cim.sudoku import load_official_npz, peer_mask


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_array(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


def frozen_validation_indices(
    dataset_rows: int,
    count: int,
    seed: int,
    excluded: set[int],
) -> np.ndarray:
    if count < 1 or count > dataset_rows - len(excluded):
        raise ValueError("validation count exceeds the eligible dataset")
    if any(index < 0 or index >= dataset_rows for index in excluded):
        raise ValueError("an excluded index lies outside the dataset")
    eligible = np.asarray(
        [index for index in range(dataset_rows) if index not in excluded],
        dtype=np.int64,
    )
    order = np.random.default_rng(seed).permutation(len(eligible))
    return eligible[order[:count]]


def evaluate_parameters(
    K: torch.Tensor,
    B: torch.Tensor,
    boards: np.ndarray,
    *,
    batch_size: int = 128,
) -> dict[str, object]:
    model = CRAM9x9(dtype=torch.float64)
    with torch.no_grad():
        model.K.copy_(K.to(dtype=model.K.dtype, device="cpu"))
        model.B.copy_(B.to(dtype=model.B.dtype, device="cpu"))
    labels = torch.as_tensor(boards, dtype=torch.long)
    correct = 0
    count = 0
    nll_sum = 0.0
    margin_sum = 0.0
    positive_energy_sum = 0.0
    for batch in labels.split(batch_size):
        with torch.no_grad():
            logits = -model.fields(model.one_hot(batch))
            flat_logits = logits.reshape(-1, 9)
            targets = batch.reshape(-1)
            correct += int((flat_logits.argmax(1) == targets).sum())
            count += int(targets.numel())
            nll_sum += float(F.cross_entropy(flat_logits, targets, reduction="sum"))
            true_logits = flat_logits.gather(1, targets[:, None]).squeeze(1)
            alternatives = flat_logits.clone()
            alternatives[torch.arange(len(targets)), targets] = -torch.inf
            margin_sum += float((true_logits - alternatives.max(1).values).sum())
            positive_energy_sum += float(model.board_energy(batch).sum())
    pairs = model.pairs.T.detach().cpu().numpy()
    peers = peer_mask()[pairs[:, 0], pairs[:, 1]]
    K_array = model.K.detach().cpu().numpy()
    return {
        "boards": int(len(labels)),
        "cells": count,
        "conditional_top1_accuracy": correct / count,
        "conditional_nll": nll_sum / count,
        "mean_true_vs_best_alternative_logit_margin": margin_sum / count,
        "mean_positive_board_energy": positive_energy_sum / len(labels),
        "peer_K_mean_absolute": float(np.mean(np.abs(K_array[peers]))),
        "nonpeer_K_mean_absolute": float(np.mean(np.abs(K_array[~peers]))),
        "nonpeer_K_nonzero_fraction": float(np.count_nonzero(K_array[~peers]) / K_array[~peers].size),
        "rule_diagnostics": rule_diagnostics(model),
    }


def _load_checkpoint(path: Path) -> tuple[torch.Tensor, torch.Tensor, int]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if "K" not in payload or "B" not in payload:
        raise ValueError(f"{path} omits K or B")
    return payload["K"], payload["B"], int(payload.get("step", -1))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-rows", type=int, default=1000)
    parser.add_argument("--selection-seed", type=int, default=20261205)
    parser.add_argument("--exclude-index", type=int, action="append", default=[])
    parser.add_argument("--minimum-accuracy", type=float, default=0.50)
    parser.add_argument("--minimum-mean-margin", type=float, default=0.0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    solutions, _ = load_official_npz(args.data)
    indices = frozen_validation_indices(
        len(solutions),
        args.validation_rows,
        args.selection_seed,
        set(args.exclude_index),
    )
    records = []
    for path in args.checkpoint:
        resolved = path.resolve()
        K, B, step = _load_checkpoint(resolved)
        records.append(
            {
                "path": str(resolved),
                "sha256": _sha256_file(resolved),
                "step": step,
                **evaluate_parameters(K, B, solutions[indices]),
            }
        )
    ranked = sorted(
        records,
        key=lambda record: (
            -float(record["conditional_top1_accuracy"]),
            float(record["conditional_nll"]),
            -float(record["mean_true_vs_best_alternative_logit_margin"]),
            int(record["step"]),
        ),
    )
    selected = ranked[0]
    readiness = (
        float(selected["conditional_top1_accuracy"]) >= args.minimum_accuracy
        and float(selected["mean_true_vs_best_alternative_logit_margin"])
        >= args.minimum_mean_margin
    )
    payload = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection_policy": (
            "maximum held-out conditional top-1 accuracy; then minimum NLL; "
            "then maximum mean true-vs-best-alternative margin; then earliest step"
        ),
        "data": str(args.data.resolve()),
        "data_sha256": _sha256_file(args.data),
        "selection_seed": args.selection_seed,
        "validation_rows": args.validation_rows,
        "excluded_indices": sorted(set(args.exclude_index)),
        "validation_indices": indices.tolist(),
        "validation_indices_sha256": _sha256_array(indices),
        "inference_readiness_gate": {
            "minimum_accuracy": args.minimum_accuracy,
            "minimum_mean_margin": args.minimum_mean_margin,
            "passed": readiness,
        },
        "selected_checkpoint": selected,
        "checkpoints": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

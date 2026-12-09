#!/usr/bin/env python3
"""Audit whether one checkpoint has memorized exactly ten training puzzles.

This performs both a floating teacher-forced audit and an offline fixed-scale
int8 audit of legal one-cell moves.  It never submits a CIM task and makes no
claim about held-out generalization.  Clue cells are fixed during conditional
inference, so the primary readiness gate is evaluated only on the free cells
of each puzzle.  All-81-cell floating metrics are reported separately as a
stricter diagnostic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from cram4x4_cim.encoding import binary_to_spins
from cram9x9_cim.energy import CRAM9x9
from cram9x9_cim.multi_reference_sampling import MultiReferenceCIMFactorSampler
from cram9x9_cim.sudoku import (
    N_CELLS,
    N_VALUES,
    is_consistent_partial,
    is_valid_solution,
    load_official_npz,
)


EXPECTED_PUZZLES = 10


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parameter_sha256(payload: dict[str, Any]) -> str:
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


def _normalize_solutions(values: np.ndarray, *, label: str) -> np.ndarray:
    solutions = np.asarray(values, dtype=np.int64)
    if solutions.ndim != 2 or solutions.shape[1:] != (N_CELLS,):
        raise ValueError(f"{label} solutions must have shape (N,81)")
    if solutions.size and solutions.min() >= 1 and solutions.max() <= 9:
        solutions = solutions - 1
    if np.any((solutions < 0) | (solutions >= N_VALUES)):
        raise ValueError(f"{label} solutions must use digits 0..8 or 1..9")
    return solutions


def _load_bound_training_puzzles(
    data_path: Path,
    training_subset_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source_solutions, source_clues = load_official_npz(data_path)
    try:
        with np.load(training_subset_path, allow_pickle=False) as subset:
            if "solutions" not in subset or "indices" not in subset:
                raise ValueError("training subset must contain solutions and indices")
            positive_solutions = _normalize_solutions(
                np.asarray(subset["solutions"]), label="training-subset"
            )
            source_indices = np.asarray(subset["indices"], dtype=np.int64).reshape(-1)
    except (OSError, EOFError) as error:
        raise ValueError("cannot read the training-subset NPZ") from error

    if len(positive_solutions) != EXPECTED_PUZZLES:
        raise ValueError(
            f"overfit diagnostic requires exactly {EXPECTED_PUZZLES} positives"
        )
    if source_indices.shape != (EXPECTED_PUZZLES,):
        raise ValueError("training-subset indices must match its ten solutions")
    if len(np.unique(source_indices)) != EXPECTED_PUZZLES:
        raise ValueError("training-subset source indices must be unique")
    if np.any((source_indices < 0) | (source_indices >= len(source_solutions))):
        raise ValueError("a training-subset source index is out of range")

    expected = source_solutions[source_indices]
    if not np.array_equal(positive_solutions, expected):
        mismatches = np.flatnonzero(np.any(positive_solutions != expected, axis=1))
        raise ValueError(
            "training-subset solutions differ from source data at subset positions "
            f"{mismatches.tolist()}"
        )

    clue_masks = np.asarray(source_clues[source_indices], dtype=bool)
    for position, (solution, clue_mask) in enumerate(
        zip(positive_solutions, clue_masks, strict=True)
    ):
        if not is_valid_solution(solution):
            raise ValueError(f"source solution at subset position {position} is invalid")
        puzzle = np.where(clue_mask, solution, -1)
        if not is_consistent_partial(puzzle):
            raise ValueError(f"clues at subset position {position} are inconsistent")
        if bool(clue_mask.all()):
            raise ValueError(
                f"subset position {position} has no free cell to evaluate"
            )
    return positive_solutions, clue_masks, source_indices


def _load_model(checkpoint: Path) -> tuple[CRAM9x9, dict[str, Any]]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint must contain one dictionary")
    model = CRAM9x9(dtype=torch.float64)
    expected_k = tuple(model.K.shape)
    expected_b = tuple(model.B.shape)
    if not isinstance(payload.get("K"), torch.Tensor) or tuple(payload["K"].shape) != expected_k:
        raise ValueError(f"checkpoint K must have shape {expected_k}")
    if not isinstance(payload.get("B"), torch.Tensor) or tuple(payload["B"].shape) != expected_b:
        raise ValueError(f"checkpoint B must have shape {expected_b}")
    with torch.no_grad():
        model.K.copy_(payload["K"].to(dtype=model.K.dtype, device="cpu"))
        model.B.copy_(payload["B"].to(dtype=model.B.dtype, device="cpu"))
    if not torch.isfinite(model.K).all() or not torch.isfinite(model.B).all():
        raise ValueError("checkpoint parameters must be finite")
    return model, payload


def _find_training_manifest(checkpoint: Path) -> Path:
    candidates = (
        checkpoint.parent / "run_manifest.json",
        checkpoint.parent.parent / "run_manifest.json",
    )
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise ValueError("checkpoint has no adjacent run_manifest.json")
    return path.resolve()


def _load_inference_sampler_config(
    checkpoint: Path,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    manifest_path = _find_training_manifest(checkpoint)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("cannot read a valid adjacent run_manifest.json") from error
    if not isinstance(manifest, dict) or not isinstance(manifest.get("sampler"), dict):
        raise ValueError("training manifest omits sampler configuration")
    saved = manifest["sampler"]
    required = (
        "onehot_penalty",
        "reference_spins",
        "synchronization_penalty",
        "quantization_scale",
        "max_physical_spins",
        "requested_device_profile",
        "task_mode",
        "canonicalize_gauge",
    )
    missing = [key for key in required if key not in saved]
    if missing:
        raise ValueError(f"training sampler configuration omits {missing}")
    config = {
        "onehot_penalty": float(saved["onehot_penalty"]),
        "reference_spins": int(saved["reference_spins"]),
        "synchronization_penalty": float(saved["synchronization_penalty"]),
        "quantization_scale": float(saved["quantization_scale"]),
        "max_physical_spins": int(saved["max_physical_spins"]),
        "requested_device_profile": str(saved["requested_device_profile"]),
        "task_mode": str(saved["task_mode"]),
        "canonicalize_gauge": bool(saved["canonicalize_gauge"]),
        "unary_scale": 0.0,
        "pairwise_scale": 0.0,
    }
    if config["quantization_scale"] != 48.0:
        raise ValueError("overfit int8 audit requires manifest quantization scale 48")
    if config["reference_spins"] != 8:
        raise ValueError("overfit int8 audit requires exactly 8 reference spins")
    if config["max_physical_spins"] > 1000:
        raise ValueError("manifest max physical spins exceeds the 1000-spin device")
    if not config["canonicalize_gauge"]:
        raise ValueError("overfit int8 audit requires inference gauge canonicalization")
    expected_onehot = int(
        np.rint(-config["onehot_penalty"] * config["quantization_scale"] / 4.0)
    )
    expected_sync = int(
        np.rint(
            config["synchronization_penalty"]
            * config["quantization_scale"]
            / 2.0
        )
    )
    if not -128 <= expected_onehot <= -1:
        raise ValueError(
            "manifest one-hot penalty does not compile to a negative int8 edge"
        )
    if expected_sync != 127:
        raise ValueError("manifest synchronization penalty does not compile to 127")
    config["expected_onehot_integer_edge"] = expected_onehot
    config["expected_reference_sync_integer_edge"] = expected_sync
    return manifest_path, manifest, config


def _integer_matrix_energy(spins: np.ndarray, matrix: np.ndarray) -> int:
    state = np.asarray(spins, dtype=np.int64)
    coefficients = np.asarray(matrix, dtype=np.int64)
    if coefficients.shape != (len(state), len(state)):
        raise ValueError("integer state and matrix widths differ")
    return int(-(state @ coefficients @ state))


def _quantized_free_single_flip_audit(
    energy: Any,
    labels: np.ndarray,
    clue_masks: np.ndarray,
    sampler_config: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    # _compile_blocks is also the compiler used by formal inference.  A dummy
    # backend is safe here because this private compile-only path never calls
    # sample() or backend.solve().
    sampler = MultiReferenceCIMFactorSampler(
        backend=None,  # type: ignore[arg-type]
        evidence_dir=Path("."),
        task_prefix="overfit10_offline_int8_audit",
        reference_spins=int(sampler_config["reference_spins"]),
        synchronization_penalty=float(
            sampler_config["synchronization_penalty"]
        ),
        onehot_penalty=float(sampler_config["onehot_penalty"]),
        unary_scale=0.0,
        pairwise_scale=0.0,
        quantization_scale=float(sampler_config["quantization_scale"]),
        sample_number=10,
        max_physical_spins=int(sampler_config["max_physical_spins"]),
        requested_device_profile=str(
            sampler_config["requested_device_profile"]
        ),
        task_mode=str(sampler_config["task_mode"]),
        canonicalize_gauge=bool(sampler_config["canonicalize_gauge"]),
        hardware_repeats_per_perturbation=1,
    )
    records: list[dict[str, Any]] = []
    all_deltas: list[int] = []
    for position, (truth, clue_mask) in enumerate(
        zip(labels, clue_masks, strict=True)
    ):
        puzzle = np.where(clue_mask, truth, -1)
        reduced, free_cells = energy.reduce_clues(puzzle)
        blocks, metadata, logical_spins = sampler._compile_blocks(  # noqa: SLF001
            reduced,
            1,
            1.0,
            np.random.default_rng(700_001 + position),
        )
        if len(blocks) != 1 or len(metadata) != 1:
            raise RuntimeError("offline compiler did not return exactly one block")
        expected_logical = len(free_cells) * N_VALUES
        if logical_spins != expected_logical:
            raise RuntimeError("offline compiler returned the wrong logical width")
        block = blocks[0]
        reference_spins = int(sampler_config["reference_spins"])
        reduced_truth = truth[free_cells]
        onehot = np.eye(N_VALUES, dtype=np.int8)[reduced_truth].reshape(-1)
        logical_truth = binary_to_spins(onehot)
        physical_truth = np.concatenate(
            [logical_truth, np.ones(reference_spins, dtype=np.int8)]
        )
        truth_energy = _integer_matrix_energy(physical_truth, block)
        deltas: list[int] = []
        for variable, true_value in enumerate(reduced_truth):
            start = variable * N_VALUES
            stop = start + N_VALUES
            for candidate in range(N_VALUES):
                if candidate == int(true_value):
                    continue
                changed = physical_truth.copy()
                changed[start:stop] = -1
                changed[start + candidate] = 1
                deltas.append(_integer_matrix_energy(changed, block) - truth_energy)
        minimum_delta = min(deltas)
        nonpositive = sum(delta <= 0 for delta in deltas)
        all_deltas.extend(deltas)
        meta = metadata[0]
        records.append(
            {
                "subset_position": position,
                "free_cells": int(len(free_cells)),
                "physical_spins": int(len(physical_truth)),
                "integer_truth_matrix_energy_without_offset": truth_energy,
                "quantized_minimum_wrong_move_energy_delta": minimum_delta,
                "quantized_nonpositive_wrong_moves": nonpositive,
                "quantized_strict_single_flip_local_minimum": minimum_delta > 0,
                "integer_matrix_sha256": str(meta["integer_matrix_sha256"]),
                "integer_minimum": int(meta["integer_minimum"]),
                "integer_maximum": int(meta["integer_maximum"]),
                "nonzero_to_zero_rate": float(meta["nonzero_to_zero_rate"]),
                "learned_k_cross_variable_logical_edge_survival_rate": float(
                    meta[
                        "learned_k_cross_variable_logical_edge_survival_rate"
                    ]
                ),
            }
        )
    strict_boards = sum(
        bool(record["quantized_strict_single_flip_local_minimum"])
        for record in records
    )
    return records, {
        "boards": EXPECTED_PUZZLES,
        "wrong_one_cell_moves": len(all_deltas),
        "quantized_minimum_wrong_move_energy_delta": min(all_deltas),
        "quantized_nonpositive_wrong_moves": sum(
            delta <= 0 for delta in all_deltas
        ),
        "quantized_strict_single_flip_local_minimum_boards": strict_boards,
        "passed": strict_boards == EXPECTED_PUZZLES and min(all_deltas) > 0,
    }


def evaluate_overfit10_checkpoint(
    checkpoint: Path,
    data: Path,
    training_subset: Path,
    *,
    strict_margin_tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Return an evidence-rich float/int8 in-sample memorization audit."""

    checkpoint = checkpoint.resolve()
    data = data.resolve()
    training_subset = training_subset.resolve()
    for path, label in (
        (checkpoint, "checkpoint"),
        (data, "data"),
        (training_subset, "training subset"),
    ):
        if not path.is_file():
            raise ValueError(f"{label} does not exist: {path}")
    if not np.isfinite(strict_margin_tolerance) or strict_margin_tolerance < 0:
        raise ValueError("strict-margin tolerance must be finite and nonnegative")

    labels_np, clue_masks_np, source_indices = _load_bound_training_puzzles(
        data, training_subset
    )
    model, payload = _load_model(checkpoint)
    manifest_path, _manifest, sampler_config = _load_inference_sampler_config(
        checkpoint
    )
    labels = torch.as_tensor(labels_np, dtype=torch.long)
    free = torch.as_tensor(~clue_masks_np, dtype=torch.bool)

    with torch.no_grad():
        fields = model.fields(model.one_hot(labels))
        true_cost = fields.gather(2, labels.unsqueeze(-1)).squeeze(-1)
        move_delta = fields - true_cost.unsqueeze(-1)
        wrong_delta = move_delta.clone()
        wrong_delta.scatter_(2, labels.unsqueeze(-1), torch.inf)
        best_wrong_margin = wrong_delta.min(dim=2).values
        prediction = fields.argmin(dim=2)
        correct = prediction.eq(labels)
        nll = F.cross_entropy(
            (-fields).transpose(1, 2), labels, reduction="none"
        )
        board_energy = model.board_energy(labels)

    tolerance = float(strict_margin_tolerance)
    records: list[dict[str, Any]] = []
    for position in range(EXPECTED_PUZZLES):
        free_mask = free[position]
        free_count = int(free_mask.sum())
        free_correct = int(correct[position, free_mask].sum())
        all_correct = int(correct[position].sum())
        free_margins = best_wrong_margin[position, free_mask]
        all_margins = best_wrong_margin[position]
        records.append(
            {
                "subset_position": position,
                "dataset_index": int(source_indices[position]),
                "clues": int(clue_masks_np[position].sum()),
                "free_cells": free_count,
                "board_energy": float(board_energy[position]),
                "free_teacher_forced_top1_correct": free_correct,
                "free_teacher_forced_top1_accuracy": free_correct / free_count,
                "free_conditional_nll": float(nll[position, free_mask].mean()),
                "free_all_top1_correct": free_correct == free_count,
                "free_minimum_wrong_move_energy_margin": float(free_margins.min()),
                "free_non_strict_wrong_moves": int(
                    (wrong_delta[position, free_mask] <= tolerance).sum()
                ),
                "free_strict_single_flip_local_minimum": bool(
                    torch.all(free_margins > tolerance)
                ),
                "all_81_teacher_forced_top1_correct": all_correct,
                "all_81_teacher_forced_top1_accuracy": all_correct / N_CELLS,
                "all_81_conditional_nll": float(nll[position].mean()),
                "all_81_all_top1_correct": all_correct == N_CELLS,
                "all_81_minimum_wrong_move_energy_margin": float(
                    all_margins.min()
                ),
                "all_81_non_strict_wrong_moves": int(
                    (wrong_delta[position] <= tolerance).sum()
                ),
                "all_81_strict_single_flip_local_minimum": bool(
                    torch.all(all_margins > tolerance)
                ),
            }
        )

    free_total = int(free.sum())
    free_correct_total = int(correct[free].sum())
    all_cells = int(labels.numel())
    all_correct_total = int(correct.sum())
    minimum_free_margin = float(best_wrong_margin[free].min())
    free_local_boards = sum(
        bool(record["free_strict_single_flip_local_minimum"])
        for record in records
    )
    all_local_boards = sum(
        bool(record["all_81_strict_single_flip_local_minimum"])
        for record in records
    )
    float_passed = (
        free_correct_total == free_total
        and free_local_boards == EXPECTED_PUZZLES
        and minimum_free_margin > tolerance
    )
    quantized_records, quantized_summary = _quantized_free_single_flip_audit(
        model.to_categorical(), labels_np, clue_masks_np, sampler_config
    )
    for record, quantized in zip(records, quantized_records, strict=True):
        if record["subset_position"] != quantized["subset_position"]:
            raise RuntimeError("float and quantized record order differs")
        record["quantized_free_single_flip"] = quantized
    return {
        "schema": "cram9x9-overfit10-checkpoint-audit-v2",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256_file(checkpoint),
        "checkpoint_parameter_sha256": _parameter_sha256(payload),
        "checkpoint_step": int(payload.get("step", -1)),
        "data": str(data),
        "data_sha256": _sha256_file(data),
        "training_subset": str(training_subset),
        "training_subset_sha256": _sha256_file(training_subset),
        "training_manifest": str(manifest_path),
        "training_manifest_sha256": _sha256_file(manifest_path),
        "training_positive_source_indices": source_indices.tolist(),
        "scope": {
            "training_positive_in_sample_diagnostic": True,
            "generalization_claim_allowed": False,
            "float_model_metrics": True,
            "offline_int8_quantization_audit": True,
            "float_only": False,
            "uses_quantization": True,
            "uses_cim_backend": False,
            "remote_cim_tasks": 0,
            "uses_source_clue_masks": True,
            "clue_cells_fixed_for_primary_gate": True,
        },
        "inference_compilation": {
            **sampler_config,
            "configured_training_unary_scale_ignored": float(
                _manifest["sampler"].get("unary_scale", 0.0)
            ),
            "configured_training_pairwise_scale_ignored": float(
                _manifest["sampler"].get("pairwise_scale", 0.0)
            ),
            "reference_spin_assignment_for_audit": 1,
            "matrix_energy_convention": "-s^T M s",
        },
        "definitions": {
            "wrong_move_energy_margin": (
                "E(x_i=a,x_-i=truth)-E(truth) for the lowest-cost a != truth"
            ),
            "strict_single_flip_local_minimum": (
                "every evaluated wrong one-cell move has energy margin greater "
                "than strict_margin_tolerance"
            ),
        },
        "strict_margin_tolerance": tolerance,
        "records": records,
        "summary": {
            "boards": EXPECTED_PUZZLES,
            "free_cells": free_total,
            "free_teacher_forced_top1_correct": free_correct_total,
            "free_teacher_forced_top1_accuracy": free_correct_total / free_total,
            "free_conditional_nll": float(nll[free].mean()),
            "free_all_top1_correct_boards": sum(
                bool(record["free_all_top1_correct"]) for record in records
            ),
            "free_strict_single_flip_local_minimum_boards": free_local_boards,
            "free_minimum_wrong_move_energy_margin": minimum_free_margin,
            "free_non_strict_wrong_moves": int(
                (wrong_delta[free] <= tolerance).sum()
            ),
            "all_81_cells": all_cells,
            "all_81_teacher_forced_top1_correct": all_correct_total,
            "all_81_teacher_forced_top1_accuracy": all_correct_total / all_cells,
            "all_81_conditional_nll": float(nll.mean()),
            "all_81_all_top1_correct_boards": sum(
                bool(record["all_81_all_top1_correct"]) for record in records
            ),
            "all_81_strict_single_flip_local_minimum_boards": all_local_boards,
            "all_81_minimum_wrong_move_energy_margin": float(
                best_wrong_margin.min()
            ),
            "all_81_non_strict_wrong_moves": int(
                (wrong_delta <= tolerance).sum()
            ),
        },
        "float_overfit_readiness_gate": {
            "requires_free_teacher_forced_top1_accuracy": 1.0,
            "requires_free_strict_local_minimum_boards": EXPECTED_PUZZLES,
            "requires_minimum_free_margin_greater_than": tolerance,
            "passed": float_passed,
        },
        "quantized_overfit_readiness_gate": quantized_summary,
        "combined_offline_readiness_gate": {
            "requires_float_gate": True,
            "requires_quantized_gate": True,
            "passed": bool(float_passed and quantized_summary["passed"]),
        },
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    encoded = (
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    with temporary.open("wb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="source NPZ containing solutions and clue_mask",
    )
    parser.add_argument("--training-subset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strict-margin-tolerance", type=float, default=1e-12)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    try:
        result = evaluate_overfit10_checkpoint(
            args.checkpoint,
            args.data,
            args.training_subset,
            strict_margin_tolerance=args.strict_margin_tolerance,
        )
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
    _write_json_atomic(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

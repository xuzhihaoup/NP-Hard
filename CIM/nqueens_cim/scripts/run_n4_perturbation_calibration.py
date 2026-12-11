#!/usr/bin/env python3
"""Calibrate N=4 factor perturbations and zero-preserving int8 encoding."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from nqueens_cim.calibration import (
    compile_quantized_perturbations,
    distribution_metrics,
    exact_factor_perturb_and_map,
    exact_quantized_map,
)
from nqueens_cim.energy import BinaryBM
from nqueens_cim.exact import exact_boltzmann_distribution
from nqueens_cim.problem import is_valid_board


DEFAULT_CONFIGURATIONS = (
    (0.1, 0.0),
    (0.2, 0.0),
    (0.4, 0.0),
    (0.7, 0.0),
    (1.0, 0.0),
    (0.0, 0.9),
    (0.1, 0.9),
    (0.2, 0.3),
    (0.2, 0.6),
    (0.2, 0.9),
    (0.2, 1.2),
    (0.4, 0.9),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_pair(value: str) -> tuple[float, float]:
    try:
        unary, pairwise = (float(part) for part in value.split(",", 1))
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("configuration must be UNARY,PAIRWISE") from error
    if unary < 0 or pairwise < 0 or not np.isfinite([unary, pairwise]).all():
        raise argparse.ArgumentTypeError("perturbation scales must be finite and nonnegative")
    return unary, pairwise


def _parse_csv_ints(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from error
    if not parsed or any(item < 1 for item in parsed):
        raise argparse.ArgumentTypeError("values must be positive integers")
    return parsed


def _parse_csv_floats(value: str) -> tuple[float, ...]:
    try:
        parsed = tuple(float(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated numbers") from error
    if not parsed or any(item <= 0 or not np.isfinite(item) for item in parsed):
        raise argparse.ArgumentTypeError("values must be finite and positive")
    return parsed


def _load_model(path: Path) -> BinaryBM:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if int(saved.get("n", -1)) != 4:
        raise ValueError("calibration model must be N=4")
    model = BinaryBM(4)
    with torch.no_grad():
        model.K.copy_(saved["K"])
        model.B.copy_(saved["B"])
    return model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--replicates", type=int, default=1)
    parser.add_argument("--quantization-samples", type=int, default=104)
    parser.add_argument("--configuration", action="append", type=_parse_pair)
    parser.add_argument("--reference-spins", type=_parse_csv_ints, default=(1, 4))
    parser.add_argument("--scale-ceilings", type=_parse_csv_floats, default=(32.0, 64.0, 128.0))
    parser.add_argument("--synchronization-penalty", type=float, default=1.984375)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--verification-topk", type=int, default=16)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if (
        args.samples < 1
        or args.replicates < 1
        or args.replicates > 16
        or args.quantization_samples < 1
        or args.batch_size < 1
        or args.verification_topk < 1
        or args.temperature <= 0
        or args.synchronization_penalty <= 0
    ):
        raise SystemExit("sample counts, temperature and penalties must be positive")
    model_path = args.model.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not model_path.is_file():
        raise SystemExit(f"model does not exist: {model_path}")
    if output.exists() and any(output.iterdir()):
        raise SystemExit("refusing to overwrite a nonempty calibration directory")
    output.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    model = _load_model(model_path)
    energy = model.to_binary_energy()
    states, exact_probabilities = exact_boltzmann_distribution(
        energy, temperature=args.temperature
    )
    legal_mask = np.asarray([is_valid_board(state, 4) for state in states], dtype=bool)
    configurations = tuple(args.configuration or DEFAULT_CONFIGURATIONS)
    seeds = np.random.SeedSequence(args.seed).spawn(max(40, args.replicates + 8))

    baseline_rng = np.random.default_rng(seeds[0])
    exact_categorical = baseline_rng.choice(
        len(states), size=args.samples * args.replicates, p=exact_probabilities
    )
    baseline = distribution_metrics(
        exact_probabilities, exact_categorical, legal_mask=legal_mask
    )

    floating_results = []
    floating_winners: dict[str, np.ndarray] = {}
    for unary_scale, pairwise_scale in configurations:
        runs = [
            exact_factor_perturb_and_map(
                energy,
                perturbations=args.samples,
                unary_scale=unary_scale,
                pairwise_scale=pairwise_scale,
                temperature=args.temperature,
                seed=int(
                    seeds[replicate + 1].generate_state(1, dtype=np.uint32)[0]
                ),
                device=args.device,
                batch_size=args.batch_size,
                verification_topk=args.verification_topk,
            )
            for replicate in range(args.replicates)
        ]
        combined_winners = np.concatenate(
            [run.winner_indices for run in runs]
        )
        metrics = distribution_metrics(
            exact_probabilities, combined_winners, legal_mask=legal_mask
        )
        replicate_metrics = [
            distribution_metrics(
                exact_probabilities,
                run.winner_indices,
                legal_mask=legal_mask,
            )
            for run in runs
        ]
        key = f"u{unary_scale:g}_p{pairwise_scale:g}"
        floating_winners[key] = combined_winners
        floating_results.append(
            {
                "key": key,
                "unary_scale": unary_scale,
                "pairwise_scale": pairwise_scale,
                "device": runs[0].device,
                "replicates": args.replicates,
                "floating_top1_corrections": int(
                    sum(run.floating_top1_corrections for run in runs)
                ),
                "replicate_total_variation_mean": float(
                    np.mean([row["total_variation"] for row in replicate_metrics])
                ),
                "replicate_total_variation_std": float(
                    np.std([row["total_variation"] for row in replicate_metrics])
                ),
                "replicate_jensen_shannon_mean": float(
                    np.mean([row["jensen_shannon"] for row in replicate_metrics])
                ),
                "replicate_jensen_shannon_std": float(
                    np.std([row["jensen_shannon"] for row in replicate_metrics])
                ),
                **metrics,
            }
        )
    floating_results.sort(key=lambda row: (row["total_variation"], row["jensen_shannon"]))
    selected = floating_results[0]

    quantized_results = []
    quantized_winners: dict[str, np.ndarray] = {}
    quant_seed_index = args.replicates + 1
    for references in args.reference_spins:
        # Reuse the same perturbations across every ceiling for a paired audit.
        seed = int(
            seeds[quant_seed_index].generate_state(1, dtype=np.uint32)[0]
        )
        quant_seed_index += 1
        for ceiling in args.scale_ceilings:
            floating_matrices, matrices, common_scale, summary = (
                compile_quantized_perturbations(
                    energy,
                    perturbations=args.quantization_samples,
                    unary_scale=float(selected["unary_scale"]),
                    pairwise_scale=float(selected["pairwise_scale"]),
                    temperature=args.temperature,
                    reference_spins=references,
                    synchronization_penalty=args.synchronization_penalty,
                    scale_ceiling=ceiling,
                    seed=seed,
                )
            )
            floating_map = exact_quantized_map(
                floating_matrices,
                logical_spins=16,
                reference_spins=references,
                common_scale=1.0,
                quantization_summary={
                    "integer_minimum": 0,
                    "integer_maximum": 0,
                    "exact_zero_to_nonzero": 0,
                    "nonzero_to_zero": 0,
                    "nonzero_coefficients": 0,
                },
                device=args.device,
                batch_size=max(1, min(args.batch_size, 8)),
            )
            quantized = exact_quantized_map(
                matrices,
                logical_spins=16,
                reference_spins=references,
                common_scale=common_scale,
                quantization_summary=summary,
                device=args.device,
                batch_size=max(1, min(args.batch_size, 8)),
            )
            metrics = distribution_metrics(
                exact_probabilities,
                quantized.winner_indices,
                legal_mask=legal_mask,
            )
            key = f"r{references}_c{ceiling:g}"
            quantized_winners[key] = quantized.winner_indices
            quantized_results.append(
                {
                    "key": key,
                    "reference_spins": references,
                    "scale_ceiling": ceiling,
                    "common_scale": quantized.common_scale,
                    "floating_reference_alignment_rate": float(
                        floating_map.reference_aligned.mean()
                    ),
                    "reference_alignment_rate": float(
                        quantized.reference_aligned.mean()
                    ),
                    "quantized_vs_floating_map_match_rate": float(
                        np.mean(
                            quantized.winner_indices
                            == floating_map.winner_indices
                        )
                    ),
                    "integer_minimum": quantized.integer_minimum,
                    "integer_maximum": quantized.integer_maximum,
                    "exact_zero_to_nonzero": quantized.exact_zero_to_nonzero,
                    "nonzero_to_zero": quantized.nonzero_to_zero,
                    "nonzero_coefficients": quantized.nonzero_coefficients,
                    "nonzero_to_zero_rate": float(
                        quantized.nonzero_to_zero
                        / max(1, quantized.nonzero_coefficients)
                    ),
                    **metrics,
                }
            )

    formal_candidates = [
        row
        for row in quantized_results
        if row["reference_spins"] == 4
        and row["reference_alignment_rate"] == 1.0
        and row["exact_zero_to_nonzero"] == 0
    ]
    if not formal_candidates:
        recommendation = None
    else:
        best_quantized = min(
            formal_candidates,
            key=lambda row: (
                -row["quantized_vs_floating_map_match_rate"],
                row["nonzero_to_zero_rate"],
                row["total_variation"],
            ),
        )
        recommendation = {
            "unary_scale": selected["unary_scale"],
            "pairwise_scale": selected["pairwise_scale"],
            "reference_spins": 4,
            "scale_ceiling": best_quantized["scale_ceiling"],
            "synchronization_penalty": args.synchronization_penalty,
            "software_only": True,
            "requires_real_cim_confirmation": True,
        }

    report = {
        "schema": "nqueens-n4-perturbation-calibration-v1",
        "remote_cim_tasks": 0,
        "model_path": str(model_path),
        "model_sha256": _sha256(model_path),
        "n": 4,
        "bits": 16,
        "enumerated_states": int(len(states)),
        "legal_solutions": int(legal_mask.sum()),
        "temperature": args.temperature,
        "samples_per_floating_configuration": args.samples,
        "floating_replicates": args.replicates,
        "total_floating_samples_per_configuration": (
            args.samples * args.replicates
        ),
        "quantization_samples_per_configuration": args.quantization_samples,
        "seed": args.seed,
        "common_random_numbers_across_floating_configurations": True,
        "exact_categorical_sampling_floor": baseline,
        "floating_factor_results": floating_results,
        "selected_floating_configuration": {
            key: selected[key]
            for key in (
                "key",
                "unary_scale",
                "pairwise_scale",
                "total_variation",
                "jensen_shannon",
                "empirical_legal_mass",
            )
        },
        "quantized_exact_map_results": quantized_results,
        "recommended_formal_configuration": recommendation,
        "seconds": time.perf_counter() - started,
    }
    arrays = {
        "exact_probabilities": exact_probabilities,
        "legal_mask": legal_mask,
        "exact_categorical_winners": exact_categorical,
    }
    arrays.update({f"floating_{key}": value for key, value in floating_winners.items()})
    arrays.update({f"quantized_{key}": value for key, value in quantized_winners.items()})
    np.savez_compressed(output / "distributions.npz", **arrays)
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Audit exact float/int Gibbs distributions without submitting CIM tasks.

The selected zero-model pilots have no cross-cell pairwise terms.  Their
partition functions and distribution distances are therefore exact after
enumerating the 2**R reference states and 2**9 local states per cell.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/cram9x9-matplotlib")
import matplotlib.pyplot as plt
import numpy as np

from cram4x4_cim.encoding import categorical_to_qubo, qubo_to_ising
from cram4x4_cim.kaiwu_backend import perturb_ising_factors
from cram9x9_cim.encoding import (
    compile_multi_reference_encoding,
    maximum_zero_preserving_scale,
    quantize_zero_preserving,
)
from cram9x9_cim.energy import CRAM9x9
from cram9x9_cim.exact_distribution_audit import (
    FactorizedGibbsDistribution,
    compare_factorized_gibbs_distributions,
)


DEFAULT_EXPERIMENTS = (
    "outputs/real-cim-9x9-multiref-pilot-n50-20261202a",
    "outputs/real-cim-9x9-multiref-penalty-p8-g4-n50-20261202a",
    "outputs/real-cim-9x9-multiref-penalty-p10-g5-n50-20261202a",
    "outputs/real-cim-9x9-multiref-penalty-p12-g6-n50-20261202a",
    "outputs/real-cim-9x9-multiref-p12-g6-no-perturb-n50-same-matrix-20261202a",
)
NO_PERTURB_EXPERIMENT = (
    "outputs/real-cim-9x9-multiref-p12-g6-no-perturb-n50-same-matrix-20261202a"
)


def _sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes(order="C")).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _configuration(directory: Path) -> dict[str, Any]:
    payload = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    if payload.get("status") != "complete":
        raise ValueError(f"incomplete experiment: {directory}")
    config = payload["configuration"]
    if float(config["pairwise_scale"]) != 0.0:
        raise ValueError("distribution audit requires pairwise_scale=0")
    return config


def _rebuild_batch(config: dict[str, Any], batch: int):
    energy = CRAM9x9().to_categorical().canonicalized()
    base = qubo_to_ising(
        categorical_to_qubo(energy, float(config["onehot_penalty"]))
    )
    child = np.random.SeedSequence(int(config["seed"])).spawn(
        int(config["batches"])
    )[batch]
    rng = np.random.default_rng(child)
    encodings = []
    for _ in range(int(config["perturbations_per_batch"])):
        perturbed = perturb_ising_factors(
            base,
            unary_scale=float(config["unary_scale"]),
            pairwise_scale=float(config["pairwise_scale"]),
            rng=rng,
        )
        encodings.append(
            compile_multi_reference_encoding(
                perturbed,
                reference_spins=int(config["reference_spins"]),
                synchronization_penalty=float(config["synchronization_penalty"]),
            )
        )
    scale = maximum_zero_preserving_scale(
        np.stack([encoding.matrix for encoding in encodings])
    )
    return [
        (encoding.matrix, quantize_zero_preserving(encoding.matrix, scale=scale))
        for encoding in encodings
    ]


def _summary_without_marginals(distribution: FactorizedGibbsDistribution):
    summary = distribution.summary().to_dict()
    summary.pop("categorical_marginals_given_strict_valid")
    return summary


def _prepare(matrix: np.ndarray, references: int) -> FactorizedGibbsDistribution:
    return FactorizedGibbsDistribution(
        matrix,
        n_variables=81,
        n_values=9,
        reference_spins=references,
    )


def _audit_pair(
    floating: np.ndarray,
    integer: np.ndarray,
    scale: float,
    references: int,
) -> dict[str, Any]:
    reconstructed = integer.astype(np.float64) / scale
    source = _prepare(floating, references)
    rounded = _prepare(reconstructed, references)
    source_summary = source.summary()
    rounded_summary = rounded.summary()
    distance = compare_factorized_gibbs_distributions(source, rounded)
    error = reconstructed - floating
    nonzero = floating != 0.0
    return {
        "floating_exact_gibbs": {
            key: value
            for key, value in source_summary.to_dict().items()
            if key != "categorical_marginals_given_strict_valid"
        },
        "temperature_matched_reconstructed_integer_exact_gibbs": {
            key: value
            for key, value in rounded_summary.to_dict().items()
            if key != "categorical_marginals_given_strict_valid"
        },
        "temperature_matched_distribution_distance": distance.to_dict(),
        "strict_valid_probability_absolute_error": abs(
            source_summary.strict_valid_probability
            - rounded_summary.strict_valid_probability
        ),
        "maximum_absolute_coefficient_reconstruction_error": float(
            np.max(np.abs(error), initial=0.0)
        ),
        "root_mean_square_coefficient_reconstruction_error": float(
            np.sqrt(np.mean(error**2))
        ),
        "float_exact_zeros": int(np.count_nonzero(floating == 0.0)),
        "exact_zero_to_nonzero": int(
            np.count_nonzero((floating == 0.0) & (integer != 0))
        ),
        "nonzero_coefficients": int(np.count_nonzero(nonzero)),
        "nonzero_to_zero": int(np.count_nonzero(nonzero & (integer == 0))),
    }


def _audit_experiment(
    directory: Path,
    cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    config = _configuration(directory)
    references = int(config["reference_spins"])
    records = []
    for batch in range(int(config["batches"])):
        for block, (floating, quantized) in enumerate(_rebuild_batch(config, batch)):
            record_path = directory / "task_records" / (
                f"step_{batch:04d}_task_{block:04d}.json"
            )
            input_path = directory / "inputs" / (
                f"step_{batch:04d}_task_{block:04d}.npy"
            )
            task = json.loads(record_path.read_text(encoding="utf-8"))
            metadata = task["blocks"][0]
            submitted = np.load(input_path, allow_pickle=False)
            float_hash = _sha256(floating)
            integer_hash = _sha256(quantized.integer)
            verified = bool(
                float_hash == metadata["float_matrix_sha256"]
                and integer_hash == metadata["integer_matrix_sha256"]
                and integer_hash == task["packed_matrix_sha256"]
                and np.array_equal(quantized.integer, submitted)
                and quantized.scale == float(metadata["zero_preserving_scale"])
            )
            cache_key = f"{float_hash}:{integer_hash}:{quantized.scale}"
            if cache_key not in cache:
                cache[cache_key] = _audit_pair(
                    floating,
                    quantized.integer,
                    quantized.scale,
                    references,
                )
            records.append(
                {
                    "batch": batch,
                    "block": block,
                    "float_matrix_sha256": float_hash,
                    "integer_matrix_sha256": integer_hash,
                    "zero_preserving_scale": quantized.scale,
                    "reconstruction_and_submitted_input_verified": verified,
                    "observed_strict_valid_rate": float(
                        metadata["onehot_valid_rate"]
                    ),
                    "observed_reference_alignment_rate": float(
                        metadata["reference_alignment_rate"]
                    ),
                    "exact_distribution_audit": cache[cache_key],
                }
            )

    unique = {}
    for record in records:
        unique.setdefault(record["integer_matrix_sha256"], record)
    audits = [record["exact_distribution_audit"] for record in unique.values()]
    distances = [item["temperature_matched_distribution_distance"] for item in audits]
    return {
        "experiment": directory.name,
        "directory": str(directory),
        "configuration": config,
        "records": len(records),
        "unique_integer_matrices": len(unique),
        "all_evidence_verified": all(
            record["reconstruction_and_submitted_input_verified"]
            for record in records
        ),
        "maximum_strict_valid_probability_absolute_error": max(
            item["strict_valid_probability_absolute_error"] for item in audits
        ),
        "maximum_temperature_matched_forward_kl": max(
            item["forward_kl"] for item in distances
        ),
        "maximum_temperature_matched_squared_hellinger": max(
            item["squared_hellinger_distance"] for item in distances
        ),
        "mean_temperature_matched_categorical_tv": float(
            np.mean(
                [
                    item[
                        "mean_categorical_total_variation_given_strict_valid"
                    ]
                    for item in distances
                ]
            )
        ),
        "maximum_temperature_matched_categorical_probability_error": max(
            item[
                "maximum_categorical_probability_error_given_strict_valid"
            ]
            for item in distances
        ),
        "records_detail": records,
    }


def _scale_cancellation_audit() -> dict[str, Any]:
    energy = CRAM9x9().to_categorical().canonicalized()
    records = []
    for penalty in (8.0, 10.0, 12.0, 16.0):
        base = qubo_to_ising(categorical_to_qubo(energy, penalty))
        encoding = compile_multi_reference_encoding(
            base,
            reference_spins=8,
            synchronization_penalty=penalty / 2.0,
        )
        quantized = quantize_zero_preserving(encoding.matrix)
        records.append(
            {
                "onehot_penalty": penalty,
                "synchronization_penalty": penalty / 2.0,
                "scale": quantized.scale,
                "integer_sha256": quantized.sha256,
                "integer_unique_values": np.unique(quantized.integer).tolist(),
                "maximum_absolute_reconstruction_error": (
                    quantized.maximum_absolute_error
                ),
                "root_mean_square_reconstruction_error": (
                    quantized.root_mean_square_error
                ),
                "nonzero_to_zero": quantized.nonzero_to_zero,
            }
        )
    return {
        "records": records,
        "all_integer_matrices_identical": len(
            {record["integer_sha256"] for record in records}
        )
        == 1,
        "interpretation": (
            "when penalty and synchronization are multiplied together and no "
            "other coefficient sets an absolute scale, adaptive global scaling "
            "cancels that multiplication"
        ),
    }


def _temperature_curve(
    project: Path,
    output_figure: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    directory = project / NO_PERTURB_EXPERIMENT
    config = _configuration(directory)
    floating, quantized = _rebuild_batch(config, 0)[0]
    reconstructed = quantized.integer.astype(np.float64) / quantized.scale
    temperatures = np.linspace(0.5, 3.5, 121)
    float_valid = []
    reconstructed_valid = []
    for temperature in temperatures:
        float_valid.append(
            _prepare(floating / temperature, int(config["reference_spins"]))
            .summary()
            .strict_valid_probability
        )
        reconstructed_valid.append(
            _prepare(reconstructed / temperature, int(config["reference_spins"]))
            .summary()
            .strict_valid_probability
        )
    float_valid_array = np.asarray(float_valid)
    reconstructed_valid_array = np.asarray(reconstructed_valid)
    difference = np.abs(float_valid_array - reconstructed_valid_array)
    maximum_index = int(np.argmax(difference))

    results = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    observed = np.asarray(
        [
            block["strict_onehot_valid_rate"]
            for batch in results["batches"]
            for block in batch["blocks"]
        ],
        dtype=np.float64,
    )
    hashes = []
    for batch in range(int(config["batches"])):
        for block in range(int(config["perturbations_per_batch"])):
            task = json.loads(
                (
                    directory
                    / "task_records"
                    / f"step_{batch:04d}_task_{block:04d}.json"
                ).read_text(encoding="utf-8")
            )
            hashes.append(task["blocks"][0]["integer_matrix_sha256"])

    # Descriptive inversion only: a finite 50-row rate is not a calibrated
    # physical-temperature estimate.
    inverse_order = np.argsort(reconstructed_valid_array)
    fitted_temperatures = np.interp(
        observed,
        reconstructed_valid_array[inverse_order],
        temperatures[inverse_order],
    )

    output_figure.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)
    axes[0].plot(
        temperatures,
        100.0 * float_valid_array,
        label="floating Hamiltonian",
        linewidth=2.2,
        color="#35618d",
    )
    axes[0].plot(
        temperatures,
        100.0 * reconstructed_valid_array,
        label="integer / global scale",
        linewidth=2.2,
        color="#d34f4f",
        linestyle="--",
    )
    axes[0].axvline(
        temperatures[maximum_index], color="#777777", linestyle=":", linewidth=1
    )
    axes[0].scatter(
        [temperatures[maximum_index]],
        [100.0 * reconstructed_valid_array[maximum_index]],
        color="#d34f4f",
        zorder=4,
    )
    axes[0].annotate(
        f"max gap = {100*difference[maximum_index]:.2f} pp\n"
        f"at T={temperatures[maximum_index]:.3g}",
        xy=(
            temperatures[maximum_index],
            100.0 * reconstructed_valid_array[maximum_index],
        ),
        xytext=(2.35, 64),
        arrowprops={"arrowstyle": "->", "color": "#555555"},
        fontsize=9,
    )
    axes[0].set(
        xlabel="theoretical temperature T",
        ylabel="exact strict full-board validity (%)",
        title="Exact equilibrium calculation",
        xlim=(temperatures[0], temperatures[-1]),
        ylim=(-2, 102),
    )
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="lower left")

    task_indices = np.arange(1, len(observed) + 1)
    axes[1].scatter(task_indices, 100.0 * observed, s=58, color="#7a4fa3")
    axes[1].plot(task_indices, 100.0 * observed, color="#7a4fa3", alpha=0.35)
    axes[1].axhspan(
        100.0 * observed.min(),
        100.0 * observed.max(),
        color="#7a4fa3",
        alpha=0.08,
    )
    axes[1].set(
        xlabel="independent hardware task (same integer matrix)",
        ylabel="observed strict validity (%)",
        title=f"Hardware: {100*observed.min():.0f}% to {100*observed.max():.0f}%",
        xticks=task_indices,
        ylim=(-2, 102),
    )
    axes[1].grid(alpha=0.25)
    axes[1].text(
        0.03,
        0.08,
        "8/8 matrix hashes identical\n50 returned rows per task",
        transform=axes[1].transAxes,
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "#bbbbbb", "alpha": 0.9},
    )
    fig.suptitle(
        "P=12, synchronization=6, no perturbation: quantization gap vs hardware spread",
        fontsize=12,
    )
    fig.savefig(output_figure, dpi=180)
    plt.close(fig)

    curve = {
        "temperatures": temperatures.tolist(),
        "floating_strict_valid_probability": float_valid_array.tolist(),
        "reconstructed_integer_strict_valid_probability": (
            reconstructed_valid_array.tolist()
        ),
        "maximum_probability_gap": float(difference[maximum_index]),
        "temperature_at_maximum_gap": float(temperatures[maximum_index]),
    }
    hardware = {
        "integer_matrix_sha256": hashes[0],
        "all_eight_integer_matrix_hashes_identical": len(set(hashes)) == 1,
        "observed_strict_valid_rates": observed.tolist(),
        "minimum_observed_strict_valid_rate": float(observed.min()),
        "maximum_observed_strict_valid_rate": float(observed.max()),
        "observed_span": float(observed.max() - observed.min()),
        "descriptive_equilibrium_temperature_fit": fitted_temperatures.tolist(),
        "fit_warning": (
            "descriptive inversion of exact validity curve only; not a calibrated "
            "hardware temperature and 50-row binomial noise is not removed"
        ),
    }
    return curve, hardware


def _detailed_scale_decomposition(project: Path) -> dict[str, Any]:
    directory = project / "outputs/real-cim-9x9-multiref-penalty-p12-g6-n50-20261202a"
    config = _configuration(directory)
    floating, quantized = _rebuild_batch(config, 0)[0]
    references = int(config["reference_spins"])
    source = _prepare(floating, references)
    reconstructed = _prepare(
        quantized.integer.astype(np.float64) / quantized.scale, references
    )
    scaled_without_rounding = _prepare(floating * quantized.scale, references)
    integer_same_numeric_temperature = _prepare(quantized.integer, references)
    return {
        "matrix": "first perturbed P=12, gamma=6 block",
        "scale": quantized.scale,
        "rounding_only_temperature_matched": compare_factorized_gibbs_distributions(
            source, reconstructed
        ).to_dict(),
        "global_scale_only_without_temperature_compensation": (
            compare_factorized_gibbs_distributions(
                source, scaled_without_rounding
            ).to_dict()
        ),
        "actual_integer_without_temperature_compensation": (
            compare_factorized_gibbs_distributions(
                source, integer_same_numeric_temperature
            ).to_dict()
        ),
        "rounding_after_global_scale_without_temperature_compensation": (
            compare_factorized_gibbs_distributions(
                scaled_without_rounding, integer_same_numeric_temperature
            ).to_dict()
        ),
        "temperature_rule": (
            "M_int≈scale*M_float; matching the float Gibbs distribution at "
            "T_float requires T_int=scale*T_float, equivalently use M_int/scale"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", action="append", type=Path)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("QUANTIZATION_DISTRIBUTION_EXACT_AUDIT.json"),
    )
    parser.add_argument(
        "--output-figure",
        type=Path,
        default=Path("figures/quantization_temperature_vs_hardware.png"),
    )
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    experiments = args.experiment or [project / item for item in DEFAULT_EXPERIMENTS]
    output_json = args.output_json
    if not output_json.is_absolute():
        output_json = project / output_json
    output_figure = args.output_figure
    if not output_figure.is_absolute():
        output_figure = project / output_figure

    cache: dict[str, dict[str, Any]] = {}
    audited = [_audit_experiment(path.resolve(), cache) for path in experiments]
    curve, hardware = _temperature_curve(project, output_figure)
    payload = {
        "experiment": "exact zero-preserving quantization distribution audit",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "remote_tasks_submitted_by_this_audit": 0,
        "method": (
            "exact 2^R reference enumeration and exact 2^9 local-state sums per "
            "cell; valid because all audited zero-model matrices have K=0 and "
            "pairwise_scale=0"
        ),
        "unique_float_integer_matrix_pairs": len(cache),
        "all_evidence_verified": all(item["all_evidence_verified"] for item in audited),
        "experiments": audited,
        "absolute_penalty_scale_cancellation": _scale_cancellation_audit(),
        "scale_rounding_temperature_decomposition": _detailed_scale_decomposition(
            project
        ),
        "no_perturbation_temperature_curve": curve,
        "same_integer_matrix_hardware_observations": hardware,
        "figure": str(output_figure),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output_json, payload)
    print(
        json.dumps(
            {
                "unique_float_integer_matrix_pairs": len(cache),
                "all_evidence_verified": payload["all_evidence_verified"],
                "maximum_no_perturb_probability_gap": curve[
                    "maximum_probability_gap"
                ],
                "same_integer_hardware_span": hardware["observed_span"],
                "output_json": str(output_json),
                "output_figure": str(output_figure),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

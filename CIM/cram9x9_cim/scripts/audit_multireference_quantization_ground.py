#!/usr/bin/env python3
"""Rebuild zero-model multi-reference pilots and exactly audit their grounds.

No remote task is submitted.  The script reconstructs every floating matrix
from the recorded configuration and RNG seed, verifies both floating and
integer hashes against the immutable evidence, and then performs the exact
factorized enumeration implemented in :mod:`cram9x9_cim.exact_ground_audit`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from cram4x4_cim.encoding import categorical_to_qubo, qubo_to_ising
from cram4x4_cim.kaiwu_backend import perturb_ising_factors
from cram9x9_cim.encoding import (
    compile_multi_reference_encoding,
    maximum_zero_preserving_scale,
    quantize_zero_preserving,
)
from cram9x9_cim.energy import CRAM9x9
from cram9x9_cim.exact_ground_audit import (
    audit_factorized_multi_reference_matrix,
)


DEFAULT_EXPERIMENTS = (
    "outputs/real-cim-9x9-multiref-pilot-20261202a",
    "outputs/real-cim-9x9-multiref-pilot-n50-20261202a",
    "outputs/real-cim-9x9-multiref-penalty-p8-g4-n50-20261202a",
    "outputs/real-cim-9x9-multiref-penalty-p10-g5-n50-20261202a",
    "outputs/real-cim-9x9-multiref-penalty-p12-g6-n50-20261202a",
    "outputs/real-cim-9x9-multiref-penalty-p12-g6-n50-confirm16-20261202a",
    "outputs/real-cim-9x9-multiref-p12-g6-no-perturb-n50-same-matrix-20261202a",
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


def _rebuild_batch(config: dict[str, Any], batch: int) -> list[tuple[np.ndarray, Any]]:
    if float(config["pairwise_scale"]) != 0.0:
        raise ValueError("exact cell-factorized audit requires pairwise_scale=0")
    energy = CRAM9x9().to_categorical().canonicalized()
    base = qubo_to_ising(
        categorical_to_qubo(energy, float(config["onehot_penalty"]))
    )
    batches = int(config["batches"])
    child = np.random.SeedSequence(int(config["seed"])).spawn(batches)[batch]
    rng = np.random.default_rng(child)
    floating = []
    for _ in range(int(config["perturbations_per_batch"])):
        perturbed = perturb_ising_factors(
            base,
            unary_scale=float(config["unary_scale"]),
            pairwise_scale=float(config["pairwise_scale"]),
            rng=rng,
        )
        floating.append(
            compile_multi_reference_encoding(
                perturbed,
                reference_spins=int(config["reference_spins"]),
                synchronization_penalty=float(config["synchronization_penalty"]),
            )
        )
    scale = maximum_zero_preserving_scale(
        np.stack([encoding.matrix for encoding in floating])
    )
    return [
        (encoding.matrix, quantize_zero_preserving(encoding.matrix, scale=scale))
        for encoding in floating
    ]


def _load_complete_configuration(directory: Path) -> dict[str, Any]:
    result_path = directory / "results.json"
    if not result_path.is_file():
        raise FileNotFoundError(f"incomplete experiment has no results.json: {directory}")
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    if payload.get("status") != "complete":
        raise ValueError(f"experiment is not complete: {directory}")
    return payload["configuration"]


def audit_experiment(directory: Path, cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    config = _load_complete_configuration(directory)
    records = []
    all_hashes_verified = True
    for batch in range(int(config["batches"])):
        rebuilt = _rebuild_batch(config, batch)
        for block, (floating, quantized) in enumerate(rebuilt):
            task_path = directory / "task_records" / (
                f"step_{batch:04d}_task_{block:04d}.json"
            )
            input_path = directory / "inputs" / (
                f"step_{batch:04d}_task_{block:04d}.npy"
            )
            task = json.loads(task_path.read_text(encoding="utf-8"))
            metadata = task["blocks"][0]
            submitted = np.load(input_path, allow_pickle=False)
            float_hash = _sha256(floating)
            integer_hash = _sha256(quantized.integer)
            verifications = {
                "float_hash_matches_task_record": (
                    float_hash == metadata["float_matrix_sha256"]
                ),
                "integer_hash_matches_task_record": (
                    integer_hash == metadata["integer_matrix_sha256"]
                ),
                "integer_hash_matches_packed_record": (
                    integer_hash == task["packed_matrix_sha256"]
                ),
                "rebuilt_integer_equals_submitted_npy": bool(
                    np.array_equal(quantized.integer, submitted)
                ),
                "reconstructed_scale_matches_record": bool(
                    np.isclose(
                        quantized.scale,
                        float(metadata["zero_preserving_scale"]),
                        atol=0.0,
                        rtol=0.0,
                    )
                ),
            }
            all_hashes_verified &= all(verifications.values())
            cache_key = f"{float_hash}:{integer_hash}"
            if cache_key not in cache:
                floating_audit = audit_factorized_multi_reference_matrix(
                    floating,
                    n_variables=81,
                    n_values=9,
                    reference_spins=int(config["reference_spins"]),
                ).to_dict()
                integer_audit = audit_factorized_multi_reference_matrix(
                    quantized.integer,
                    n_variables=81,
                    n_values=9,
                    reference_spins=int(config["reference_spins"]),
                ).to_dict()
                cache[cache_key] = {
                    "floating": floating_audit,
                    "integer": integer_audit,
                }
            audits = cache[cache_key]
            record = {
                "batch": batch,
                "block": block,
                "sample_number": int(config["sample_number"]),
                "float_matrix_sha256": float_hash,
                "integer_matrix_sha256": integer_hash,
                "zero_preserving_scale": quantized.scale,
                "hash_and_input_verification": verifications,
                "floating_exact_ground_audit": audits["floating"],
                "submitted_integer_exact_ground_audit": audits["integer"],
                "submitted_integer_gap_in_float_units": (
                    float(audits["integer"]["invalid_minus_valid_gap"])
                    / quantized.scale
                ),
                "quantization_preserves_all_ground_strict_validity": bool(
                    audits["floating"]["all_global_grounds_are_strict_valid"]
                    and audits["integer"]["all_global_grounds_are_strict_valid"]
                ),
                "observed_reference_alignment_rate": float(
                    metadata["reference_alignment_rate"]
                ),
                "observed_strict_onehot_valid_rate": float(
                    metadata["onehot_valid_rate"]
                ),
            }
            records.append(record)

    floating_gaps = [
        row["floating_exact_ground_audit"]["invalid_minus_valid_gap"]
        for row in records
    ]
    integer_gaps = [
        row["submitted_integer_exact_ground_audit"]["invalid_minus_valid_gap"]
        for row in records
    ]
    return {
        "experiment": directory.name,
        "directory": str(directory),
        "configuration": config,
        "matrices": len(records),
        "all_reconstruction_hashes_and_inputs_verified": bool(all_hashes_verified),
        "all_floating_global_grounds_strict_valid": bool(
            all(
                row["floating_exact_ground_audit"][
                    "all_global_grounds_are_strict_valid"
                ]
                for row in records
            )
        ),
        "all_submitted_integer_global_grounds_strict_valid": bool(
            all(
                row["submitted_integer_exact_ground_audit"][
                    "all_global_grounds_are_strict_valid"
                ]
                for row in records
            )
        ),
        "minimum_floating_invalid_minus_valid_gap": float(min(floating_gaps)),
        "minimum_integer_invalid_minus_valid_gap": int(min(integer_gaps)),
        "minimum_integer_gap_in_float_units": float(
            min(row["submitted_integer_gap_in_float_units"] for row in records)
        ),
        "observed_strict_valid_rate_minimum": float(
            min(row["observed_strict_onehot_valid_rate"] for row in records)
        ),
        "observed_strict_valid_rate_maximum": float(
            max(row["observed_strict_onehot_valid_rate"] for row in records)
        ),
        "records": records,
    }


def audit_zero_model_absolute_penalty_scaling() -> dict[str, Any]:
    """Show that adaptive scaling cancels a common absolute penalty factor."""

    categorical = CRAM9x9().to_categorical().canonicalized()
    rows = []
    for penalty in (8.0, 10.0, 12.0, 16.0):
        source = qubo_to_ising(categorical_to_qubo(categorical, penalty))
        encoding = compile_multi_reference_encoding(
            source,
            reference_spins=8,
            synchronization_penalty=penalty / 2.0,
        )
        quantized = quantize_zero_preserving(encoding.matrix)
        rows.append(
            {
                "onehot_penalty": penalty,
                "synchronization_penalty": penalty / 2.0,
                "zero_preserving_scale": quantized.scale,
                "integer_matrix_sha256": quantized.sha256,
                "integer_unique_values": np.unique(quantized.integer).tolist(),
            }
        )
    hashes = {row["integer_matrix_sha256"] for row in rows}
    integer_values = {
        tuple(row["integer_unique_values"])
        for row in rows
    }
    return {
        "conditions": {
            "model": "K=B=0",
            "unary_scale": 0.0,
            "pairwise_scale": 0.0,
            "reference_spins": 8,
            "synchronization_to_onehot_ratio": 0.5,
        },
        "all_integer_matrices_byte_identical": len(hashes) == 1,
        "shared_integer_matrix_sha256": next(iter(hashes)) if len(hashes) == 1 else None,
        "shared_integer_unique_values": (
            list(next(iter(integer_values))) if len(integer_values) == 1 else None
        ),
        "p12_floating_invalid_minus_valid_gap": 12.0,
        "p12_integer_invalid_minus_valid_gap": 504,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        action="append",
        type=Path,
        help="completed experiment directory; repeat as needed",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("MULTI_REFERENCE_QUANTIZATION_EXACT_AUDIT.json"),
    )
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    experiments = args.experiment or [project / item for item in DEFAULT_EXPERIMENTS]
    cache: dict[str, dict[str, Any]] = {}
    audited = [audit_experiment(path.resolve(), cache) for path in experiments]
    payload = {
        "experiment": "exact zero-model multi-reference quantization ground audit",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": (
            "enumerate all 2^R reference configurations and all 2^9 states "
            "per cell; exact because K=0 and pairwise_scale=0"
        ),
        "remote_tasks_submitted_by_this_audit": 0,
        "unique_matrix_pairs_audited": len(cache),
        "all_evidence_reconstruction_verified": bool(
            all(item["all_reconstruction_hashes_and_inputs_verified"] for item in audited)
        ),
        "all_floating_global_grounds_strict_valid": bool(
            all(item["all_floating_global_grounds_strict_valid"] for item in audited)
        ),
        "all_submitted_integer_global_grounds_strict_valid": bool(
            all(
                item["all_submitted_integer_global_grounds_strict_valid"]
                for item in audited
            )
        ),
        "zero_model_absolute_penalty_scale_invariance": (
            audit_zero_model_absolute_penalty_scaling()
        ),
        "experiments": audited,
    }
    output = args.output_json
    if not output.is_absolute():
        output = project / output
    _write_json(output, payload)
    print(json.dumps({key: payload[key] for key in (
        "unique_matrix_pairs_audited",
        "all_evidence_reconstruction_verified",
        "all_floating_global_grounds_strict_valid",
        "all_submitted_integer_global_grounds_strict_valid",
    )}, indent=2))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

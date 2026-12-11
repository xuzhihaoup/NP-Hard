#!/usr/bin/env python3
"""Build the hash-audited N-Queens CIM experiment report and figures."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import re
import subprocess
from typing import Any

import numpy as np
import torch

from nqueens_cim.energy import BinaryBM
from nqueens_cim.problem import attack_pair_mask, enumerate_solutions, is_valid_board


OUTPUT_FILENAMES = (
    "NQUEENS_CIM_EXPERIMENT_REPORT.md",
    "experiment_summary.json",
    "training_curves.png",
    "K_attack_vs_nonattack.png",
    "winner_93class.png",
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_N4_SOURCE_COMMIT = "06ca213c74da2a3d8762f2b2688038d130a730d1"
FROZEN_TRAIN_RUN_ID = "nq8_1000_map104x20_20261209"
FROZEN_INFERENCE_RUN_ID = "nq8_zero104_20261209"
FROZEN_PHASE_B_SELECTED = {
    "key": "u0.2_p1.2",
    "unary_scale": 0.2,
    "pairwise_scale": 1.2,
}
FROZEN_PHASE_B_RECOMMENDED = {
    "unary_scale": 0.2,
    "pairwise_scale": 1.2,
    "reference_spins": 4,
    "scale_ceiling": 128.0,
    "synchronization_penalty": 1.984375,
    "software_only": True,
    "requires_real_cim_confirmation": True,
}
FROZEN_TRAINING_CONFIGURATION = {
    "steps": 20,
    "perturbations_per_step": 104,
    "temperature": 1.0,
    "learning_rate": 0.03,
    "l2": 0.0,
    "gradient_clip": 5.0,
    "parameter_clip": 4.0,
    "seed": 20261209,
}
FROZEN_SAMPLER_CONFIGURATION = {
    "reference_spins": 4,
    "synchronization_penalty": 1.984375,
    "unary_scale": 0.2,
    "pairwise_scale": 1.2,
    "quantization_scale_ceiling": 128.0,
    "quantization_scale_policy": "adaptive-under-fixed-ceiling",
    "sample_number": 1000,
    "max_physical_spins": 1000,
    "requested_device_profile": "spqc-1000",
    "candidate_policy": "blockwise_map",
    "maximum_remote_tasks": 160,
}
FROZEN_BUDGET_CONFIGURATION = {
    "logical_spins_per_block": 64,
    "physical_spins_per_block": 68,
    "blocks_per_task": 14,
    "tasks_per_step": 8,
    "planned_tasks": 160,
    "returned_rows_per_task": 1000,
}
FROZEN_TRACKING_CONFIGURATION = {
    "backend": "wandb",
    "mode": "online",
    "project": "CIM-NP",
    "entity": None,
    "run_id": FROZEN_TRAIN_RUN_ID,
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_array_bytes(array: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(array).tobytes(order="C")
    ).hexdigest()


def _sha256_typed_array(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def _read_json(path: Path, description: str) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"missing {description}: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{description} must contain one JSON object")
    return payload


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _verify_hash(path: Path, expected: object, description: str) -> str:
    if not path.is_file():
        raise ValueError(f"missing {description}: {path}")
    actual = _sha256_file(path)
    if not isinstance(expected, str) or actual != expected:
        raise ValueError(f"{description} SHA-256 mismatch: {path}")
    return actual


def _verify_source_hashes(
    value: object,
    description: str,
    *,
    legacy_commit: str | None = None,
) -> dict[str, str]:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{description} omits source SHA-256 evidence")
    verified: dict[str, str] = {}
    for raw_path, expected in value.items():
        path = Path(str(raw_path)).expanduser().resolve()
        if path.is_file() and _sha256_file(path) == expected:
            verified[str(path)] = str(expected)
            continue
        if legacy_commit is None:
            raise ValueError(f"{description} SHA-256 mismatch: {path}")
        git_root = PROJECT_ROOT.parents[1]
        try:
            relative = path.relative_to(git_root)
            completed = subprocess.run(
                ["git", "show", f"{legacy_commit}:{relative.as_posix()}"],
                cwd=git_root,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except (ValueError, OSError, subprocess.CalledProcessError) as error:
            raise ValueError(
                f"{description} historical source is unavailable: {path}"
            ) from error
        digest = hashlib.sha256(completed.stdout).hexdigest()
        if digest != expected:
            raise ValueError(f"{description} SHA-256 mismatch: {path}")
        verified[f"git:{legacy_commit}:{relative.as_posix()}"] = digest
    return verified


def _load_script_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"could not load audit implementation: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _recompute_blockwise_map_candidates(
    root: Path,
    task_records: list[dict[str, Any]],
    planned_tasks: list[dict[str, Any]],
    integer_blocks: np.ndarray,
    *,
    logical_spins: int,
    reference_spins: int,
    sample_number: int,
    max_physical_spins: int,
) -> np.ndarray:
    """Recompute first integer-MAP winners from immutable input/raw artifacts."""

    from cram4x4_cim.encoding import matrix_energy, spins_to_binary
    from cram4x4_cim.kaiwu_backend import pack_blocks
    from cram9x9_cim.encoding import (
        decode_multi_reference_spins,
        multi_reference_alignment_mask,
    )

    blocks = np.asarray(integer_blocks)
    width = logical_spins + reference_spins
    if (
        blocks.ndim != 3
        or blocks.shape[1:] != (width, width)
        or not np.issubdtype(blocks.dtype, np.integer)
        or len(task_records) != len(planned_tasks)
    ):
        raise ValueError("reviewed integer blocks/task records are malformed")
    selected: dict[int, np.ndarray] = {}
    for record, planned in zip(task_records, planned_tasks, strict=True):
        if not isinstance(record, dict) or not isinstance(planned, dict):
            raise ValueError("blockwise task evidence is malformed")
        ids = planned.get("perturbation_ids")
        if not isinstance(ids, list) or not ids:
            raise ValueError("planned task omits perturbation IDs")
        expected_packed, slices = pack_blocks(
            [blocks[int(index)] for index in ids],
            max_spins=max_physical_spins,
        )
        step = int(record.get("step", -1))
        task_index = int(record.get("task_index", -1))
        stem = f"step_{step:04d}_task_{task_index:04d}"
        input_path = root / "inputs" / f"{stem}.npy"
        raw_path = root / "raw_tasks" / f"{stem}.npz"
        packed = np.load(input_path, allow_pickle=False)
        with np.load(raw_path, allow_pickle=False) as archive:
            if set(archive.files) != {"spins"}:
                raise ValueError("raw CIM archive has unexpected arrays")
            raw = np.asarray(archive["spins"])
        if (
            packed.dtype != np.int16
            or not np.array_equal(packed, expected_packed)
            or _sha256_array_bytes(packed) != planned.get("packed_matrix_sha256")
            or _sha256_array_bytes(packed) != record.get("packed_matrix_sha256")
            or raw.dtype != np.int8
            or raw.shape != (sample_number, packed.shape[0])
            or np.any((raw != -1) & (raw != 1))
            or _sha256_array_bytes(raw) != record.get("raw_result_sha256")
        ):
            raise ValueError("raw CIM input/result differs from the reviewed task")
        block_records = record.get("blocks")
        if not isinstance(block_records, list) or len(block_records) != len(ids):
            raise ValueError("task record omits per-block selection evidence")
        for perturbation_id, location, block_record in zip(
            ids,
            slices,
            block_records,
            strict=True,
        ):
            index = int(perturbation_id)
            candidates = raw[:, location]
            unique, inverse = np.unique(candidates, axis=0, return_inverse=True)
            energies = np.asarray(
                matrix_energy(unique, blocks[index]), dtype=np.float64
            )[inverse]
            selected_row = int(np.flatnonzero(energies == energies.min())[0])
            physical = candidates[selected_row]
            aligned = bool(
                multi_reference_alignment_mask(physical, reference_spins)
            )
            if not aligned:
                raise ValueError("integer-MAP winner has misaligned references")
            decoded = spins_to_binary(
                decode_multi_reference_spins(physical, reference_spins)
            ).astype(np.int8)
            if (
                not isinstance(block_record, dict)
                or block_record.get("perturbation_id") != index
                or block_record.get("integer_matrix_sha256")
                != _sha256_array_bytes(blocks[index])
                or block_record.get("selected_row_index") != selected_row
                or block_record.get("selected_integer_energy")
                != float(energies[selected_row])
                or block_record.get("selected_reference_aligned") is not True
                or block_record.get("selected_binary_state")
                != decoded.astype(int).tolist()
            ):
                raise ValueError("recorded block winner differs from raw integer MAP")
            if index in selected:
                raise ValueError("a perturbation has more than one retained winner")
            selected[index] = decoded
    if sorted(selected) != list(range(len(blocks))):
        raise ValueError("blockwise MAP evidence does not cover every perturbation")
    return np.stack([selected[index] for index in range(len(blocks))])


def _verify_sdk_checkpoint_rows(
    root: Path,
    task_record: dict[str, Any],
    raw: np.ndarray,
) -> dict[str, str]:
    """Bind trusted local SDK pickle rows to the normalized raw-task artifact."""

    from cram4x4_cim.kaiwu_backend import normalize_spin_result

    backend = task_record.get("backend_record")
    if not isinstance(backend, dict):
        raise ValueError("real-CIM task omits backend evidence")
    filenames = backend.get("checkpoint_result_files")
    matrix_hashes = backend.get("checkpoint_matrix_hashes")
    task_name = str(task_record.get("task_name", ""))
    if (
        not isinstance(filenames, list)
        or not filenames
        or not isinstance(matrix_hashes, list)
        or len(filenames) != len(matrix_hashes)
    ):
        raise ValueError("real-CIM task omits SDK checkpoint files")
    verified: dict[str, str] = {}
    for filename, matrix_hash in zip(filenames, matrix_hashes, strict=True):
        if (
            not isinstance(filename, str)
            or Path(filename).name != filename
            or not isinstance(matrix_hash, str)
            or re.fullmatch(r"[0-9a-f]{32}", matrix_hash) is None
            or filename != f"{task_name}_{matrix_hash}_results.pkl"
        ):
            raise ValueError("SDK checkpoint filename/hash semantics changed")
        path = (root / "kaiwu_checkpoints" / filename).resolve()
        checkpoint_root = (root / "kaiwu_checkpoints").resolve()
        if path.parent != checkpoint_root or not path.is_file():
            raise ValueError("SDK checkpoint file is missing or outside evidence root")
        with path.open("rb") as handle:
            payload = pickle.load(handle)  # trusted, hash-bound local SDK artifact
        normalized = normalize_spin_result(np.asarray(payload), raw.shape[1])
        if not np.array_equal(normalized, raw):
            raise ValueError("SDK checkpoint rows differ from raw-task evidence")
        verified[str(path.relative_to(root))] = _sha256_file(path)
    return verified


def _load_phase_a(path: Path) -> dict[str, Any]:
    report = _read_json(path, "Phase A report")
    required = {
        "schema": "nqueens-n4-exact-calibration-v2",
        "remote_cim_tasks": 0,
        "n": 4,
        "bits": 16,
        "enumerated_states": 65_536,
        "legal_solutions": 2,
    }
    for key, value in required.items():
        if report.get(key) != value:
            raise ValueError(f"Phase A report mismatch for {key}")
    if (
        float(report.get("energy_identity_maximum_absolute_error", np.inf))
        > 1e-10
        or float(
            report.get("finite_difference_maximum_absolute_error", np.inf)
        )
        > 1e-5
    ):
        raise ValueError("Phase A numerical audit did not pass")
    model_path = path.parent / "model.pt"
    model_hash = _verify_hash(
        model_path,
        report.get("model_sha256"),
        "Phase A model",
    )
    model, _ = _load_model_artifact(model_path)
    if model.n != 4:
        raise ValueError("Phase A model is not N=4")
    from nqueens_cim.exact import (
        exact_boltzmann_distribution,
        exact_nll_gradient,
    )

    positives = enumerate_solutions(4)
    exact_result = exact_nll_gradient(model.to_binary_energy(), positives)
    states, probabilities = exact_boltzmann_distribution(model.to_binary_energy())
    legal = np.asarray([is_valid_board(state, 4) for state in states], dtype=bool)
    legal_mass = float(probabilities[legal].sum())
    conditional = probabilities[legal] / legal_mass
    conditional_tv = float(
        0.5
        * np.abs(conditional - np.full(len(conditional), 1.0 / len(conditional))).sum()
    )
    recomputed = {
        "final_nll": exact_result.nll,
        "model_probability_mass_on_legal_solutions": legal_mass,
        "conditional_legal_distribution_tv_from_uniform": conditional_tv,
    }
    for key, value in recomputed.items():
        if not np.isclose(float(report.get(key, np.nan)), value, atol=1e-12, rtol=1e-12):
            raise ValueError(f"Phase A model recomputation differs for {key}")
    source_hashes = _verify_source_hashes(
        report.get("source_sha256"),
        "Phase A",
    )
    return {
        "path": str(path),
        "sha256": _sha256_file(path),
        "model_path": str(model_path.resolve()),
        "model_sha256": model_hash,
        "source_sha256": source_hashes,
        "final_nll": float(report["final_nll"]),
        "legal_probability_mass": float(
            report["model_probability_mass_on_legal_solutions"]
        ),
        "conditional_legal_tv": float(
            report["conditional_legal_distribution_tv_from_uniform"]
        ),
        "energy_identity_max_error": float(
            report["energy_identity_maximum_absolute_error"]
        ),
        "finite_difference_max_error": float(
            report["finite_difference_maximum_absolute_error"]
        ),
    }


def _load_phase_b_software(
    path: Path,
    phase_a: dict[str, Any],
) -> dict[str, Any]:
    report = _read_json(path, "Phase B software report")
    if (
        report.get("schema") != "nqueens-n4-perturbation-calibration-v1"
        or report.get("remote_cim_tasks") != 0
        or report.get("n") != 4
        or report.get("enumerated_states") != 65_536
    ):
        raise ValueError("Phase B software report has the wrong experiment schema")
    model_path = Path(str(report.get("model_path", ""))).expanduser().resolve()
    model_hash = _verify_hash(
        model_path,
        report.get("model_sha256"),
        "Phase B software model",
    )
    if model_hash != phase_a["model_sha256"]:
        raise ValueError("Phase A and Phase B software use different N=4 models")
    distributions = path.parent / "distributions.npz"
    if not distributions.is_file():
        raise ValueError("Phase B software distribution artifact is missing")
    selected = report.get("selected_floating_configuration")
    recommended = report.get("recommended_formal_configuration")
    if not isinstance(selected, dict) or not isinstance(recommended, dict):
        raise ValueError("Phase B software report omits its selected configuration")
    if any(
        selected.get(key) != value
        for key, value in FROZEN_PHASE_B_SELECTED.items()
    ):
        raise ValueError("Phase B selected perturbation is not the frozen protocol")
    if any(
        recommended.get(key) != value
        for key, value in FROZEN_PHASE_B_RECOMMENDED.items()
    ):
        raise ValueError("Phase B recommendation is not the frozen protocol")
    with np.load(distributions, allow_pickle=False) as archive:
        required_arrays = {
            "exact_probabilities",
            "legal_mask",
            "exact_categorical_winners",
            f"floating_{selected.get('key')}",
        }
        if not required_arrays <= set(archive.files):
            raise ValueError("Phase B software distributions omit selected samples")
        exact = np.asarray(archive["exact_probabilities"], dtype=np.float64)
        legal_mask = np.asarray(archive["legal_mask"], dtype=bool)
        categorical_winners = np.asarray(
            archive["exact_categorical_winners"], dtype=np.int64
        )
        selected_winners = np.asarray(
            archive[f"floating_{selected['key']}"], dtype=np.int64
        )
        quantized_arrays = {
            name: np.asarray(archive[name], dtype=np.int64)
            for name in archive.files
            if name.startswith("quantized_")
        }
    if (
        exact.shape != (65_536,)
        or legal_mask.shape != (65_536,)
        or not np.isclose(exact.sum(), 1.0, atol=1e-12)
        or len(selected_winners) < 1
    ):
        raise ValueError("Phase B software exact distribution is malformed")
    calibration_model, _ = _load_model_artifact(model_path)
    from nqueens_cim.exact import exact_boltzmann_distribution

    states, recomputed_exact = exact_boltzmann_distribution(
        calibration_model.to_binary_energy(),
        temperature=float(report.get("temperature", 1.0)),
    )
    recomputed_legal = np.asarray(
        [is_valid_board(state, 4) for state in states], dtype=bool
    )
    if (
        not np.allclose(exact, recomputed_exact, atol=1e-14, rtol=1e-14)
        or not np.array_equal(legal_mask, recomputed_legal)
    ):
        raise ValueError("Phase B exact distribution differs from its N=4 model")
    from nqueens_cim.calibration import distribution_metrics

    selected_metrics = distribution_metrics(
        exact, selected_winners, legal_mask=legal_mask
    )
    baseline_metrics = distribution_metrics(
        exact, categorical_winners, legal_mask=legal_mask
    )
    for key in ("total_variation", "jensen_shannon", "empirical_legal_mass"):
        if not np.isclose(selected_metrics[key], float(selected[key]), atol=1e-12):
            raise ValueError(f"Phase B selected software metric changed for {key}")
    baseline = report.get("exact_categorical_sampling_floor")
    if not isinstance(baseline, dict):
        raise ValueError("Phase B software report omits its sampling floor")
    for key in ("total_variation", "jensen_shannon", "empirical_legal_mass"):
        if not np.isclose(baseline_metrics[key], float(baseline[key]), atol=1e-12):
            raise ValueError(f"Phase B categorical baseline changed for {key}")
    quantized_rows = report.get("quantized_exact_map_results")
    if not isinstance(quantized_rows, list):
        raise ValueError("Phase B software report omits quantized results")
    matching_quantized = [
        row
        for row in quantized_rows
        if isinstance(row, dict)
        and row.get("reference_spins") == recommended.get("reference_spins")
        and row.get("scale_ceiling") == recommended.get("scale_ceiling")
    ]
    quantized_key = (
        f"quantized_r{recommended.get('reference_spins')}_"
        f"c{recommended.get('scale_ceiling'):g}"
    )
    if len(matching_quantized) != 1 or quantized_key not in quantized_arrays:
        raise ValueError("Phase B recommended quantized configuration is absent")
    quantized_metrics = distribution_metrics(
        exact,
        quantized_arrays[quantized_key],
        legal_mask=legal_mask,
    )
    for key in ("total_variation", "jensen_shannon", "empirical_legal_mass"):
        if not np.isclose(
            quantized_metrics[key],
            float(matching_quantized[0][key]),
            atol=1e-12,
        ):
            raise ValueError(f"Phase B quantized metric changed for {key}")
    return {
        "path": str(path),
        "sha256": _sha256_file(path),
        "distributions_path": str(distributions.resolve()),
        "distributions_sha256": _sha256_file(distributions),
        "model_sha256": model_hash,
        "selected_floating_configuration": selected,
        "recommended_formal_configuration": recommended,
        "categorical_sampling_floor": baseline,
    }


def _load_phase_b_real(
    path: Path,
    phase_a: dict[str, Any],
    software: dict[str, Any],
) -> dict[str, Any]:
    report = _read_json(path, "Phase B real-CIM results")
    if (
        report.get("schema")
        != "nqueens-n4-real-cim-calibration-result-v1"
        or report.get("status") != "complete"
        or report.get("hardware_required") is not True
        or report.get("remote_tasks_used") != 4
        or report.get("exact_zero_to_nonzero") != 0
    ):
        raise ValueError("Phase B real-CIM calibration is incomplete or invalid")
    alignment = report.get("alignment", {})
    comparison = report.get("distribution_comparison", {})
    if (
        not isinstance(alignment, dict)
        or alignment.get("aligned_winners") != 104
        or alignment.get("winner_count") != 104
        or alignment.get("rate") != 1.0
        or not isinstance(comparison, dict)
        or comparison.get("winner_count") != 104
    ):
        raise ValueError("Phase B real-CIM winners are incomplete")
    evidence = report.get("evidence")
    if not isinstance(evidence, dict):
        raise ValueError("Phase B real-CIM results omit evidence")
    contract = report.get("contract")
    if not isinstance(contract, dict):
        raise ValueError("Phase B real-CIM results omit the reviewed contract")
    configuration = contract.get("configuration", {})
    sampler_configuration = configuration.get("sampler", {})
    recommended = software["recommended_formal_configuration"]
    expected_configuration = {
        "unary_scale": recommended.get("unary_scale"),
        "pairwise_scale": recommended.get("pairwise_scale"),
        "reference_spins": recommended.get("reference_spins"),
        "quantization_scale_ceiling": recommended.get("scale_ceiling"),
        "synchronization_penalty": recommended.get("synchronization_penalty"),
    }
    if not isinstance(sampler_configuration, dict):
        raise ValueError("Phase B real-CIM sampler configuration is malformed")
    for key, value in expected_configuration.items():
        if sampler_configuration.get(key) != value:
            raise ValueError(
                f"Phase B real-CIM configuration differs from software for {key}"
            )
    declared = {
        "model": ("model_path", "model_file_sha256"),
        "preflight": ("preflight_path", "preflight_sha256"),
        "winners": ("winners_path", "winners_sha256"),
        "distribution": ("distribution_path", "distribution_sha256"),
        "sampler diagnostics": (
            "sampler_diagnostics_path",
            "sampler_diagnostics_sha256",
        ),
    }
    artifact_hashes: dict[str, str] = {}
    for label, (path_key, hash_key) in declared.items():
        artifact = Path(str(evidence.get(path_key, ""))).expanduser().resolve()
        artifact_hashes[label] = _verify_hash(
            artifact,
            evidence.get(hash_key),
            f"Phase B real-CIM {label}",
        )
    if artifact_hashes["model"] != phase_a["model_sha256"]:
        raise ValueError("Phase A and Phase B real-CIM use different N=4 models")
    sampler_hashes = evidence.get("sampler_evidence_sha256")
    if not isinstance(sampler_hashes, dict) or not sampler_hashes:
        raise ValueError("Phase B real-CIM omits sampler evidence hashes")
    verified_sampler: dict[str, str] = {}
    for relative, expected in sampler_hashes.items():
        artifact = path.parent / str(relative)
        verified_sampler[str(relative)] = _verify_hash(
            artifact,
            expected,
            "Phase B sampler evidence",
        )
    source_hashes = _verify_source_hashes(
        evidence.get("source_sha256"),
        "Phase B real-CIM",
        legacy_commit=LEGACY_N4_SOURCE_COMMIT,
    )
    audit_module = _load_script_module(
        PROJECT_ROOT / "scripts" / "run_n4_real_cim_calibration.py",
        "nqueens_phase_b_real_audit",
    )
    model_path = Path(str(evidence["model_path"])).expanduser().resolve()
    model, _ = audit_module._load_n4_model(model_path)
    sampler = configuration["sampler"]
    budget = configuration["budget"]
    audit_args = argparse.Namespace(
        output=path.parent,
        model=model_path,
        reviewed_preflight=Path(str(evidence["preflight_path"])),
        run_id=configuration["run_id"],
        seed=configuration["seed"],
        temperature=configuration["temperature"],
        perturbations=configuration["perturbations"],
        reference_spins=sampler["reference_spins"],
        synchronization_penalty=sampler["synchronization_penalty"],
        unary_scale=sampler["unary_scale"],
        pairwise_scale=sampler["pairwise_scale"],
        quantization_scale_ceiling=sampler["quantization_scale_ceiling"],
        sample_number=sampler["sample_number"],
        maximum_remote_tasks=budget["maximum_remote_tasks"],
    )
    # This calibration was executed before later diagnostics-only sampler
    # changes.  Audit its immutable reviewed matrices and raw returns instead
    # of requiring the current source tree to reproduce historical metadata.
    preflight_path = Path(str(evidence["preflight_path"])).expanduser().resolve()
    preflight_payload = _read_json(preflight_path, "Phase B reviewed preflight")
    if (
        preflight_payload.get("schema")
        != "nqueens-n4-real-cim-calibration-preflight-v1"
        or preflight_payload.get("status") != "passed-no-remote-submission"
        or preflight_payload.get("remote_tasks_submitted") != 0
        or preflight_payload.get("contract") != contract
    ):
        raise ValueError("Phase B reviewed preflight contract changed")
    integer_artifact = preflight_payload.get("artifacts", {}).get(
        "integer_blocks"
    )
    if not isinstance(integer_artifact, dict):
        raise ValueError("Phase B preflight omits integer blocks")
    integer_path = Path(str(integer_artifact.get("path", ""))).expanduser().resolve()
    _verify_hash(
        integer_path,
        integer_artifact.get("file_sha256"),
        "Phase B reviewed integer blocks",
    )
    with np.load(integer_path, allow_pickle=False) as archive:
        if set(archive.files) != {"integer_blocks"}:
            raise ValueError("Phase B integer-block archive has unexpected arrays")
        blocks = np.asarray(archive["integer_blocks"])
    compiler = contract.get("compiler", {})
    if (
        not isinstance(compiler, dict)
        or blocks.dtype != np.int16
        or blocks.shape != (104, 20, 20)
        or integer_artifact.get("array_sha256")
        != _sha256_typed_array(blocks)
        or compiler.get("integer_blocks_sha256")
        != _sha256_typed_array(blocks)
    ):
        raise ValueError("Phase B reviewed integer blocks changed")
    compiled_contract = contract
    diagnostics = _read_json(
        Path(str(evidence["sampler_diagnostics_path"])),
        "Phase B sampler diagnostics",
    )
    block_records = audit_module._validate_runtime_evidence(
        diagnostics,
        compiled_contract,
        require_hardware=True,
    )
    sdk_checkpoint_hashes: dict[str, str] = {}
    for task in diagnostics["task_records"]:
        stem = (
            f"step_{int(task['step']):04d}_"
            f"task_{int(task['task_index']):04d}"
        )
        with np.load(
            path.parent / "raw_tasks" / f"{stem}.npz",
            allow_pickle=False,
        ) as archive:
            raw = np.asarray(archive["spins"])
        sdk_checkpoint_hashes.update(
            _verify_sdk_checkpoint_rows(path.parent, task, raw)
        )
    winners_path = Path(str(evidence["winners_path"])).expanduser().resolve()
    with np.load(winners_path, allow_pickle=False) as archive:
        if set(archive.files) != {"states", "source_perturbation_ids"}:
            raise ValueError("Phase B winner archive has unexpected arrays")
        raw_winners = np.asarray(archive["states"])
        raw_source_ids = np.asarray(archive["source_perturbation_ids"])
    if (
        raw_winners.dtype != np.int8
        or raw_winners.shape != (104, 16)
        or raw_source_ids.dtype != np.int64
        or not np.array_equal(raw_source_ids, np.arange(104))
    ):
        raise ValueError("Phase B winners do not cover perturbations 0..103")
    recomputed_winners = _recompute_blockwise_map_candidates(
        path.parent,
        diagnostics["task_records"],
        compiled_contract["compiler"]["tasks"],
        blocks,
        logical_spins=16,
        reference_spins=4,
        sample_number=int(sampler["sample_number"]),
        max_physical_spins=550,
    )
    if not np.array_equal(recomputed_winners, raw_winners):
        raise ValueError("Phase B winners.npz differs from raw-task integer MAP")
    recomputed_comparison, recomputed_arrays = (
        audit_module._distribution_comparison(
            model,
            raw_winners,
            temperature=audit_args.temperature,
        )
    )
    for key, value in recomputed_comparison.items():
        recorded = comparison.get(key)
        if isinstance(value, float):
            equal = isinstance(recorded, (int, float)) and np.isclose(
                value, float(recorded), atol=1e-12, rtol=1e-12
            )
        else:
            equal = recorded == value
        if not equal:
            raise ValueError(f"Phase B distribution metric changed for {key}")
    recomputed_records = audit_module._winner_records(
        model,
        raw_winners,
        recomputed_arrays,
        block_records,
    )
    if report.get("winners") != recomputed_records:
        raise ValueError("Phase B winner records differ after recomputation")
    distribution_path = Path(
        str(evidence["distribution_path"])
    ).expanduser().resolve()
    with np.load(distribution_path, allow_pickle=False) as archive:
        if set(archive.files) != set(recomputed_arrays):
            raise ValueError("Phase B distribution archive has unexpected arrays")
        for key, value in recomputed_arrays.items():
            recorded = np.asarray(archive[key])
            if np.issubdtype(value.dtype, np.floating):
                equal = np.allclose(recorded, value, atol=1e-14, rtol=1e-14)
            else:
                equal = np.array_equal(recorded, value)
            if not equal:
                raise ValueError(f"Phase B distribution array changed for {key}")
    return {
        "path": str(path),
        "sha256": _sha256_file(path),
        "remote_tasks": 4,
        "alignment_rate": 1.0,
        "distribution_comparison": comparison,
        "artifact_sha256": artifact_hashes,
        "sampler_evidence_sha256": verified_sampler,
        "sdk_checkpoint_sha256": sdk_checkpoint_hashes,
        "source_sha256": source_hashes,
    }


def _load_model_artifact(path: Path) -> tuple[BinaryBM, dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"model artifact is missing: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("model artifact must contain one mapping")
    n = int(payload.get("n", 0))
    model = BinaryBM(n)
    K = payload.get("K")
    B = payload.get("B")
    if (
        not isinstance(K, torch.Tensor)
        or not isinstance(B, torch.Tensor)
        or tuple(K.shape) != tuple(model.K.shape)
        or tuple(B.shape) != tuple(model.B.shape)
        or K.dtype != model.K.dtype
        or B.dtype != model.B.dtype
        or not bool(torch.isfinite(K).all())
        or not bool(torch.isfinite(B).all())
    ):
        raise ValueError("model artifact has invalid K/B tensors")
    with torch.no_grad():
        model.K.copy_(K)
        model.B.copy_(B)
    return model, payload


def _validate_training_task_records(
    root: Path,
    *,
    require_hardware: bool,
    allow_input_only: bool,
    completed_steps: int,
) -> dict[str, Any]:
    from cram4x4_cim.encoding import matrix_energy, spins_to_binary
    from cram4x4_cim.kaiwu_backend import validate_integer_matrix
    from cram9x9_cim.encoding import (
        decode_multi_reference_spins,
        multi_reference_alignment_mask,
    )

    record_paths = sorted((root / "task_records").glob("*.json"))
    ordinals: list[int] = []
    names: set[str] = set()
    hashes: dict[str, str] = {}
    retained_blocks = 0
    returned_row_counts: dict[int, int] = {}
    tasks_with_extra_returned_rows = 0
    extra_returned_rows = 0
    per_step_ids: dict[int, list[int]] = {}
    records_by_step_task: dict[tuple[int, int], dict[str, Any]] = {}
    selected_by_step: dict[int, dict[int, np.ndarray]] = {}
    for record_path in record_paths:
        record = _read_json(record_path, "training task record")
        stem = record_path.stem
        input_path = root / "inputs" / f"{stem}.npy"
        raw_path = root / "raw_tasks" / f"{stem}.npz"
        if not input_path.is_file() or not raw_path.is_file():
            raise ValueError(f"training task {stem} has incomplete evidence")
        packed = validate_integer_matrix(
            np.load(input_path, allow_pickle=False), max_spins=1000
        )
        with np.load(raw_path, allow_pickle=False) as archive:
            if set(archive.files) != {"spins"}:
                raise ValueError(f"training raw task {stem} has unexpected arrays")
            raw = np.asarray(archive["spins"])
        if (
            record.get("packed_matrix_sha256") != _sha256_array_bytes(packed)
            or record.get("raw_result_sha256") != _sha256_array_bytes(raw)
            or record.get("packed_shape") != list(packed.shape)
            or record.get("returned_shape") != list(raw.shape)
            # The formal request is 1000 rows.  The SDK occasionally returns
            # one additional row; retain and audit it because training used the
            # complete returned array.  Fewer rows would violate the request.
            or raw.shape[0] < 1000
            or packed.shape[0] > 1000
        ):
            raise ValueError(f"training task {stem} hash/shape evidence changed")
        returned_rows = int(raw.shape[0])
        returned_row_counts[returned_rows] = (
            returned_row_counts.get(returned_rows, 0) + 1
        )
        if returned_rows > 1000:
            tasks_with_extra_returned_rows += 1
            extra_returned_rows += returned_rows - 1000
        ordinal = record.get("remote_task_ordinal")
        after = record.get("remote_tasks_used_after_submission")
        name = record.get("task_name")
        step = record.get("step")
        task_index = record.get("task_index")
        if (
            not isinstance(ordinal, int)
            or after != ordinal + 1
            or not isinstance(name, str)
            or name in names
            or not isinstance(step, int)
            or not isinstance(task_index, int)
            or (step, task_index) in records_by_step_task
        ):
            raise ValueError(f"training task {stem} has invalid provenance")
        ordinals.append(ordinal)
        names.add(name)
        records_by_step_task[(step, task_index)] = record
        backend = record.get("backend_record")
        if require_hardware:
            if (
                not isinstance(backend, dict)
                or backend.get("source") != "kaiwu.cim.CIMOptimizer.solve"
                or backend.get("task_name") != name
                or backend.get("matrix_sha256")
                != record.get("packed_matrix_sha256")
                or backend.get("result_sha256")
                != record.get("raw_result_sha256")
                or backend.get("returned_shape") != list(raw.shape)
                or backend.get("requested_device_profile") != "spqc-1000"
            ):
                raise ValueError(f"training task {stem} lacks real-CIM evidence")
            hashes.update(_verify_sdk_checkpoint_rows(root, record, raw))
        perturbation_ids = record.get("perturbation_ids")
        blocks = record.get("blocks")
        if (
            not isinstance(perturbation_ids, list)
            or not isinstance(blocks, list)
            or len(blocks) != len(perturbation_ids)
        ):
            raise ValueError(f"training task {stem} omits retained block winners")
        for block, perturbation_id in zip(blocks, perturbation_ids, strict=True):
            if (
                not isinstance(block, dict)
                or block.get("perturbation_id") != perturbation_id
                or block.get("selected_reference_aligned") is not True
                or block.get("selected_binary_state") is None
                or block.get("exact_zero_to_nonzero") != 0
                or block.get("returned_rows") != returned_rows
            ):
                raise ValueError(f"training task {stem} has invalid block evidence")
        if len(perturbation_ids) < 1 or packed.shape[0] % len(perturbation_ids):
            raise ValueError(f"training task {stem} has an invalid block layout")
        block_width = packed.shape[0] // len(perturbation_ids)
        if block_width != 68 or raw.shape[1] != packed.shape[0]:
            raise ValueError(f"training task {stem} is not packed as N=8 blocks")
        for block_index, block in enumerate(blocks):
            start = block_index * block_width
            stop = start + block_width
            integer = np.asarray(packed[start:stop, start:stop])
            candidates = np.asarray(raw[:, start:stop])
            unique_candidates, inverse = np.unique(
                candidates, axis=0, return_inverse=True
            )
            unique_energies = np.asarray(
                matrix_energy(unique_candidates, integer), dtype=np.float64
            )
            energies = unique_energies[inverse]
            selected_row = int(np.flatnonzero(energies == energies.min())[0])
            physical = candidates[selected_row]
            aligned = bool(multi_reference_alignment_mask(physical, 4))
            if not aligned:
                raise ValueError(f"training task {stem} selected unaligned references")
            decoded = spins_to_binary(
                decode_multi_reference_spins(physical, 4)
            )
            if (
                block.get("integer_matrix_sha256")
                != _sha256_array_bytes(integer)
                or block.get("selected_row_index") != selected_row
                or block.get("selected_integer_energy")
                != float(energies[selected_row])
                or block.get("selected_binary_state")
                != decoded.astype(int).tolist()
            ):
                raise ValueError(
                    f"training task {stem} winner differs after MAP recomputation"
                )
            selected_for_step = selected_by_step.setdefault(step, {})
            perturbation_id = int(block["perturbation_id"])
            if perturbation_id in selected_for_step:
                raise ValueError("training perturbation has duplicate winners")
            selected_for_step[perturbation_id] = decoded.astype(np.int8)
        per_step_ids.setdefault(step, []).extend(
            int(value) for value in perturbation_ids
        )
        retained_blocks += len(blocks)
        hashes[str(input_path.relative_to(root))] = _sha256_file(input_path)
        hashes[str(raw_path.relative_to(root))] = _sha256_file(raw_path)
        hashes[str(record_path.relative_to(root))] = _sha256_file(record_path)
    if sorted(ordinals) != list(range(len(record_paths))):
        raise ValueError("training task ordinals are not unique and continuous")
    schedules = sorted((root / "submission_schedules").glob("*.json"))
    for schedule in schedules:
        schedule_payload = _read_json(schedule, "training submission schedule")
        step = schedule_payload.get("step")
        order = schedule_payload.get("order")
        tasks = schedule_payload.get("tasks")
        if (
            not isinstance(step, int)
            or not isinstance(order, list)
            or sorted(order) != list(range(104))
            or not isinstance(tasks, list)
            or len(tasks) != 8
        ):
            raise ValueError("training submission schedule is malformed")
        if step >= completed_steps:
            if not allow_input_only or step != completed_steps:
                raise ValueError("training has an uncommitted future schedule")
            hashes[str(schedule.relative_to(root))] = _sha256_file(schedule)
            continue
        for task_index, task in enumerate(tasks):
            record = records_by_step_task.get((step, task_index))
            if not isinstance(task, dict) or record is None:
                raise ValueError("training schedule has no matching task record")
            for key in (
                "task_name",
                "perturbation_ids",
                "packed_shape",
                "packed_matrix_sha256",
            ):
                if task.get(key) != record.get(key):
                    raise ValueError(f"training schedule differs for {key}")
        hashes[str(schedule.relative_to(root))] = _sha256_file(schedule)
    input_only = 0
    for input_path in sorted((root / "inputs").glob("*.npy")):
        relative = str(input_path.relative_to(root))
        if relative not in hashes:
            if not allow_input_only:
                raise ValueError("formal training contains input-only task evidence")
            np.load(input_path, allow_pickle=False)
            hashes[relative] = _sha256_file(input_path)
            input_only += 1
    for raw_path in sorted((root / "raw_tasks").glob("*.npz")):
        if str(raw_path.relative_to(root)) not in hashes:
            raise ValueError("training contains an unbound raw task artifact")
    for step, ids in per_step_ids.items():
        if sorted(ids) != list(range(104)):
            raise ValueError(
                f"training step {step} does not cover perturbations 0..103 exactly"
            )
    if set(per_step_ids) != set(range(completed_steps)):
        raise ValueError("training task evidence does not cover accepted step numbers")
    recomputed_winners: dict[int, np.ndarray] = {}
    for step in range(completed_steps):
        selected = selected_by_step.get(step, {})
        if sorted(selected) != list(range(104)):
            raise ValueError(f"training step {step} has incomplete raw MAP winners")
        recomputed_winners[step] = np.stack(
            [selected[index] for index in range(104)]
        )
    return {
        "records": len(record_paths),
        "schedules": len(schedules),
        "retained_blocks": retained_blocks,
        "input_only_tasks": input_only,
        "requested_rows_per_task": 1000,
        "returned_row_counts": {
            str(rows): count for rows, count in sorted(returned_row_counts.items())
        },
        "tasks_with_extra_returned_rows": tasks_with_extra_returned_rows,
        "extra_returned_rows": extra_returned_rows,
        "artifact_sha256": hashes,
        "_recomputed_winners_by_step": recomputed_winners,
        "_records_by_step_task": records_by_step_task,
    }


def _nested_equal(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(
            _nested_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _nested_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return left.dtype == right.dtype and np.array_equal(left, right)
    return left == right


def _audit_training_replay(
    root: Path,
    positives: np.ndarray,
    history: list[dict[str, Any]],
    winners_by_step: dict[int, np.ndarray],
    records_by_step_task: dict[tuple[int, int], dict[str, Any]],
    sampler_configuration: dict[str, Any],
    run_id: str,
    reviewed_initial_blocks: np.ndarray | None,
) -> dict[str, Any]:
    """Replay Adam from initial.pt using only raw-task reconstructed negatives."""

    from nqueens_cim.energy import sufficient_statistics
    from nqueens_cim.evaluation import (
        conflict_components,
        empirical_diversity,
        mode_coverage,
    )
    from nqueens_cim.training import binary_pseudolikelihood_nll
    from nqueens_cim.sampling import BinaryCIMSampler
    from cram4x4_cim.kaiwu_backend import pack_blocks

    initial = torch.load(
        root / "checkpoints" / "initial.pt",
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(initial, dict) or initial.get("step") != -1:
        raise ValueError("training initial checkpoint is malformed")
    config = initial.get("config")
    if not isinstance(config, dict):
        raise ValueError("training initial checkpoint omits config")
    model = BinaryBM(8)
    with torch.no_grad():
        model.K.copy_(initial["K"])
        model.B.copy_(initial["B"])
    optimizer = torch.optim.Adam(
        model.parameters(), learning_rate := float(config["learning_rate"])
    )
    if learning_rate <= 0:
        raise ValueError("training replay learning rate is invalid")
    optimizer.load_state_dict(initial["optimizer"])
    sampler_signature = initial.get("sampler_signature")
    if not isinstance(sampler_signature, dict):
        raise ValueError("training initial checkpoint omits sampler signature")
    expected_signature = {
        "reference_spins": sampler_configuration["reference_spins"],
        "synchronization_penalty": sampler_configuration[
            "synchronization_penalty"
        ],
        "unary_scale": sampler_configuration["unary_scale"],
        "pairwise_scale": sampler_configuration["pairwise_scale"],
        "quantization_scale_ceiling": sampler_configuration[
            "quantization_scale_ceiling"
        ],
        "sample_number": sampler_configuration["sample_number"],
        "max_physical_spins": 1000,
        "requested_device_profile": "spqc-1000",
        "task_mode": "sampling",
        "candidate_policy": "blockwise_map",
        "task_prefix": run_id,
        "maximum_remote_tasks": 160,
        "backend_type": "KaiwuBackend",
    }
    for key, value in expected_signature.items():
        if sampler_signature.get(key) != value:
            raise ValueError(f"training sampler signature differs for {key}")
    compile_sampler = BinaryCIMSampler(
        backend=object(),  # type: ignore[arg-type]
        evidence_dir=root,
        task_prefix=run_id,
        reference_spins=int(sampler_configuration["reference_spins"]),
        synchronization_penalty=float(
            sampler_configuration["synchronization_penalty"]
        ),
        unary_scale=float(sampler_configuration["unary_scale"]),
        pairwise_scale=float(sampler_configuration["pairwise_scale"]),
        quantization_scale_ceiling=float(
            sampler_configuration["quantization_scale_ceiling"]
        ),
        sample_number=int(sampler_configuration["sample_number"]),
        max_physical_spins=1000,
        requested_device_profile="spqc-1000",
        task_mode="sampling",
        candidate_policy="blockwise_map",
        maximum_remote_tasks=160,
    )
    rng = np.random.default_rng()
    rng.bit_generator.state = initial["rng_state"]
    pairs = model.pairs.T.detach().cpu().numpy()
    positive_pair, positive_unary = sufficient_statistics(positives, pairs)
    temperature = float(config["temperature"])
    l2 = float(config["l2"])
    gradient_clip = float(config["gradient_clip"])
    parameter_clip = float(config["parameter_clip"])

    def close(recorded: object, expected: float, name: str, step: int) -> None:
        if not isinstance(recorded, (int, float)) or not np.isclose(
            float(recorded), expected, atol=1e-10, rtol=1e-10
        ):
            raise ValueError(f"training history step {step} differs for {name}")

    previous_elapsed = 0.0
    for step, metric in enumerate(history):
        negatives = winners_by_step[step]
        compiled_blocks, compiled_metadata, logical_spins = (
            compile_sampler._compile_blocks(
            model.to_binary_energy(),
            perturbations=104,
            temperature=temperature,
            rng=rng,
            )
        )
        if logical_spins != 64 or any(
            block.shape != (68, 68) for block in compiled_blocks
        ):
            raise ValueError("training replay compiled the wrong block geometry")
        if (
            step == 0
            and reviewed_initial_blocks is not None
            and not np.array_equal(
                np.stack(compiled_blocks), reviewed_initial_blocks
            )
        ):
            raise ValueError(
                "training step 0 differs from reviewed preflight matrices"
            )
        order = np.asarray(rng.permutation(104), dtype=np.int64)
        expected_tasks: list[dict[str, Any]] = []
        for shard, start in enumerate(range(0, 104, 14)):
            ids = order[start : start + 14]
            packed, _ = pack_blocks(
                [compiled_blocks[int(index)] for index in ids],
                max_spins=1000,
            )
            packed_hash = _sha256_array_bytes(packed)
            expected_tasks.append(
                {
                    "shard": shard,
                    "perturbation_ids": ids.tolist(),
                    "task_name": (
                        f"{run_id}_s{step:04d}_p{shard:04d}_"
                        f"{packed_hash[:12]}"
                    ),
                    "packed_matrix_sha256": packed_hash,
                    "packed_shape": list(packed.shape),
                }
            )
            recorded_input = np.load(
                root / "inputs" / f"step_{step:04d}_task_{shard:04d}.npy",
                allow_pickle=False,
            )
            if not np.array_equal(recorded_input, packed):
                raise ValueError(
                    f"training step {step} input differs from RNG/model replay"
                )
        schedule = _read_json(
            root / "submission_schedules" / f"step_{step:04d}.json",
            "training replay schedule",
        )
        expected_schedule = {
            "step": step,
            "perturbations": 104,
            "blocks_per_task": 14,
            "order": order.tolist(),
            "tasks": expected_tasks,
        }
        if schedule != expected_schedule:
            raise ValueError(f"training step {step} schedule differs after RNG replay")
        sampler_metric = metric.get("sampler")
        disk_records = [records_by_step_task[(step, index)] for index in range(8)]
        expected_sampler_metrics = {
            "evidence": "real-cim",
            "hardware_generated": True,
            "candidate_policy": "blockwise_map",
            "nqueens_oracle_filtering": False,
            "post_cim_gibbs_sweeps": 0,
            "post_cim_local_moves": 0,
            "perturbations": 104,
            "retained_states": 104,
            "tasks": 8,
            "remote_tasks_used": (step + 1) * 8,
            "maximum_remote_tasks": 160,
            # Audit what the SDK actually returned.  The formal request was
            # 1000 rows, but a small number of real tasks contain one extra
            # row; those rows were retained by training and must be replayed.
            "returned_rows_per_task": [
                int(record["returned_shape"][0]) for record in disk_records
            ],
            "logical_spins_per_block": 64,
            "reference_spins_per_block": 4,
            "physical_spins_per_block": 68,
            "blocks_per_task": 14,
            "max_physical_spins": 1000,
            "quantization_scale_ceiling": float(
                sampler_configuration["quantization_scale_ceiling"]
            ),
            "common_quantization_scale": float(
                compiled_metadata[0]["common_step_scale"]
            ),
            "integer_minimum": min(
                int(item["integer_minimum"]) for item in compiled_metadata
            ),
            "integer_maximum": max(
                int(item["integer_maximum"]) for item in compiled_metadata
            ),
            "total_nonzero_coefficients": sum(
                int(item["nonzero_coefficients"]) for item in compiled_metadata
            ),
            "total_nonzero_to_zero": sum(
                int(item["nonzero_to_zero"]) for item in compiled_metadata
            ),
            "exact_zero_to_nonzero": sum(
                int(item["exact_zero_to_nonzero"]) for item in compiled_metadata
            ),
            "minimum_unary_perturbation_survival_rate": min(
                float(item["unary_reference_perturbation_survival_rate"])
                for item in compiled_metadata
            ),
            "mean_unary_perturbation_survival_rate": float(
                np.mean(
                    [
                        item["unary_reference_perturbation_survival_rate"]
                        for item in compiled_metadata
                    ]
                )
            ),
            "minimum_pairwise_perturbation_survival_rate": min(
                float(item["pairwise_perturbation_survival_rate"])
                for item in compiled_metadata
            ),
            "mean_pairwise_perturbation_survival_rate": float(
                np.mean(
                    [
                        item["pairwise_perturbation_survival_rate"]
                        for item in compiled_metadata
                    ]
                )
            ),
            "learned_K_nonzero_before_quantization": int(
                compiled_metadata[0]["learned_K_nonzero_before_quantization"]
            ),
            "learned_K_nonzero_after_quantization": int(
                compiled_metadata[0]["learned_K_nonzero_after_quantization"]
            ),
            "learned_K_survival_rate": float(
                compiled_metadata[0]["learned_K_survival_rate"]
            ),
            "unary_scale": float(sampler_configuration["unary_scale"]),
            "pairwise_scale": float(sampler_configuration["pairwise_scale"]),
            "pre_registered_schedule_path": str(
                (
                    root
                    / "submission_schedules"
                    / f"step_{step:04d}.json"
                ).resolve()
            ),
            "task_records": disk_records,
        }
        if (
            not isinstance(sampler_metric, dict)
            or any(
                sampler_metric.get(key) != value
                for key, value in expected_sampler_metrics.items()
            )
        ):
            raise ValueError(f"training history step {step} sampler evidence changed")
        total_nonzero = expected_sampler_metrics["total_nonzero_coefficients"]
        expected_nonzero_rate = (
            expected_sampler_metrics["total_nonzero_to_zero"] / total_nonzero
            if total_nonzero
            else 0.0
        )
        close(
            sampler_metric.get("total_nonzero_to_zero_rate"),
            float(expected_nonzero_rate),
            "sampler.total_nonzero_to_zero_rate",
            step,
        )
        recovery_counts = [
            sampler_metric.get("fresh_submissions"),
            sampler_metric.get("complete_cache_reuses"),
            sampler_metric.get("input_only_recoveries"),
        ]
        if (
            any(not isinstance(value, int) or value < 0 for value in recovery_counts)
            or sum(recovery_counts) != 8
        ):
            raise ValueError(f"training history step {step} recovery counts changed")
        energy_before = model.to_binary_energy()
        negative_pair, negative_unary = sufficient_statistics(negatives, pairs)
        positive_energy = float(
            np.asarray(energy_before.evaluate(positives)).mean()
        )
        negative_energy = float(
            np.asarray(energy_before.evaluate(negatives)).mean()
        )
        pair_gradient = (positive_pair - negative_pair) / temperature
        unary_gradient = (positive_unary - negative_unary) / temperature
        optimizer.zero_grad(set_to_none=True)
        model.K.grad = torch.as_tensor(pair_gradient, dtype=model.K.dtype)
        model.B.grad = torch.as_tensor(unary_gradient, dtype=model.B.dtype)
        if l2:
            model.K.grad.add_(model.K.detach(), alpha=l2)
            model.B.grad.add_(model.B.detach(), alpha=l2)
        gradient_norm = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        )
        nll_before = binary_pseudolikelihood_nll(
            energy_before, positives, temperature=temperature
        )
        optimizer.step()
        with torch.no_grad():
            model.K.clamp_(-parameter_clip, parameter_clip)
            model.B.clamp_(-parameter_clip, parameter_clip)
        energy_after = model.to_binary_energy()
        nll_after = binary_pseudolikelihood_nll(
            energy_after, positives, temperature=temperature
        )
        unique = len(np.unique(negatives, axis=0))
        valid = np.asarray([is_valid_board(board, 8) for board in negatives])
        conflict_data = conflict_components(negatives, 8)
        conflicts = np.asarray(conflict_data["total_attack_pairs"])
        diversity = empirical_diversity(negatives)
        coverage = mode_coverage(positives, negatives, n=8)
        queen_counts = negatives.sum(axis=1)
        expected_metrics = {
            "positive_samples": float(len(positives)),
            "negative_samples": 104.0,
            "negative_unique_states": float(unique),
            "negative_unique_ratio": float(unique / 104),
            "positive_mean_energy_before_update": positive_energy,
            "negative_mean_energy_before_update": negative_energy,
            "energy_gap_positive_minus_negative_before_update": (
                positive_energy - negative_energy
            ),
            "positive_pseudolikelihood_nll_before_update": nll_before,
            "positive_pseudolikelihood_nll_after_update": nll_after,
            "unary_moment_mae": float(
                np.mean(np.abs(positive_unary - negative_unary))
            ),
            "pair_moment_mae": float(
                np.mean(np.abs(positive_pair - negative_pair))
            ),
            "gradient_norm_before_clip": gradient_norm,
            "parameter_norm_after_update": float(
                np.sqrt(
                    torch.sum(model.K.detach() ** 2).item()
                    + torch.sum(model.B.detach() ** 2).item()
                )
            ),
            "K_norm_after_update": float(
                torch.linalg.vector_norm(model.K.detach()).cpu()
            ),
            "B_norm_after_update": float(
                torch.linalg.vector_norm(model.B.detach()).cpu()
            ),
            "maximum_absolute_K_after_update": float(model.K.abs().max()),
            "maximum_absolute_B_after_update": float(model.B.abs().max()),
            "negative_valid_rate_reporting_only": float(valid.mean()),
            "negative_valid_count_reporting_only": float(valid.sum()),
            "negative_mean_queen_count": float(queen_counts.mean()),
            "negative_minimum_queen_count": float(queen_counts.min()),
            "negative_maximum_queen_count": float(queen_counts.max()),
            "negative_mean_attack_pairs": float(conflicts.mean()),
            "negative_minimum_attack_pairs": float(conflicts.min()),
            "negative_maximum_attack_pairs": float(conflicts.max()),
            "negative_mean_row_attack_pairs": float(
                np.asarray(conflict_data["row_attack_pairs"]).mean()
            ),
            "negative_minimum_row_attack_pairs": float(
                np.asarray(conflict_data["row_attack_pairs"]).min()
            ),
            "negative_maximum_row_attack_pairs": float(
                np.asarray(conflict_data["row_attack_pairs"]).max()
            ),
            "negative_mean_column_attack_pairs": float(
                np.asarray(conflict_data["column_attack_pairs"]).mean()
            ),
            "negative_minimum_column_attack_pairs": float(
                np.asarray(conflict_data["column_attack_pairs"]).min()
            ),
            "negative_maximum_column_attack_pairs": float(
                np.asarray(conflict_data["column_attack_pairs"]).max()
            ),
            "negative_mean_descending_diagonal_attack_pairs": float(
                np.asarray(
                    conflict_data["descending_diagonal_attack_pairs"]
                ).mean()
            ),
            "negative_minimum_descending_diagonal_attack_pairs": float(
                np.asarray(
                    conflict_data["descending_diagonal_attack_pairs"]
                ).min()
            ),
            "negative_maximum_descending_diagonal_attack_pairs": float(
                np.asarray(
                    conflict_data["descending_diagonal_attack_pairs"]
                ).max()
            ),
            "negative_mean_ascending_diagonal_attack_pairs": float(
                np.asarray(
                    conflict_data["ascending_diagonal_attack_pairs"]
                ).mean()
            ),
            "negative_minimum_ascending_diagonal_attack_pairs": float(
                np.asarray(
                    conflict_data["ascending_diagonal_attack_pairs"]
                ).min()
            ),
            "negative_maximum_ascending_diagonal_attack_pairs": float(
                np.asarray(
                    conflict_data["ascending_diagonal_attack_pairs"]
                ).max()
            ),
            "negative_duplicate_rate": float(diversity["duplicate_rate"]),
            "negative_entropy_nats": float(diversity["entropy_nats"]),
            "negative_inverse_simpson": float(diversity["inverse_simpson"]),
            "negative_maximum_state_frequency": float(
                diversity["maximum_state_frequency"]
            ),
            "negative_covered_labelled_modes": float(
                coverage["covered_labelled_modes"]
            ),
            "negative_labelled_mode_coverage_rate": float(
                coverage["labelled_mode_coverage_rate"]
            ),
            "negative_covered_fundamental_classes": float(
                coverage["covered_fundamental_classes"]
            ),
            "negative_fundamental_class_coverage_rate": float(
                coverage["fundamental_class_coverage_rate"]
            ),
            "negative_other_count_reporting_only": float(
                coverage["other_count"]
            ),
            "remote_tasks_used": float((step + 1) * 8),
        }
        for key, value in expected_metrics.items():
            close(metric.get(key), value, key, step)
        checkpoint = torch.load(
            root / "checkpoints" / f"step_{step:04d}.pt",
            map_location="cpu",
            weights_only=True,
        )
        elapsed = metric.get("elapsed_seconds")
        if (
            not isinstance(elapsed, (int, float))
            or not np.isfinite(elapsed)
            or float(elapsed) < previous_elapsed
            or checkpoint.get("seconds") != elapsed
        ):
            raise ValueError(f"training history step {step} elapsed time is invalid")
        previous_elapsed = float(elapsed)
        if (
            not isinstance(checkpoint, dict)
            or not torch.equal(checkpoint["K"], model.K.detach())
            or not torch.equal(checkpoint["B"], model.B.detach())
            or not _nested_equal(checkpoint["optimizer"], optimizer.state_dict())
            or not _nested_equal(
                checkpoint.get("rng_state"), rng.bit_generator.state
            )
            or checkpoint.get("history") != history[: step + 1]
        ):
            raise ValueError(f"training checkpoint step {step} differs after replay")
    return {
        "steps_replayed": len(history),
        "negative_winners_recomputed": len(history) * 104,
        "optimizer_replayed": True,
    }


def _load_training(
    root: Path,
    *,
    allow_incomplete: bool,
    formal_sampler_configuration: dict[str, Any],
) -> tuple[dict[str, Any], BinaryBM, list[dict[str, Any]]]:
    if not root.is_dir():
        raise ValueError(f"training directory is missing: {root}")
    manifest_path = root / "run_manifest.json"
    progress_path = root / "progress.json"
    metrics_path = root / "metrics.json"
    manifest = _read_json(manifest_path, "training manifest")
    progress = _read_json(progress_path, "training progress")
    configuration = manifest.get("configuration")
    if not isinstance(configuration, dict) or configuration.get("n") != 8:
        raise ValueError("training manifest is not an N=8 run")
    training_config = configuration.get("training", {})
    sampler_config = configuration.get("sampler", {})
    budget = configuration.get("budget", {})
    tracking = configuration.get("tracking", {})
    if not all(
        isinstance(value, dict)
        for value in (training_config, sampler_config, budget, tracking)
    ):
        raise ValueError("training manifest configuration is malformed")
    frozen_sections = (
        (training_config, FROZEN_TRAINING_CONFIGURATION, "training"),
        (sampler_config, FROZEN_SAMPLER_CONFIGURATION, "sampler"),
        (budget, FROZEN_BUDGET_CONFIGURATION, "budget"),
        (tracking, FROZEN_TRACKING_CONFIGURATION, "tracking"),
    )
    for actual, expected, section in frozen_sections:
        for key, value in expected.items():
            if actual.get(key) != value:
                raise ValueError(
                    f"N=8 {section} configuration is not frozen for {key}"
                )
    if manifest.get("run_id") != FROZEN_TRAIN_RUN_ID:
        raise ValueError("training manifest run id is not the frozen formal run")
    expected_sampler = {
        "unary_scale": formal_sampler_configuration.get("unary_scale"),
        "pairwise_scale": formal_sampler_configuration.get("pairwise_scale"),
        "reference_spins": formal_sampler_configuration.get("reference_spins"),
        "synchronization_penalty": formal_sampler_configuration.get(
            "synchronization_penalty"
        ),
        "quantization_scale_ceiling": formal_sampler_configuration.get(
            "scale_ceiling"
        ),
    }
    for key, value in expected_sampler.items():
        if sampler_config.get(key) != value:
            raise ValueError(
                f"N=8 training configuration differs from Phase B for {key}"
            )
    configured_steps = int(training_config.get("steps", 0))
    completed_steps = int(progress.get("completed_steps", 0))
    remote_tasks = int(progress.get("remote_tasks_used", 0))
    complete = bool(
        progress.get("status") == "complete"
        and completed_steps == configured_steps
    )
    if not allow_incomplete and (
        not complete
        or configured_steps != 20
        or completed_steps != 20
        or training_config.get("perturbations_per_step") != 104
        or budget.get("tasks_per_step") != 8
        or budget.get("planned_tasks") != 160
        or sampler_config.get("sample_number") != 1000
        or remote_tasks != 160
        or manifest.get("schema") != "nqueens-real-cim-training-v2"
    ):
        raise ValueError("formal N=8 training evidence is incomplete")
    if completed_steps < 0 or configured_steps < 1 or completed_steps > configured_steps:
        raise ValueError("training progress step counts are invalid")

    data_path = Path(str(manifest.get("data", ""))).expanduser().resolve()
    data_hash = _verify_hash(
        data_path,
        manifest.get("data_sha256"),
        "training dataset",
    )
    with np.load(data_path, allow_pickle=False) as archive:
        if set(archive.files) != {"n", "solutions"}:
            raise ValueError("training dataset archive has unexpected arrays")
        dataset_n = int(np.asarray(archive["n"]).item())
        solutions = np.asarray(archive["solutions"], dtype=np.int8)
    expected_solutions = enumerate_solutions(8)
    if (
        dataset_n != 8
        or not np.array_equal(solutions, expected_solutions)
        or manifest.get("positive_solutions") != 92
        or manifest.get("positive_solutions_sha256")
        != _sha256_typed_array(solutions)
    ):
        raise ValueError("training data is not the complete labelled N=8 set")
    source_hashes = _verify_source_hashes(
        manifest.get("source_sha256"),
        "training",
    )
    reviewed = manifest.get("reviewed_preflight")
    reviewed_initial_blocks: np.ndarray | None = None
    if not isinstance(reviewed, dict):
        if not allow_incomplete:
            raise ValueError("formal training omits reviewed preflight evidence")
        reviewed_summary: dict[str, Any] | None = None
    else:
        plan_path = Path(str(reviewed.get("path", ""))).expanduser().resolve()
        plan_hash = _verify_hash(
            plan_path,
            reviewed.get("preflight_sha256"),
            "training preflight",
        )
        integer_path = Path(
            str(reviewed.get("integer_blocks_path", ""))
        ).expanduser().resolve()
        integer_hash = _verify_hash(
            integer_path,
            reviewed.get("integer_blocks_file_sha256"),
            "training preflight matrices",
        )
        with np.load(integer_path, allow_pickle=False) as archive:
            if set(archive.files) != {"integer_blocks"}:
                raise ValueError(
                    "training preflight matrix archive has unexpected arrays"
                )
            reviewed_initial_blocks = np.asarray(archive["integer_blocks"])
        reviewed_array_hash = _sha256_typed_array(reviewed_initial_blocks)
        plan_payload = _read_json(plan_path, "training preflight")
        if (
            plan_payload.get("status") != "passed-no-remote-submission"
            or plan_payload.get("remote_tasks_submitted") != 0
            or plan_payload.get("configuration") != configuration
            or reviewed_initial_blocks.dtype != np.int16
            or reviewed_initial_blocks.shape != (104, 68, 68)
            or reviewed.get("integer_blocks_array_sha256")
            != reviewed_array_hash
            or plan_payload.get("integer_blocks_sha256")
            != reviewed_array_hash
            or Path(
                str(plan_payload.get("integer_blocks_path", ""))
            ).expanduser().resolve()
            != integer_path
            or plan_payload.get("integer_blocks_file_sha256") != integer_hash
        ):
            raise ValueError("training preflight is not bound to the manifest")
        reviewed_summary = {
            "path": str(plan_path),
            "sha256": plan_hash,
            "integer_blocks_path": str(integer_path),
            "integer_blocks_sha256": integer_hash,
            "integer_blocks_array_sha256": reviewed_array_hash,
        }

    model_path = root / "model.pt" if complete else root / "checkpoints" / "latest.pt"
    model, model_payload = _load_model_artifact(model_path)
    if model.n != 8:
        raise ValueError("training checkpoint is not N=8")
    expected_step = completed_steps - 1
    if int(model_payload.get("step", -2)) != expected_step:
        raise ValueError("training checkpoint does not match progress.json")
    saved_config = model_payload.get("config")
    metadata = model_payload.get("metadata")
    if not isinstance(saved_config, dict) or not isinstance(metadata, dict):
        raise ValueError("training checkpoint omits config/metadata provenance")
    for key, value in saved_config.items():
        if training_config.get(key) != value:
            raise ValueError(f"checkpoint config differs from manifest for {key}")
    if (
        Path(str(metadata.get("manifest", ""))).expanduser().resolve()
        != manifest_path.resolve()
        or metadata.get("run_id") != manifest.get("run_id")
        or metadata.get("data_sha256") != data_hash
        or metadata.get("reviewed_preflight_sha256")
        != (reviewed_summary or {}).get("sha256")
    ):
        raise ValueError("training checkpoint metadata differs from its manifest")
    history = model_payload.get("history")
    if (
        not isinstance(history, list)
        or len(history) != completed_steps
        or any(not isinstance(item, dict) for item in history)
        or [item.get("step") for item in history]
        != list(range(completed_steps))
    ):
        raise ValueError("training checkpoint history is incomplete")
    checkpoint_dir = root / "checkpoints"
    initial_path = checkpoint_dir / "initial.pt"
    latest_path = checkpoint_dir / "latest.pt"
    if not initial_path.is_file() or not latest_path.is_file():
        raise ValueError("training initial/latest checkpoints are missing")
    initial_payload = torch.load(
        initial_path,
        map_location="cpu",
        weights_only=True,
    )
    if (
        not isinstance(initial_payload, dict)
        or initial_payload.get("n") != 8
        or initial_payload.get("step") != -1
        or initial_payload.get("history") != []
        or initial_payload.get("config") != saved_config
        or initial_payload.get("metadata") != metadata
        or not isinstance(initial_payload.get("K"), torch.Tensor)
        or not isinstance(initial_payload.get("B"), torch.Tensor)
        or torch.count_nonzero(initial_payload["K"]).item() != 0
        or torch.count_nonzero(initial_payload["B"]).item() != 0
        or not isinstance(initial_payload.get("optimizer"), dict)
        or initial_payload["optimizer"].get("state") != {}
        or not _nested_equal(
            initial_payload.get("rng_state"),
            np.random.default_rng(20261209).bit_generator.state,
        )
    ):
        raise ValueError(
            "formal training initial model/Adam/RNG state is not frozen"
        )
    checkpoint_hashes = {
        "checkpoints/initial.pt": _sha256_file(initial_path),
        "checkpoints/latest.pt": _sha256_file(latest_path),
    }
    step_paths = sorted(checkpoint_dir.glob("step_*.pt"))
    if len(step_paths) != completed_steps:
        raise ValueError("training per-step checkpoint count is incomplete")
    for expected_step, checkpoint_path in enumerate(step_paths):
        saved = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        if (
            not isinstance(saved, dict)
            or saved.get("step") != expected_step
            or not isinstance(saved.get("history"), list)
            or len(saved["history"]) != expected_step + 1
            or saved.get("config") != saved_config
            or saved.get("metadata") != metadata
        ):
            raise ValueError(f"training checkpoint step {expected_step} is invalid")
        checkpoint_hashes[
            str(checkpoint_path.relative_to(root))
        ] = _sha256_file(checkpoint_path)
    latest_payload = torch.load(latest_path, map_location="cpu", weights_only=True)
    if (
        not isinstance(latest_payload, dict)
        or latest_payload.get("step") != expected_step
        or latest_payload.get("history") != history
        or not torch.equal(latest_payload["K"], model_payload["K"])
        or not torch.equal(latest_payload["B"], model_payload["B"])
    ):
        raise ValueError("training latest checkpoint differs from selected model")
    if complete:
        metrics = _read_json(metrics_path, "training metrics")
        if (
            metrics.get("status") != "complete"
            or metrics.get("steps") != completed_steps
            or metrics.get("history") != history
            or metrics.get("remote_tasks_used") != remote_tasks
        ):
            raise ValueError("training metrics differ from the final checkpoint")
        metrics_hash: str | None = _sha256_file(metrics_path)
    else:
        metrics_hash = _sha256_file(metrics_path) if metrics_path.is_file() else None
    task_evidence = _validate_training_task_records(
        root,
        require_hardware=True,
        allow_input_only=allow_incomplete,
        completed_steps=completed_steps,
    )
    winners_by_step = task_evidence.pop("_recomputed_winners_by_step")
    records_by_step_task = task_evidence.pop("_records_by_step_task")
    if task_evidence["records"] != remote_tasks:
        raise ValueError("training task records do not match the remote task counter")
    if (
        task_evidence["records"] != completed_steps * 8
        or task_evidence["retained_blocks"] != completed_steps * 104
        or task_evidence["schedules"]
        not in ({completed_steps} if not allow_incomplete else {completed_steps, completed_steps + 1})
    ):
        raise ValueError("training evidence does not contain 8 tasks/104 winners per round")
    if not allow_incomplete and (
        task_evidence["records"] != 160
        or task_evidence["schedules"] != 20
        or task_evidence["retained_blocks"] != 20 * 104
    ):
        raise ValueError("formal training lacks 160 tasks or 20 schedules")
    if history:
        replay_audit = _audit_training_replay(
            root,
            solutions,
            history,
            winners_by_step,
            records_by_step_task,
            sampler_config,
            str(manifest.get("run_id", "")),
            reviewed_initial_blocks,
        )
    else:
        replay_audit = {
            "steps_replayed": 0,
            "negative_winners_recomputed": 0,
            "optimizer_replayed": True,
        }
    formal_protocol_complete = bool(
        complete
        and manifest.get("schema") == "nqueens-real-cim-training-v2"
        and configured_steps == 20
        and completed_steps == 20
        and training_config.get("perturbations_per_step") == 104
        and budget.get("tasks_per_step") == 8
        and budget.get("planned_tasks") == 160
        and sampler_config.get("sample_number") == 1000
        and remote_tasks == 160
        and task_evidence["records"] == 160
        and task_evidence["schedules"] == 20
        and task_evidence["retained_blocks"] == 20 * 104
        and task_evidence["input_only_tasks"] == 0
        and reviewed_summary is not None
    )
    return (
        {
            "path": str(root),
            "status": (
                "complete"
                if formal_protocol_complete
                else ("nonformal-complete" if complete else "in-progress")
            ),
            "formal_protocol_complete": formal_protocol_complete,
            "manifest_sha256": _sha256_file(manifest_path),
            "progress_sha256": _sha256_file(progress_path),
            "metrics_sha256": metrics_hash,
            "model_path": str(model_path.resolve()),
            "model_sha256": _sha256_file(model_path),
            "data_path": str(data_path),
            "data_sha256": data_hash,
            "source_sha256": source_hashes,
            "reviewed_preflight": reviewed_summary,
            "configured_steps": configured_steps,
            "completed_steps": completed_steps,
            "remote_tasks_used": remote_tasks,
            "task_evidence": task_evidence,
            "checkpoint_sha256": checkpoint_hashes,
            "training_replay": replay_audit,
            "final_metrics": history[-1] if history else None,
        },
        model,
        history,
    )


def _load_inference(
    root: Path,
    *,
    allow_incomplete: bool,
    model: BinaryBM,
    training: dict[str, Any],
) -> tuple[dict[str, Any] | None, np.ndarray | None]:
    results_path = root / "results.json"
    if not results_path.is_file():
        if allow_incomplete:
            return (
                {
                    "path": str(root),
                    "status": "not-yet-complete",
                    "reason": "results.json is absent",
                },
                None,
            )
        raise ValueError(f"formal inference results are missing: {results_path}")
    results = _read_json(results_path, "inference results")
    if (
        results.get("schema")
        != "nqueens-n8-zero-perturbation-real-cim-inference-v1"
        or results.get("status") != "complete"
        or results.get("remote_tasks_used") != 8
    ):
        if allow_incomplete:
            return (
                {
                    "path": str(root),
                    "status": "not-yet-complete",
                    "reason": "results.json is not a completed stage-E result",
                },
                None,
            )
        raise ValueError("formal inference result has the wrong schema/status")
    evidence = results.get("evidence")
    selection = results.get("selection")
    summary = results.get("summary")
    if not all(isinstance(item, dict) for item in (evidence, selection, summary)):
        raise ValueError("inference results contain malformed evidence")
    assert isinstance(evidence, dict)
    assert isinstance(selection, dict)
    assert isinstance(summary, dict)
    if (
        evidence.get("checkpoint_sha256") != training["model_sha256"]
        or evidence.get("training_manifest_sha256")
        != training["manifest_sha256"]
        or selection.get("nqueens_oracle_used") is not False
        or summary.get("nqueens_oracle_used_for_selection") is not False
        or summary.get("replicas") != 104
        or summary.get("candidate_count") != 104
    ):
        raise ValueError("inference result is not bound to the reviewed model/policy")
    declared = {
        "checkpoint": ("checkpoint", "checkpoint_sha256"),
        "training manifest": (
            "training_manifest",
            "training_manifest_sha256",
        ),
        "preflight": ("preflight", "preflight_sha256"),
        "candidates": ("candidates_path", "candidates_sha256"),
        "sampler diagnostics": (
            "sampler_diagnostics_path",
            "sampler_diagnostics_sha256",
        ),
    }
    verified: dict[str, str] = {}
    for label, (path_key, hash_key) in declared.items():
        artifact = Path(str(evidence.get(path_key, ""))).expanduser().resolve()
        verified[label] = _verify_hash(
            artifact,
            evidence.get(hash_key),
            f"inference {label}",
        )
    if (
        Path(str(evidence["checkpoint"])).expanduser().resolve()
        != Path(training["model_path"])
        or Path(str(evidence["training_manifest"])).expanduser().resolve()
        != Path(training["path"]) / "run_manifest.json"
    ):
        raise ValueError("inference evidence points to another training run")
    sampler_hashes = evidence.get("sampler_evidence_sha256")
    if not isinstance(sampler_hashes, dict) or not sampler_hashes:
        raise ValueError("inference results omit sampler evidence hashes")
    verified_sampler: dict[str, str] = {}
    for relative, expected in sampler_hashes.items():
        artifact = root / str(relative)
        verified_sampler[str(relative)] = _verify_hash(
            artifact,
            expected,
            "inference sampler evidence",
        )
    source_hashes = _verify_source_hashes(
        evidence.get("source_sha256"),
        "inference",
    )
    candidates_path = Path(str(evidence["candidates_path"]))
    with np.load(candidates_path, allow_pickle=False) as archive:
        expected_arrays = {
            "states",
            "source_perturbation_ids",
            "float_energies",
            "valid_reporting_only",
        }
        if set(archive.files) != expected_arrays:
            raise ValueError("inference candidate archive has unexpected arrays")
        raw_winners = np.asarray(archive["states"])
        raw_source_ids = np.asarray(archive["source_perturbation_ids"])
        winners = raw_winners.astype(np.int8, copy=False)
        source_ids = raw_source_ids.astype(np.int64, copy=False)
        raw_recorded_energies = np.asarray(archive["float_energies"])
        raw_recorded_valid = np.asarray(archive["valid_reporting_only"])
        recorded_energies = raw_recorded_energies.astype(np.float64, copy=False)
        recorded_valid = raw_recorded_valid.astype(bool, copy=False)
    if (
        winners.shape != (104, 64)
        or raw_winners.dtype != np.int8
        or raw_source_ids.dtype != np.int64
        or raw_recorded_energies.dtype != np.float64
        or raw_recorded_energies.shape != (104,)
        or raw_recorded_valid.dtype != np.bool_
        or raw_recorded_valid.shape != (104,)
        or not np.array_equal(raw_winners, winners)
        or not np.array_equal(raw_source_ids, source_ids)
        or np.any((winners != 0) & (winners != 1))
        or not np.array_equal(source_ids, np.arange(104))
    ):
        raise ValueError("inference candidates are incomplete")
    energies = np.asarray(
        model.to_binary_energy().evaluate(winners), dtype=np.float64
    )
    valid = np.asarray([is_valid_board(board, 8) for board in winners])
    selected = int(np.flatnonzero(energies == energies.min())[0])
    if (
        not np.array_equal(energies, recorded_energies)
        or not np.array_equal(valid, recorded_valid)
        or selection.get("selected_index") != selected
        or selection.get("selected_float_energy") != float(energies[selected])
        or selection.get("selected_state") != winners[selected].astype(int).tolist()
        or selection.get("selected_valid_reporting_only")
        is not bool(valid[selected])
    ):
        raise ValueError("inference selection differs after offline recomputation")
    preflight_contract = evidence.get("preflight_contract")
    if not isinstance(preflight_contract, dict):
        raise ValueError("inference evidence omits its preflight contract")
    contract = preflight_contract.get("compiler", {})
    from nqueens_cim.inference import model_parameter_sha256

    if (
        preflight_contract.get("schema")
        != "nqueens-n8-stage-e-reviewed-contract-v1"
        or preflight_contract.get("run_id") != FROZEN_INFERENCE_RUN_ID
        or preflight_contract.get("checkpoint_step") != 19
        or preflight_contract.get("model_parameter_sha256")
        != model_parameter_sha256(model)
        or
        preflight_contract.get("checkpoint_sha256")
        != training["model_sha256"]
        or preflight_contract.get("training_manifest_sha256")
        != training["manifest_sha256"]
        or preflight_contract.get("training_progress_sha256")
        != training["progress_sha256"]
        or preflight_contract.get("training_metrics_sha256")
        != training["metrics_sha256"]
    ):
        raise ValueError("inference preflight is not bound to training evidence")
    if (
        not isinstance(contract, dict)
        or contract.get("replicas") != 104
        or contract.get("planned_remote_tasks") != 8
        or contract.get("sample_number") != 1000
        or contract.get("unary_scale") != 0.0
        or contract.get("pairwise_scale") != 0.0
        or contract.get("exact_zero_to_nonzero") != 0
    ):
        raise ValueError("inference preflight contract is not the reviewed stage E")
    preflight_path = Path(str(evidence["preflight"])).expanduser().resolve()
    preflight_payload = _read_json(preflight_path, "inference preflight")
    if (
        preflight_payload.get("status") != "passed-no-remote-submission"
        or preflight_payload.get("remote_tasks_submitted") != 0
        or preflight_payload.get("contract") != preflight_contract
    ):
        raise ValueError("inference preflight is not bound to results.json")
    artifacts = preflight_payload.get("artifacts")
    if not isinstance(artifacts, dict) or not isinstance(
        artifacts.get("integer_blocks"), dict
    ):
        raise ValueError("inference preflight omits integer-block evidence")
    integer_artifact = artifacts["integer_blocks"]
    integer_path = Path(str(integer_artifact.get("path", ""))).expanduser().resolve()
    _verify_hash(
        integer_path,
        integer_artifact.get("sha256"),
        "inference integer blocks",
    )
    with np.load(integer_path, allow_pickle=False) as archive:
        if set(archive.files) != {"integer_blocks"}:
            raise ValueError("inference integer-block archive has unexpected arrays")
        integer_blocks = np.asarray(archive["integer_blocks"])
    if (
        integer_blocks.dtype != np.int16
        or integer_blocks.shape != (104, 68, 68)
        or integer_artifact.get("array_sha256")
        != _sha256_array_bytes(integer_blocks)
        or integer_artifact.get("array_sha256")
        != contract.get("integer_blocks_sha256")
    ):
        raise ValueError("inference integer-block evidence changed")
    from nqueens_cim.inference import compile_zero_perturbation_contract
    from nqueens_cim.sampling import BinaryCIMSampler

    compile_sampler = BinaryCIMSampler(
        backend=object(),  # type: ignore[arg-type]
        evidence_dir=root,
        task_prefix=FROZEN_INFERENCE_RUN_ID,
        reference_spins=4,
        synchronization_penalty=1.984375,
        unary_scale=0.0,
        pairwise_scale=0.0,
        quantization_scale_ceiling=128.0,
        sample_number=1000,
        max_physical_spins=1000,
        requested_device_profile="spqc-1000",
        task_mode="sampling",
        candidate_policy="blockwise_map",
        maximum_remote_tasks=8,
    )
    recompiled_contract, recompiled_blocks = (
        compile_zero_perturbation_contract(
            model.to_binary_energy(),
            compile_sampler,
            replicas=104,
            seed=20261209,
            step=0,
        )
    )
    if contract != recompiled_contract or not np.array_equal(
        integer_blocks, recompiled_blocks
    ):
        raise ValueError(
            "inference matrices differ from the final trained model"
        )
    diagnostics_path = Path(str(evidence["sampler_diagnostics_path"]))
    diagnostics = _read_json(diagnostics_path, "inference sampler diagnostics")
    from nqueens_cim.inference import validate_sampler_against_contract

    validate_sampler_against_contract(
        diagnostics,
        contract,
        require_hardware=True,
    )
    recomputed_candidates = _recompute_blockwise_map_candidates(
        root,
        diagnostics["task_records"],
        contract["tasks"],
        integer_blocks,
        logical_spins=64,
        reference_spins=4,
        sample_number=1000,
        max_physical_spins=1000,
    )
    if not np.array_equal(recomputed_candidates, winners):
        raise ValueError("inference candidates differ from raw-task integer MAP")
    checkpoint_evidence: dict[str, str] = {}
    for task in diagnostics["task_records"]:
        stem = (
            f"step_{int(task['step']):04d}_"
            f"task_{int(task['task_index']):04d}"
        )
        with np.load(root / "raw_tasks" / f"{stem}.npz", allow_pickle=False) as archive:
            raw = np.asarray(archive["spins"])
        checkpoint_evidence.update(_verify_sdk_checkpoint_rows(root, task, raw))
    if (
        not checkpoint_evidence
        or any(
            verified_sampler.get(relative) != digest
            for relative, digest in checkpoint_evidence.items()
        )
    ):
        raise ValueError("inference SDK checkpoints are absent from hashed evidence")
    return (
        {
            "path": str(root),
            "status": "complete",
            "formal_protocol_complete": True,
            "results_sha256": _sha256_file(results_path),
            "artifact_sha256": verified,
            "sampler_evidence_sha256": verified_sampler,
            "source_sha256": source_hashes,
            "selected_index": selected,
            "selected_energy": float(energies[selected]),
            "selected_valid_reporting_only": bool(valid[selected]),
            "valid_candidate_count_reporting_only": int(valid.sum()),
            "valid_candidate_rate_reporting_only": float(valid.mean()),
        },
        winners,
    )


def _evaluate(
    model: BinaryBM,
    winners: np.ndarray | None,
    *,
    allow_incomplete: bool,
) -> dict[str, Any]:
    # Delayed import keeps the report CLI usable while evaluation.py is built
    # concurrently and ensures its absence is a formal-mode hard failure.
    try:
        from nqueens_cim.evaluation import (
            evaluate_nqueens,
            pair_structure_metrics,
        )
    except ImportError as error:
        if not allow_incomplete:
            raise ValueError("nqueens_cim.evaluation is required") from error
        return {"status": "unavailable", "reason": str(error)}
    energy = model.to_binary_energy()
    if winners is None:
        return {
            "status": "structure-only-progress",
            "n": model.n,
            "structure": pair_structure_metrics(energy, n=model.n),
        }
    result = evaluate_nqueens(
        energy,
        enumerate_solutions(model.n),
        winners,
        temperature=1.0,
    )
    if result.get("schema") != "nqueens-offline-evaluation-v1":
        raise ValueError("offline evaluation returned the wrong schema")
    return result


def _pyplot(output: Path):
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def _save_figure(figure: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    figure.savefig(
        temporary,
        format="png",
        dpi=160,
        bbox_inches="tight",
        facecolor="white",
    )
    temporary.replace(path)


def _series(history: list[dict[str, Any]], key: str) -> np.ndarray:
    values: list[float] = []
    for row in history:
        value = row.get(key)
        values.append(float(value) if isinstance(value, (int, float)) else np.nan)
    return np.asarray(values, dtype=np.float64)


def _plot_training_curves(
    history: list[dict[str, Any]],
    path: Path,
) -> None:
    plt = _pyplot(path.parent)
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    steps = np.asarray([int(row["step"]) + 1 for row in history], dtype=int)

    def plot_if_present(axis: Any, key: str, label: str) -> None:
        values = _series(history, key)
        finite = np.isfinite(values)
        if finite.any():
            axis.plot(steps[finite], values[finite], marker="o", label=label)

    plot_if_present(
        axes[0, 0],
        "positive_mean_energy_before_update",
        "positive mean energy",
    )
    plot_if_present(
        axes[0, 0],
        "negative_mean_energy_before_update",
        "negative mean energy",
    )
    axes[0, 0].set_title("Energy during training")

    plot_if_present(axes[0, 1], "unary_moment_mae", "unary moment MAE")
    plot_if_present(axes[0, 1], "pair_moment_mae", "pair moment MAE")
    axes[0, 1].set_title("Moment matching")

    plot_if_present(
        axes[1, 0],
        "positive_pseudolikelihood_nll_after_update",
        "positive pseudolikelihood NLL",
    )
    plot_if_present(
        axes[1, 0],
        "energy_gap_positive_minus_negative_before_update",
        "positive - negative energy",
    )
    axes[1, 0].set_title("Model objectives")

    plot_if_present(
        axes[1, 1],
        "negative_valid_rate_reporting_only",
        "negative valid rate (report only)",
    )
    plot_if_present(
        axes[1, 1],
        "negative_unique_ratio",
        "negative unique ratio",
    )
    axes[1, 1].set_title("Negative-sample diagnostics")

    for axis in axes.ravel():
        axis.set_xlabel("training round")
        axis.grid(alpha=0.25)
        if axis.lines:
            axis.legend(fontsize=8)
        else:
            axis.text(
                0.5,
                0.5,
                "metric not yet available",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
    _save_figure(figure, path)
    plt.close(figure)


def _plot_pair_structure(model: BinaryBM, path: Path) -> None:
    plt = _pyplot(path.parent)
    energy = model.to_binary_energy()
    pairs = np.asarray(energy.pairs, dtype=np.int64)
    mask = attack_pair_mask(model.n)
    attacking = mask[pairs[:, 0], pairs[:, 1]]
    attack_values = energy.pair_costs[attacking]
    nonattack_values = energy.pair_costs[~attacking]
    figure, axis = plt.subplots(figsize=(8.5, 5), constrained_layout=True)
    axis.hist(
        nonattack_values,
        bins=35,
        alpha=0.65,
        density=True,
        label=f"nonattacking pairs (n={len(nonattack_values)})",
        color="#4C78A8",
    )
    axis.hist(
        attack_values,
        bins=35,
        alpha=0.65,
        density=True,
        label=f"attacking pairs (n={len(attack_values)})",
        color="#E45756",
    )
    axis.axvline(float(attack_values.mean()), color="#B22222", linestyle="--")
    axis.axvline(float(nonattack_values.mean()), color="#1F4E79", linestyle="--")
    axis.set_title("Learned pair energy: attacking vs nonattacking squares")
    axis.set_xlabel("learned K coefficient")
    axis.set_ylabel("density")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    _save_figure(figure, path)
    plt.close(figure)


def _plot_winner_histogram(evaluation: dict[str, Any], path: Path) -> None:
    plt = _pyplot(path.parent)
    if evaluation.get("schema") != "nqueens-offline-evaluation-v1":
        figure, axis = plt.subplots(figsize=(13, 5), constrained_layout=True)
        axis.axis("off")
        axis.text(
            0.5,
            0.5,
            "Winner histogram unavailable: zero-perturbation inference is incomplete",
            ha="center",
            va="center",
            fontsize=12,
            transform=axis.transAxes,
        )
        axis.set_title("92 legal modes + other (not yet available)")
        _save_figure(figure, path)
        plt.close(figure)
        return
    histogram = evaluation.get("histogram_92_plus_other", {})
    counts = np.asarray(histogram.get("counts", []), dtype=np.int64)
    if counts.shape != (93,):
        raise ValueError("formal evaluation does not contain 93 winner bins")
    figure, axis = plt.subplots(figsize=(13, 5), constrained_layout=True)
    positions = np.arange(93)
    colors = np.full(93, "#4C78A8", dtype=object)
    colors[-1] = "#E45756"
    axis.bar(positions, counts, color=colors, width=0.9)
    axis.set_xticks([0, 14, 29, 44, 59, 74, 91, 92])
    axis.set_xticklabels(["1", "15", "30", "45", "60", "75", "92", "other"])
    axis.set_title("Zero-perturbation CIM winners: 92 legal modes + other")
    axis.set_xlabel("labelled N=8 solution mode")
    axis.set_ylabel("winner count")
    axis.grid(axis="y", alpha=0.2)
    _save_figure(figure, path)
    plt.close(figure)


def _numeric_metrics(row: dict[str, Any] | None) -> dict[str, float | int]:
    if not isinstance(row, dict):
        return {}
    return {
        key: value
        for key, value in row.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def _format_number(value: object, digits: int = 6) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _build_markdown(summary: dict[str, Any]) -> str:
    phase_a = summary["phase_a"]
    software = summary["phase_b_software"]
    real = summary["phase_b_real_cim"]
    training = summary["training"]
    inference = summary["inference"]
    evaluation = summary["evaluation"]
    final = training.get("final_metrics") or {}
    final_sampler = training.get("final_sampler_metrics") or {}
    lines = [
        "# N-Queens CRAM + CIM experiment report",
        "",
        f"Report status: **{summary['status']}**.",
        "",
    ]
    if summary["status"] != "complete":
        lines.extend(
            [
                "> This is an explicitly incomplete progress report. It must not be "
                "used as the formal experiment conclusion.",
                "",
            ]
        )
    lines.extend(
        [
            "## 1. Evidence chain",
            "",
            "| Stage | Artifact | SHA-256 |",
            "|---|---|---|",
            f"| Phase A | `{phase_a['path']}` | `{phase_a['sha256']}` |",
            f"| Phase B software | `{software['path']}` | `{software['sha256']}` |",
            f"| Phase B real CIM | `{real['path']}` | `{real['sha256']}` |",
            f"| N=8 training model | `{training['model_path']}` | "
            f"`{training['model_sha256']}` |",
            "",
            "## 2. Phase A: exact N=4 validation",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Final exact NLL | {_format_number(phase_a['final_nll'])} |",
            f"| Legal probability mass | {_format_number(phase_a['legal_probability_mass'])} |",
            f"| Conditional legal TV | {_format_number(phase_a['conditional_legal_tv'])} |",
            f"| Energy identity max error | {_format_number(phase_a['energy_identity_max_error'])} |",
            f"| Finite-difference max error | {_format_number(phase_a['finite_difference_max_error'])} |",
            "",
            "## 3. Phase B: perturbation calibration",
            "",
            "Software-selected factor configuration:",
            "",
            f"- `{json.dumps(software['selected_floating_configuration'], ensure_ascii=False)}`",
            "",
            "Real-CIM distribution check:",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Hardware tasks | {real['remote_tasks']} |",
            f"| Reference alignment | {_format_number(real['alignment_rate'])} |",
            f"| Full-distribution TV | {_format_number(real['distribution_comparison'].get('full_distribution_tv'))} |",
            f"| Full-distribution JS (nats) | {_format_number(real['distribution_comparison'].get('full_distribution_js_nats'))} |",
            f"| Empirical legal mass | {_format_number(real['distribution_comparison'].get('empirical_legal_probability_mass'))} |",
            "",
            "## 4. N=8 real-CIM training",
            "",
            f"Training status: **{training['status']}**, "
            f"{training['completed_steps']}/{training['configured_steps']} rounds, "
            f"{training['remote_tasks_used']} recorded real-CIM tasks.",
            "",
            "| Final-round metric | Value |",
            "|---|---:|",
            f"| Positive mean energy | {_format_number(final.get('positive_mean_energy_before_update'))} |",
            f"| Negative mean energy | {_format_number(final.get('negative_mean_energy_before_update'))} |",
            f"| Unary moment MAE | {_format_number(final.get('unary_moment_mae'))} |",
            f"| Pair moment MAE | {_format_number(final.get('pair_moment_mae'))} |",
            f"| Pseudolikelihood NLL | {_format_number(final.get('positive_pseudolikelihood_nll_after_update'))} |",
            f"| K norm / B norm | {_format_number(final.get('K_norm_after_update'))} / {_format_number(final.get('B_norm_after_update'))} |",
            f"| Negative valid rate (report only) | {_format_number(final.get('negative_valid_rate_reporting_only'))} |",
            f"| Negative duplicate rate | {_format_number(final.get('negative_duplicate_rate'))} |",
            f"| Negative entropy / inverse-Simpson | {_format_number(final.get('negative_entropy_nats'))} / {_format_number(final.get('negative_inverse_simpson'))} |",
            f"| Labelled / fundamental modes covered | {_format_number(final.get('negative_covered_labelled_modes'))}/92 / {_format_number(final.get('negative_covered_fundamental_classes'))}/12 |",
            f"| Mean row / column attack pairs | {_format_number(final.get('negative_mean_row_attack_pairs'))} / {_format_number(final.get('negative_mean_column_attack_pairs'))} |",
            f"| Mean descending / ascending diagonal attack pairs | {_format_number(final.get('negative_mean_descending_diagonal_attack_pairs'))} / {_format_number(final.get('negative_mean_ascending_diagonal_attack_pairs'))} |",
            f"| Quantized integer range | [{_format_number(final_sampler.get('integer_minimum'))}, {_format_number(final_sampler.get('integer_maximum'))}] |",
            f"| Nonzero-to-zero rate | {_format_number(final_sampler.get('total_nonzero_to_zero_rate'))} |",
            f"| Learned-K survival rate | {_format_number(final_sampler.get('learned_K_survival_rate'))} |",
            f"| SDK returned-row counts | `{json.dumps(training.get('task_evidence', {}).get('returned_row_counts', {}), ensure_ascii=False)}` |",
            f"| Tasks/rows above requested 1000 | {_format_number(training.get('task_evidence', {}).get('tasks_with_extra_returned_rows'))} / {_format_number(training.get('task_evidence', {}).get('extra_returned_rows'))} |",
            "",
            "![Training curves](training_curves.png)",
            "",
            "![Learned pair structure](K_attack_vs_nonattack.png)",
            "",
            "## 5. Zero-perturbation inference",
            "",
        ]
    )
    if inference and inference.get("status") == "complete":
        lines.extend(
            [
                "Inference used 104 zero-perturbation replicas in 8 real-CIM "
                "tasks. Integer MAP was selected within each block, followed by "
                "stable first-minimum reranking under the original floating CRAM "
                "energy. N-Queens validity was reporting-only.",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| Selected float energy | {_format_number(inference['selected_energy'])} |",
                f"| Selected board valid (report only) | {_format_number(inference['selected_valid_reporting_only'])} |",
                f"| Valid candidates (report only) | {inference['valid_candidate_count_reporting_only']}/104 |",
                "",
            ]
        )
    else:
        reason = inference.get("reason") if inference else "not available"
        lines.extend([f"Inference is not complete: {reason}.", ""])
    structure = evaluation.get("structure", {})
    attack_K = structure.get("attack_K", {})
    nonattack_K = structure.get("nonattack_K", {})
    winner_statistics = evaluation.get("winner_statistics", {})
    correlation = evaluation.get("energy_conflict_spearman", {})
    coverage = evaluation.get("mode_coverage", {})
    conditional = evaluation.get("conditional_legal_distribution", {})
    conflict = evaluation.get("conflicts", {}).get("summary", {})
    lines.extend(
        [
            "## 6. Offline evaluation",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Attack/nonattack K mean gap | {_format_number(structure.get('attack_mean_minus_nonattack_mean'))} |",
            f"| Attack-vs-nonattack AUROC | {_format_number(structure.get('attack_vs_nonattack_auroc'))} |",
            f"| Attack K mean / median / std | {_format_number(attack_K.get('mean'))} / {_format_number(attack_K.get('median'))} / {_format_number(attack_K.get('std'))} |",
            f"| Nonattack K mean / median / std | {_format_number(nonattack_K.get('mean'))} / {_format_number(nonattack_K.get('median'))} / {_format_number(nonattack_K.get('std'))} |",
            f"| Energy-conflict Spearman | {_format_number(correlation.get('value'))} |",
            f"| Unique winner states / rate | {_format_number(winner_statistics.get('unique_state_count'))} / {_format_number(winner_statistics.get('unique_rate'))} |",
            f"| Duplicate rate | {_format_number(winner_statistics.get('duplicate_rate'))} |",
            f"| Winner entropy / inverse-Simpson | {_format_number(winner_statistics.get('entropy_nats'))} / {_format_number(winner_statistics.get('inverse_simpson'))} |",
            f"| Labelled modes covered | {_format_number(coverage.get('covered_labelled_modes'))}/92 |",
            f"| Fundamental classes covered | {_format_number(coverage.get('covered_fundamental_classes'))}/12 |",
            f"| Conditional legal TV | {_format_number(conditional.get('tv_from_uniform'))} |",
            f"| Conditional legal JS | {_format_number(conditional.get('js_from_uniform_nats'))} |",
            f"| KL(uniform‖model) / KL(model‖uniform) | {_format_number(conditional.get('kl_uniform_to_model_nats'))} / {_format_number(conditional.get('kl_model_to_uniform_nats'))} |",
            f"| Conditional entropy / inverse-Simpson | {_format_number(conditional.get('entropy_nats'))} / {_format_number(conditional.get('inverse_simpson'))} |",
            f"| Mean row attack pairs | {_format_number(conflict.get('row_attack_pairs', {}).get('mean') if isinstance(conflict.get('row_attack_pairs'), dict) else None)} |",
            f"| Mean column attack pairs | {_format_number(conflict.get('column_attack_pairs', {}).get('mean') if isinstance(conflict.get('column_attack_pairs'), dict) else None)} |",
            f"| Mean descending/ascending diagonal pairs | {_format_number(conflict.get('descending_diagonal_attack_pairs', {}).get('mean') if isinstance(conflict.get('descending_diagonal_attack_pairs'), dict) else None)} / {_format_number(conflict.get('ascending_diagonal_attack_pairs', {}).get('mean') if isinstance(conflict.get('ascending_diagonal_attack_pairs'), dict) else None)} |",
            f"| Mean total attack pairs / queen-count error | {_format_number(conflict.get('total_attack_pairs', {}).get('mean') if isinstance(conflict.get('total_attack_pairs'), dict) else None)} / {_format_number(conflict.get('queen_count_error', {}).get('mean') if isinstance(conflict.get('queen_count_error'), dict) else None)} |",
            f"| Winner mean explicit conflict | {_format_number(conflict.get('explicit_conflict_score', {}).get('mean') if isinstance(conflict.get('explicit_conflict_score'), dict) else None)} |",
            "",
            "![Winner histogram](winner_93class.png)",
            "",
            "## 7. Selection-policy audit",
            "",
            "All legality, conflict and mode labels in this report were computed "
            "after CIM winners and the final floating-energy winner had already "
            "been fixed. They did not participate in sampling or selection.",
            "",
        ]
    )
    return "\n".join(lines)


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    phase_a_path = args.phase_a_report.expanduser().resolve()
    software_path = args.phase_b_software_report.expanduser().resolve()
    real_path = args.phase_b_real_results.expanduser().resolve()
    training_root = args.training_dir.expanduser().resolve()
    inference_root = args.inference_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()

    phase_a = _load_phase_a(phase_a_path)
    software = _load_phase_b_software(software_path, phase_a)
    real = _load_phase_b_real(real_path, phase_a, software)
    training, model, history = _load_training(
        training_root,
        allow_incomplete=args.allow_incomplete,
        formal_sampler_configuration=software[
            "recommended_formal_configuration"
        ],
    )
    inference, winners = _load_inference(
        inference_root,
        allow_incomplete=args.allow_incomplete,
        model=model,
        training=training,
    )
    evaluation = _evaluate(
        model,
        winners,
        allow_incomplete=args.allow_incomplete,
    )
    complete = bool(
        training["formal_protocol_complete"] is True
        and inference is not None
        and inference.get("status") == "complete"
        and inference.get("formal_protocol_complete") is True
        and evaluation.get("schema") == "nqueens-offline-evaluation-v1"
    )
    if not args.allow_incomplete and not complete:
        raise ValueError("formal report cannot be generated from incomplete evidence")

    output.mkdir(parents=True, exist_ok=True)
    training_plot = output / "training_curves.png"
    structure_plot = output / "K_attack_vs_nonattack.png"
    winner_plot = output / "winner_93class.png"
    _plot_training_curves(history, training_plot)
    _plot_pair_structure(model, structure_plot)
    _plot_winner_histogram(evaluation, winner_plot)

    raw_final = training.get("final_metrics")
    summary: dict[str, Any] = {
        "schema": "nqueens-cim-experiment-summary-v1",
        "status": "complete" if complete else "incomplete-progress",
        "allow_incomplete": bool(args.allow_incomplete),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "phase_a": phase_a,
        "phase_b_software": software,
        "phase_b_real_cim": real,
        "training": {
            **training,
            "final_metrics": _numeric_metrics(raw_final),
            "final_sampler_metrics": _numeric_metrics(
                raw_final.get("sampler") if isinstance(raw_final, dict) else None
            ),
        },
        "inference": inference,
        "evaluation": evaluation,
        "report_builder_sha256": _sha256_file(Path(__file__).resolve()),
    }
    report_path = output / "NQUEENS_CIM_EXPERIMENT_REPORT.md"
    _atomic_text(report_path, _build_markdown(summary))
    summary["artifacts"] = {
        "report": {
            "path": str(report_path),
            "sha256": _sha256_file(report_path),
        },
        "training_curves": {
            "path": str(training_plot),
            "sha256": _sha256_file(training_plot),
        },
        "K_attack_vs_nonattack": {
            "path": str(structure_plot),
            "sha256": _sha256_file(structure_plot),
        },
        "winner_93class": {
            "path": str(winner_plot),
            "sha256": _sha256_file(winner_plot),
        },
    }
    _atomic_json(output / "experiment_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase-a-report", type=Path, required=True)
    parser.add_argument("--phase-b-software-report", type=Path, required=True)
    parser.add_argument("--phase-b-real-results", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--inference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        summary = build_report(args)
    except (ValueError, OSError, UnicodeError, json.JSONDecodeError) as error:
        raise SystemExit(str(error)) from error
    print(
        json.dumps(
            {
                "status": summary["status"],
                "output_dir": str(args.output_dir.expanduser().resolve()),
                "summary": str(
                    args.output_dir.expanduser().resolve()
                    / "experiment_summary.json"
                ),
                "report": str(
                    args.output_dir.expanduser().resolve()
                    / "NQUEENS_CIM_EXPERIMENT_REPORT.md"
                ),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

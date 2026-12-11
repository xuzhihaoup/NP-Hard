#!/usr/bin/env python3
"""Preflight or run the minimal real-CIM N=4 distribution calibration.

The calibration starts from an already trained N=4 binary BM.  Each of 104
independent unary and pair-factor Gumbel perturbations contributes exactly one
integer-MAP winner.  N-Queens rules are evaluated only after all winners have
been fixed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any

import numpy as np
import torch

from cram4x4_cim.kaiwu_backend import KaiwuBackend, pack_blocks
from nqueens_cim.energy import BinaryBM
from nqueens_cim.exact import exact_boltzmann_distribution
from nqueens_cim.problem import is_valid_board
from nqueens_cim.sampling import BinaryCIMSampler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    PROJECT_ROOT / "scripts" / "run_n4_real_cim_calibration.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "problem.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "energy.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "exact.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "encoding.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "sampling.py",
    PROJECT_ROOT.parent / "cram4x4_cim" / "src" / "cram4x4_cim" / "encoding.py",
    PROJECT_ROOT.parent
    / "cram4x4_cim"
    / "src"
    / "cram4x4_cim"
    / "kaiwu_backend.py",
    PROJECT_ROOT.parent / "cram9x9_cim" / "src" / "cram9x9_cim" / "encoding.py",
)


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_array(array: np.ndarray) -> str:
    """Hash an array together with its dtype and shape."""

    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def _sampler_array_sha256(array: np.ndarray) -> str:
    """Use the byte-only hash convention stored by BinaryCIMSampler."""

    return hashlib.sha256(
        np.ascontiguousarray(array).tobytes(order="C")
    ).hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def _source_hashes() -> dict[str, str]:
    return {str(path.resolve()): _sha256_file(path) for path in SOURCE_FILES}


def _model_parameter_sha256(model: BinaryBM) -> str:
    digest = hashlib.sha256()
    for name in ("K", "B"):
        values = np.ascontiguousarray(
            getattr(model, name).detach().cpu().numpy()
        )
        digest.update(name.encode("ascii"))
        digest.update(str(values.dtype).encode("ascii"))
        digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
        digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def _load_n4_model(path: Path) -> tuple[BinaryBM, dict[str, Any]]:
    model_path = path.expanduser().resolve()
    if not model_path.is_file():
        raise ValueError(f"N=4 model does not exist: {model_path}")
    payload = torch.load(model_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or int(payload.get("n", 0)) != 4:
        raise ValueError("calibration requires an N=4 model payload")
    model = BinaryBM(4)
    if payload.get("K") is None or payload.get("B") is None:
        raise ValueError("N=4 model omits K or B")
    if tuple(payload["K"].shape) != tuple(model.K.shape):
        raise ValueError("N=4 model K shape is invalid")
    if tuple(payload["B"].shape) != tuple(model.B.shape):
        raise ValueError("N=4 model B shape is invalid")
    with torch.no_grad():
        model.K.copy_(payload["K"])
        model.B.copy_(payload["B"])
    # BinaryEnergy performs the final finite-value validation.
    model.to_binary_energy()
    return model, payload


def _configuration(args: argparse.Namespace) -> dict[str, Any]:
    physical = 16 + args.reference_spins
    blocks_per_task = 550 // physical
    return {
        "run_id": args.run_id,
        "n": 4,
        "temperature": float(args.temperature),
        "seed": int(args.seed),
        "perturbations": int(args.perturbations),
        "sampler": {
            "reference_spins": int(args.reference_spins),
            "synchronization_penalty": float(args.synchronization_penalty),
            "unary_scale": float(args.unary_scale),
            "pairwise_scale": float(args.pairwise_scale),
            "quantization_scale_ceiling": float(
                args.quantization_scale_ceiling
            ),
            "sample_number": int(args.sample_number),
            "max_physical_spins": 550,
            "requested_device_profile": "spqc-550",
            "task_mode": "sampling",
            "candidate_policy": "blockwise_map",
        },
        "budget": {
            "logical_spins_per_block": 16,
            "physical_spins_per_block": physical,
            "blocks_per_task": blocks_per_task,
            "planned_tasks": math.ceil(args.perturbations / blocks_per_task),
            "maximum_remote_tasks": int(args.maximum_remote_tasks),
        },
    }


def _sampler(args: argparse.Namespace, backend: object) -> BinaryCIMSampler:
    return BinaryCIMSampler(
        backend=backend,  # type: ignore[arg-type]
        evidence_dir=args.output,
        task_prefix=args.run_id,
        reference_spins=args.reference_spins,
        synchronization_penalty=args.synchronization_penalty,
        unary_scale=args.unary_scale,
        pairwise_scale=args.pairwise_scale,
        quantization_scale_ceiling=args.quantization_scale_ceiling,
        sample_number=args.sample_number,
        max_physical_spins=550,
        requested_device_profile="spqc-550",
        task_mode="sampling",
        candidate_policy="blockwise_map",
        maximum_remote_tasks=args.maximum_remote_tasks,
    )


def _compile_contract(
    args: argparse.Namespace,
    model: BinaryBM,
) -> tuple[dict[str, Any], np.ndarray]:
    """Compile the exact reviewed matrices and deterministic task schedule."""

    rng = np.random.default_rng(args.seed)
    sampler = _sampler(args, backend=object())
    blocks, metadata, logical_spins = sampler._compile_blocks(  # noqa: SLF001
        model.to_binary_energy(),
        perturbations=args.perturbations,
        temperature=args.temperature,
        rng=rng,
    )
    stack = np.stack(blocks)
    physical_spins = logical_spins + args.reference_spins
    blocks_per_task = 550 // physical_spins
    order = np.asarray(rng.permutation(args.perturbations), dtype=np.int64)
    tasks: list[dict[str, Any]] = []
    for shard, start in enumerate(range(0, args.perturbations, blocks_per_task)):
        ids = order[start : start + blocks_per_task]
        packed, _ = pack_blocks(
            [blocks[int(index)] for index in ids], max_spins=550
        )
        packed_hash = _sampler_array_sha256(packed)
        tasks.append(
            {
                "shard": shard,
                "perturbation_ids": ids.tolist(),
                "task_name": (
                    f"{args.run_id}_s0000_p{shard:04d}_{packed_hash[:12]}"
                ),
                "packed_shape": list(packed.shape),
                "packed_matrix_sha256": packed_hash,
            }
        )
    if logical_spins != 16 or physical_spins != 20 or blocks_per_task != 27:
        raise ValueError("N=4 calibration must compile as 16+4 spins and 27 blocks/task")
    if len(tasks) != 4:
        raise ValueError("N=4 calibration must compile to exactly four tasks")
    contract = {
        "schema": "nqueens-n4-real-cim-calibration-contract-v1",
        "model": {
            "path": str(args.model),
            "file_sha256": _sha256_file(args.model),
            "parameter_sha256": _model_parameter_sha256(model),
        },
        "configuration": _configuration(args),
        "source_sha256": _source_hashes(),
        "compiler": {
            "logical_spins_per_block": logical_spins,
            "physical_spins_per_block": physical_spins,
            "blocks_per_task": blocks_per_task,
            "planned_remote_tasks": len(tasks),
            "integer_blocks_shape": list(stack.shape),
            "integer_blocks_dtype": str(stack.dtype),
            "integer_blocks_sha256": _sha256_array(stack),
            "integer_minimum": int(stack.min()),
            "integer_maximum": int(stack.max()),
            "common_quantization_scale": float(metadata[0]["common_step_scale"]),
            "exact_zero_to_nonzero": int(
                sum(int(item["exact_zero_to_nonzero"]) for item in metadata)
            ),
            "minimum_unary_perturbation_survival_rate": min(
                float(item["unary_reference_perturbation_survival_rate"])
                for item in metadata
            ),
            "minimum_pairwise_perturbation_survival_rate": min(
                float(item["pairwise_perturbation_survival_rate"])
                for item in metadata
            ),
            "block_integer_matrix_sha256": [
                str(item["integer_matrix_sha256"]) for item in metadata
            ],
            "block_metadata": metadata,
            "order": order.tolist(),
            "tasks": tasks,
        },
    }
    return contract, stack


def _write_preflight(
    args: argparse.Namespace,
    model: BinaryBM,
) -> dict[str, Any]:
    destination = args.preflight_output.expanduser().resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("refusing to overwrite a nonempty preflight directory")
    destination.mkdir(parents=True, exist_ok=True)
    contract, blocks = _compile_contract(args, model)
    matrix_path = destination / "integer_blocks.npz"
    _atomic_npz(matrix_path, integer_blocks=blocks)
    payload = {
        "schema": "nqueens-n4-real-cim-calibration-preflight-v1",
        "status": "passed-no-remote-submission",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "remote_tasks_submitted": 0,
        "contract": contract,
        "artifacts": {
            "integer_blocks": {
                "path": str(matrix_path),
                "file_sha256": _sha256_file(matrix_path),
                "array_sha256": _sha256_array(blocks),
            }
        },
    }
    _atomic_json(destination / "preflight.json", payload)
    return payload


def _verify_reviewed_preflight(
    args: argparse.Namespace,
    contract: dict[str, Any],
    current_blocks: np.ndarray,
) -> dict[str, Any]:
    if args.reviewed_preflight is None:
        raise ValueError("real calibration requires --reviewed-preflight")
    path = args.reviewed_preflight.expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"reviewed preflight does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("reviewed preflight must be one JSON object")
    if (
        payload.get("status") != "passed-no-remote-submission"
        or payload.get("remote_tasks_submitted") != 0
        or payload.get("contract") != contract
    ):
        raise ValueError("reviewed preflight differs from current model/config/source")
    if int(contract["compiler"]["planned_remote_tasks"]) != 4:
        raise ValueError("reviewed calibration budget must contain exactly four tasks")
    artifact = payload.get("artifacts", {}).get("integer_blocks", {})
    matrix_path = Path(str(artifact.get("path", ""))).expanduser().resolve()
    expected_path = (path.parent / "integer_blocks.npz").resolve()
    if matrix_path != expected_path or not matrix_path.is_file():
        raise ValueError("reviewed integer block artifact is missing or misplaced")
    if artifact.get("file_sha256") != _sha256_file(matrix_path):
        raise ValueError("reviewed integer block file hash changed")
    with np.load(matrix_path, allow_pickle=False) as archive:
        if archive.files != ["integer_blocks"]:
            raise ValueError("reviewed block archive has unexpected arrays")
        reviewed_blocks = np.asarray(archive["integer_blocks"])
    if (
        artifact.get("array_sha256") != _sha256_array(reviewed_blocks)
        or artifact.get("array_sha256")
        != contract["compiler"]["integer_blocks_sha256"]
        or reviewed_blocks.dtype != np.int16
        or reviewed_blocks.shape != (104, 20, 20)
        or not np.array_equal(reviewed_blocks, current_blocks)
    ):
        raise ValueError("reviewed integer blocks differ from current compilation")
    return {
        "path": str(path),
        "sha256": _sha256_file(path),
        "integer_blocks_path": str(matrix_path),
        "integer_blocks_file_sha256": _sha256_file(matrix_path),
        "integer_blocks_array_sha256": _sha256_array(reviewed_blocks),
    }


def _sampler_evidence_hashes(output: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for directory in ("inputs", "raw_tasks", "task_records", "submission_schedules"):
        root = output / directory
        for path in sorted(root.glob("*")):
            if path.is_file():
                hashes[str(path.relative_to(output))] = _sha256_file(path)
    return hashes


def _validate_runtime_evidence(
    diagnostics: dict[str, Any],
    contract: dict[str, Any],
    *,
    require_hardware: bool,
) -> dict[int, dict[str, Any]]:
    configuration = contract["configuration"]
    sampler_config = configuration["sampler"]
    compiler = contract["compiler"]
    expected = {
        "candidate_policy": "blockwise_map",
        "nqueens_oracle_filtering": False,
        "post_cim_gibbs_sweeps": 0,
        "post_cim_local_moves": 0,
        "perturbations": 104,
        "retained_states": 104,
        "tasks": 4,
        "remote_tasks_used": 4,
        "maximum_remote_tasks": 4,
        "logical_spins_per_block": 16,
        "reference_spins_per_block": 4,
        "physical_spins_per_block": 20,
        "blocks_per_task": 27,
        "max_physical_spins": 550,
        "unary_scale": float(sampler_config["unary_scale"]),
        "pairwise_scale": float(sampler_config["pairwise_scale"]),
        "quantization_scale_ceiling": float(
            sampler_config["quantization_scale_ceiling"]
        ),
        "common_quantization_scale": float(
            compiler["common_quantization_scale"]
        ),
    }
    for key, value in expected.items():
        if diagnostics.get(key) != value:
            raise RuntimeError(f"runtime calibration evidence differs for {key}")
    if require_hardware and diagnostics.get("hardware_generated") is not True:
        raise RuntimeError("formal calibration winners are not hardware-generated")
    returned = diagnostics.get("returned_rows_per_task")
    if returned != [int(sampler_config["sample_number"])] * 4:
        raise RuntimeError("runtime returned-row counts differ from reviewed config")
    records = diagnostics.get("task_records")
    if not isinstance(records, list) or len(records) != 4:
        raise RuntimeError("runtime calibration must contain four task records")
    by_perturbation: dict[int, dict[str, Any]] = {}
    ordinals: list[int] = []
    for record, planned in zip(records, compiler["tasks"], strict=True):
        for key in (
            "task_name",
            "perturbation_ids",
            "packed_shape",
            "packed_matrix_sha256",
        ):
            expected_value = planned[key]
            if record.get(key) != expected_value:
                raise RuntimeError(f"runtime task differs from preflight for {key}")
        if record.get("task_index") != planned["shard"]:
            raise RuntimeError("runtime task index differs from preflight")
        ordinal = record.get("remote_task_ordinal")
        if not isinstance(ordinal, int):
            raise RuntimeError("runtime task omits its remote ordinal")
        ordinals.append(ordinal)
        backend_record = record.get("backend_record")
        if require_hardware:
            if not isinstance(backend_record, dict):
                raise RuntimeError("real-CIM task omits Kaiwu backend evidence")
            if (
                backend_record.get("source") != "kaiwu.cim.CIMOptimizer.solve"
                or backend_record.get("task_name") != record["task_name"]
                or backend_record.get("matrix_sha256")
                != record["packed_matrix_sha256"]
                or backend_record.get("result_sha256")
                != record["raw_result_sha256"]
                or backend_record.get("returned_shape") != record["returned_shape"]
            ):
                raise RuntimeError("Kaiwu backend evidence differs from task record")
        blocks = record.get("blocks")
        ids = planned["perturbation_ids"]
        if not isinstance(blocks, list) or len(blocks) != len(ids):
            raise RuntimeError("runtime task omits winner evidence")
        for block, perturbation_id in zip(blocks, ids, strict=True):
            if block.get("perturbation_id") != perturbation_id:
                raise RuntimeError("winner order differs from reviewed schedule")
            if (
                block.get("integer_matrix_sha256")
                != compiler["block_integer_matrix_sha256"][perturbation_id]
            ):
                raise RuntimeError("winner matrix differs from reviewed block")
            if block.get("selected_reference_aligned") is not True:
                raise RuntimeError("integer-MAP winner has unaligned references")
            if block.get("selected_binary_state") is None:
                raise RuntimeError("integer-MAP winner was not decoded")
            if block.get("exact_zero_to_nonzero") != 0:
                raise RuntimeError("runtime winner reports exact-zero leakage")
            by_perturbation[int(perturbation_id)] = dict(block)
    if sorted(ordinals) != list(range(4)):
        raise RuntimeError("runtime task ordinals are not exactly 0..3")
    if sorted(by_perturbation) != list(range(104)):
        raise RuntimeError("runtime evidence does not cover all 104 winners")
    return by_perturbation


def _jensen_shannon(left: np.ndarray, right: np.ndarray) -> float:
    midpoint = 0.5 * (left + right)
    left_mask = left > 0
    right_mask = right > 0
    left_kl = float(np.sum(left[left_mask] * np.log(left[left_mask] / midpoint[left_mask])))
    right_kl = float(
        np.sum(right[right_mask] * np.log(right[right_mask] / midpoint[right_mask]))
    )
    return 0.5 * (left_kl + right_kl)


def _distribution_comparison(
    model: BinaryBM,
    winners: np.ndarray,
    *,
    temperature: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    energy = model.to_binary_energy()
    states, exact = exact_boltzmann_distribution(energy, temperature=temperature)
    lookup = {
        np.ascontiguousarray(state).tobytes(): index
        for index, state in enumerate(states)
    }
    state_indices = np.asarray(
        [lookup[np.ascontiguousarray(state).tobytes()] for state in winners],
        dtype=np.int64,
    )
    counts = np.bincount(state_indices, minlength=len(states)).astype(np.int64)
    empirical = counts.astype(np.float64) / len(winners)
    legal = np.asarray([is_valid_board(state, 4) for state in states], dtype=bool)
    winner_valid = legal[state_indices]
    comparison = {
        "state_space_size": int(len(states)),
        "winner_count": int(len(winners)),
        "unique_winner_count": int(np.count_nonzero(counts)),
        "full_distribution_tv": float(0.5 * np.abs(empirical - exact).sum()),
        "full_distribution_js_nats": _jensen_shannon(empirical, exact),
        "exact_legal_probability_mass": float(exact[legal].sum()),
        "empirical_legal_probability_mass": float(winner_valid.mean()),
        "legal_winner_count": int(winner_valid.sum()),
    }
    arrays = {
        "states": states,
        "exact_probabilities": exact,
        "empirical_probabilities": empirical,
        "empirical_counts": counts,
        "winner_state_indices": state_indices,
        "winner_valid_reporting_only": winner_valid,
    }
    return comparison, arrays


def _winner_records(
    model: BinaryBM,
    winners: np.ndarray,
    distribution_arrays: dict[str, np.ndarray],
    block_records: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    float_energies = np.asarray(
        model.to_binary_energy().evaluate(winners), dtype=np.float64
    )
    indices = distribution_arrays["winner_state_indices"]
    valid = distribution_arrays["winner_valid_reporting_only"]
    records: list[dict[str, Any]] = []
    for perturbation_id in range(len(winners)):
        source = block_records[perturbation_id]
        records.append(
            {
                "perturbation_id": perturbation_id,
                "state": winners[perturbation_id].astype(int).tolist(),
                "exact_state_index": int(indices[perturbation_id]),
                "float_model_energy": float(float_energies[perturbation_id]),
                "valid_reporting_only": bool(valid[perturbation_id]),
                "task_name": source["task_name"],
                "selected_row_index": int(source["selected_row_index"]),
                "selected_integer_energy": float(
                    source["selected_integer_energy"]
                ),
                "integer_matrix_sha256": source["integer_matrix_sha256"],
                "reference_aligned": bool(source["selected_reference_aligned"]),
            }
        )
    return records


def _validate_completed_result(
    args: argparse.Namespace,
    model: BinaryBM,
    contract: dict[str, Any],
    preflight: dict[str, Any],
) -> dict[str, Any]:
    output = args.output
    results_path = output / "results.json"
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    evidence = payload.get("evidence", {})
    if (
        payload.get("status") != "complete"
        or payload.get("contract") != contract
        or evidence.get("preflight_sha256") != preflight["sha256"]
        or evidence.get("model_file_sha256") != _sha256_file(args.model)
        or evidence.get("model_parameter_sha256")
        != _model_parameter_sha256(model)
    ):
        raise ValueError("completed calibration provenance differs")
    files = {
        "winners": output / "winners.npz",
        "distribution": output / "distribution.npz",
        "sampler_diagnostics": output / "sampler_diagnostics.json",
    }
    for name, path in files.items():
        if (
            not path.is_file()
            or evidence.get(f"{name}_sha256") != _sha256_file(path)
        ):
            raise ValueError(f"completed calibration {name} artifact changed")
    if evidence.get("sampler_evidence_sha256") != _sampler_evidence_hashes(output):
        raise ValueError("completed sampler evidence changed")
    with np.load(files["winners"], allow_pickle=False) as archive:
        if set(archive.files) != {"states", "source_perturbation_ids"}:
            raise ValueError("winner archive has unexpected arrays")
        winners = np.asarray(archive["states"], dtype=np.int8)
        source_ids = np.asarray(archive["source_perturbation_ids"], dtype=np.int64)
    if winners.shape != (104, 16) or not np.array_equal(source_ids, np.arange(104)):
        raise ValueError("completed winners do not cover perturbations 0..103")
    diagnostics = json.loads(files["sampler_diagnostics"].read_text(encoding="utf-8"))
    block_records = _validate_runtime_evidence(
        diagnostics, contract, require_hardware=bool(payload["hardware_required"])
    )
    comparison, arrays = _distribution_comparison(
        model, winners, temperature=args.temperature
    )
    records = _winner_records(model, winners, arrays, block_records)
    if payload.get("distribution_comparison") != comparison or payload.get("winners") != records:
        raise ValueError("completed calibration metrics differ after recomputation")
    return payload


def _execute_calibration(
    args: argparse.Namespace,
    model: BinaryBM,
    contract: dict[str, Any],
    preflight: dict[str, Any],
    backend: object,
    *,
    require_hardware: bool,
) -> dict[str, Any]:
    output = args.output
    results_path = output / "results.json"
    if args.resume:
        if not output.is_dir():
            raise ValueError("--resume requires an existing output directory")
        if results_path.is_file():
            return _validate_completed_result(args, model, contract, preflight)
    elif output.exists() and any(output.iterdir()):
        raise ValueError("output directory must be empty unless --resume is used")
    output.mkdir(parents=True, exist_ok=True)

    sampler = _sampler(args, backend)
    batch = sampler.sample(
        model.to_binary_energy(),
        perturbations=args.perturbations,
        temperature=args.temperature,
        rng=np.random.default_rng(args.seed),
        step=0,
    )
    block_records = _validate_runtime_evidence(
        batch.diagnostics, contract, require_hardware=require_hardware
    )
    winners = np.asarray(batch.states, dtype=np.int8)
    source_ids = np.asarray(batch.source_perturbation_ids, dtype=np.int64)
    if winners.shape != (104, 16) or not np.array_equal(source_ids, np.arange(104)):
        raise RuntimeError("calibration did not retain all 104 perturbation winners")
    comparison, distribution_arrays = _distribution_comparison(
        model, winners, temperature=args.temperature
    )
    winner_records = _winner_records(
        model, winners, distribution_arrays, block_records
    )

    winners_path = output / "winners.npz"
    distribution_path = output / "distribution.npz"
    diagnostics_path = output / "sampler_diagnostics.json"
    _atomic_npz(
        winners_path,
        states=winners,
        source_perturbation_ids=source_ids,
    )
    _atomic_npz(distribution_path, **distribution_arrays)
    _atomic_json(diagnostics_path, dict(batch.diagnostics))
    results = {
        "schema": "nqueens-n4-real-cim-calibration-result-v1",
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": args.run_id,
        "hardware_required": bool(require_hardware),
        "remote_tasks_used": int(sampler.remote_tasks_used),
        "selection_policy": {
            "integer_map": "first absolute minimum returned row per perturbation",
            "nqueens_oracle_filtering": False,
            "gibbs_correction": False,
            "local_repair": False,
        },
        "contract": contract,
        "distribution_comparison": comparison,
        "alignment": {
            "aligned_winners": 104,
            "winner_count": 104,
            "rate": 1.0,
        },
        "exact_zero_to_nonzero": 0,
        "winners": winner_records,
        "evidence": {
            "model_path": str(args.model),
            "model_file_sha256": _sha256_file(args.model),
            "model_parameter_sha256": _model_parameter_sha256(model),
            "preflight_path": preflight["path"],
            "preflight_sha256": preflight["sha256"],
            "winners_path": str(winners_path),
            "winners_sha256": _sha256_file(winners_path),
            "distribution_path": str(distribution_path),
            "distribution_sha256": _sha256_file(distribution_path),
            "sampler_diagnostics_path": str(diagnostics_path),
            "sampler_diagnostics_sha256": _sha256_file(diagnostics_path),
            "sampler_evidence_sha256": _sampler_evidence_hashes(output),
            "source_sha256": _source_hashes(),
        },
    }
    _atomic_json(results_path, results)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--perturbations", type=int, default=104)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--sample-number", type=int, default=1000)
    parser.add_argument("--reference-spins", type=int, default=4)
    parser.add_argument("--synchronization-penalty", type=float, default=1.984375)
    parser.add_argument("--unary-scale", type=float, default=0.2)
    parser.add_argument("--pairwise-scale", type=float, default=1.2)
    parser.add_argument("--quantization-scale-ceiling", type=float, default=128.0)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--maximum-remote-tasks", type=int, default=4)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--preflight-output", type=Path)
    parser.add_argument("--reviewed-preflight", type=Path)
    parser.add_argument("--confirm-remote", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=3.0)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--max-network-attempts", type=int, default=20)
    parser.add_argument("--kaiwu-project-no")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if re.fullmatch(r"[A-Za-z0-9_-]{1,48}", args.run_id) is None:
        raise ValueError("run-id must contain 1..48 letters, digits, '_' or '-'")
    finite = (
        args.temperature,
        args.synchronization_penalty,
        args.unary_scale,
        args.pairwise_scale,
        args.quantization_scale_ceiling,
    )
    if not all(math.isfinite(value) for value in finite):
        raise ValueError("calibration scales and temperature must be finite")
    if (
        args.perturbations != 104
        or args.reference_spins != 4
        or args.maximum_remote_tasks != 4
    ):
        raise ValueError("formal N=4 calibration requires 104 perturbations, 4 refs, 4 tasks")
    if (
        args.temperature <= 0
        or args.synchronization_penalty <= 0
        or args.unary_scale < 0
        or args.pairwise_scale < 0
        or args.quantization_scale_ceiling <= 0
        or not 10 <= args.sample_number <= 2000
    ):
        raise ValueError("invalid calibration scale, temperature, or returned-row count")
    if args.preflight_only != (args.preflight_output is not None):
        raise ValueError("--preflight-only and --preflight-output must be used together")
    if args.preflight_only and (
        args.confirm_remote or args.reviewed_preflight is not None or args.resume
    ):
        raise ValueError("preflight cannot confirm, consume a plan, or resume")
    if not args.preflight_only and (
        not args.confirm_remote or args.reviewed_preflight is None
    ):
        raise ValueError("real calibration requires explicit confirmation and reviewed preflight")


def main() -> int:
    args = build_parser().parse_args()
    try:
        _validate_args(args)
        args.model = args.model.expanduser().resolve()
        args.output = args.output.expanduser().resolve()
        model, _ = _load_n4_model(args.model)
        if args.preflight_only:
            payload = _write_preflight(args, model)
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0

        contract, blocks = _compile_contract(args, model)
        preflight = _verify_reviewed_preflight(args, contract, blocks)
        if not os.environ.get("LICENSE_USER_ID") or not os.environ.get("LICENSE_SDK_CODE"):
            raise ValueError("LICENSE_USER_ID and LICENSE_SDK_CODE are required")
        backend = KaiwuBackend(
            checkpoint_dir=args.output / "kaiwu_checkpoints",
            poll_seconds=args.poll_seconds,
            timeout_seconds=args.timeout_seconds,
            max_attempts=args.max_network_attempts,
            project_no=args.kaiwu_project_no,
        )
        results = _execute_calibration(
            args,
            model,
            contract,
            preflight,
            backend,
            require_hardware=True,
        )
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return 0
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    raise SystemExit(main())

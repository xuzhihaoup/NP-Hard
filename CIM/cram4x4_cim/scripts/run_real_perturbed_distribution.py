#!/usr/bin/env python3
"""Exact-audited, real-CIM perturb-and-MAP distribution experiment.

The frozen three-free-cell CRAM has only 12 logical Ising spins, so every
perturbed Hamiltonian can be exhaustively checked over all 4096 binary states.
Each independent factor-Gumbel perturbation is compiled to one 13-spin
reference-spin block.  A 1000-spin task holds at most 76 such blocks.  The
device may return many rows, but each perturbation contributes exactly one
blockwise minimum-energy winner to the probability histogram.

This runner intentionally differs from raw CIM Sampling: returned row
frequencies are *not* interpreted as Boltzmann probabilities.  It also keeps
invalid one-hot winners instead of rejecting or repairing them.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from cram4x4_cim.encoding import (
    categorical_to_qubo,
    compile_reference_matrix,
    decode_reference_spin,
    onehot_valid_mask,
    qubo_to_ising,
    spins_to_binary,
)
from cram4x4_cim.energy import CRAM4x4, CategoricalEnergy
from cram4x4_cim.kaiwu_backend import (
    CIMRequest,
    KaiwuBackend,
    pack_blocks,
    perturb_ising_factors,
    validate_integer_matrix,
)
from cram4x4_cim.sudoku import is_valid_solution, parse_puzzle


EXPECTED_CHECKPOINT_SHA256 = (
    "a3b401500275522f415877d05c69d2c8a3db101607450809ff1d43ce75eef169"
)
FREE_CELLS = np.asarray([1, 2, 3], dtype=np.int64)
N_LOGICAL = 12
N_PHYSICAL = 13
N_STATES = 1 << N_LOGICAL
MAX_SPINS = 1000
BLOCKS_PER_TASK = MAX_SPINS // N_PHYSICAL


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes(order="C")).hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return "infinity" if value > 0 else "-infinity"
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"cannot JSON-encode {type(value).__name__}")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def _git(command: list[str]) -> str:
    try:
        return subprocess.run(
            ["git", *command], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _enumerate_states() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = np.arange(N_STATES, dtype=np.int64)
    shifts = np.arange(N_LOGICAL - 1, -1, -1, dtype=np.int64)
    binary = ((ids[:, None] >> shifts[None, :]) & 1).astype(np.int8)
    logical = binary * 2 - 1
    raw = np.concatenate(
        [logical, np.ones((N_STATES, 1), dtype=np.int8)], axis=1
    )
    return ids, binary, raw


def _upper_features(raw_states: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    left, right = np.triu_indices(raw_states.shape[1], 1)
    features = (
        raw_states[:, left].astype(np.float64)
        * raw_states[:, right].astype(np.float64)
    )
    return left, right, features


def _matrix_energies(
    matrices: np.ndarray,
    features: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    values = np.asarray(matrices)
    if values.ndim == 2:
        values = values[None, :, :]
    coefficients = values[:, left, right].astype(np.float64, copy=False)
    return -2.0 * (coefficients @ features.T)


def _softmax_negative(energies: np.ndarray) -> np.ndarray:
    logits = -np.asarray(energies, dtype=np.float64)
    logits -= logits.max()
    weights = np.exp(logits)
    return weights / weights.sum()


def _load_problem(
    checkpoint: Path, fixture: Path
) -> tuple[CRAM4x4, CategoricalEnergy, np.ndarray, np.ndarray, np.ndarray]:
    checkpoint_sha = _sha256_file(checkpoint)
    if checkpoint_sha != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError(f"checkpoint SHA mismatch: {checkpoint_sha}")
    source = json.loads(fixture.read_text(encoding="utf-8"))
    records = source.get("results")
    if not isinstance(records, list) or len(records) != 1:
        raise RuntimeError("fixture must contain exactly one result")
    record = records[0]
    puzzle = parse_puzzle(record["puzzle"])
    target = parse_puzzle(record["target"])
    if not is_valid_solution(target, puzzle):
        raise RuntimeError("fixture target is not a valid clue-preserving solution")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = CRAM4x4()
    with torch.no_grad():
        model.K.copy_(payload["K"])
        model.B.copy_(payload["B"])
    clues = target.copy()
    clues[FREE_CELLS] = -1
    reduced, free_cells = model.to_categorical().reduce_clues(clues)
    if not np.array_equal(free_cells, FREE_CELLS):
        raise RuntimeError("unexpected reduced free-cell order")
    return model, reduced, puzzle, target, clues


def _compile_base(energy: CategoricalEnergy, penalty: float):
    qubo = categorical_to_qubo(energy.canonicalized(), penalty)
    ising = qubo_to_ising(qubo)
    matrix = compile_reference_matrix(ising)
    if matrix.shape != (N_PHYSICAL, N_PHYSICAL):
        raise RuntimeError(f"unexpected reference matrix shape {matrix.shape}")
    return ising, matrix


def _generate_float_bank(
    base_ising,
    *,
    perturbations: int,
    seed: int,
    unary_scale: float,
    pairwise_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    seed_sequence = np.random.SeedSequence(seed)
    children = seed_sequence.spawn(perturbations)
    matrices = np.empty((perturbations, N_PHYSICAL, N_PHYSICAL), dtype=np.float64)
    child_fingerprints = np.empty((perturbations, 4), dtype=np.uint32)
    for index, child in enumerate(children):
        child_fingerprints[index] = child.generate_state(4)
        perturbed = perturb_ising_factors(
            base_ising,
            unary_scale=unary_scale,
            pairwise_scale=pairwise_scale,
            rng=np.random.default_rng(child),
        )
        matrices[index] = compile_reference_matrix(perturbed)
    return matrices, child_fingerprints


def _common_zero_preserving_scale(matrices: np.ndarray) -> float:
    maximum = float(np.max(matrices, initial=0.0))
    minimum = float(np.min(matrices, initial=0.0))
    candidates = []
    if maximum > 0:
        candidates.append(127.0 / maximum)
    if minimum < 0:
        candidates.append(128.0 / abs(minimum))
    if not candidates:
        raise ValueError("matrix bank contains no nonzero coefficients")
    return float(min(candidates))


def _quantize_bank(matrices: np.ndarray, scale: float) -> np.ndarray:
    rounded = np.rint(np.asarray(matrices, dtype=np.float64) * scale)
    if rounded.min() < -128 or rounded.max() > 127:
        raise OverflowError(
            f"common-scale int8 overflow: [{rounded.min()}, {rounded.max()}]"
        )
    integer = rounded.astype(np.int16)
    for matrix in integer:
        validate_integer_matrix(matrix, max_spins=N_PHYSICAL)
    if np.any(integer[np.asarray(matrices) == 0] != 0):
        raise AssertionError("zero-preserving map changed an exact zero")
    return integer


def _exact_winners(
    float_bank: np.ndarray,
    integer_bank: np.ndarray,
    features: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    *,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    n = len(float_bank)
    float_winner = np.empty(n, dtype=np.int32)
    integer_winner = np.empty(n, dtype=np.int32)
    integer_ground_energy = np.empty(n, dtype=np.int32)
    integer_ground_count = np.empty(n, dtype=np.int32)
    float_ground_energy = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        float_energy = _matrix_energies(float_bank[start:stop], features, left, right)
        int_energy = _matrix_energies(integer_bank[start:stop], features, left, right)
        for local in range(stop - start):
            index = start + local
            float_winner[index] = int(np.argmin(float_energy[local]))
            float_ground_energy[index] = float(float_energy[local, float_winner[index]])
            minimum = int(np.min(int_energy[local]))
            ground = np.flatnonzero(int_energy[local] == minimum)
            integer_ground_energy[index] = minimum
            integer_ground_count[index] = len(ground)
            # Predeclared deterministic tie-break: original perturbed float
            # objective first, then the smallest state id.
            float_on_ground = float_energy[local, ground]
            best_float = float_on_ground.min()
            finalists = ground[float_on_ground == best_float]
            integer_winner[index] = int(finalists.min())
    return {
        "float_winner": float_winner,
        "integer_winner": integer_winner,
        "float_ground_energy": float_ground_energy,
        "integer_ground_energy": integer_ground_energy,
        "integer_ground_count": integer_ground_count,
    }


def _full_state_gumbel_winners(
    base_energies: np.ndarray, *, count: int, seed: int, batch_size: int = 128
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    winners = np.empty(count, dtype=np.int32)
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        uniform = np.clip(
            rng.random((stop - start, len(base_energies))), 1e-12, 1.0 - 1e-12
        )
        gumbel = -np.log(-np.log(uniform))
        winners[start:stop] = np.argmax(gumbel - base_energies[None, :], axis=1)
    return winners


def _build_tasks(
    integer_bank: np.ndarray, *, inputs: Path, run_id: str
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for task_index, start in enumerate(range(0, len(integer_bank), BLOCKS_PER_TASK)):
        stop = min(start + BLOCKS_PER_TASK, len(integer_bank))
        blocks = [matrix for matrix in integer_bank[start:stop]]
        packed, slices = pack_blocks(blocks, max_spins=MAX_SPINS)
        block_mask = np.zeros_like(packed, dtype=bool)
        for location in slices:
            block_mask[location, location] = True
        if np.any(packed[~block_mask] != 0):
            raise AssertionError("packed task contains cross-block coefficients")
        packed_path = inputs / f"packed_task_{task_index:03d}.npy"
        np.save(packed_path, packed)
        digest = _sha256_array(packed)
        tasks.append(
            {
                "task_index": task_index,
                "perturbation_start": start,
                "perturbation_stop": stop,
                "blocks": stop - start,
                "packed_spins": int(len(packed)),
                "packed_path": str(packed_path),
                "packed_sha256": digest,
                "task_name": f"{run_id}_t{task_index:03d}_{digest[:12]}",
                "slices": [[location.start, location.stop] for location in slices],
                "off_block_nonzero_count": 0,
            }
        )
    return tasks


def _prepare(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    calibrated = calibration.get("configuration", {}).get("recommended_scale", {})
    if calibration.get("status") != "complete" or not calibration.get(
        "independent_validation", {}
    ).get("verified", False):
        raise RuntimeError("factor-Gumbel calibration is incomplete or unverified")
    if calibrated.get("unary") != args.unary_scale or calibrated.get(
        "pairwise"
    ) != args.pairwise_scale:
        raise RuntimeError("requested perturbation scales do not match calibration")
    _, reduced, puzzle, target, clues = _load_problem(args.checkpoint, args.fixture)
    base_ising, base_matrix = _compile_base(reduced, args.onehot_penalty)
    state_ids, binary, raw = _enumerate_states()
    left, right, features = _upper_features(raw)
    base_energy = _matrix_energies(base_matrix, features, left, right)[0]
    target_probability = _softmax_negative(base_energy)
    onehot = onehot_valid_mask(binary, 3, 4)

    float_bank, child_fingerprints = _generate_float_bank(
        base_ising,
        perturbations=args.perturbations,
        seed=args.perturbation_seed,
        unary_scale=args.unary_scale,
        pairwise_scale=args.pairwise_scale,
    )
    common_scale = _common_zero_preserving_scale(float_bank)
    integer_bank = _quantize_bank(float_bank, common_scale)
    exact = _exact_winners(float_bank, integer_bank, features, left, right)
    full_state_winner = _full_state_gumbel_winners(
        base_energy,
        count=args.perturbations,
        seed=args.full_state_seed,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    inputs = args.output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    np.save(inputs / "base_reference_matrix.npy", base_matrix)
    np.save(inputs / "perturbed_float_matrices.npy", float_bank)
    np.save(inputs / "perturbed_integer_matrices.npy", integer_bank)
    _save_npz(
        inputs / "exact_references.npz",
        state_ids=state_ids,
        binary_states=binary,
        canonical_raw_states=raw,
        onehot_mask=onehot,
        base_energies=base_energy,
        target_probability=target_probability,
        child_seed_fingerprints=child_fingerprints,
        full_state_winner=full_state_winner,
        **exact,
    )
    tasks = _build_tasks(integer_bank, inputs=inputs, run_id=args.run_id)

    nonzero = float_bank != 0
    collapsed = nonzero & (integer_bank == 0)
    reconstruction_error = integer_bank.astype(np.float64) / common_scale - float_bank
    git_status = _git(["status", "--short"])
    manifest = {
        "status": "configured",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "run_id": args.run_id,
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": _sha256_file(args.checkpoint),
            "fixture": str(args.fixture),
            "fixture_sha256": _sha256_file(args.fixture),
            "calibration": str(args.calibration),
            "calibration_sha256": _sha256_file(args.calibration),
            "puzzle": "".join("." if value < 0 else str(value + 1) for value in puzzle),
            "target": "".join(str(value + 1) for value in target),
            "conditional_clues": "".join(
                "." if value < 0 else str(value + 1) for value in clues
            ),
            "free_cells": FREE_CELLS.tolist(),
            "onehot_penalty": args.onehot_penalty,
            "unary_scale": args.unary_scale,
            "pairwise_scale": args.pairwise_scale,
            "perturbations": args.perturbations,
            "perturbation_seed": args.perturbation_seed,
            "full_state_seed": args.full_state_seed,
            "sample_number": args.sample_number,
            "selection_policy": "one blockwise integer-MAP candidate per perturbation",
            "integer_tie_break": "minimum perturbed float energy, then minimum state id",
            "invalid_onehot_policy": "retain as an invalid-state vote",
            "quantization": "one common positive zero-preserving scale over the frozen evaluation bank",
            "common_scale": common_scale,
            "blocks_per_task": BLOCKS_PER_TASK,
            "tasks": len(tasks),
            "max_spins": MAX_SPINS,
            "requested_device_profile": "spqc-1000",
            "sort_solutions": False,
            "command": " ".join(sys.argv),
            "bootstrap_repetitions": args.bootstrap_repetitions,
        },
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "platform": platform.platform(),
            "hostname_sha256": hashlib.sha256(socket.gethostname().encode()).hexdigest(),
            "script": str(Path(__file__).resolve()),
            "script_sha256": _sha256_file(Path(__file__).resolve()),
            "git_commit": _git(["rev-parse", "HEAD"]),
            "git_dirty": bool(git_status),
            "git_status_sha256": hashlib.sha256(git_status.encode()).hexdigest(),
            "credentials_values_recorded": False,
        },
        "banks": {
            "base_matrix_sha256": _sha256_array(base_matrix),
            "float_bank_sha256": _sha256_array(float_bank),
            "integer_bank_sha256": _sha256_array(integer_bank),
            "seed_fingerprints_sha256": _sha256_array(child_fingerprints),
            "float_shape": list(float_bank.shape),
            "integer_shape": list(integer_bank.shape),
            "float_minimum": float(float_bank.min()),
            "float_maximum": float(float_bank.max()),
            "integer_minimum": int(integer_bank.min()),
            "integer_maximum": int(integer_bank.max()),
            "exact_zero_count": int((~nonzero).sum()),
            "zero_mapped_nonzero_count": int(((~nonzero) & (integer_bank != 0)).sum()),
            "nonzero_collapsed_to_zero_count": int(collapsed.sum()),
            "nonzero_collapsed_to_zero_fraction": float(collapsed.sum() / nonzero.sum()),
            "maximum_reconstruction_error": float(np.abs(reconstruction_error).max()),
            "root_mean_square_reconstruction_error": float(
                np.sqrt(np.mean(np.square(reconstruction_error)))
            ),
            "float_integer_winner_agreement": float(
                np.mean(exact["float_winner"] == exact["integer_winner"])
            ),
            "integer_tied_ground_fraction": float(
                np.mean(exact["integer_ground_count"] > 1)
            ),
            "target_onehot_mass": float(target_probability[onehot].sum()),
            "float_factor_winner_onehot_fraction": float(
                np.mean(onehot[exact["float_winner"]])
            ),
            "integer_factor_winner_onehot_fraction": float(
                np.mean(onehot[exact["integer_winner"]])
            ),
        },
        "calibration_summary": calibration["independent_validation"],
        "tasks": tasks,
    }
    return manifest, tasks


def _resume_guard(previous: dict[str, Any], current: dict[str, Any]) -> None:
    old = previous.get("configuration", {})
    new = current.get("configuration", {})
    for key in (
        "run_id",
        "checkpoint_sha256",
        "fixture_sha256",
        "calibration_sha256",
        "onehot_penalty",
        "unary_scale",
        "pairwise_scale",
        "perturbations",
        "perturbation_seed",
        "full_state_seed",
        "sample_number",
        "common_scale",
        "tasks",
    ):
        if old.get(key) != new.get(key):
            raise RuntimeError(f"resume configuration mismatch for {key}")
    for key in ("float_bank_sha256", "integer_bank_sha256"):
        if previous.get("banks", {}).get(key) != current.get("banks", {}).get(key):
            raise RuntimeError(f"resume bank mismatch for {key}")


def _run_remote(
    args: argparse.Namespace,
    tasks: list[dict[str, Any]],
) -> tuple[list[Path], list[dict[str, Any]]]:
    backend = KaiwuBackend(
        checkpoint_dir=args.output / "kaiwu_checkpoints",
        poll_seconds=args.poll_seconds,
        timeout_seconds=args.timeout_seconds,
        max_attempts=args.max_network_attempts,
        project_no=args.kaiwu_project_no,
    )
    raw_dir = args.output / "raw_tasks"
    record_dir = args.output / "task_records"
    raw_paths: list[Path] = []
    records: list[dict[str, Any]] = []
    for task in tasks:
        index = int(task["task_index"])
        raw_path = raw_dir / f"task_{index:03d}.npz"
        record_path = record_dir / f"task_{index:03d}.json"
        packed = np.load(task["packed_path"], allow_pickle=False)
        if _sha256_array(packed) != task["packed_sha256"]:
            raise RuntimeError("packed task SHA mismatch")
        if raw_path.exists() and record_path.exists():
            with np.load(raw_path, allow_pickle=False) as saved:
                raw = saved["raw_spins"]
                saved_hash = str(saved["matrix_sha256"].item())
                saved_name = str(saved["task_name"].item())
            evidence = json.loads(record_path.read_text(encoding="utf-8"))
            if saved_hash != task["packed_sha256"] or saved_name != task["task_name"]:
                raise RuntimeError("resume raw task identity mismatch")
            if evidence.get("raw_path_sha256") != _sha256_file(raw_path):
                raise RuntimeError("resume raw task file SHA mismatch")
            backend_record = evidence.get("backend_record", {})
            if backend_record.get("result_sha256") != _sha256_array(raw):
                raise RuntimeError("resume raw result SHA mismatch")
            print(
                f"RESUME task={index + 1}/{len(tasks)} rows={len(raw)} file={raw_path}",
                flush=True,
            )
        else:
            if raw_path.exists() != record_path.exists():
                raise RuntimeError("partial task journal found; inspect before resuming")
            print(
                f"SUBMIT task={index + 1}/{len(tasks)} name={task['task_name']} "
                f"blocks={task['blocks']} spins={len(packed)} n={args.sample_number}",
                flush=True,
            )
            request = CIMRequest(
                matrix=packed,
                task_name=task["task_name"],
                sample_number=args.sample_number,
                sort_solutions=False,
                max_spins=MAX_SPINS,
                task_mode="sampling",
                requested_device_profile="spqc-1000",
            )
            started_utc = datetime.now(timezone.utc).isoformat()
            started = time.perf_counter()
            raw = backend.solve(request)
            elapsed = time.perf_counter() - started
            if not backend.solve_records:
                raise RuntimeError("real backend returned no solve record")
            backend_record = backend.solve_records[-1]
            if backend_record.get("matrix_sha256") != task["packed_sha256"]:
                raise RuntimeError("backend matrix evidence mismatch")
            _save_npz(
                raw_path,
                raw_spins=raw.astype(np.int8, copy=False),
                perturbation_ids=np.arange(
                    task["perturbation_start"], task["perturbation_stop"], dtype=np.int32
                ),
                matrix_sha256=np.asarray(task["packed_sha256"]),
                task_name=np.asarray(task["task_name"]),
            )
            evidence = {
                "task_index": index,
                "task_name": task["task_name"],
                "started_utc": started_utc,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "wall_seconds": elapsed,
                "perturbation_start": task["perturbation_start"],
                "perturbation_stop": task["perturbation_stop"],
                "raw_path": str(raw_path),
                "raw_path_sha256": _sha256_file(raw_path),
                "backend_record": backend_record,
            }
            _write_json(record_path, evidence)
            print(
                f"COMPLETE task={index + 1}/{len(tasks)} rows={len(raw)} "
                f"seconds={elapsed:.1f}",
                flush=True,
            )
        raw_paths.append(raw_path)
        records.append(evidence)
        _write_json(
            args.output / "progress.json",
            {
                "status": "running",
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "completed_tasks": len(raw_paths),
                "total_tasks": len(tasks),
                "completed_perturbations": int(task["perturbation_stop"]),
            },
        )
    return raw_paths, records


def _select_hardware_winners(
    raw_paths: list[Path],
    tasks: list[dict[str, Any]],
    float_bank: np.ndarray,
    integer_bank: np.ndarray,
    exact_integer_winner: np.ndarray,
    exact_integer_ground: np.ndarray,
    features: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    n = len(float_bank)
    winner = np.empty(n, dtype=np.int32)
    candidate_min = np.empty(n, dtype=np.int32)
    gap = np.empty(n, dtype=np.int32)
    unique_count = np.empty(n, dtype=np.int32)
    min_candidate_count = np.empty(n, dtype=np.int32)
    task_index_by_perturbation = np.full(n, -1, dtype=np.int16)
    powers = (1 << np.arange(N_LOGICAL - 1, -1, -1, dtype=np.int64))
    audits: list[dict[str, Any]] = []
    for task, raw_path in zip(tasks, raw_paths):
        with np.load(raw_path, allow_pickle=False) as saved:
            raw = saved["raw_spins"]
            perturbation_ids = saved["perturbation_ids"].astype(np.int64)
        if raw.ndim != 2 or raw.shape[1] != task["packed_spins"]:
            raise RuntimeError(f"invalid raw shape in {raw_path}: {raw.shape}")
        expected_ids = np.arange(
            task["perturbation_start"], task["perturbation_stop"], dtype=np.int64
        )
        if not np.array_equal(perturbation_ids, expected_ids):
            raise RuntimeError(f"perturbation-id journal mismatch in {raw_path}")
        if len(perturbation_ids) != len(task["slices"]):
            raise RuntimeError(f"block/slice journal mismatch in {raw_path}")
        if len(raw) < 1:
            raise RuntimeError(f"empty raw result in {raw_path}")
        task_hits = []
        task_gaps = []
        for slot, perturbation_id in enumerate(perturbation_ids.tolist()):
            start, stop = task["slices"][slot]
            logical = decode_reference_spin(raw[:, start:stop])
            binary = spins_to_binary(logical).astype(np.int64)
            state_ids = np.unique(binary @ powers)
            unique_count[perturbation_id] = len(state_ids)
            int_energy = _matrix_energies(
                integer_bank[perturbation_id], features[state_ids], left, right
            )[0]
            minimum = int(int_energy.min())
            minima = state_ids[int_energy == minimum]
            min_candidate_count[perturbation_id] = len(minima)
            float_energy = _matrix_energies(
                float_bank[perturbation_id], features[minima], left, right
            )[0]
            best_float = float_energy.min()
            finalists = minima[float_energy == best_float]
            chosen = int(finalists.min())
            winner[perturbation_id] = chosen
            candidate_min[perturbation_id] = minimum
            gap[perturbation_id] = minimum - int(exact_integer_ground[perturbation_id])
            task_index_by_perturbation[perturbation_id] = int(task["task_index"])
            task_hits.append(gap[perturbation_id] == 0)
            task_gaps.append(gap[perturbation_id])
        audits.append(
            {
                "task_index": int(task["task_index"]),
                "raw_path": str(raw_path),
                "raw_path_sha256": _sha256_file(raw_path),
                "returned_rows": int(len(raw)),
                "blocks": len(perturbation_ids),
                "exact_integer_objective_hit_rate": float(np.mean(task_hits)),
                "maximum_integer_objective_gap": int(np.max(task_gaps)),
            }
        )
    if np.any(task_index_by_perturbation < 0):
        raise AssertionError("not every perturbation was assigned to a task")
    return {
        "winner": winner,
        "candidate_minimum_energy": candidate_min,
        "integer_objective_gap": gap,
        "unique_candidate_states": unique_count,
        "minimum_candidate_states": min_candidate_count,
        "task_index": task_index_by_perturbation,
        "objective_hit": gap == 0,
        "tie_resolved_winner_agreement": winner == exact_integer_winner,
    }, audits


def _histogram(winners: np.ndarray) -> np.ndarray:
    return np.bincount(np.asarray(winners, dtype=np.int64), minlength=N_STATES).astype(
        np.float64
    ) / len(winners)


def _distribution_metrics(
    observed: np.ndarray,
    target: np.ndarray,
    onehot: np.ndarray,
    binary: np.ndarray,
    base_energies: np.ndarray,
) -> dict[str, Any]:
    p = np.asarray(observed, dtype=np.float64)
    q = np.asarray(target, dtype=np.float64)
    p /= p.sum()
    q /= q.sum()
    midpoint = 0.5 * (p + q)
    p_positive = p > 0
    q_positive = q > 0
    js = 0.5 * float(np.sum(p[p_positive] * np.log(p[p_positive] / midpoint[p_positive])))
    js += 0.5 * float(np.sum(q[q_positive] * np.log(q[q_positive] / midpoint[q_positive])))
    p_mass = float(p[onehot].sum())
    q_mass = float(q[onehot].sum())
    conditional = None
    if p_mass > 0 and q_mass > 0:
        conditional = float(
            0.5 * np.abs(p[onehot] / p_mass - q[onehot] / q_mass).sum()
        )
    p_binary_mean = p @ binary
    q_binary_mean = q @ binary
    grouped = binary.reshape(N_STATES, 3, 4)
    p_pair = np.einsum("s,sia,sjb->iajb", p, grouped, grouped)
    q_pair = np.einsum("s,sia,sjb->iajb", q, grouped, grouped)
    return {
        "total_variation": float(0.5 * np.abs(p - q).sum()),
        "jensen_shannon_nats": js,
        "maximum_state_probability_error": float(np.abs(p - q).max()),
        "onehot_mass": p_mass,
        "target_onehot_mass": q_mass,
        "conditioned_onehot_total_variation": conditional,
        "binary_unary_marginal_mae": float(np.abs(p_binary_mean - q_binary_mean).mean()),
        "binary_pair_marginal_mae": float(np.abs(p_pair - q_pair).mean()),
        "mean_base_energy": float(np.dot(p, base_energies)),
        "target_mean_base_energy": float(np.dot(q, base_energies)),
        "entropy_nats": float(-np.sum(p[p_positive] * np.log(p[p_positive]))),
        "unique_observed_states": int(np.count_nonzero(p)),
    }


def _quantiles(values: np.ndarray) -> dict[str, float]:
    x = np.asarray(values, dtype=np.float64)
    return {
        "minimum": float(x.min()),
        "p2_5": float(np.quantile(x, 0.025)),
        "median": float(np.quantile(x, 0.5)),
        "p97_5": float(np.quantile(x, 0.975)),
        "maximum": float(x.max()),
    }


def _cluster_bootstrap(
    winners: np.ndarray,
    task_ids: np.ndarray,
    target: np.ndarray,
    *,
    repetitions: int,
    seed: int,
) -> dict[str, Any]:
    tasks = np.unique(task_ids)
    counts = np.stack(
        [np.bincount(winners[task_ids == task], minlength=N_STATES) for task in tasks]
    )
    rng = np.random.default_rng(seed)
    tv = np.empty(repetitions, dtype=np.float64)
    hit_mass = np.empty(repetitions, dtype=np.float64)
    for index in range(repetitions):
        selected = rng.integers(0, len(tasks), size=len(tasks))
        pooled = counts[selected].sum(axis=0).astype(np.float64)
        pooled /= pooled.sum()
        tv[index] = 0.5 * np.abs(pooled - target).sum()
        hit_mass[index] = pooled.sum()
    return {
        "independent_cluster": "one remote Kaiwu task",
        "clusters": int(len(tasks)),
        "repetitions": repetitions,
        "full_binary_tv": _quantiles(tv),
        "probability_mass_conservation": _quantiles(hit_mass),
    }


def _iid_baseline(
    target: np.ndarray, *, count: int, repetitions: int, seed: int
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    tv = np.empty(repetitions, dtype=np.float64)
    for index in range(repetitions):
        sample = rng.multinomial(count, target) / count
        tv[index] = 0.5 * np.abs(sample - target).sum()
    return {"repetitions": repetitions, "full_binary_tv": _quantiles(tv)}


def _aggregate_bars(
    distribution: np.ndarray, top: np.ndarray, onehot: np.ndarray
) -> np.ndarray:
    selected = np.asarray(distribution)[top]
    other_valid = float(np.asarray(distribution)[onehot].sum() - selected.sum())
    invalid = float(np.asarray(distribution)[~onehot].sum())
    return np.concatenate([selected, [other_valid, invalid]])


def _state_label(binary: np.ndarray) -> str:
    grouped = binary.reshape(3, 4)
    if np.all(grouped.sum(axis=1) == 1):
        return "".join(str(int(row.argmax()) + 1) for row in grouped)
    return "invalid"


def _plot_results(
    figure_dir: Path,
    distributions: dict[str, np.ndarray],
    metrics: dict[str, dict[str, Any]],
    binary: np.ndarray,
    onehot: np.ndarray,
    hardware: dict[str, np.ndarray],
) -> dict[str, str]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    target = distributions["exact_boltzmann"]
    valid_ids = np.flatnonzero(onehot)
    top = valid_ids[np.argsort(target[valid_ids])[-16:][::-1]]
    labels = [_state_label(binary[index]) for index in top] + ["other-valid", "invalid"]
    display = {
        "exact Boltzmann": distributions["exact_boltzmann"],
        "full-state Gumbel": distributions["full_state_gumbel"],
        "factor float exact-MAP": distributions["factor_float_exact_map"],
        "factor int8 exact-MAP": distributions["factor_integer_exact_map"],
        "real CIM factor-P&M": distributions["real_cim_factor_map"],
    }
    colors = ["#455A64", "#8E7CC3", "#4C9F70", "#E69F00", "#E64B73"]
    x = np.arange(len(labels))
    width = 0.16
    fig, ax = plt.subplots(figsize=(15.5, 6.7))
    for series, ((name, distribution), color) in enumerate(zip(display.items(), colors)):
        ax.bar(
            x + (series - 2) * width,
            _aggregate_bars(distribution, top, onehot),
            width=width,
            label=name,
            color=color,
            alpha=0.88,
        )
    ax.set_xticks(x, labels, rotation=35, ha="right")
    ax.set_ylabel("probability / empirical frequency")
    ax.set_title("Perturbed distribution: exact target vs exact controls vs real CIM")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, fontsize=9)
    fig.tight_layout()
    top_path = figure_dir / "perturbed_distribution_top16.png"
    fig.savefig(top_path, dpi=190)
    fig.savefig(top_path.with_suffix(".svg"))
    plt.close(fig)

    names = list(metrics)
    tv = [metrics[name]["total_variation"] for name in names]
    conditional = [
        metrics[name]["conditioned_onehot_total_variation"] or 0.0 for name in names
    ]
    mass = [metrics[name]["onehot_mass"] for name in names]
    short = ["full-state", "factor-float", "factor-int8", "real-CIM"]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].bar(x - 0.18, tv, 0.36, label="full 4096-state TV", color="#4C78A8")
    axes[0].bar(x + 0.18, conditional, 0.36, label="conditional one-hot TV", color="#F58518")
    axes[0].set_xticks(x, short, rotation=20)
    axes[0].set_ylabel("total variation")
    axes[0].legend(fontsize=9)
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(x, mass, color="#54A24B")
    axes[1].axhline(float(target[onehot].sum()), color="black", linestyle="--", label="exact target")
    axes[1].set_xticks(x, short, rotation=20)
    axes[1].set_ylim(0, 1.03)
    axes[1].set_ylabel("one-hot probability mass")
    axes[1].legend(fontsize=9)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    error_path = figure_dir / "perturbation_error_decomposition.png"
    fig.savefig(error_path, dpi=190)
    fig.savefig(error_path.with_suffix(".svg"))
    plt.close(fig)

    gaps = hardware["integer_objective_gap"]
    task_ids = hardware["task_index"]
    unique_tasks = np.unique(task_ids)
    hit_rates = [float(np.mean(hardware["objective_hit"][task_ids == task])) for task in unique_tasks]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    values, frequencies = np.unique(gaps, return_counts=True)
    axes[0].bar(values.astype(str), frequencies / len(gaps), color="#B279A2")
    axes[0].set_xlabel("integer objective gap")
    axes[0].set_ylabel("fraction of perturbations")
    axes[0].set_title("Real-CIM candidate gap to exact int8 ground")
    axes[1].plot(unique_tasks, hit_rates, marker="o", markersize=3, linewidth=1)
    axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel("remote task index")
    axes[1].set_ylabel("exact-objective hit rate")
    axes[1].set_title("MAP hit rate by independent remote task")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    solver_path = figure_dir / "real_cim_map_solver_audit.png"
    fig.savefig(solver_path, dpi=190)
    fig.savefig(solver_path.with_suffix(".svg"))
    plt.close(fig)
    return {
        "top16": str(top_path),
        "error_decomposition": str(error_path),
        "solver_audit": str(solver_path),
    }


def _analyze_and_report(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    tasks: list[dict[str, Any]],
    raw_paths: list[Path],
    task_records: list[dict[str, Any]],
) -> dict[str, Any]:
    inputs = args.output / "inputs"
    float_bank = np.load(inputs / "perturbed_float_matrices.npy", allow_pickle=False)
    integer_bank = np.load(inputs / "perturbed_integer_matrices.npy", allow_pickle=False)
    with np.load(inputs / "exact_references.npz", allow_pickle=False) as exact:
        binary = exact["binary_states"]
        raw = exact["canonical_raw_states"]
        onehot = exact["onehot_mask"].astype(bool)
        base_energies = exact["base_energies"]
        target_probability = exact["target_probability"]
        full_state_winner = exact["full_state_winner"]
        float_winner = exact["float_winner"]
        integer_winner = exact["integer_winner"]
        integer_ground_energy = exact["integer_ground_energy"]
        integer_ground_count = exact["integer_ground_count"]
    left, right, features = _upper_features(raw)
    hardware, raw_audits = _select_hardware_winners(
        raw_paths,
        tasks,
        float_bank,
        integer_bank,
        integer_winner,
        integer_ground_energy,
        features,
        left,
        right,
    )
    if len(hardware["winner"]) != args.perturbations:
        raise AssertionError("one-vote-per-perturbation conservation failed")
    distributions = {
        "exact_boltzmann": target_probability,
        "full_state_gumbel": _histogram(full_state_winner),
        "factor_float_exact_map": _histogram(float_winner),
        "factor_integer_exact_map": _histogram(integer_winner),
        "real_cim_factor_map": _histogram(hardware["winner"]),
    }
    metrics = {
        name: _distribution_metrics(
            distribution, target_probability, onehot, binary, base_energies
        )
        for name, distribution in distributions.items()
        if name != "exact_boltzmann"
    }
    task_ids = hardware["task_index"]
    bootstrap = _cluster_bootstrap(
        hardware["winner"],
        task_ids,
        target_probability,
        repetitions=args.bootstrap_repetitions,
        seed=args.analysis_seed,
    )
    iid = _iid_baseline(
        target_probability,
        count=args.perturbations,
        repetitions=args.iid_repetitions,
        seed=args.analysis_seed + 1,
    )
    figures = _plot_results(
        args.figure_dir, distributions, metrics, binary, onehot, hardware
    )
    _save_npz(
        args.output / "analysis_arrays.npz",
        **{f"distribution_{key}": value for key, value in distributions.items()},
        **hardware,
        integer_ground_count=integer_ground_count,
    )
    total_remote_seconds = float(sum(record.get("wall_seconds", 0.0) for record in task_records))
    results = {
        "status": "complete",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": manifest["configuration"],
        "runtime": {
            **manifest["runtime"],
            "kaiwu": metadata.version("kaiwu"),
            "kaiwu_community": metadata.version("kaiwu-community"),
        },
        "banks": manifest["banks"],
        "calibration_summary": manifest["calibration_summary"],
        "probability_protocol": {
            "independent_perturbations": args.perturbations,
            "votes": int(len(hardware["winner"])),
            "raw_candidate_rows_per_block": args.sample_number,
            "raw_candidate_rows_are_probability_votes": False,
            "one_winner_vote_per_perturbation": True,
            "invalid_winners_retained": True,
            "gibbs_correction_sweeps": 0,
            "local_repair_moves": 0,
            "sudoku_oracle_used_for_selection": False,
        },
        "metrics_vs_exact_float_boltzmann": metrics,
        "solver_audit": {
            "exact_integer_objective_hit_rate": float(np.mean(hardware["objective_hit"])),
            "tie_resolved_winner_agreement": float(
                np.mean(hardware["tie_resolved_winner_agreement"])
            ),
            "integer_objective_gap": _quantiles(hardware["integer_objective_gap"]),
            "unique_candidate_states": _quantiles(hardware["unique_candidate_states"]),
            "exact_integer_ground_set_size": _quantiles(integer_ground_count),
            "tasks": len(tasks),
            "total_remote_wall_seconds": total_remote_seconds,
        },
        "task_cluster_bootstrap": bootstrap,
        "iid_multinomial_finite_sample_baseline": iid,
        "figures": figures,
        "tasks": [{**record, **audit} for record, audit in zip(task_records, raw_audits)],
        "evidence": {
            "manifest_sha256": _sha256_file(args.output / "run_manifest.json"),
            "analysis_arrays_sha256": _sha256_file(args.output / "analysis_arrays.npz"),
            "raw_task_files": len(raw_paths),
            "all_raw_rows_saved": True,
        },
    }
    _write_json(args.output / "results.json", results)
    _write_report(args.report, results)
    return results


def _fmt(value: float | None, digits: int = 6) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _write_report(path: Path, results: dict[str, Any]) -> None:
    cfg = results["configuration"]
    banks = results["banks"]
    metrics = results["metrics_vs_exact_float_boltzmann"]
    solver = results["solver_audit"]
    figures = results["figures"]
    relative_figures = {
        key: os.path.relpath(value, start=path.parent) for key, value in figures.items()
    }
    labels = (
        ("full_state_gumbel", "完整状态 Gumbel（有限样本基线）"),
        ("factor_float_exact_map", "factor-Gumbel + 浮点精确 MAP"),
        ("factor_integer_exact_map", "factor-Gumbel + int8 精确 MAP"),
        ("real_cim_factor_map", "factor-Gumbel + 真实 CIM MAP"),
    )
    lines = [
        "# 真实 CIM 独立扰动分布实验报告",
        "",
        f"> 完成时间：`{results['completed_utc']}`  ",
        f"> 运行：`{cfg['run_id']}`  ",
        f"> 真机任务：`{solver['tasks']}` 个；独立扰动/最终票数：`{cfg['perturbations']}`  ",
        f"> 每块内部候选：`{cfg['sample_number']}` 行；Gibbs 修正：`0`；局部修复：`0`",
        "",
        "## 结论",
        "",
        "这次测试使用了真正的独立扰动，不再把同一矩阵的 raw Sampling 行频率当作目标分布。"
        "每个 Gumbel 扰动只生成一个 Hamiltonian block；CIM 返回的多行只构成该 block 的 MAP"
        "候选池，最终严格投一票。",
        "",
        f"真实 CIM 端到端 full-binary TV 为 "
        f"`{metrics['real_cim_factor_map']['total_variation']:.6f}`，one-hot 条件 TV 为 "
        f"`{_fmt(metrics['real_cim_factor_map']['conditioned_onehot_total_variation'])}`。"
        f"精确整数目标命中率为 `{solver['exact_integer_objective_hit_rate']:.4%}`；因此可以把"
        " factor 近似、int8 量化和 CIM 求解误差分开，而不是把所有误差都归给硬件。",
        "",
        f"![扰动分布主图]({relative_figures['top16']})",
        "",
        "## 1. 为什么上一轮不够",
        "",
        "上一轮零点保持真机实验把相同矩阵重复放入 block，统计的是 CIM Sampling 原始行频率。"
        "本实验按 Perturb-and-MAP 协议：先对每个 block 独立加 factor-Gumbel，再用 CIM 近似求"
        "扰动后 MAP。概率来自 5000 个独立扰动的 winner 频率，而不是一个 block 内 2000 行的重复率。",
        "",
        "## 2. 固定模型与扰动协议",
        "",
        f"- 条件题面：`{cfg['conditional_clues']}`，自由格：`{cfg['free_cells']}`；",
        f"- 12 个逻辑自旋 + 1 个参考自旋，共 13 spins/block；",
        f"- one-hot penalty：`{cfg['onehot_penalty']}`；",
        f"- 冻结尺度：unary=`{cfg['unary_scale']}`，pairwise=`{cfg['pairwise_scale']}`；",
        f"- 独立扰动：`{cfg['perturbations']}`，每个扰动一票；",
        f"- 1000-spin 任务最多打包 `{cfg['blocks_per_task']}` 个 block；",
        f"- 每个 block 的 CIM 内部候选行数：`{cfg['sample_number']}`。",
        "",
        "`unary=0.225 / pairwise=0.725` 在独立 20 万次离线精确校准中优于旧的"
        " `0.2 / 0.9`；正式真机使用另一组 seed，校准数据没有进入本表。factor-Gumbel 本身仍是"
        "对完整状态 Gumbel 的结构化近似，所以即使 MAP 求解完全准确，TV 也不必为零。",
        "",
        "## 3. 保零 int8 映射",
        "",
        "先冻结全部正式扰动矩阵，再用同一个正倍率",
        "",
        "\\[",
        "S=\\min\\!\\left(\\frac{127}{\\max M^+},\\frac{128}{|\\min M^-|}\\right),",
        "\\qquad Q=\\operatorname{round}(SM).",
        "\\]",
        "",
        f"本次 `S={cfg['common_scale']:.9g}`，整数范围 "
        f"`[{banks['integer_minimum']}, {banks['integer_maximum']}]`。精确零变成非零的数量为 "
        f"`{banks['zero_mapped_nonzero_count']}`；非零舍入成零的比例为 "
        f"`{banks['nonzero_collapsed_to_zero_fraction']:.4%}`。没有仿射零点、裁剪或溢出重采样。",
        "",
        "## 4. 分布误差分解",
        "",
        "| 分布 | full 4096-state TV | JS (nats) | one-hot mass | 条件 one-hot TV | unary MAE | pair MAE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in labels:
        value = metrics[key]
        lines.append(
            f"| {label} | {value['total_variation']:.6f} | "
            f"{value['jensen_shannon_nats']:.6f} | {value['onehot_mass']:.6f} | "
            f"{_fmt(value['conditioned_onehot_total_variation'])} | "
            f"{value['binary_unary_marginal_mae']:.6f} | "
            f"{value['binary_pair_marginal_mae']:.6f} |"
        )
    lines.extend(
        [
            "",
            f"![误差分解]({relative_figures['error_decomposition']})",
            "",
            "读表顺序：",
            "",
            "1. exact Boltzmann → full-state Gumbel：5000 票本身的有限样本误差；",
            "2. full-state → factor float：结构化 factor 扰动近似；",
            "3. factor float → factor int8：保零量化与整数并列；",
            "4. factor int8 → real CIM：真实硬件近似 MAP 的求解误差。",
            "",
            "## 5. CIM 是否找到每个扰动的 MAP",
            "",
            f"- exact int8 objective hit：`{solver['exact_integer_objective_hit_rate']:.4%}`；",
            f"- 经过预注册 tie-break 后 winner agreement："
            f"`{solver['tie_resolved_winner_agreement']:.4%}`；",
            f"- 最大整数 objective gap：`{solver['integer_objective_gap']['maximum']:.0f}`；",
            f"- 每块返回的唯一候选状态中位数："
            f"`{solver['unique_candidate_states']['median']:.1f}`。",
            "",
            f"![CIM MAP 求解审计]({relative_figures['solver_audit']})",
            "",
            "同一整数最低能量可能对应多个状态。选择规则在运行前固定为：先取返回候选中的最低"
            "整数能量；若并列，用该扰动的原始浮点能量；仍并列则取最小 state id。所有非法"
            "one-hot winner 都保留到 `invalid` 桶，不拒绝、不补采。",
            "",
            "## 6. 统计口径",
            "",
            f"- 真机 task-cluster bootstrap：`{results['task_cluster_bootstrap']['clusters']}` 个"
            "远程任务作为独立簇；",
            f"- real-CIM TV 的 cluster 95% 区间："
            f"`[{results['task_cluster_bootstrap']['full_binary_tv']['p2_5']:.6f}, "
            f"{results['task_cluster_bootstrap']['full_binary_tv']['p97_5']:.6f}]`；",
            f"- 从精确目标直接抽 5000 票的 IID TV 中位基线："
            f"`{results['iid_multinomial_finite_sample_baseline']['full_binary_tv']['median']:.6f}`。",
            "",
            "同一 packed task 中的 block 及返回行可能相关，因此置信区间不把 5000 个 winner"
            "简单当作完全 IID。主结果仍是一次冻结协议的 5000 票点估计。",
            "",
            "## 7. 证据与复现",
            "",
            f"- checkpoint SHA-256：`{cfg['checkpoint_sha256']}`；",
            f"- 离线扰动校准 SHA-256：`{cfg['calibration_sha256']}`；",
            f"- float 扰动 bank SHA-256：`{banks['float_bank_sha256']}`；",
            f"- int8 bank SHA-256：`{banks['integer_bank_sha256']}`；",
            f"- 原始真机文件：`{results['evidence']['raw_task_files']}` 个，全部保存；",
            f"- 结果：`{cfg['output'] if 'output' in cfg else '见输出目录'}/results.json`；",
            "- 凭证值没有写入 manifest、结果或报告。",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-remote", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--run-id", default="real_perturb_dist_20261203a")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/train-cim-allrows-lr030-sweep-20261129a/model.pt"),
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=Path("outputs/pure-cim-allrows-pertprob-val1-r3000-20261201a/results.json"),
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("outputs/factor-gumbel-scale-calibration-20261202a/results.json"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/real-perturbed-distribution-20261203a")
    )
    parser.add_argument(
        "--report", type=Path, default=Path("REAL_PERTURBED_CIM_DISTRIBUTION_REPORT.md")
    )
    parser.add_argument(
        "--figure-dir", type=Path, default=Path("figures/real_perturbed_distribution")
    )
    parser.add_argument("--perturbations", type=int, default=5000)
    parser.add_argument("--sample-number", type=int, default=2000)
    parser.add_argument("--onehot-penalty", type=float, default=8.0)
    parser.add_argument("--unary-scale", type=float, default=0.225)
    parser.add_argument("--pairwise-scale", type=float, default=0.725)
    parser.add_argument("--perturbation-seed", type=int, default=2026120301)
    parser.add_argument("--full-state-seed", type=int, default=2026120302)
    parser.add_argument("--analysis-seed", type=int, default=2026120303)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--iid-repetitions", type=int, default=1200)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--max-network-attempts", type=int, default=5)
    parser.add_argument("--kaiwu-project-no")
    args = parser.parse_args()
    if args.perturbations != 5000:
        parser.error("the preregistered real experiment requires exactly 5000 perturbations")
    if args.sample_number != 2000:
        parser.error("the preregistered MAP audit requires sample_number=2000")
    if args.bootstrap_repetitions < 100 or args.iid_repetitions < 100:
        parser.error("analysis repetition counts must each be at least 100")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        parser.error("output already exists; use a fresh path or pass --resume")

    manifest, tasks = _prepare(args)
    # The output path is deliberately made explicit in results/report metadata.
    manifest["configuration"]["output"] = str(args.output)
    manifest_path = args.output / "run_manifest.json"
    if manifest_path.exists() and args.resume:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        _resume_guard(previous, manifest)
    _write_json(manifest_path, manifest)
    if args.prepare_only:
        print(
            json.dumps(
                {
                    "status": "configured",
                    "manifest": str(manifest_path),
                    "tasks": len(tasks),
                    "perturbations": args.perturbations,
                    "common_scale": manifest["configuration"]["common_scale"],
                    "integer_range": [
                        manifest["banks"]["integer_minimum"],
                        manifest["banks"]["integer_maximum"],
                    ],
                    "float_integer_winner_agreement": manifest["banks"][
                        "float_integer_winner_agreement"
                    ],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    if not args.confirm_remote:
        parser.error("pass --confirm-remote to submit the 66 real Kaiwu Sampling tasks")
    if not os.environ.get("LICENSE_USER_ID") or not os.environ.get("LICENSE_SDK_CODE"):
        parser.error("LICENSE_USER_ID and LICENSE_SDK_CODE are required")
    for proxy in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        if os.environ.get(proxy):
            parser.error(f"proxy variable {proxy} must be unset")
    raw_paths, task_records = _run_remote(args, tasks)
    results = _analyze_and_report(args, manifest, tasks, raw_paths, task_records)
    _write_json(
        args.output / "progress.json",
        {
            "status": "complete",
            "completed_utc": results["completed_utc"],
            "completed_tasks": len(tasks),
            "completed_perturbations": args.perturbations,
        },
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "results": str(args.output / "results.json"),
                "report": str(args.report),
                "real_cim_tv": results["metrics_vs_exact_float_boltzmann"][
                    "real_cim_factor_map"
                ]["total_variation"],
                "exact_integer_objective_hit_rate": results["solver_audit"][
                    "exact_integer_objective_hit_rate"
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

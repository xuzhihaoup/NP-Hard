#!/usr/bin/env python3
"""Real-CIM inference for the 80-round model with two queens clamped to one."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

import run_real_cim_inference as base
from cram4x4_cim.kaiwu_backend import KaiwuBackend
from nqueens_cim.energy import BinaryEnergy
from nqueens_cim.inference import (
    compile_zero_perturbation_contract,
    load_trained_model,
    model_parameter_sha256,
    select_first_float_minimum,
    validate_sampler_against_contract,
)
from nqueens_cim.problem import conflict_counts, enumerate_solutions, is_valid_board
from nqueens_cim.sampling import BinaryCIMSampler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = (
    PROJECT_ROOT
    / "outputs"
    / "n8-rawfreq-p50-r2000-x80-1000-real-20261215"
    / "model.pt"
)
PLAN = (
    PROJECT_ROOT
    / "outputs"
    / "n8-x80-two-clue-zero104-r2000-1000-plan-20261215"
)
OUTPUT = (
    PROJECT_ROOT
    / "outputs"
    / "n8-x80-two-clue-zero104-r2000-1000-real-20261215"
)
RUN_ID = "nq8_x80_c2_zero104_20261215"
SEED = 20261215
REPLICAS = 104
SAMPLE_NUMBER = 2000
# One-based clues: (row 1, column 5), (row 2, column 3).
CLUE_INDICES = np.asarray([4, 10], dtype=np.int64)
SOURCE_FILES = (
    Path(__file__).resolve(),
    PROJECT_ROOT / "scripts" / "run_real_cim_inference.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "problem.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "energy.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "encoding.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "sampling.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "inference.py",
    PROJECT_ROOT.parent
    / "cram4x4_cim"
    / "src"
    / "cram4x4_cim"
    / "kaiwu_backend.py",
    PROJECT_ROOT.parent
    / "cram4x4_cim"
    / "src"
    / "cram4x4_cim"
    / "encoding.py",
    PROJECT_ROOT.parent
    / "cram9x9_cim"
    / "src"
    / "cram9x9_cim"
    / "encoding.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


def _source_hashes() -> dict[str, str]:
    return {str(path.resolve()): _sha256(path) for path in SOURCE_FILES}


def condition_on_ones(
    energy: BinaryEnergy,
    fixed_indices: np.ndarray,
) -> tuple[BinaryEnergy, np.ndarray]:
    """Eliminate binary variables fixed to one, preserving exact energy."""

    fixed = np.asarray(fixed_indices, dtype=np.int64).reshape(-1)
    if (
        len(fixed) == 0
        or len(np.unique(fixed)) != len(fixed)
        or np.any(fixed < 0)
        or np.any(fixed >= energy.n_bits)
    ):
        raise ValueError("fixed indices must be distinct valid variables")
    fixed_mask = np.zeros(energy.n_bits, dtype=bool)
    fixed_mask[fixed] = True
    free = np.flatnonzero(~fixed_mask)
    remap = np.full(energy.n_bits, -1, dtype=np.int64)
    remap[free] = np.arange(len(free), dtype=np.int64)
    unary = energy.unary[free].copy()
    offset = float(energy.offset + energy.unary[fixed].sum())
    new_pairs: list[tuple[int, int]] = []
    new_costs: list[float] = []
    for (left, right), cost in zip(
        energy.pairs, energy.pair_costs, strict=True
    ):
        left_fixed = bool(fixed_mask[left])
        right_fixed = bool(fixed_mask[right])
        if left_fixed and right_fixed:
            offset += float(cost)
        elif left_fixed:
            unary[remap[right]] += float(cost)
        elif right_fixed:
            unary[remap[left]] += float(cost)
        else:
            new_pairs.append((int(remap[left]), int(remap[right])))
            new_costs.append(float(cost))
    return (
        BinaryEnergy(
            unary=unary,
            pair_costs=np.asarray(new_costs, dtype=np.float64),
            pairs=np.asarray(new_pairs, dtype=np.int64).reshape(-1, 2),
            offset=offset,
        ),
        free,
    )


def _restore(free_states: np.ndarray, free_indices: np.ndarray) -> np.ndarray:
    values = np.asarray(free_states, dtype=np.int8)
    full = np.zeros((len(values), 64), dtype=np.int8)
    full[:, free_indices] = values
    full[:, CLUE_INDICES] = 1
    return full


def _sampler(backend: object, *, evidence_dir: Path) -> BinaryCIMSampler:
    return BinaryCIMSampler(
        backend=backend,  # type: ignore[arg-type]
        evidence_dir=evidence_dir,
        task_prefix=RUN_ID,
        reference_spins=4,
        synchronization_penalty=1.984375,
        unary_scale=0.0,
        pairwise_scale=0.0,
        quantization_scale_ceiling=128.0,
        sample_number=SAMPLE_NUMBER,
        max_physical_spins=1000,
        requested_device_profile="spqc-1000",
        task_mode="sampling",
        candidate_policy="blockwise_map",
        maximum_remote_tasks=7,
    )


def _reviewed_contract() -> tuple[dict[str, Any], np.ndarray, BinaryEnergy, np.ndarray]:
    model, payload = load_trained_model(CHECKPOINT, require_complete=True)
    if model.n != 8 or int(payload["step"]) != 79:
        raise ValueError("two-clue inference requires the completed 80-round model")
    full_energy = model.to_binary_energy()
    conditioned, free = condition_on_ones(full_energy, CLUE_INDICES)
    sampler = _sampler(object(), evidence_dir=OUTPUT)
    compiler, blocks = compile_zero_perturbation_contract(
        conditioned,
        sampler,
        replicas=REPLICAS,
        seed=SEED,
        step=0,
    )
    if (
        compiler["logical_spins_per_block"] != 62
        or compiler["physical_spins_per_block"] != 66
        or compiler["blocks_per_task"] != 15
        or compiler["planned_remote_tasks"] != 7
        or compiler["exact_zero_to_nonzero"] != 0
    ):
        raise RuntimeError("conditioned compiler contract is unexpected")
    contract = {
        "schema": "nqueens-n8-two-clue-cim-contract-v1",
        "checkpoint": str(CHECKPOINT.resolve()),
        "checkpoint_sha256": _sha256(CHECKPOINT),
        "model_parameter_sha256": model_parameter_sha256(model),
        "checkpoint_step": 79,
        "run_id": RUN_ID,
        "seed": SEED,
        "clues_one_based": [[1, 5], [2, 3]],
        "fixed_one_indices": CLUE_INDICES.tolist(),
        "free_indices": free.tolist(),
        "conditioned_offset": float(conditioned.offset),
        "source_sha256": _source_hashes(),
        "compiler": compiler,
    }
    return contract, blocks, full_energy, free


def _preflight() -> int:
    if PLAN.exists() and any(PLAN.iterdir()):
        raise SystemExit("refusing to overwrite nonempty two-clue preflight")
    PLAN.mkdir(parents=True, exist_ok=True)
    contract, blocks, _, _ = _reviewed_contract()
    matrix_path = PLAN / "integer_blocks.npz"
    np.savez_compressed(matrix_path, integer_blocks=blocks)
    payload = {
        "status": "passed-no-remote-submission",
        "remote_tasks_submitted": 0,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "contract": contract,
        "artifacts": {
            "integer_blocks": {
                "path": str(matrix_path.resolve()),
                "sha256": _sha256(matrix_path),
                "array_sha256": _array_sha256(blocks),
            }
        },
    }
    base._atomic_json(PLAN / "preflight.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _load_plan(current: dict[str, Any], blocks: np.ndarray) -> str:
    path = PLAN / "preflight.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("status") != "passed-no-remote-submission"
        or payload.get("contract") != current
        or payload.get("remote_tasks_submitted") != 0
    ):
        raise ValueError("two-clue preflight differs from current contract")
    artifact = payload.get("artifacts", {}).get("integer_blocks", {})
    matrix_path = Path(str(artifact.get("path", ""))).resolve()
    if (
        matrix_path != (PLAN / "integer_blocks.npz").resolve()
        or not matrix_path.is_file()
        or artifact.get("sha256") != _sha256(matrix_path)
        or artifact.get("array_sha256") != _array_sha256(blocks)
    ):
        raise ValueError("two-clue preflight matrix evidence changed")
    return _sha256(path)


def _run() -> int:
    contract, blocks, full_energy, free = _reviewed_contract()
    preflight_sha256 = _load_plan(contract, blocks)
    results_path = OUTPUT / "results.json"
    if results_path.is_file():
        print(results_path.read_text(encoding="utf-8"))
        return 0
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not os.environ.get("LICENSE_USER_ID") or not os.environ.get(
        "LICENSE_SDK_CODE"
    ):
        raise SystemExit("Kaiwu credentials are required")
    base._clear_proxy_environment_for_kaiwu()
    backend = KaiwuBackend(
        checkpoint_dir=OUTPUT / "kaiwu_checkpoints",
        poll_seconds=3.0,
        timeout_seconds=1800.0,
        max_attempts=20,
        project_no=None,
    )
    sampler = _sampler(backend, evidence_dir=OUTPUT)
    batch = sampler.sample(
        condition_on_ones(full_energy, CLUE_INDICES)[0],
        perturbations=REPLICAS,
        temperature=1.0,
        rng=np.random.default_rng(SEED),
        step=0,
    )
    validate_sampler_against_contract(
        batch.diagnostics,
        contract["compiler"],
        require_hardware=True,
    )
    if not np.array_equal(
        batch.source_perturbation_ids,
        np.arange(REPLICAS, dtype=np.int64),
    ):
        raise RuntimeError("conditioned candidates do not cover every replica")
    states = _restore(batch.states, free)
    if not bool(np.all(states[:, CLUE_INDICES] == 1)):
        raise RuntimeError("restored candidates violated a fixed clue")
    selected, energies = select_first_float_minimum(full_energy, states)
    valid = np.asarray([is_valid_board(state, 8) for state in states], dtype=bool)
    known = enumerate_solutions(8)
    lookup = {
        np.ascontiguousarray(board).tobytes(): index
        for index, board in enumerate(known)
    }
    covered = {
        lookup[np.ascontiguousarray(state).tobytes()]
        for state, accepted in zip(states, valid, strict=True)
        if accepted
    }
    unique = int(len(np.unique(states, axis=0)))
    selected_state = states[selected]
    candidates_path = OUTPUT / "candidates.npz"
    diagnostics_path = OUTPUT / "sampler_diagnostics.json"
    base._atomic_npz(
        candidates_path,
        states=states,
        free_states=batch.states,
        source_perturbation_ids=batch.source_perturbation_ids,
        float_energies=energies,
        valid_reporting_only=valid,
    )
    base._atomic_json(diagnostics_path, batch.diagnostics)
    results = {
        "schema": "nqueens-n8-two-clue-real-cim-inference-v1",
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": RUN_ID,
        "clues_one_based": [[1, 5], [2, 3]],
        "selection": {
            "rule": "first minimum under the full trained float energy",
            "nqueens_oracle_used": False,
            "selected_index": selected,
            "selected_state": selected_state.astype(int).tolist(),
            "selected_float_energy": float(energies[selected]),
            "selected_valid_reporting_only": bool(valid[selected]),
            "selected_conflicts_reporting_only": conflict_counts(
                selected_state, 8
            ),
            "clues_preserved": bool(
                np.all(selected_state[CLUE_INDICES] == 1)
            ),
        },
        "summary": {
            "replicas": REPLICAS,
            "candidate_count": REPLICAS,
            "unique_candidate_count": unique,
            "duplicate_rate": float(1.0 - unique / REPLICAS),
            "valid_candidate_count_reporting_only": int(valid.sum()),
            "valid_candidate_rate_reporting_only": float(valid.mean()),
            "covered_labelled_solution_modes_reporting_only": len(covered),
            "available_labelled_solution_modes": len(known),
            "all_candidates_preserved_clues": bool(
                np.all(states[:, CLUE_INDICES] == 1)
            ),
        },
        "evidence": {
            "checkpoint": str(CHECKPOINT.resolve()),
            "checkpoint_sha256": _sha256(CHECKPOINT),
            "preflight": str((PLAN / "preflight.json").resolve()),
            "preflight_sha256": preflight_sha256,
            "contract": contract,
            "candidates_path": str(candidates_path.resolve()),
            "candidates_sha256": _sha256(candidates_path),
            "sampler_diagnostics_path": str(diagnostics_path.resolve()),
            "sampler_diagnostics_sha256": _sha256(diagnostics_path),
        },
    }
    base._atomic_json(results_path, results)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("preflight", "inference-run"))
    args = parser.parse_args()
    try:
        return _preflight() if args.mode == "preflight" else _run()
    except (ValueError, RuntimeError, OSError, json.JSONDecodeError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    raise SystemExit(main())

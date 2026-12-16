"""Oracle-free zero-perturbation inference for a trained binary N-Queens BM."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cram4x4_cim.kaiwu_backend import pack_blocks

from .energy import BinaryBM, BinaryEnergy
from .problem import conflict_counts, enumerate_solutions, is_valid_board
from .sampling import BinaryCIMSampler


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(array).tobytes(order="C")
    ).hexdigest()


def model_parameter_sha256(model: BinaryBM) -> str:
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


def load_trained_model(
    checkpoint: str | Path,
    *,
    require_complete: bool = True,
) -> tuple[BinaryBM, dict[str, Any]]:
    """Load K/B from a final training model artifact and verify its dimensions."""

    path = Path(checkpoint).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"checkpoint does not exist: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a mapping")
    n = int(payload.get("n", 0))
    if n < 1:
        raise ValueError("checkpoint omits a valid board size")
    model = BinaryBM(n)
    if payload.get("K") is None or payload.get("B") is None:
        raise ValueError("checkpoint omits K or B")
    if not isinstance(payload["K"], torch.Tensor) or not isinstance(
        payload["B"], torch.Tensor
    ):
        raise ValueError("checkpoint K/B must be tensors")
    if tuple(payload["K"].shape) != tuple(model.K.shape):
        raise ValueError("checkpoint K shape does not match board size")
    if tuple(payload["B"].shape) != tuple(model.B.shape):
        raise ValueError("checkpoint B shape does not match board size")
    if payload["K"].dtype != model.K.dtype or payload["B"].dtype != model.B.dtype:
        raise ValueError("checkpoint K/B dtype differs from the trained model dtype")
    if not bool(torch.isfinite(payload["K"]).all()) or not bool(
        torch.isfinite(payload["B"]).all()
    ):
        raise ValueError("checkpoint K/B contain non-finite values")
    if require_complete:
        config = payload.get("config")
        if not isinstance(config, dict):
            raise ValueError("final model omits its training config")
        steps = int(config.get("steps", 0))
        if steps < 1 or int(payload.get("step", -2)) != steps - 1:
            raise ValueError("checkpoint is not the final configured training step")
    with torch.no_grad():
        model.K.copy_(payload["K"])
        model.B.copy_(payload["B"])
    return model, payload


def compile_zero_perturbation_contract(
    energy: BinaryEnergy,
    sampler: BinaryCIMSampler,
    *,
    replicas: int = 104,
    seed: int = 20261209,
    step: int = 0,
) -> tuple[dict[str, Any], np.ndarray]:
    """Compile the exact matrices and schedule without calling a backend."""

    if replicas < 1:
        raise ValueError("replicas must be positive")
    if sampler.unary_scale != 0.0 or sampler.pairwise_scale != 0.0:
        raise ValueError("formal inference requires zero perturbation scales")
    rng = np.random.default_rng(seed)
    blocks, metadata, logical_spins = sampler._compile_blocks(  # noqa: SLF001
        energy,
        perturbations=replicas,
        temperature=1.0,
        rng=rng,
    )
    physical_spins = logical_spins + sampler.reference_spins
    blocks_per_task = sampler.max_physical_spins // physical_spins
    if blocks_per_task < 1:
        raise ValueError("one inference replica exceeds the spin capacity")
    block_stack = np.stack(blocks)
    block_hashes = [sha256_array(block) for block in blocks]
    if len(set(block_hashes)) != 1:
        raise RuntimeError("zero-perturbation replicas compiled to different matrices")
    order = np.asarray(rng.permutation(replicas), dtype=np.int64)
    tasks: list[dict[str, Any]] = []
    for shard, start in enumerate(range(0, replicas, blocks_per_task)):
        ids = order[start : start + blocks_per_task]
        packed, _ = pack_blocks(
            [blocks[int(index)] for index in ids],
            max_spins=sampler.max_physical_spins,
        )
        packed_hash = sha256_array(packed)
        tasks.append(
            {
                "shard": shard,
                "perturbation_ids": ids.tolist(),
                "task_name": (
                    f"{sampler.task_prefix}_s{step:04d}_p{shard:04d}_"
                    f"{packed_hash[:12]}"
                ),
                "packed_matrix_sha256": packed_hash,
                "packed_shape": list(packed.shape),
            }
        )
    exact_zero_to_nonzero = sum(
        int(record["exact_zero_to_nonzero"]) for record in metadata
    )
    contract = {
        "schema": "nqueens-zero-perturbation-cim-contract-v1",
        "replicas": int(replicas),
        "seed": int(seed),
        "step": int(step),
        "candidate_policy": "blockwise_map",
        "nqueens_oracle_filtering": False,
        "unary_scale": 0.0,
        "pairwise_scale": 0.0,
        "logical_spins_per_block": int(logical_spins),
        "reference_spins_per_block": int(sampler.reference_spins),
        "physical_spins_per_block": int(physical_spins),
        "max_physical_spins": int(sampler.max_physical_spins),
        "requested_device_profile": str(sampler.requested_device_profile),
        "blocks_per_task": int(blocks_per_task),
        "planned_remote_tasks": int(len(tasks)),
        "sample_number": int(sampler.sample_number),
        "quantization_scale_ceiling": float(
            sampler.quantization_scale_ceiling
        ),
        "common_quantization_scale": float(
            metadata[0]["common_step_scale"]
        ),
        "integer_minimum": int(block_stack.min()),
        "integer_maximum": int(block_stack.max()),
        "exact_zero_to_nonzero": int(exact_zero_to_nonzero),
        "unique_integer_matrix_sha256": sorted(set(block_hashes)),
        "integer_blocks_sha256": sha256_array(block_stack),
        "tasks": tasks,
    }
    return contract, block_stack


def validate_sampler_against_contract(
    diagnostics: dict[str, Any],
    contract: dict[str, Any],
    *,
    require_hardware: bool,
) -> None:
    """Bind runtime task evidence to the reviewed compile-only contract."""

    expected = {
        "candidate_policy": "blockwise_map",
        "nqueens_oracle_filtering": False,
        "post_cim_gibbs_sweeps": 0,
        "post_cim_local_moves": 0,
        "perturbations": int(contract["replicas"]),
        "retained_states": int(contract["replicas"]),
        "tasks": int(contract["planned_remote_tasks"]),
        "remote_tasks_used": int(contract["planned_remote_tasks"]),
        "maximum_remote_tasks": int(contract["planned_remote_tasks"]),
        "logical_spins_per_block": int(contract["logical_spins_per_block"]),
        "reference_spins_per_block": int(contract["reference_spins_per_block"]),
        "physical_spins_per_block": int(contract["physical_spins_per_block"]),
        "blocks_per_task": int(contract["blocks_per_task"]),
        "max_physical_spins": int(contract["max_physical_spins"]),
        "quantization_scale_ceiling": float(
            contract["quantization_scale_ceiling"]
        ),
        "common_quantization_scale": float(
            contract["common_quantization_scale"]
        ),
        "unary_scale": 0.0,
        "pairwise_scale": 0.0,
    }
    for key, value in expected.items():
        if diagnostics.get(key) != value:
            raise RuntimeError(f"runtime sampler evidence differs for {key}")
    if require_hardware and diagnostics.get("hardware_generated") is not True:
        raise RuntimeError("formal inference candidates are not hardware-generated")
    records = diagnostics.get("task_records")
    if not isinstance(records, list) or len(records) != len(contract["tasks"]):
        raise RuntimeError("runtime task record count differs from preflight")
    returned_rows = diagnostics.get("returned_rows_per_task")
    requested_rows = int(contract["sample_number"])
    if (
        not isinstance(returned_rows, list)
        or len(returned_rows) != int(contract["planned_remote_tasks"])
        or any(
            not isinstance(rows, int)
            or rows not in {requested_rows, requested_rows + 1}
            for rows in returned_rows
        )
    ):
        raise RuntimeError("runtime returned-row count differs from preflight")
    ordinals: list[int] = []
    for record, planned in zip(records, contract["tasks"], strict=True):
        if not isinstance(record, dict):
            raise RuntimeError("runtime task record is malformed")
        checks = {
            "task_index": planned["shard"],
            "task_name": planned["task_name"],
            "perturbation_ids": planned["perturbation_ids"],
            "packed_shape": planned["packed_shape"],
            "packed_matrix_sha256": planned["packed_matrix_sha256"],
        }
        for key, value in checks.items():
            if record.get(key) != value:
                raise RuntimeError(
                    f"runtime task differs from preflight for {key}"
                )
        returned_shape = record.get("returned_shape")
        if (
            not isinstance(returned_shape, list)
            or len(returned_shape) != 2
            or returned_shape[0] not in {requested_rows, requested_rows + 1}
            or returned_shape[1] != int(planned["packed_shape"][0])
        ):
            raise RuntimeError("runtime task returned the wrong number of rows")
        ordinal = record.get("remote_task_ordinal")
        after = record.get("remote_tasks_used_after_submission")
        if (
            not isinstance(ordinal, int)
            or after != ordinal + 1
            or not 0 <= ordinal < int(contract["planned_remote_tasks"])
        ):
            raise RuntimeError("runtime task has invalid remote submission evidence")
        ordinals.append(ordinal)
        backend = record.get("backend_record")
        if require_hardware:
            if not isinstance(backend, dict):
                raise RuntimeError("runtime task omits Kaiwu backend evidence")
            backend_checks = {
                "source": "kaiwu.cim.CIMOptimizer.solve",
                "task_name": planned["task_name"],
                "requested_device_profile": str(
                    contract["requested_device_profile"]
                ),
                "max_spins": int(contract["max_physical_spins"]),
                "submitted_spins": int(planned["packed_shape"][0]),
                "matrix_sha256": planned["packed_matrix_sha256"],
                "result_sha256": record.get("raw_result_sha256"),
                "returned_shape": returned_shape,
            }
            for key, value in backend_checks.items():
                if backend.get(key) != value:
                    raise RuntimeError(
                        f"runtime Kaiwu evidence differs for {key}"
                    )
            checkpoint_files = backend.get("checkpoint_result_files")
            checkpoint_hashes = backend.get("checkpoint_matrix_hashes")
            if (
                not isinstance(checkpoint_files, list)
                or not checkpoint_files
                or not isinstance(checkpoint_hashes, list)
                or len(checkpoint_hashes) != len(checkpoint_files)
                or not all(
                    isinstance(value, str) and len(value) == 32
                    for value in checkpoint_hashes
                )
            ):
                raise RuntimeError("runtime task omits SDK checkpoint evidence")
        blocks = record.get("blocks")
        planned_ids = planned["perturbation_ids"]
        if not isinstance(blocks, list) or len(blocks) != len(planned_ids):
            raise RuntimeError("runtime task omits block selection evidence")
        for block, planned_id in zip(blocks, planned_ids, strict=True):
            if not isinstance(block, dict):
                raise RuntimeError("runtime block selection evidence is malformed")
            if block.get("perturbation_id") != planned_id:
                raise RuntimeError(
                    "runtime block order differs from the reviewed schedule"
                )
            if (
                block.get("integer_matrix_sha256")
                not in contract["unique_integer_matrix_sha256"]
            ):
                raise RuntimeError(
                    "runtime block matrix differs from the reviewed matrix"
                )
            if block.get("selected_reference_aligned") is not True:
                raise RuntimeError("runtime MAP winner has misaligned references")
            if block.get("selected_binary_state") is None:
                raise RuntimeError("runtime MAP winner was not decoded")
    if sorted(ordinals) != list(range(int(contract["planned_remote_tasks"]))):
        raise RuntimeError("runtime remote task ordinals are not unique/continuous")


def select_first_float_minimum(
    energy: BinaryEnergy,
    candidates: np.ndarray,
) -> tuple[int, np.ndarray]:
    """Select by learned float energy only, with stable first-minimum ties."""

    states = np.asarray(candidates, dtype=np.int8)
    energies = np.asarray(energy.evaluate(states), dtype=np.float64)
    selected = int(np.flatnonzero(energies == energies.min())[0])
    return selected, energies


@dataclass(frozen=True)
class InferenceRun:
    candidates: np.ndarray
    source_perturbation_ids: np.ndarray
    float_energies: np.ndarray
    valid_reporting_only: np.ndarray
    selected_index: int
    selected_state: np.ndarray
    selected_energy: float
    selected_valid_reporting_only: bool
    selected_conflicts_reporting_only: dict[str, int]
    summary: dict[str, Any]
    sampler_diagnostics: dict[str, Any]


def run_zero_perturbation_inference(
    energy: BinaryEnergy,
    sampler: BinaryCIMSampler,
    contract: dict[str, Any],
    *,
    seed: int = 20261209,
    require_hardware: bool = True,
) -> InferenceRun:
    """Run reviewed replicas and choose the learned-float-energy minimum."""

    replicas = int(contract["replicas"])
    if sampler.maximum_remote_tasks > int(contract["planned_remote_tasks"]):
        raise ValueError("sampler remote budget exceeds the reviewed task count")
    batch = sampler.sample(
        energy,
        perturbations=replicas,
        temperature=1.0,
        rng=np.random.default_rng(seed),
        step=int(contract["step"]),
    )
    validate_sampler_against_contract(
        batch.diagnostics,
        contract,
        require_hardware=require_hardware,
    )
    states = np.asarray(batch.states, dtype=np.int8)
    source_ids = np.asarray(batch.source_perturbation_ids, dtype=np.int64)
    if not np.array_equal(source_ids, np.arange(replicas, dtype=np.int64)):
        raise RuntimeError("candidate provenance does not cover every replica once")

    # Selection is complete before any N-Queens rule is evaluated.
    selected_index, float_energies = select_first_float_minimum(energy, states)
    selected_state = states[selected_index].copy()
    n = int(round(np.sqrt(energy.n_bits)))
    if n * n != energy.n_bits:
        raise ValueError("N-Queens energy width is not a square")

    valid = np.asarray(
        [is_valid_board(state, n) for state in states], dtype=bool
    )
    selected_conflicts = conflict_counts(selected_state, n)
    known_solutions = enumerate_solutions(n)
    solution_lookup = {
        np.ascontiguousarray(board).tobytes(): index
        for index, board in enumerate(known_solutions)
    }
    covered_modes = {
        solution_lookup[np.ascontiguousarray(state).tobytes()]
        for state, is_valid in zip(states, valid, strict=True)
        if is_valid
    }
    unique_states = int(len(np.unique(states, axis=0)))
    summary = {
        "selection_rule": (
            "first minimum under the trained original float binary energy"
        ),
        "nqueens_oracle_used_for_selection": False,
        "replicas": replicas,
        "candidate_count": int(len(states)),
        "unique_candidate_count": unique_states,
        "duplicate_rate": float(1.0 - unique_states / len(states)),
        "valid_candidate_count_reporting_only": int(valid.sum()),
        "valid_candidate_rate_reporting_only": float(valid.mean()),
        "covered_labelled_solution_modes_reporting_only": int(
            len(covered_modes)
        ),
        "available_labelled_solution_modes": int(len(known_solutions)),
        "selected_index": selected_index,
        "selected_float_energy": float(float_energies[selected_index]),
        "selected_valid_reporting_only": bool(valid[selected_index]),
        "selected_conflicts_reporting_only": selected_conflicts,
    }
    return InferenceRun(
        candidates=states,
        source_perturbation_ids=source_ids,
        float_energies=float_energies,
        valid_reporting_only=valid,
        selected_index=selected_index,
        selected_state=selected_state,
        selected_energy=float(float_energies[selected_index]),
        selected_valid_reporting_only=bool(valid[selected_index]),
        selected_conflicts_reporting_only=selected_conflicts,
        summary=summary,
        sampler_diagnostics=dict(batch.diagnostics),
    )


__all__ = [
    "InferenceRun",
    "compile_zero_perturbation_contract",
    "load_trained_model",
    "model_parameter_sha256",
    "run_zero_perturbation_inference",
    "select_first_float_minimum",
    "sha256_array",
    "sha256_file",
    "validate_sampler_against_contract",
]

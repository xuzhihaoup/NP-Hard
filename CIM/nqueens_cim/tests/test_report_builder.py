from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle

import numpy as np
import pytest
import torch

from cram4x4_cim.encoding import binary_to_spins, matrix_energy
from cram4x4_cim.kaiwu_backend import pack_blocks

from nqueens_cim.energy import BinaryBM
from nqueens_cim.calibration import distribution_metrics
from nqueens_cim.exact import exact_boltzmann_distribution, exact_nll_gradient
from nqueens_cim.problem import enumerate_solutions
from nqueens_cim.problem import is_valid_board
from nqueens_cim.sampling import BinaryCIMSampler, BinarySampleBatch
from nqueens_cim.training import TrainingConfig, train


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "build_nqueens_experiment_report.py"
FORMAL_TRAIN_RUN_ID = "nq8_1000_map104x20_20261209"
FORMAL_INFERENCE_RUN_ID = "nq8_zero104_20261209"


class _FormalFixtureSampler:
    reference_spins = 4
    synchronization_penalty = 1.984375
    unary_scale = 0.2
    pairwise_scale = 1.2
    quantization_scale_ceiling = 128.0
    sample_number = 1000
    max_physical_spins = 1000
    requested_device_profile = "spqc-1000"
    task_mode = "sampling"
    candidate_policy = "blockwise_map"
    maximum_remote_tasks = 160

    def __init__(self, output: Path, task_prefix: str) -> None:
        self.output = output
        self.task_prefix = task_prefix
        self.remote_tasks_used = 0
        self.backend = type("KaiwuBackend", (), {})()
        self.compiler = BinaryCIMSampler(
            backend=object(),  # type: ignore[arg-type]
            evidence_dir=output,
            task_prefix=task_prefix,
            reference_spins=4,
            synchronization_penalty=self.synchronization_penalty,
            unary_scale=self.unary_scale,
            pairwise_scale=self.pairwise_scale,
            quantization_scale_ceiling=128.0,
            sample_number=1000,
            max_physical_spins=1000,
            requested_device_profile="spqc-1000",
            maximum_remote_tasks=160,
        )

    def sample(self, energy, *, perturbations, temperature, rng, step):
        blocks, metadata, logical = self.compiler._compile_blocks(
            energy,
            perturbations=perturbations,
            temperature=temperature,
            rng=rng,
        )
        assert logical == 64 and perturbations == 104
        order = np.asarray(rng.permutation(104), dtype=np.int64)
        physical = np.concatenate(
            [binary_to_spins(np.zeros(64, dtype=np.int8)), np.ones(4, dtype=np.int8)]
        )
        for name in (
            "inputs",
            "raw_tasks",
            "task_records",
            "submission_schedules",
            "kaiwu_checkpoints",
        ):
            (self.output / name).mkdir(parents=True, exist_ok=True)
        tasks = []
        records = []
        for shard, start in enumerate(range(0, 104, 14)):
            ids = order[start : start + 14]
            packed, _ = pack_blocks(
                [blocks[int(index)] for index in ids], max_spins=1000
            )
            packed_hash = hashlib.sha256(packed.tobytes()).hexdigest()
            task_name = (
                f"{self.task_prefix}_s{step:04d}_p{shard:04d}_"
                f"{packed_hash[:12]}"
            )
            task = {
                "shard": shard,
                "perturbation_ids": ids.tolist(),
                "task_name": task_name,
                "packed_matrix_sha256": packed_hash,
                "packed_shape": list(packed.shape),
            }
            tasks.append(task)
            row = np.tile(physical, len(ids))
            raw = np.repeat(row[None, :], 1000, axis=0)
            stem = f"step_{step:04d}_task_{shard:04d}"
            np.save(self.output / "inputs" / f"{stem}.npy", packed)
            np.savez_compressed(
                self.output / "raw_tasks" / f"{stem}.npz", spins=raw
            )
            checkpoint_hash = hashlib.md5(
                packed.tobytes(), usedforsecurity=False
            ).hexdigest()
            checkpoint_name = f"{task_name}_{checkpoint_hash}_results.pkl"
            with (
                self.output / "kaiwu_checkpoints" / checkpoint_name
            ).open("wb") as handle:
                pickle.dump(raw, handle)
            block_records = []
            for perturbation_id in ids:
                index = int(perturbation_id)
                block_records.append(
                    {
                        **metadata[index],
                        "selected_row_index": 0,
                        "selected_integer_energy": float(
                            matrix_energy(physical, blocks[index])
                        ),
                        "returned_batch_minimum_frequency": 1.0,
                        "selected_reference_aligned": True,
                        "selected_binary_state": np.zeros(64, dtype=int).tolist(),
                        "returned_rows": 1000,
                        "task_name": task_name,
                    }
                )
            ordinal = self.remote_tasks_used
            self.remote_tasks_used += 1
            record = {
                "step": step,
                "task_index": shard,
                "task_name": task_name,
                "perturbation_ids": ids.tolist(),
                "packed_shape": list(packed.shape),
                "packed_matrix_sha256": packed_hash,
                "raw_result_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
                "returned_shape": list(raw.shape),
                "blocks": block_records,
                "backend_record": {
                    "source": "kaiwu.cim.CIMOptimizer.solve",
                    "task_name": task_name,
                    "requested_device_profile": "spqc-1000",
                    "max_spins": 1000,
                    "submitted_spins": int(packed.shape[0]),
                    "matrix_sha256": packed_hash,
                    "result_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
                    "returned_shape": list(raw.shape),
                    "checkpoint_result_files": [checkpoint_name],
                    "checkpoint_matrix_hashes": [checkpoint_hash],
                },
                "recovery_classification": "fresh-submission",
                "remote_task_ordinal": ordinal,
                "remote_tasks_used_after_submission": self.remote_tasks_used,
            }
            _write_json(self.output / "task_records" / f"{stem}.json", record)
            records.append(record)
        schedule_path = self.output / "submission_schedules" / f"step_{step:04d}.json"
        _write_json(
            schedule_path,
            {
                "step": step,
                "perturbations": 104,
                "blocks_per_task": 14,
                "order": order.tolist(),
                "tasks": tasks,
            },
        )
        diagnostics = {
            "evidence": "real-cim",
            "hardware_generated": True,
            "candidate_policy": "blockwise_map",
            "nqueens_oracle_filtering": False,
            "post_cim_gibbs_sweeps": 0,
            "post_cim_local_moves": 0,
            "perturbations": 104,
            "retained_states": 104,
            "tasks": 8,
            "fresh_submissions": 8,
            "complete_cache_reuses": 0,
            "input_only_recoveries": 0,
            "remote_tasks_used": self.remote_tasks_used,
            "maximum_remote_tasks": 160,
            "returned_rows_per_task": [1000] * 8,
            "logical_spins_per_block": 64,
            "reference_spins_per_block": 4,
            "physical_spins_per_block": 68,
            "blocks_per_task": 14,
            "max_physical_spins": 1000,
            "quantization_scale_ceiling": 128.0,
            "common_quantization_scale": float(metadata[0]["common_step_scale"]),
            "integer_minimum": min(int(item["integer_minimum"]) for item in metadata),
            "integer_maximum": max(int(item["integer_maximum"]) for item in metadata),
            "total_nonzero_coefficients": sum(
                int(item["nonzero_coefficients"]) for item in metadata
            ),
            "total_nonzero_to_zero": sum(
                int(item["nonzero_to_zero"]) for item in metadata
            ),
            "total_nonzero_to_zero_rate": (
                sum(int(item["nonzero_to_zero"]) for item in metadata)
                / sum(int(item["nonzero_coefficients"]) for item in metadata)
            ),
            "exact_zero_to_nonzero": sum(
                int(item["exact_zero_to_nonzero"]) for item in metadata
            ),
            "minimum_unary_perturbation_survival_rate": min(
                float(item["unary_reference_perturbation_survival_rate"])
                for item in metadata
            ),
            "mean_unary_perturbation_survival_rate": float(
                np.mean(
                    [
                        item["unary_reference_perturbation_survival_rate"]
                        for item in metadata
                    ]
                )
            ),
            "minimum_pairwise_perturbation_survival_rate": min(
                float(item["pairwise_perturbation_survival_rate"])
                for item in metadata
            ),
            "mean_pairwise_perturbation_survival_rate": float(
                np.mean(
                    [
                        item["pairwise_perturbation_survival_rate"]
                        for item in metadata
                    ]
                )
            ),
            "learned_K_nonzero_before_quantization": int(
                metadata[0]["learned_K_nonzero_before_quantization"]
            ),
            "learned_K_nonzero_after_quantization": int(
                metadata[0]["learned_K_nonzero_after_quantization"]
            ),
            "learned_K_survival_rate": float(
                metadata[0]["learned_K_survival_rate"]
            ),
            "unary_scale": self.unary_scale,
            "pairwise_scale": self.pairwise_scale,
            "pre_registered_schedule_path": str(schedule_path.resolve()),
            "task_records": records,
        }
        return BinarySampleBatch(
            np.zeros((104, 64), dtype=np.int8),
            np.arange(104),
            diagnostics,
        )


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "nqueens_report_builder_test_module",
        SCRIPT_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _typed_sha256(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _source_evidence(root: Path, name: str) -> dict[str, str]:
    source = root / f"{name}.py"
    source.write_text(f"# {name}\n", encoding="utf-8")
    return {str(source.resolve()): _sha256(source)}


def _write_phase_fixtures(root: Path) -> tuple[Path, Path, Path, Path]:
    phase_a_dir = root / "phase-a"
    phase_a_dir.mkdir()
    n4 = BinaryBM(4)
    phase_a_model = phase_a_dir / "model.pt"
    torch.save(
        {"n": 4, "K": n4.K.detach(), "B": n4.B.detach()},
        phase_a_model,
    )
    phase_a_states, phase_a_probabilities = exact_boltzmann_distribution(
        n4.to_binary_energy()
    )
    phase_a_legal = np.asarray(
        [is_valid_board(state, 4) for state in phase_a_states]
    )
    phase_a_legal_mass = float(phase_a_probabilities[phase_a_legal].sum())
    phase_a_conditional = (
        phase_a_probabilities[phase_a_legal] / phase_a_legal_mass
    )
    phase_a_tv = float(
        0.5
        * np.abs(
            phase_a_conditional
            - np.full(len(phase_a_conditional), 1.0 / len(phase_a_conditional))
        ).sum()
    )
    phase_a_nll = exact_nll_gradient(
        n4.to_binary_energy(), enumerate_solutions(4)
    ).nll
    phase_a_report = phase_a_dir / "report.json"
    _write_json(
        phase_a_report,
        {
            "schema": "nqueens-n4-exact-calibration-v2",
            "remote_cim_tasks": 0,
            "n": 4,
            "bits": 16,
            "enumerated_states": 65_536,
            "legal_solutions": 2,
            "final_nll": phase_a_nll,
            "model_probability_mass_on_legal_solutions": phase_a_legal_mass,
            "conditional_legal_distribution_tv_from_uniform": phase_a_tv,
            "energy_identity_maximum_absolute_error": 1e-13,
            "finite_difference_maximum_absolute_error": 1e-10,
            "model_sha256": _sha256(phase_a_model),
            "source_sha256": _source_evidence(root, "phase_a_source"),
        },
    )

    software_dir = root / "phase-b-software"
    software_dir.mkdir()
    states, exact = exact_boltzmann_distribution(n4.to_binary_energy())
    legal_mask = np.asarray([is_valid_board(state, 4) for state in states])
    categorical_winners = np.arange(128, dtype=np.int64)
    selected_winners = np.arange(256, dtype=np.int64)
    quantized_winners = np.arange(104, dtype=np.int64)
    np.savez_compressed(
        software_dir / "distributions.npz",
        exact_probabilities=exact,
        legal_mask=legal_mask,
        exact_categorical_winners=categorical_winners,
        **{
            "floating_u0.2_p1.2": selected_winners,
            "quantized_r4_c128": quantized_winners,
        },
    )
    baseline = distribution_metrics(
        exact, categorical_winners, legal_mask=legal_mask
    )
    selected_metrics = distribution_metrics(
        exact, selected_winners, legal_mask=legal_mask
    )
    quantized_metrics = distribution_metrics(
        exact, quantized_winners, legal_mask=legal_mask
    )
    software_report = software_dir / "report.json"
    _write_json(
        software_report,
        {
            "schema": "nqueens-n4-perturbation-calibration-v1",
            "remote_cim_tasks": 0,
            "model_path": str(phase_a_model.resolve()),
            "model_sha256": _sha256(phase_a_model),
            "n": 4,
            "enumerated_states": 65_536,
            "selected_floating_configuration": {
                "key": "u0.2_p1.2",
                "unary_scale": 0.2,
                "pairwise_scale": 1.2,
                "total_variation": selected_metrics["total_variation"],
                "jensen_shannon": selected_metrics["jensen_shannon"],
                "empirical_legal_mass": selected_metrics[
                    "empirical_legal_mass"
                ],
            },
            "recommended_formal_configuration": {
                "unary_scale": 0.2,
                "pairwise_scale": 1.2,
                "reference_spins": 4,
                "scale_ceiling": 128.0,
                "synchronization_penalty": 1.984375,
                "software_only": True,
                "requires_real_cim_confirmation": True,
            },
            "exact_categorical_sampling_floor": baseline,
            "quantized_exact_map_results": [
                {
                    "key": "r4_c128",
                    "reference_spins": 4,
                    "scale_ceiling": 128.0,
                    **quantized_metrics,
                }
            ],
        },
    )

    real_dir = root / "phase-b-real"
    real_dir.mkdir()
    preflight = real_dir / "preflight.json"
    winners = real_dir / "winners.npz"
    distribution = real_dir / "distribution.npz"
    diagnostics = real_dir / "sampler_diagnostics.json"
    _write_json(preflight, {"status": "passed-no-remote-submission"})
    np.savez_compressed(winners, states=np.zeros((104, 16), dtype=np.int8))
    np.savez_compressed(distribution, exact=np.asarray([1.0]))
    _write_json(diagnostics, {"hardware_generated": True})
    sampler_file = real_dir / "inputs" / "task.npy"
    sampler_file.parent.mkdir()
    np.save(sampler_file, np.asarray([[0, 1], [1, 0]], dtype=np.int16))
    real_results = real_dir / "results.json"
    _write_json(
        real_results,
        {
            "schema": "nqueens-n4-real-cim-calibration-result-v1",
            "status": "complete",
            "hardware_required": True,
            "remote_tasks_used": 4,
            "exact_zero_to_nonzero": 0,
            "alignment": {
                "aligned_winners": 104,
                "winner_count": 104,
                "rate": 1.0,
            },
            "distribution_comparison": {
                "winner_count": 104,
                "full_distribution_tv": 0.03,
                "full_distribution_js_nats": 0.01,
                "empirical_legal_probability_mass": 0.97,
            },
            "evidence": {
                "model_path": str(phase_a_model.resolve()),
                "model_file_sha256": _sha256(phase_a_model),
                "preflight_path": str(preflight.resolve()),
                "preflight_sha256": _sha256(preflight),
                "winners_path": str(winners.resolve()),
                "winners_sha256": _sha256(winners),
                "distribution_path": str(distribution.resolve()),
                "distribution_sha256": _sha256(distribution),
                "sampler_diagnostics_path": str(diagnostics.resolve()),
                "sampler_diagnostics_sha256": _sha256(diagnostics),
                "sampler_evidence_sha256": {
                    "inputs/task.npy": _sha256(sampler_file)
                },
                "source_sha256": _source_evidence(root, "phase_b_real_source"),
            },
        },
    )
    return phase_a_report, software_report, real_results, sampler_file


def _write_incomplete_training(root: Path) -> Path:
    training = root / "training"
    (training / "checkpoints").mkdir(parents=True)
    dataset = training / "data.npz"
    solutions = enumerate_solutions(8)
    np.savez_compressed(dataset, n=np.asarray(8), solutions=solutions)
    plan = training / "training-preflight.json"
    matrices = training / "integer_blocks.npz"
    incomplete_blocks = np.zeros((104, 68, 68), dtype=np.int16)
    np.savez_compressed(matrices, integer_blocks=incomplete_blocks)
    configuration = {
        "n": 8,
        "training": {
            "steps": 20,
            "perturbations_per_step": 104,
            "temperature": 1.0,
            "learning_rate": 0.03,
            "l2": 0.0,
            "gradient_clip": 5.0,
            "parameter_clip": 4.0,
            "seed": 20261209,
        },
        "sampler": {
            "sample_number": 1000,
            "unary_scale": 0.2,
            "pairwise_scale": 1.2,
            "reference_spins": 4,
            "synchronization_penalty": 1.984375,
            "quantization_scale_ceiling": 128.0,
            "quantization_scale_policy": "adaptive-under-fixed-ceiling",
            "max_physical_spins": 1000,
            "requested_device_profile": "spqc-1000",
            "candidate_policy": "blockwise_map",
            "maximum_remote_tasks": 160,
        },
        "budget": {
            "logical_spins_per_block": 64,
            "physical_spins_per_block": 68,
            "blocks_per_task": 14,
            "tasks_per_step": 8,
            "planned_tasks": 160,
            "returned_rows_per_task": 1000,
        },
        "tracking": {
            "backend": "wandb",
            "mode": "online",
            "project": "CIM-NP",
            "entity": None,
            "run_id": FORMAL_TRAIN_RUN_ID,
        },
    }
    _write_json(
        plan,
        {
            "status": "passed-no-remote-submission",
            "remote_tasks_submitted": 0,
            "configuration": configuration,
            "integer_blocks_path": str(matrices.resolve()),
            "integer_blocks_sha256": _typed_sha256(incomplete_blocks),
            "integer_blocks_file_sha256": _sha256(matrices),
        },
    )
    manifest = {
        "schema": "nqueens-real-cim-training-v2",
        "run_id": FORMAL_TRAIN_RUN_ID,
        "data": str(dataset.resolve()),
        "data_sha256": _sha256(dataset),
        "positive_solutions": 92,
        "positive_solutions_sha256": _typed_sha256(solutions),
        "configuration": configuration,
        "source_sha256": _source_evidence(root, "training_source"),
        "reviewed_preflight": {
            "path": str(plan.resolve()),
            "preflight_sha256": _sha256(plan),
            "integer_blocks_path": str(matrices.resolve()),
            "integer_blocks_file_sha256": _sha256(matrices),
            "integer_blocks_array_sha256": _typed_sha256(incomplete_blocks),
        },
    }
    _write_json(training / "run_manifest.json", manifest)
    _write_json(
        training / "progress.json",
        {
            "status": "checkpointed",
            "completed_steps": 0,
            "configured_steps": 20,
            "remote_tasks_used": 0,
        },
    )
    model = BinaryBM(8)
    history: list[dict] = []
    checkpoint = {
        "n": 8,
        "K": model.K.detach(),
        "B": model.B.detach(),
        "step": -1,
        "history": history,
        "config": configuration["training"],
        "optimizer": {"state": {}, "param_groups": []},
        "rng_state": np.random.default_rng(20261209).bit_generator.state,
        "metadata": {
            "manifest": str((training / "run_manifest.json").resolve()),
            "run_id": FORMAL_TRAIN_RUN_ID,
            "data_sha256": _sha256(dataset),
            "reviewed_preflight_sha256": _sha256(plan),
        },
    }
    torch.save(checkpoint, training / "checkpoints" / "initial.pt")
    torch.save(checkpoint, training / "checkpoints" / "latest.pt")
    return training


def _write_formal_training(root: Path) -> Path:
    training = root / "formal-training"
    training.mkdir()
    solutions = enumerate_solutions(8)
    dataset = training / "data.npz"
    np.savez_compressed(dataset, n=np.asarray(8), solutions=solutions)
    configuration = {
        "n": 8,
        "training": {
            "steps": 20,
            "perturbations_per_step": 104,
            "temperature": 1.0,
            "learning_rate": 0.03,
            "l2": 0.0,
            "gradient_clip": 5.0,
            "parameter_clip": 4.0,
            "seed": 20261209,
        },
        "sampler": {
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
        },
        "budget": {
            "logical_spins_per_block": 64,
            "physical_spins_per_block": 68,
            "blocks_per_task": 14,
            "tasks_per_step": 8,
            "planned_tasks": 160,
            "returned_rows_per_task": 1000,
        },
        "tracking": {
            "backend": "wandb",
            "mode": "online",
            "project": "CIM-NP",
            "entity": None,
            "run_id": FORMAL_TRAIN_RUN_ID,
        },
    }
    plan_dir = training / "reviewed-plan"
    plan_dir.mkdir()
    matrices = plan_dir / "integer_blocks.npz"
    preflight_sampler = BinaryCIMSampler(
        backend=object(),  # type: ignore[arg-type]
        evidence_dir=training,
        task_prefix=FORMAL_TRAIN_RUN_ID,
        reference_spins=4,
        synchronization_penalty=1.984375,
        unary_scale=0.2,
        pairwise_scale=1.2,
        quantization_scale_ceiling=128.0,
        sample_number=1000,
        max_physical_spins=1000,
        requested_device_profile="spqc-1000",
        maximum_remote_tasks=160,
    )
    preflight_blocks, _, _ = preflight_sampler._compile_blocks(
        BinaryBM(8).to_binary_energy(),
        perturbations=104,
        temperature=1.0,
        rng=np.random.default_rng(20261209),
    )
    preflight_stack = np.stack(preflight_blocks)
    np.savez_compressed(matrices, integer_blocks=preflight_stack)
    plan = plan_dir / "preflight.json"
    _write_json(
        plan,
        {
            "status": "passed-no-remote-submission",
            "remote_tasks_submitted": 0,
            "configuration": configuration,
            "integer_blocks_path": str(matrices.resolve()),
            "integer_blocks_sha256": _typed_sha256(preflight_stack),
            "integer_blocks_file_sha256": _sha256(matrices),
        },
    )
    source_hashes = _source_evidence(root, "formal_training_source")
    reviewed = {
        "schema": "nqueens-reviewed-preflight-binding-v1",
        "path": str(plan.resolve()),
        "preflight_sha256": _sha256(plan),
        "integer_blocks_path": str(matrices.resolve()),
        "integer_blocks_file_sha256": _sha256(matrices),
        "integer_blocks_array_sha256": _typed_sha256(preflight_stack),
        "planned_tasks": 160,
    }
    manifest_path = training / "run_manifest.json"
    manifest = {
        "schema": "nqueens-real-cim-training-v2",
        "run_id": FORMAL_TRAIN_RUN_ID,
        "data": str(dataset.resolve()),
        "data_sha256": _sha256(dataset),
        "positive_solutions": 92,
        "positive_solutions_sha256": _typed_sha256(solutions),
        "configuration": configuration,
        "negative_phase": {
            "one_winner_per_independent_perturbation": True,
            "nqueens_oracle_filtering": False,
            "gibbs_correction": False,
            "local_repair": False,
            "integer_map_selection": "first-absolute-minimum-returned-row",
        },
        "source_sha256": source_hashes,
        "reviewed_preflight": reviewed,
    }
    _write_json(manifest_path, manifest)
    sampler = _FormalFixtureSampler(training, FORMAL_TRAIN_RUN_ID)
    result = train(
        BinaryBM(8),
        solutions,
        sampler,
        training,
        TrainingConfig(),
        metadata={
            "run_id": FORMAL_TRAIN_RUN_ID,
            "manifest": str(manifest_path.resolve()),
            "data_sha256": _sha256(dataset),
            "reviewed_preflight_sha256": _sha256(plan),
        },
    )
    assert result.complete and sampler.remote_tasks_used == 160
    return training


def _write_formal_inference(root: Path, training: Path) -> Path:
    from nqueens_cim.inference import (
        compile_zero_perturbation_contract,
        model_parameter_sha256,
    )

    inference = root / "formal-inference"
    inference.mkdir()
    payload = torch.load(training / "model.pt", map_location="cpu", weights_only=True)
    model = BinaryBM(8)
    with torch.no_grad():
        model.K.copy_(payload["K"])
        model.B.copy_(payload["B"])
    sampler = BinaryCIMSampler(
        backend=object(),  # type: ignore[arg-type]
        evidence_dir=inference,
        task_prefix=FORMAL_INFERENCE_RUN_ID,
        reference_spins=4,
        synchronization_penalty=1.984375,
        unary_scale=0.0,
        pairwise_scale=0.0,
        quantization_scale_ceiling=128.0,
        sample_number=1000,
        max_physical_spins=1000,
        requested_device_profile="spqc-1000",
        maximum_remote_tasks=8,
    )
    compiler, blocks = compile_zero_perturbation_contract(
        model.to_binary_energy(),
        sampler,
        replicas=104,
        seed=20261209,
    )
    for name in (
        "inputs",
        "raw_tasks",
        "task_records",
        "submission_schedules",
        "kaiwu_checkpoints",
    ):
        (inference / name).mkdir()
    physical = np.concatenate(
        [binary_to_spins(np.zeros(64, dtype=np.int8)), np.ones(4, dtype=np.int8)]
    )
    records = []
    evidence_hashes: dict[str, str] = {}
    for task in compiler["tasks"]:
        shard = int(task["shard"])
        ids = [int(value) for value in task["perturbation_ids"]]
        packed, _ = pack_blocks([blocks[index] for index in ids], max_spins=1000)
        raw = np.repeat(np.tile(physical, len(ids))[None, :], 1000, axis=0)
        stem = f"step_0000_task_{shard:04d}"
        input_path = inference / "inputs" / f"{stem}.npy"
        raw_path = inference / "raw_tasks" / f"{stem}.npz"
        np.save(input_path, packed)
        np.savez_compressed(raw_path, spins=raw)
        checkpoint_hash = hashlib.md5(
            packed.tobytes(), usedforsecurity=False
        ).hexdigest()
        checkpoint_name = (
            f"{task['task_name']}_{checkpoint_hash}_results.pkl"
        )
        checkpoint_path = inference / "kaiwu_checkpoints" / checkpoint_name
        with checkpoint_path.open("wb") as handle:
            pickle.dump(raw, handle)
        block_records = [
            {
                "perturbation_id": index,
                "integer_matrix_sha256": hashlib.sha256(
                    blocks[index].tobytes()
                ).hexdigest(),
                "selected_row_index": 0,
                "selected_integer_energy": float(
                    matrix_energy(physical, blocks[index])
                ),
                "selected_reference_aligned": True,
                "selected_binary_state": np.zeros(64, dtype=int).tolist(),
            }
            for index in ids
        ]
        record = {
            "step": 0,
            "task_index": shard,
            "task_name": task["task_name"],
            "perturbation_ids": ids,
            "packed_shape": list(packed.shape),
            "packed_matrix_sha256": task["packed_matrix_sha256"],
            "raw_result_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
            "returned_shape": list(raw.shape),
            "blocks": block_records,
            "backend_record": {
                "source": "kaiwu.cim.CIMOptimizer.solve",
                "task_name": task["task_name"],
                "requested_device_profile": "spqc-1000",
                "max_spins": 1000,
                "submitted_spins": int(packed.shape[0]),
                "matrix_sha256": task["packed_matrix_sha256"],
                "result_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
                "returned_shape": list(raw.shape),
                "checkpoint_result_files": [checkpoint_name],
                "checkpoint_matrix_hashes": [checkpoint_hash],
            },
            "remote_task_ordinal": shard,
            "remote_tasks_used_after_submission": shard + 1,
        }
        record_path = inference / "task_records" / f"{stem}.json"
        _write_json(record_path, record)
        records.append(record)
        for artifact in (input_path, raw_path, record_path, checkpoint_path):
            evidence_hashes[str(artifact.relative_to(inference))] = _sha256(artifact)
    schedule_path = inference / "submission_schedules" / "step_0000.json"
    _write_json(
        schedule_path,
        {
            "step": 0,
            "perturbations": 104,
            "blocks_per_task": 14,
            "order": [
                index
                for task in compiler["tasks"]
                for index in task["perturbation_ids"]
            ],
            "tasks": compiler["tasks"],
        },
    )
    evidence_hashes[str(schedule_path.relative_to(inference))] = _sha256(
        schedule_path
    )
    diagnostics = {
        "evidence": "real-cim",
        "hardware_generated": True,
        "candidate_policy": "blockwise_map",
        "nqueens_oracle_filtering": False,
        "post_cim_gibbs_sweeps": 0,
        "post_cim_local_moves": 0,
        "perturbations": 104,
        "retained_states": 104,
        "tasks": 8,
        "fresh_submissions": 8,
        "complete_cache_reuses": 0,
        "input_only_recoveries": 0,
        "remote_tasks_used": 8,
        "maximum_remote_tasks": 8,
        "returned_rows_per_task": [1000] * 8,
        "logical_spins_per_block": 64,
        "reference_spins_per_block": 4,
        "physical_spins_per_block": 68,
        "blocks_per_task": 14,
        "max_physical_spins": 1000,
        "requested_device_profile": "spqc-1000",
        "quantization_scale_ceiling": 128.0,
        "common_quantization_scale": compiler["common_quantization_scale"],
        "unary_scale": 0.0,
        "pairwise_scale": 0.0,
        "pre_registered_schedule_path": str(schedule_path.resolve()),
        "task_records": records,
    }
    diagnostics_path = inference / "sampler_diagnostics.json"
    _write_json(diagnostics_path, diagnostics)
    candidates_path = inference / "candidates.npz"
    winners = np.zeros((104, 64), dtype=np.int8)
    energies = np.asarray(model.to_binary_energy().evaluate(winners))
    valid = np.zeros(104, dtype=bool)
    np.savez_compressed(
        candidates_path,
        states=winners,
        source_perturbation_ids=np.arange(104, dtype=np.int64),
        float_energies=energies.astype(np.float64),
        valid_reporting_only=valid,
    )
    training_manifest = training / "run_manifest.json"
    progress = training / "progress.json"
    metrics = training / "metrics.json"
    preflight_contract = {
        "schema": "nqueens-n8-stage-e-reviewed-contract-v1",
        "checkpoint": str((training / "model.pt").resolve()),
        "checkpoint_sha256": _sha256(training / "model.pt"),
        "model_parameter_sha256": model_parameter_sha256(model),
        "checkpoint_step": 19,
        "training_manifest": str(training_manifest.resolve()),
        "training_manifest_sha256": _sha256(training_manifest),
        "training_progress": str(progress.resolve()),
        "training_progress_sha256": _sha256(progress),
        "training_metrics": str(metrics.resolve()),
        "training_metrics_sha256": _sha256(metrics),
        "run_id": FORMAL_INFERENCE_RUN_ID,
        "compiler": compiler,
    }
    plan_dir = inference / "reviewed-plan"
    plan_dir.mkdir()
    integer_path = plan_dir / "integer_blocks.npz"
    np.savez_compressed(integer_path, integer_blocks=blocks)
    preflight_path = plan_dir / "preflight.json"
    _write_json(
        preflight_path,
        {
            "status": "passed-no-remote-submission",
            "remote_tasks_submitted": 0,
            "contract": preflight_contract,
            "artifacts": {
                "integer_blocks": {
                    "path": str(integer_path.resolve()),
                    "sha256": _sha256(integer_path),
                    "array_sha256": hashlib.sha256(blocks.tobytes()).hexdigest(),
                }
            },
        },
    )
    source_hashes = _source_evidence(root, "formal_inference_source")
    results = {
        "schema": "nqueens-n8-zero-perturbation-real-cim-inference-v1",
        "status": "complete",
        "remote_tasks_used": 8,
        "selection": {
            "rule": "first minimum under the trained original float binary energy",
            "nqueens_oracle_used": False,
            "selected_index": 0,
            "selected_state": winners[0].astype(int).tolist(),
            "selected_float_energy": float(energies[0]),
            "selected_valid_reporting_only": False,
            "selected_conflicts_reporting_only": {},
        },
        "summary": {
            "nqueens_oracle_used_for_selection": False,
            "replicas": 104,
            "candidate_count": 104,
        },
        "evidence": {
            "checkpoint": str((training / "model.pt").resolve()),
            "checkpoint_sha256": _sha256(training / "model.pt"),
            "training_manifest": str(training_manifest.resolve()),
            "training_manifest_sha256": _sha256(training_manifest),
            "preflight": str(preflight_path.resolve()),
            "preflight_sha256": _sha256(preflight_path),
            "preflight_contract": preflight_contract,
            "candidates_path": str(candidates_path.resolve()),
            "candidates_sha256": _sha256(candidates_path),
            "sampler_diagnostics_path": str(diagnostics_path.resolve()),
            "sampler_diagnostics_sha256": _sha256(diagnostics_path),
            "sampler_evidence_sha256": evidence_hashes,
            "source_sha256": source_hashes,
        },
    }
    _write_json(inference / "results.json", results)
    return inference


def _fixture_args(tmp_path: Path) -> tuple[argparse.Namespace, Path]:
    phase_a, software, real, sampler_file = _write_phase_fixtures(tmp_path)
    training = _write_incomplete_training(tmp_path)
    inference = tmp_path / "inference"
    inference.mkdir()
    output = tmp_path / "report"
    return (
        argparse.Namespace(
            phase_a_report=phase_a,
            phase_b_software_report=software,
            phase_b_real_results=real,
            training_dir=training,
            inference_dir=inference,
            output_dir=output,
            allow_incomplete=True,
        ),
        sampler_file,
    )


def _stub_real_summary(path: Path, *_: object) -> dict:
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "remote_tasks": 4,
        "alignment_rate": 1.0,
        "distribution_comparison": {
            "full_distribution_tv": 0.03,
            "full_distribution_js_nats": 0.01,
            "empirical_legal_probability_mass": 0.97,
        },
        "artifact_sha256": {},
        "sampler_evidence_sha256": {},
        "source_sha256": {},
    }


def test_allow_incomplete_builds_progress_report_and_all_figures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_module()
    args, _ = _fixture_args(tmp_path)
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    monkeypatch.setattr(module, "_load_phase_b_real", _stub_real_summary)

    summary = module.build_report(args)

    assert summary["status"] == "incomplete-progress"
    assert summary["training"]["completed_steps"] == 0
    assert summary["evaluation"]["status"] == "structure-only-progress"
    for filename in module.OUTPUT_FILENAMES:
        artifact = args.output_dir / filename
        assert artifact.is_file()
        assert artifact.stat().st_size > 0
    assert (args.output_dir / "training_curves.png").read_bytes().startswith(
        b"\x89PNG"
    )
    markdown = (
        args.output_dir / "NQUEENS_CIM_EXPERIMENT_REPORT.md"
    ).read_text(encoding="utf-8")
    assert "explicitly incomplete progress report" in markdown


def test_formal_mode_fails_closed_on_incomplete_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_module()
    args, _ = _fixture_args(tmp_path)
    args.allow_incomplete = False
    monkeypatch.setattr(module, "_load_phase_b_real", _stub_real_summary)

    with pytest.raises(ValueError, match="formal N=8 training evidence"):
        module.build_report(args)


def test_fake_phase_b_real_claim_is_rejected(tmp_path: Path) -> None:
    module = _load_module()
    args, _ = _fixture_args(tmp_path)
    phase_a = module._load_phase_a(args.phase_a_report)
    software = module._load_phase_b_software(
        args.phase_b_software_report,
        phase_a,
    )

    with pytest.raises(ValueError, match="reviewed contract"):
        module._load_phase_b_real(args.phase_b_real_results, phase_a, software)


def test_phase_b_frozen_protocol_rejects_alternative_scales(
    tmp_path: Path,
) -> None:
    module = _load_module()
    phase_a_path, software_path, _, _ = _write_phase_fixtures(tmp_path)
    phase_a = module._load_phase_a(phase_a_path)
    payload = json.loads(software_path.read_text(encoding="utf-8"))
    payload["recommended_formal_configuration"]["unary_scale"] = 0.0
    _write_json(software_path, payload)

    with pytest.raises(ValueError, match="frozen protocol"):
        module._load_phase_b_software(software_path, phase_a)


def test_declared_artifact_hash_tamper_is_rejected(tmp_path: Path) -> None:
    module = _load_module()
    args, _ = _fixture_args(tmp_path)
    (args.phase_a_report.parent / "model.pt").write_bytes(b"tampered")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        module.build_report(args)


def test_evaluation_drives_the_93_class_winner_plot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_module()
    model = BinaryBM(8)
    legal = enumerate_solutions(8)
    winners = np.concatenate([legal, legal[:12]], axis=0)
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))

    evaluation = module._evaluate(model, winners, allow_incomplete=False)
    path = tmp_path / "winner_93class.png"
    module._plot_winner_histogram(evaluation, path)

    histogram = evaluation["histogram_92_plus_other"]
    assert evaluation["winner_count"] == 104
    assert len(histogram["counts"]) == 93
    assert sum(histogram["counts"]) == 104
    assert histogram["other_count"] == 0
    assert path.read_bytes().startswith(b"\x89PNG")


def test_training_task_audit_recomputes_all_104_integer_map_winners(
    tmp_path: Path,
) -> None:
    module = _load_module()
    root = tmp_path / "task-evidence"
    for name in (
        "inputs",
        "raw_tasks",
        "task_records",
        "submission_schedules",
        "kaiwu_checkpoints",
    ):
        (root / name).mkdir(parents=True)
    logical = binary_to_spins(np.zeros(64, dtype=np.int8))
    physical = np.concatenate([logical, np.ones(4, dtype=np.int8)])
    block_matrix = np.zeros((68, 68), dtype=np.int16)
    block_matrix[0, 64] = 1
    block_matrix[64, 0] = 1
    selected_energy = float(matrix_energy(physical, block_matrix))
    tasks: list[dict] = []
    for task_index in range(8):
        ids = list(range(task_index * 14, min((task_index + 1) * 14, 104)))
        packed_width = len(ids) * 68
        packed = np.zeros((packed_width, packed_width), dtype=np.int16)
        for block_index in range(len(ids)):
            start = block_index * 68
            packed[start : start + 68, start : start + 68] = block_matrix
        row = np.tile(physical, len(ids))
        returned_rows = 1001 if task_index == 0 else 1000
        raw = np.repeat(row[None, :], returned_rows, axis=0)
        stem = f"step_0000_task_{task_index:04d}"
        input_path = root / "inputs" / f"{stem}.npy"
        raw_path = root / "raw_tasks" / f"{stem}.npz"
        np.save(input_path, packed)
        np.savez_compressed(raw_path, spins=raw)
        task_name = f"fixture_s0000_p{task_index:04d}"
        checkpoint_name = f"{task_name}_0123456789abcdef0123456789abcdef_results.pkl"
        with (root / "kaiwu_checkpoints" / checkpoint_name).open("wb") as handle:
            pickle.dump(raw, handle)
        task = {
            "task_name": task_name,
            "perturbation_ids": ids,
            "packed_shape": list(packed.shape),
            "packed_matrix_sha256": module._sha256_array_bytes(packed),
        }
        tasks.append(task)
        blocks = [
            {
                "perturbation_id": perturbation_id,
                "integer_matrix_sha256": module._sha256_array_bytes(
                    block_matrix
                ),
                "selected_row_index": 0,
                "selected_integer_energy": selected_energy,
                "selected_reference_aligned": True,
                "selected_binary_state": np.zeros(64, dtype=int).tolist(),
                "exact_zero_to_nonzero": 0,
                "returned_rows": returned_rows,
            }
            for perturbation_id in ids
        ]
        _write_json(
            root / "task_records" / f"{stem}.json",
            {
                "step": 0,
                "task_index": task_index,
                **task,
                "raw_result_sha256": module._sha256_array_bytes(raw),
                "returned_shape": list(raw.shape),
                "remote_task_ordinal": task_index,
                "remote_tasks_used_after_submission": task_index + 1,
                "backend_record": {
                    "source": "kaiwu.cim.CIMOptimizer.solve",
                    "task_name": task_name,
                    "matrix_sha256": module._sha256_array_bytes(packed),
                    "result_sha256": module._sha256_array_bytes(raw),
                    "returned_shape": list(raw.shape),
                    "requested_device_profile": "spqc-1000",
                    "checkpoint_result_files": [checkpoint_name],
                    "checkpoint_matrix_hashes": [
                        "0123456789abcdef0123456789abcdef"
                    ],
                },
                "blocks": blocks,
            },
        )
    _write_json(
        root / "submission_schedules" / "step_0000.json",
        {
            "step": 0,
            "perturbations": 104,
            "blocks_per_task": 14,
            "order": list(range(104)),
            "tasks": tasks,
        },
    )

    audit = module._validate_training_task_records(
        root,
        require_hardware=True,
        allow_input_only=False,
        completed_steps=1,
    )

    assert audit["records"] == 8
    assert audit["retained_blocks"] == 104
    assert audit["schedules"] == 1
    assert audit["returned_row_counts"] == {"1000": 7, "1001": 1}
    assert audit["tasks_with_extra_returned_rows"] == 1
    assert audit["extra_returned_rows"] == 1

    raw_path = root / "raw_tasks" / "step_0000_task_0000.npz"
    record_path = root / "task_records" / "step_0000_task_0000.json"
    with np.load(raw_path, allow_pickle=False) as archive:
        tampered_raw = np.asarray(archive["spins"]).copy()
    tampered_raw[0, 0] *= -1
    np.savez_compressed(raw_path, spins=tampered_raw)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    raw_hash = module._sha256_array_bytes(tampered_raw)
    record["raw_result_sha256"] = raw_hash
    record["backend_record"]["result_sha256"] = raw_hash
    _write_json(record_path, record)
    checkpoint_name = record["backend_record"]["checkpoint_result_files"][0]
    with (root / "kaiwu_checkpoints" / checkpoint_name).open("wb") as handle:
        pickle.dump(tampered_raw, handle)
    with pytest.raises(ValueError, match="winner differs after MAP recomputation"):
        module._validate_training_task_records(
            root,
            require_hardware=True,
            allow_input_only=False,
            completed_steps=1,
        )


def test_full_formal_training_fixture_replays_optimizer_and_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_module()
    training_root = _write_formal_training(tmp_path)

    training_summary, model, history = module._load_training(
        training_root,
        allow_incomplete=False,
        formal_sampler_configuration={
            "unary_scale": 0.2,
            "pairwise_scale": 1.2,
            "reference_spins": 4,
            "synchronization_penalty": 1.984375,
            "scale_ceiling": 128.0,
        },
    )

    assert training_summary["formal_protocol_complete"] is True
    assert training_summary["training_replay"]["steps_replayed"] == 20
    assert training_summary["training_replay"]["negative_winners_recomputed"] == 2080
    assert len(history) == 20
    manifest_path = training_root / "run_manifest.json"
    original_manifest = manifest_path.read_bytes()
    tampered_manifest = json.loads(original_manifest.decode("utf-8"))
    tampered_manifest["configuration"]["training"]["learning_rate"] = 0.04
    _write_json(manifest_path, tampered_manifest)
    with pytest.raises(ValueError, match="not frozen for learning_rate"):
        module._load_training(
            training_root,
            allow_incomplete=False,
            formal_sampler_configuration={
                "unary_scale": 0.2,
                "pairwise_scale": 1.2,
                "reference_spins": 4,
                "synchronization_penalty": 1.984375,
                "scale_ceiling": 128.0,
            },
        )
    manifest_path.write_bytes(original_manifest)

    initial_path = training_root / "checkpoints" / "initial.pt"
    original_initial = initial_path.read_bytes()
    tampered_initial = torch.load(
        initial_path, map_location="cpu", weights_only=True
    )
    tampered_initial["K"] = tampered_initial["K"].clone()
    tampered_initial["K"][0] = 1.0
    torch.save(tampered_initial, initial_path)
    with pytest.raises(ValueError, match="initial model/Adam/RNG"):
        module._load_training(
            training_root,
            allow_incomplete=False,
            formal_sampler_configuration={
                "unary_scale": 0.2,
                "pairwise_scale": 1.2,
                "reference_spins": 4,
                "synchronization_penalty": 1.984375,
                "scale_ceiling": 128.0,
            },
        )
    initial_path.write_bytes(original_initial)
    replay_evidence = module._validate_training_task_records(
        training_root,
        require_hardware=True,
        allow_input_only=False,
        completed_steps=20,
    )
    replay_winners = replay_evidence.pop("_recomputed_winners_by_step")
    replay_records = replay_evidence.pop("_records_by_step_task")
    tampered_history = copy.deepcopy(history)
    tampered_history[0]["unary_moment_mae"] += 0.1
    with pytest.raises(ValueError, match="unary_moment_mae"):
        module._audit_training_replay(
            training_root,
            enumerate_solutions(8),
            tampered_history,
            replay_winners,
            replay_records,
            {
                "reference_spins": 4,
                "synchronization_penalty": 1.984375,
                "unary_scale": 0.2,
                "pairwise_scale": 1.2,
                "quantization_scale_ceiling": 128.0,
                "sample_number": 1000,
            },
            FORMAL_TRAIN_RUN_ID,
            np.load(
                training_root / "reviewed-plan" / "integer_blocks.npz",
                allow_pickle=False,
            )["integer_blocks"],
        )
    inference_root = _write_formal_inference(tmp_path, training_root)
    inference_summary, winners = module._load_inference(
        inference_root,
        allow_incomplete=False,
        model=model,
        training=training_summary,
    )
    assert inference_summary["formal_protocol_complete"] is True
    assert winners.shape == (104, 64)

    results_path = inference_root / "results.json"
    preflight_path = inference_root / "reviewed-plan" / "preflight.json"
    original_results = results_path.read_bytes()
    original_preflight = preflight_path.read_bytes()
    stale_results = json.loads(original_results.decode("utf-8"))
    stale_preflight = json.loads(original_preflight.decode("utf-8"))
    stale_results["evidence"]["preflight_contract"]["compiler"]["seed"] = 7
    stale_preflight["contract"]["compiler"]["seed"] = 7
    _write_json(preflight_path, stale_preflight)
    stale_results["evidence"]["preflight_sha256"] = _sha256(preflight_path)
    _write_json(results_path, stale_results)
    with pytest.raises(ValueError, match="final trained model"):
        module._load_inference(
            inference_root,
            allow_incomplete=False,
            model=model,
            training=training_summary,
        )
    results_path.write_bytes(original_results)
    preflight_path.write_bytes(original_preflight)

    integer_path = inference_root / "reviewed-plan" / "integer_blocks.npz"
    original_integer_file = integer_path.read_bytes()
    with np.load(integer_path, allow_pickle=False) as archive:
        tampered_blocks = np.asarray(archive["integer_blocks"]).copy()
    tampered_blocks[0, 0, 1] += 1
    tampered_blocks[0, 1, 0] += 1
    np.savez_compressed(integer_path, integer_blocks=tampered_blocks)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        module._load_inference(
            inference_root,
            allow_incomplete=False,
            model=model,
            training=training_summary,
        )
    integer_path.write_bytes(original_integer_file)

    candidates_path = inference_root / "candidates.npz"
    with np.load(candidates_path, allow_pickle=False) as archive:
        candidate_states = np.asarray(archive["states"]).copy()
        candidate_ids = np.asarray(archive["source_perturbation_ids"]).copy()
    candidate_states[1, 0] = 1
    candidate_energies = np.asarray(
        model.to_binary_energy().evaluate(candidate_states), dtype=np.float64
    )
    candidate_valid = np.asarray(
        [is_valid_board(board, 8) for board in candidate_states], dtype=bool
    )
    np.savez_compressed(
        candidates_path,
        states=candidate_states,
        source_perturbation_ids=candidate_ids,
        float_energies=candidate_energies,
        valid_reporting_only=candidate_valid,
    )
    results = json.loads(results_path.read_text(encoding="utf-8"))
    selected = int(np.flatnonzero(candidate_energies == candidate_energies.min())[0])
    results["selection"].update(
        {
            "selected_index": selected,
            "selected_state": candidate_states[selected].astype(int).tolist(),
            "selected_float_energy": float(candidate_energies[selected]),
            "selected_valid_reporting_only": bool(candidate_valid[selected]),
        }
    )
    results["evidence"]["candidates_sha256"] = _sha256(candidates_path)
    _write_json(results_path, results)
    with pytest.raises(ValueError, match="raw-task integer MAP"):
        module._load_inference(
            inference_root,
            allow_incomplete=False,
            model=model,
            training=training_summary,
        )

    phase_a = {
        "path": "fixture-a",
        "sha256": "a",
        "model_sha256": "a",
        "final_nll": 0.0,
        "legal_probability_mass": 0.0,
        "conditional_legal_tv": 0.0,
        "energy_identity_max_error": 0.0,
        "finite_difference_max_error": 0.0,
    }
    software = {
        "path": "fixture-b-software",
        "sha256": "b",
        "selected_floating_configuration": {},
        "recommended_formal_configuration": {
            "unary_scale": 0.2,
            "pairwise_scale": 1.2,
            "reference_spins": 4,
            "synchronization_penalty": 1.984375,
            "scale_ceiling": 128.0,
            "software_only": True,
            "requires_real_cim_confirmation": True,
        },
    }
    real = {
        "path": "fixture-b-real",
        "sha256": "c",
        "remote_tasks": 4,
        "alignment_rate": 1.0,
        "distribution_comparison": {},
    }
    monkeypatch.setattr(module, "_load_phase_a", lambda _: phase_a)
    monkeypatch.setattr(module, "_load_phase_b_software", lambda *_: software)
    monkeypatch.setattr(module, "_load_phase_b_real", lambda *_: real)
    monkeypatch.setattr(
        module,
        "_load_training",
        lambda *_args, **_kwargs: (training_summary, model, history),
    )
    monkeypatch.setattr(
        module,
        "_load_inference",
        lambda *_args, **_kwargs: (inference_summary, winners),
    )
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl-formal"))
    args = argparse.Namespace(
        phase_a_report=tmp_path / "a.json",
        phase_b_software_report=tmp_path / "b.json",
        phase_b_real_results=tmp_path / "c.json",
        training_dir=training_root,
        inference_dir=inference_root,
        output_dir=tmp_path / "formal-report",
        allow_incomplete=False,
    )
    final = module.build_report(args)
    assert final["status"] == "complete"

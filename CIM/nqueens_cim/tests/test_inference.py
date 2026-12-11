from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from cram4x4_cim.encoding import binary_to_spins
from cram4x4_cim.kaiwu_backend import FakeCIMBackend

from nqueens_cim.energy import BinaryBM
from nqueens_cim.inference import (
    compile_zero_perturbation_contract,
    load_trained_model,
    run_zero_perturbation_inference,
    select_first_float_minimum,
    sha256_file,
    validate_sampler_against_contract,
)
from nqueens_cim.problem import enumerate_solutions
from nqueens_cim.sampling import BinaryCIMSampler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "run_real_cim_inference.py"


def _physical(binary: np.ndarray, references: int = 4) -> np.ndarray:
    return np.concatenate(
        [
            binary_to_spins(np.asarray(binary, dtype=np.int8)),
            np.ones(references, dtype=np.int8),
        ]
    )


def _sampler(
    tmp_path: Path,
    backend: object,
    *,
    maximum_remote_tasks: int = 8,
    sample_number: int = 10,
) -> BinaryCIMSampler:
    return BinaryCIMSampler(
        backend=backend,  # type: ignore[arg-type]
        evidence_dir=tmp_path,
        task_prefix="stage_e_test",
        reference_spins=4,
        synchronization_penalty=1.984375,
        unary_scale=0.0,
        pairwise_scale=0.0,
        quantization_scale_ceiling=128.0,
        sample_number=sample_number,
        max_physical_spins=1000,
        requested_device_profile="spqc-1000",
        task_mode="sampling",
        candidate_policy="blockwise_map",
        maximum_remote_tasks=maximum_remote_tasks,
    )


def _save_complete_checkpoint(path: Path, model: BinaryBM) -> None:
    history = [{"step": step} for step in range(20)]
    torch.save(
        {
            "n": model.n,
            "K": model.K.detach().cpu(),
            "B": model.B.detach().cpu(),
            "step": 19,
            "history": history,
            "config": {
                "steps": 20,
                "perturbations_per_step": 104,
                "temperature": 1.0,
            },
            "metadata": {},
        },
        path,
    )


def _write_reviewed_training_run(
    directory: Path,
    model: BinaryBM,
) -> tuple[Path, Path]:
    directory.mkdir()
    checkpoint = directory / "model.pt"
    manifest_path = directory / "run_manifest.json"
    data_path = directory / "nqueens_n8_all.npz"
    solutions = enumerate_solutions(8)
    np.savez_compressed(data_path, n=np.asarray(8), solutions=solutions)
    solution_digest = hashlib.sha256()
    solution_digest.update(str(solutions.dtype).encode("ascii"))
    solution_digest.update(np.asarray(solutions.shape, dtype=np.int64).tobytes())
    solution_digest.update(np.ascontiguousarray(solutions).tobytes())
    history = [{"step": step} for step in range(20)]
    manifest = {
        "schema": "nqueens-real-cim-training-v2",
        "run_id": "nq8_1000_map104x20_20261209",
        "data": str(data_path.resolve()),
        "data_sha256": sha256_file(data_path),
        "positive_solutions": 92,
        "positive_solutions_sha256": solution_digest.hexdigest(),
        "configuration": {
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
        },
        "negative_phase": {
            "one_winner_per_independent_perturbation": True,
            "nqueens_oracle_filtering": False,
            "gibbs_correction": False,
            "local_repair": False,
            "integer_map_selection": "first-absolute-minimum-returned-row",
        },
        "reviewed_preflight": {"preflight_sha256": "training-plan-hash"},
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    torch.save(
        {
            "n": model.n,
            "K": model.K.detach().cpu(),
            "B": model.B.detach().cpu(),
            "step": 19,
            "history": history,
            "config": {
                "steps": 20,
                "perturbations_per_step": 104,
                "temperature": 1.0,
                "learning_rate": 0.03,
                "l2": 0.0,
                "gradient_clip": 5.0,
                "parameter_clip": 4.0,
                "seed": 20261209,
            },
            "metadata": {
                "run_id": "nq8_1000_map104x20_20261209",
                "manifest": str(manifest_path.resolve()),
                "data_sha256": sha256_file(data_path),
                "reviewed_preflight_sha256": "training-plan-hash",
            },
        },
        checkpoint,
    )
    (directory / "progress.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "completed_steps": 20,
                "configured_steps": 20,
                "remote_tasks_used": 160,
            }
        ),
        encoding="utf-8",
    )
    (directory / "metrics.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "n": 8,
                "steps": 20,
                "history": history,
                "remote_tasks_used": 160,
            }
        ),
        encoding="utf-8",
    )
    return checkpoint, manifest_path


def _load_script_module():
    spec = importlib.util.spec_from_file_location(
        "nqueens_real_cim_inference_test_module", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_inference_clears_proxy_before_kaiwu(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_script_module()
    proxy_names = (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    )
    for name in proxy_names:
        monkeypatch.setenv(name, "http://127.0.0.1:7897")

    module._clear_proxy_environment_for_kaiwu()

    assert all(name not in module.os.environ for name in proxy_names)


def test_zero_perturbation_contract_is_104_blocks_in_8_tasks(
    tmp_path: Path,
) -> None:
    model = BinaryBM(8)
    sampler = _sampler(tmp_path, backend=object())

    contract, blocks = compile_zero_perturbation_contract(
        model.to_binary_energy(), sampler, replicas=104, seed=19
    )

    assert blocks.shape == (104, 68, 68)
    assert contract["replicas"] == 104
    assert contract["logical_spins_per_block"] == 64
    assert contract["reference_spins_per_block"] == 4
    assert contract["physical_spins_per_block"] == 68
    assert contract["max_physical_spins"] == 1000
    assert contract["requested_device_profile"] == "spqc-1000"
    assert contract["blocks_per_task"] == 14
    assert contract["planned_remote_tasks"] == 8
    assert contract["unary_scale"] == 0.0
    assert contract["pairwise_scale"] == 0.0
    assert contract["exact_zero_to_nonzero"] == 0
    assert len(contract["unique_integer_matrix_sha256"]) == 1
    assert {tuple(task["packed_shape"]) for task in contract["tasks"]} == {
        (952, 952),
        (408, 408),
    }
    assert sorted(
        perturbation_id
        for task in contract["tasks"]
        for perturbation_id in task["perturbation_ids"]
    ) == list(range(104))


def test_float_reranking_does_not_use_nqueens_legality() -> None:
    model = BinaryBM(4)
    with torch.no_grad():
        model.B.fill_(1.0)
    valid = enumerate_solutions(4)[0]
    illegal_empty = np.zeros(16, dtype=np.int8)

    selected, energies = select_first_float_minimum(
        model.to_binary_energy(), np.stack([valid, illegal_empty])
    )

    assert selected == 1
    assert energies.tolist() == [4.0, 0.0]


def test_end_to_end_keeps_integer_map_candidates_then_float_reranks(
    tmp_path: Path,
) -> None:
    model = BinaryBM(8)
    empty = np.zeros(64, dtype=np.int8)
    one_block = _physical(empty)

    def callback(request):
        assert request.matrix.shape == (544, 544)
        row = np.tile(one_block, 8)
        return np.repeat(row[None, :], 10, axis=0)

    backend = FakeCIMBackend(callback)
    sampler = _sampler(
        tmp_path, backend=backend, maximum_remote_tasks=1
    )
    contract, _ = compile_zero_perturbation_contract(
        model.to_binary_energy(), sampler, replicas=8, seed=23
    )

    run = run_zero_perturbation_inference(
        model.to_binary_energy(),
        sampler,
        contract,
        seed=23,
        require_hardware=False,
    )

    assert len(backend.requests) == 1
    np.testing.assert_array_equal(run.candidates, np.zeros((8, 64)))
    assert run.selected_index == 0
    assert run.selected_valid_reporting_only is False
    assert run.summary["nqueens_oracle_used_for_selection"] is False
    assert run.summary["valid_candidate_count_reporting_only"] == 0
    assert run.sampler_diagnostics["candidate_policy"] == "blockwise_map"

    replay_sampler = _sampler(
        tmp_path, backend=backend, maximum_remote_tasks=1
    )
    replay = run_zero_perturbation_inference(
        model.to_binary_energy(),
        replay_sampler,
        contract,
        seed=23,
        require_hardware=False,
    )
    assert len(backend.requests) == 1
    assert replay.sampler_diagnostics["complete_cache_reuses"] == 1

    forged_hardware = dict(replay.sampler_diagnostics)
    forged_hardware["hardware_generated"] = True
    with pytest.raises(RuntimeError, match="Kaiwu backend evidence"):
        validate_sampler_against_contract(
            forged_hardware,
            contract,
            require_hardware=True,
        )


def test_load_trained_model_requires_final_configured_step(tmp_path: Path) -> None:
    model = BinaryBM(8)
    checkpoint = tmp_path / "model.pt"
    _save_complete_checkpoint(checkpoint, model)

    loaded, payload = load_trained_model(checkpoint)

    assert loaded.n == 8
    assert int(payload["step"]) == 19
    np.testing.assert_array_equal(
        loaded.B.detach().cpu().numpy(), model.B.detach().cpu().numpy()
    )

    payload["step"] = 0
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="not the final"):
        load_trained_model(checkpoint)


def test_preflight_writes_review_contract_without_credentials_or_backend_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = BinaryBM(8)
    training = tmp_path / "training"
    checkpoint, manifest = _write_reviewed_training_run(training, model)
    preflight = tmp_path / "preflight"
    future_output = tmp_path / "formal-output"
    module = _load_script_module()
    monkeypatch.delenv("LICENSE_USER_ID", raising=False)
    monkeypatch.delenv("LICENSE_SDK_CODE", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT_PATH),
            "--checkpoint",
            str(checkpoint),
            "--training-manifest",
            str(manifest),
            "--output",
            str(future_output),
            "--run-id",
            "nq8_zero104_20261209",
            "--preflight-only",
            "--preflight-output",
            str(preflight),
        ],
    )

    assert module.main() == 0
    payload = json.loads(
        (preflight / "preflight.json").read_text(encoding="utf-8")
    )
    assert payload["status"] == "passed-no-remote-submission"
    assert payload["remote_tasks_submitted"] == 0
    compiler = payload["contract"]["compiler"]
    assert compiler["replicas"] == 104
    assert compiler["planned_remote_tasks"] == 8
    assert compiler["blocks_per_task"] == 14
    assert not future_output.exists()


def test_non_preflight_requires_explicit_remote_confirmation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_script_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT_PATH),
            "--checkpoint",
            str(tmp_path / "unused.pt"),
            "--output",
            str(tmp_path / "output"),
            "--run-id",
            "nq8_zero104_20261209",
        ],
    )

    with pytest.raises(SystemExit, match="requires --confirm-remote"):
        module.main()


def test_cli_rejects_reduced_formal_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_script_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT_PATH),
            "--checkpoint",
            str(tmp_path / "unused.pt"),
            "--output",
            str(tmp_path / "output"),
            "--run-id",
            "nq8_zero104_20261209",
            "--replicas",
            "8",
            "--maximum-remote-tasks",
            "1",
        ],
    )

    with pytest.raises(SystemExit, match="frozen to 104 replicas"):
        module.main()


@pytest.mark.parametrize(
    ("run_id", "seed"),
    [
        ("wrong-stage-e-run", 20261209),
        ("nq8_zero104_20261209", 7),
    ],
)
def test_cli_rejects_nonfrozen_run_identity_before_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_id: str,
    seed: int,
) -> None:
    module = _load_script_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT_PATH),
            "--checkpoint",
            str(tmp_path / "unused.pt"),
            "--output",
            str(tmp_path / "output"),
            "--run-id",
            run_id,
            "--seed",
            str(seed),
            "--preflight-only",
            "--preflight-output",
            str(tmp_path / "preflight"),
        ],
    )

    with pytest.raises(SystemExit, match="frozen to 104 replicas"):
        module.main()

from __future__ import annotations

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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "run_n4_real_cim_calibration.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location(
        "nqueens_n4_real_calibration_test_module", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _save_model(path: Path) -> None:
    model = BinaryBM(4)
    with torch.no_grad():
        model.B.copy_(torch.linspace(-0.2, 0.2, 16, dtype=torch.float64))
        model.K.copy_(torch.linspace(-0.05, 0.05, 120, dtype=torch.float64))
    torch.save(
        {
            "n": 4,
            "K": model.K.detach().cpu(),
            "B": model.B.detach().cpu(),
            "report": {
                "schema": "nqueens-n4-exact-calibration-v1",
                "training_steps": 1,
            },
        },
        path,
    )


def _preflight_argv(model: Path, preflight: Path, output: Path) -> list[str]:
    return [
        str(SCRIPT_PATH),
        "--model",
        str(model),
        "--output",
        str(output),
        "--run-id",
        "n4_real_calibration_test",
        "--preflight-only",
        "--preflight-output",
        str(preflight),
    ]


def _run_args(module, model: Path, preflight: Path, output: Path):
    args = module.build_parser().parse_args(
        [
            "--model",
            str(model),
            "--output",
            str(output),
            "--run-id",
            "n4_real_calibration_test",
            "--confirm-remote",
            "--reviewed-preflight",
            str(preflight / "preflight.json"),
        ]
    )
    module._validate_args(args)
    args.model = args.model.resolve()
    args.output = args.output.resolve()
    return args


def _physical_empty() -> np.ndarray:
    return np.concatenate(
        [binary_to_spins(np.zeros(16, dtype=np.int8)), np.ones(4, dtype=np.int8)]
    )


def test_preflight_is_zero_remote_and_compiles_104_blocks_into_four_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_script_module()
    model = tmp_path / "model.pt"
    preflight = tmp_path / "preflight"
    future_output = tmp_path / "future-real-output"
    _save_model(model)
    monkeypatch.delenv("LICENSE_USER_ID", raising=False)
    monkeypatch.delenv("LICENSE_SDK_CODE", raising=False)
    monkeypatch.setattr(sys, "argv", _preflight_argv(model, preflight, future_output))

    assert module.main() == 0

    payload = json.loads((preflight / "preflight.json").read_text(encoding="utf-8"))
    assert payload["status"] == "passed-no-remote-submission"
    assert payload["remote_tasks_submitted"] == 0
    compiler = payload["contract"]["compiler"]
    sampler_config = payload["contract"]["configuration"]["sampler"]
    assert sampler_config["unary_scale"] == 0.2
    assert sampler_config["pairwise_scale"] == 1.2
    assert compiler["integer_blocks_shape"] == [104, 20, 20]
    assert compiler["blocks_per_task"] == 27
    assert compiler["planned_remote_tasks"] == 4
    assert [task["packed_shape"] for task in compiler["tasks"]] == [
        [540, 540],
        [540, 540],
        [540, 540],
        [460, 460],
    ]
    assert sorted(
        perturbation_id
        for task in compiler["tasks"]
        for perturbation_id in task["perturbation_ids"]
    ) == list(range(104))
    with np.load(preflight / "integer_blocks.npz", allow_pickle=False) as archive:
        assert archive["integer_blocks"].shape == (104, 20, 20)
        assert archive["integer_blocks"].dtype == np.int16
    assert not future_output.exists()


def test_fake_backend_records_all_winners_and_exact_distribution_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_script_module()
    model_path = tmp_path / "model.pt"
    preflight_dir = tmp_path / "preflight"
    output = tmp_path / "real-output"
    _save_model(model_path)
    monkeypatch.setattr(
        sys,
        "argv",
        _preflight_argv(model_path, preflight_dir, output),
    )
    assert module.main() == 0

    args = _run_args(module, model_path, preflight_dir, output)
    model, _ = module._load_n4_model(args.model)
    contract, blocks = module._compile_contract(args, model)
    reviewed = module._verify_reviewed_preflight(args, contract, blocks)
    empty = _physical_empty()

    def callback(request):
        assert request.matrix.shape[0] in (540, 460)
        block_count = request.matrix.shape[0] // 20
        row = np.tile(empty, block_count)
        return np.repeat(row[None, :], 1000, axis=0)

    backend = FakeCIMBackend(callback)
    results = module._execute_calibration(
        args,
        model,
        contract,
        reviewed,
        backend,
        require_hardware=False,
    )

    assert len(backend.requests) == 4
    assert [request.matrix.shape for request in backend.requests] == [
        (540, 540),
        (540, 540),
        (540, 540),
        (460, 460),
    ]
    assert results["remote_tasks_used"] == 4
    assert results["selection_policy"]["nqueens_oracle_filtering"] is False
    assert results["distribution_comparison"]["winner_count"] == 104
    assert results["distribution_comparison"]["empirical_legal_probability_mass"] == 0.0
    assert 0.0 <= results["distribution_comparison"]["full_distribution_tv"] <= 1.0
    assert results["distribution_comparison"]["full_distribution_js_nats"] >= 0.0
    assert len(results["winners"]) == 104
    assert all(not row["valid_reporting_only"] for row in results["winners"])
    assert all(row["reference_aligned"] for row in results["winners"])
    assert results["exact_zero_to_nonzero"] == 0
    with np.load(output / "winners.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["states"], np.zeros((104, 16), dtype=np.int8))
        np.testing.assert_array_equal(archive["source_perturbation_ids"], np.arange(104))

    class NoCallBackend:
        def solve(self, request):  # pragma: no cover - failure path only
            raise AssertionError(f"completed resume submitted {request.task_name}")

    args.resume = True
    resumed = module._execute_calibration(
        args,
        model,
        contract,
        reviewed,
        NoCallBackend(),
        require_hardware=False,
    )
    assert resumed == results


def test_reviewed_preflight_rejects_tampered_integer_blocks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_script_module()
    model_path = tmp_path / "model.pt"
    preflight_dir = tmp_path / "preflight"
    output = tmp_path / "output"
    _save_model(model_path)
    monkeypatch.setattr(
        sys,
        "argv",
        _preflight_argv(model_path, preflight_dir, output),
    )
    assert module.main() == 0
    args = _run_args(module, model_path, preflight_dir, output)
    model, _ = module._load_n4_model(args.model)
    contract, blocks = module._compile_contract(args, model)
    archive_path = preflight_dir / "integer_blocks.npz"
    tampered = blocks.copy()
    tampered[0, 0, 1] += 1
    with archive_path.open("wb") as handle:
        np.savez_compressed(handle, integer_blocks=tampered)

    with pytest.raises(ValueError, match="file hash changed"):
        module._verify_reviewed_preflight(args, contract, blocks)


def test_real_mode_requires_explicit_confirmation_and_reviewed_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_script_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT_PATH),
            "--model",
            str(tmp_path / "unused.pt"),
            "--output",
            str(tmp_path / "output"),
            "--run-id",
            "n4_no_confirmation",
        ],
    )
    with pytest.raises(SystemExit, match="explicit confirmation"):
        module.main()

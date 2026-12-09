from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cram9x9_cim.energy import CRAM9x9


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "evaluate_overfit10_checkpoint.py"
)
SPEC = importlib.util.spec_from_file_location("evaluate_overfit10_checkpoint", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _valid_board(offset: int = 0) -> np.ndarray:
    board = np.asarray(
        [
            [(row * 3 + row // 3 + column) % 9 for column in range(9)]
            for row in range(9)
        ],
        dtype=np.int64,
    )
    return ((board + offset) % 9).reshape(-1)


def _write_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    solution = _valid_board()
    solutions = np.repeat(solution[None, :], 12, axis=0)
    clue_mask = np.zeros_like(solutions, dtype=bool)
    clue_mask[:, :33] = True
    data = tmp_path / "data.npz"
    np.savez_compressed(data, solutions=solutions, clue_mask=clue_mask)

    indices = np.asarray([9, 1, 7, 0, 11, 3, 8, 2, 10, 4], dtype=np.int64)
    subset = tmp_path / "positive_subset.npz"
    np.savez_compressed(subset, solutions=solutions[indices], indices=indices)

    model = CRAM9x9(dtype=torch.float64)
    with torch.no_grad():
        model.B.fill_(1.0)
        targets = torch.as_tensor(solution, dtype=torch.long)
        model.B[torch.arange(81), targets] = 0.0
        # Deliberately make one fixed clue prefer a wrong digit.  This proves
        # that the primary gate masks clues while all-81 metrics still expose it.
        true_digit = int(solution[0])
        model.B[0, true_digit] = 1.0
        model.B[0, (true_digit + 1) % 9] = 0.0
    checkpoint = tmp_path / "model.pt"
    torch.save(
        {"K": model.K.detach(), "B": model.B.detach(), "step": 17},
        checkpoint,
    )
    manifest = {
        "sampler": {
            "implementation": "synchronized-multi-reference",
            "onehot_penalty": 8.0,
            "reference_spins": 8,
            "synchronization_penalty": 5.291666666666667,
            "quantization_scale": 48.0,
            "max_physical_spins": 1000,
            "requested_device_profile": "spqc-1000",
            "task_mode": "sampling",
            "canonicalize_gauge": True,
            "unary_scale": 0.2,
            "pairwise_scale": 0.9,
        }
    }
    (tmp_path / "run_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return checkpoint, data, subset


def test_free_cell_gate_passes_and_all_81_exposes_bad_clue(tmp_path: Path) -> None:
    checkpoint, data, subset = _write_fixture(tmp_path)
    result = MODULE.evaluate_overfit10_checkpoint(checkpoint, data, subset)

    assert result["scope"]["float_only"] is False
    assert result["scope"]["uses_quantization"] is True
    assert result["scope"]["uses_cim_backend"] is False
    assert result["scope"]["remote_cim_tasks"] == 0
    assert result["float_overfit_readiness_gate"]["passed"] is True
    summary = result["summary"]
    assert summary["boards"] == 10
    assert summary["free_cells"] == 480
    assert summary["free_teacher_forced_top1_accuracy"] == 1.0
    assert summary["free_strict_single_flip_local_minimum_boards"] == 10
    assert summary["free_minimum_wrong_move_energy_margin"] == pytest.approx(1.0)
    assert summary["all_81_teacher_forced_top1_correct"] == 800
    assert summary["all_81_teacher_forced_top1_accuracy"] == pytest.approx(800 / 810)
    assert summary["all_81_strict_single_flip_local_minimum_boards"] == 0
    assert summary["all_81_minimum_wrong_move_energy_margin"] == pytest.approx(-1.0)
    assert all(record["free_all_top1_correct"] for record in result["records"])
    assert not any(
        record["all_81_all_top1_correct"] for record in result["records"]
    )
    quantized = result["quantized_overfit_readiness_gate"]
    assert quantized["passed"] is True
    assert quantized["quantized_strict_single_flip_local_minimum_boards"] == 10
    assert quantized["quantized_minimum_wrong_move_energy_delta"] > 0
    assert result["combined_offline_readiness_gate"]["passed"] is True
    for record in result["records"]:
        integer = record["quantized_free_single_flip"]
        assert integer["quantized_strict_single_flip_local_minimum"] is True
        assert integer["physical_spins"] == 440


def test_rejects_training_subset_solution_mismatch(tmp_path: Path) -> None:
    checkpoint, data, subset = _write_fixture(tmp_path)
    with np.load(subset, allow_pickle=False) as archive:
        solutions = np.asarray(archive["solutions"]).copy()
        indices = np.asarray(archive["indices"]).copy()
    solutions[4] = _valid_board(offset=1)
    np.savez_compressed(subset, solutions=solutions, indices=indices)

    with pytest.raises(ValueError, match="differ from source data"):
        MODULE.evaluate_overfit10_checkpoint(checkpoint, data, subset)


def test_rejects_a_subset_that_is_not_exactly_ten(tmp_path: Path) -> None:
    checkpoint, data, subset = _write_fixture(tmp_path)
    with np.load(subset, allow_pickle=False) as archive:
        solutions = np.asarray(archive["solutions"])
        indices = np.asarray(archive["indices"])
    np.savez_compressed(subset, solutions=solutions[:9], indices=indices[:9])

    with pytest.raises(ValueError, match="exactly 10 positives"):
        MODULE.evaluate_overfit10_checkpoint(checkpoint, data, subset)


def test_accepts_manifest_penalty_10_5_as_integer_edge_minus_126(
    tmp_path: Path,
) -> None:
    checkpoint, data, subset = _write_fixture(tmp_path)
    manifest_path = tmp_path / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sampler"]["onehot_penalty"] = 10.5
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = MODULE.evaluate_overfit10_checkpoint(checkpoint, data, subset)

    assert result["inference_compilation"]["expected_onehot_integer_edge"] == -126
    assert result["inference_compilation"]["expected_reference_sync_integer_edge"] == 127
    assert result["quantized_overfit_readiness_gate"]["passed"] is True

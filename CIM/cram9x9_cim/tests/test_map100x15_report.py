from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.build_map100x15_report import (
    summarize_inference,
    summarize_overflow_recovery,
    summarize_training_tasks,
)


def _write_task(
    root: Path,
    *,
    step: int,
    perturbation: int,
    state: list[int],
    retained: int = 1,
    scale: float | None = None,
    policy: str | None = None,
) -> None:
    path = root / "task_records" / f"step_{step:04d}_task_{perturbation:04d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix_hash = f"{step * 10 + perturbation + 1:064x}"
    selected_valid = retained == 1
    record = {
        "step": step,
        "repeat_id": 0,
        "blocks": [
            {
                "perturbation_id": perturbation,
                "repeat_id": 0,
                "returned_rows": 10,
                "reference_aligned_rows": 9,
                "onehot_valid_rows": 8,
                "retained_states": retained,
                "selected_row_index": 0,
                "selected_integer_energy": -10.0,
                "integer_energy_minimum": -10.0,
                "selected_reference_aligned": selected_valid,
                "selected_onehot_valid": selected_valid,
                "selected_categorical_state": state,
                "returned_batch_minimum_frequency": 0.2,
                "integer_matrix_sha256": matrix_hash,
            }
        ],
    }
    if scale is not None:
        block = record["blocks"][0]
        block.update(
            {
                "common_step_scale": scale,
                "configured_quantization_scale": 48.0,
                "quantization_scale_policy": policy,
                "exact_zero_to_nonzero": 0,
                "integer_minimum": -128,
                "integer_maximum": 127,
                "expected_onehot_same_variable_integer_edge": round(
                    -10.5 * scale / 4.0
                ),
            }
        )
        if policy == "adaptive-under-fixed-ceiling":
            block["maximum_safe_zero_preserving_scale"] = scale
    path.write_text(json.dumps(record), encoding="utf-8")


def test_training_task_summary_counts_one_map_winner_per_perturbation(tmp_path: Path) -> None:
    state_a = [0] * 81
    state_b = [1] * 81
    for step in range(2):
        for perturbation in range(3):
            _write_task(
                tmp_path,
                step=step,
                perturbation=perturbation,
                state=state_a if perturbation < 2 else state_b,
            )
    summary = summarize_training_tasks(
        tmp_path,
        expected_rounds=2,
        expected_perturbations=3,
        expected_rows_per_task=10,
    )
    assert summary["tasks"] == 6
    assert summary["raw_rows"] == 60
    assert summary["retained_map_winners"] == 6
    assert summary["unique_integer_matrices"] == 6
    assert summary["unique_winner_states"] == 2
    assert summary["maximum_winner_frequency"] == 4
    assert summary["reference_alignment_rate"] == pytest.approx(0.9)
    assert summary["onehot_valid_rate"] == pytest.approx(0.8)
    assert summary["mean_returned_minimum_multiplicity"] == pytest.approx(2.0)
    assert [row["unique_winners"] for row in summary["steps"]] == [2, 2]


def test_training_task_summary_rejects_invalid_map_winner(tmp_path: Path) -> None:
    _write_task(tmp_path, step=0, perturbation=0, state=[0] * 81, retained=0)
    with pytest.raises(ValueError, match="exactly one MAP winner"):
        summarize_training_tasks(
            tmp_path,
            expected_rounds=1,
            expected_perturbations=1,
            expected_rows_per_task=10,
        )


def test_training_summary_audits_scale_ceiling_and_legacy_step0(
    tmp_path: Path,
) -> None:
    for perturbation in range(2):
        _write_task(
            tmp_path,
            step=0,
            perturbation=perturbation,
            state=[0] * 81,
            scale=48.0,
            policy="fixed-across-training",
        )
        _write_task(
            tmp_path,
            step=1,
            perturbation=perturbation,
            state=[1] * 81,
            scale=47.713907165984956,
            policy="adaptive-under-fixed-ceiling",
        )
    summary = summarize_training_tasks(
        tmp_path,
        expected_rounds=2,
        expected_perturbations=2,
        expected_rows_per_task=10,
        quantization_scale_ceiling=48.0,
        onehot_penalty=10.5,
    )
    quantization = summary["quantization"]
    assert quantization["scale_ceiling"] == 48.0
    assert quantization["minimum_effective_scale"] == pytest.approx(
        47.713907165984956
    )
    assert quantization["maximum_effective_scale"] == 48.0
    assert quantization["legacy_fixed_step0_compatible"] is True
    assert quantization["observed_onehot_integer_levels"] == [-126, -125]


def test_overflow_recovery_summary_binds_rejection_and_authorization(
    tmp_path: Path,
) -> None:
    rejection = tmp_path / "rejected_steps" / "step_0001.json"
    authorization = (
        tmp_path / "overflow_recovery" / "authorize_step_0001.json"
    )
    rejection.parent.mkdir(parents=True)
    authorization.parent.mkdir(parents=True)
    rejection.write_text(
        json.dumps(
            {
                "reason_type": "OverflowError",
                "task_names": [],
                "blocks": [],
                "parameters_updated": False,
                "optimizer_updated": False,
                "latest_checkpoint_advanced": False,
            }
        ),
        encoding="utf-8",
    )
    import hashlib

    rejection_sha = hashlib.sha256(rejection.read_bytes()).hexdigest()
    authorization.write_text(
        json.dumps(
            {
                "status": "authorized-pre-submit-overflow-replay",
                "step": 1,
                "quantization_scale_policy": (
                    "adaptive-under-fixed-ceiling"
                ),
                "configured_quantization_scale_ceiling": 48.0,
                "verified_effective_scale": 47.713907165984956,
                "verified_blocks": 100,
                "verified_integer_minimum": -128,
                "verified_integer_maximum": 126,
                "verified_exact_zero_to_nonzero": 0,
                "remote_tasks_added_by_failed_attempt": 0,
                "parameters_updated_by_failed_attempt": False,
                "rejected_step_path": str(rejection),
                "rejected_step_sha256": rejection_sha,
            }
        ),
        encoding="utf-8",
    )
    authorization_sha = hashlib.sha256(authorization.read_bytes()).hexdigest()
    manifest = {
        "policy_migrations": [
            {
                "type": (
                    "pre-submit-overflow-to-zero-preserving-ceiling"
                ),
                "step": 1,
                "authorization_path": str(authorization),
                "authorization_sha256": authorization_sha,
            }
        ]
    }
    summary = summarize_overflow_recovery(tmp_path, manifest)
    assert summary["verified_effective_scale"] == pytest.approx(
        47.713907165984956
    )
    assert summary["remote_tasks_added_by_failed_attempt"] == 0
    assert summary["parameters_updated_by_failed_attempt"] is False


def test_inference_summary_recomputes_cell_accuracy() -> None:
    truth = "123456789" * 9
    puzzle = "." + truth[1:]
    prediction = "9" + truth[1:]
    records = []
    for index in range(10):
        records.append(
            {
                "dataset_index": index,
                "puzzle": puzzle,
                "dataset_solution": truth,
                "prediction": truth if index else prediction,
                "valid": index != 0,
                "equals_dataset_solution": index != 0,
                "diagnostics": {
                    "candidate_count": 2,
                    "unique_candidate_count": 2,
                    "unique_valid_candidates_reporting_only": 1,
                },
            }
        )
    summary = summarize_inference(
        {
            "records": records,
            "actual_remote_tasks": 10,
            "seconds": 12.5,
        }
    )
    assert summary["solved"] == 9
    assert summary["exact_truth"] == 9
    assert summary["free_cells"] == 10
    assert summary["free_correct"] == 9
    assert summary["all_correct"] == 809
    assert summary["candidate_count"] == 20
    assert summary["valid_unique_candidates"] == 10

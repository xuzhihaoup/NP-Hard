from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_continuation_checkpoints.py"
SPEC = importlib.util.spec_from_file_location("evaluate_continuation_checkpoints", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_frozen_validation_indices_are_reproducible_and_exclude_final_test() -> None:
    excluded = {3, 8, 17}
    first = MODULE.frozen_validation_indices(100, 20, 42, excluded)
    second = MODULE.frozen_validation_indices(100, 20, 42, excluded)
    assert np.array_equal(first, second)
    assert len(np.unique(first)) == 20
    assert not (set(first.tolist()) & excluded)


def test_zero_model_has_zero_margin_and_uniform_nll() -> None:
    solutions = np.tile(np.arange(9), 9)[None, :]
    K = torch.zeros((3240, 9, 9), dtype=torch.float64)
    B = torch.zeros((81, 9), dtype=torch.float64)
    result = MODULE.evaluate_parameters(K, B, solutions)
    assert result["mean_true_vs_best_alternative_logit_margin"] == 0.0
    assert result["conditional_nll"] == pytest.approx(np.log(9.0))

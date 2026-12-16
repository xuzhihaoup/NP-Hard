from __future__ import annotations

import numpy as np
import torch

from nqueens_cim.cardinality_probe import (
    enumerate_nonattacking_partial_boards,
    nonattacking_cardinality_probe,
)
from nqueens_cim.energy import BinaryBM


def test_n4_nonattacking_partial_counts_are_exact() -> None:
    states = enumerate_nonattacking_partial_boards(4)
    counts = np.bincount(states.sum(axis=1), minlength=5)
    assert counts.tolist() == [1, 16, 44, 24, 2]


def test_probe_reports_legal_margin_against_every_partial_count() -> None:
    model = BinaryBM(4)
    with torch.no_grad():
        # Negative unary makes larger conflict-free cardinalities lower energy.
        model.B.fill_(-1.0)
        model.K.zero_()
    probe = nonattacking_cardinality_probe(model.to_binary_energy(), n=4)
    assert probe["nonattacking_state_count"] == 87
    assert probe["minimum_energy_by_queen_count"] == {
        "q0": 0.0,
        "q1": -1.0,
        "q2": -2.0,
        "q3": -3.0,
        "q4": -4.0,
    }
    assert probe["best_partial_queen_count"] == 3
    assert probe["legal_minus_best_partial_margin"] == -1.0
    assert probe["legal_below_every_partial"] is True

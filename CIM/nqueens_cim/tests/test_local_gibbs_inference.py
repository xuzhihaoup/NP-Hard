from __future__ import annotations

import numpy as np
import torch

from nqueens_cim.energy import BinaryBM
from nqueens_cim.local_gibbs_inference import (
    run_annealed_gibbs,
    run_fixed_temperature_gibbs,
)


def test_fixed_temperature_inference_returns_all_chain_samples() -> None:
    energy = BinaryBM(4).to_binary_energy()
    run = run_fixed_temperature_gibbs(
        energy,
        n=4,
        chains=4,
        temperature=1.0,
        burn_in_sweeps=20,
        samples_per_chain=50,
        thinning_sweeps=2,
        seed=11,
    )
    assert run.states.shape == (200, 16)
    assert run.source_chain_ids.shape == (200,)
    assert abs(float(run.states.mean()) - 0.5) < 0.06
    assert run.summary["candidate_count"] == 200
    assert run.summary["nqueens_oracle_used_for_selection"] is False


def test_annealed_inference_tracks_float_minimum_without_oracle() -> None:
    model = BinaryBM(4)
    with torch.no_grad():
        model.B.fill_(5.0)
    run = run_annealed_gibbs(
        model.to_binary_energy(),
        n=4,
        chains=8,
        temperatures=(1.0, 0.2, 0.05),
        sweeps_per_temperature=30,
        seed=12,
    )
    selected = run.chain_best_states[run.selected_index]
    assert np.array_equal(selected, np.zeros(16, dtype=np.int8))
    assert run.summary["selected_float_energy"] == 0.0
    assert run.summary["nqueens_oracle_used_for_selection"] is False
    assert run.summary["selected_valid_reporting_only"] is False
    assert len(run.stages) == 3

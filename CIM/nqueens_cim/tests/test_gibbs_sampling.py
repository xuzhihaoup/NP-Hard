from __future__ import annotations

from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from nqueens_cim.energy import BinaryBM
from nqueens_cim.gibbs_sampling import LocalGibbsSampler
from nqueens_cim.problem import enumerate_solutions
from nqueens_cim.training import TrainingConfig, train


class LocalGibbsSamplerTests(unittest.TestCase):
    def test_zero_energy_has_half_occupied_marginals(self) -> None:
        energy = BinaryBM(4).to_binary_energy()
        sampler = LocalGibbsSampler(
            chains=4,
            initial_burn_in_sweeps=20,
            adaptation_sweeps=5,
            samples_per_chain=500,
            thinning_sweeps=1,
        )
        batch = sampler.sample(
            energy,
            perturbations=4,
            temperature=1.0,
            rng=np.random.default_rng(123),
            step=0,
        )
        self.assertEqual(batch.states.shape, (2000, 16))
        self.assertLess(abs(float(batch.states.mean()) - 0.5), 0.03)
        self.assertEqual(batch.diagnostics["warmup_sweeps_executed"], 20)
        self.assertEqual(batch.diagnostics["retained_states"], 2000)
        self.assertFalse(batch.diagnostics["nqueens_oracle_filtering"])

    def test_state_and_rng_restore_reproduce_next_round_exactly(self) -> None:
        energy = BinaryBM(4).to_binary_energy()
        sampler = LocalGibbsSampler(
            chains=3,
            initial_burn_in_sweeps=4,
            adaptation_sweeps=2,
            samples_per_chain=7,
            thinning_sweeps=1,
        )
        rng = np.random.default_rng(456)
        sampler.sample(
            energy,
            perturbations=3,
            temperature=1.0,
            rng=rng,
            step=0,
        )
        sampler_state = sampler.state_dict()
        rng_state = rng.bit_generator.state
        expected = sampler.sample(
            energy,
            perturbations=3,
            temperature=1.0,
            rng=rng,
            step=1,
        )

        restored = LocalGibbsSampler(
            chains=3,
            initial_burn_in_sweeps=4,
            adaptation_sweeps=2,
            samples_per_chain=7,
            thinning_sweeps=1,
        )
        restored.load_state_dict(sampler_state)
        restored_rng = np.random.default_rng()
        restored_rng.bit_generator.state = rng_state
        actual = restored.sample(
            energy,
            perturbations=3,
            temperature=1.0,
            rng=restored_rng,
            step=1,
        )
        np.testing.assert_array_equal(actual.states, expected.states)

    def test_training_checkpoint_restores_persistent_chains(self) -> None:
        positives = enumerate_solutions(4)
        config = TrainingConfig(
            steps=2,
            perturbations_per_step=2,
            learning_rate=0.01,
            seed=789,
        )
        settings = dict(
            chains=2,
            initial_burn_in_sweeps=3,
            adaptation_sweeps=2,
            samples_per_chain=5,
            thinning_sweeps=1,
        )
        with TemporaryDirectory() as directory:
            first = train(
                BinaryBM(4),
                positives,
                LocalGibbsSampler(**settings),
                directory,
                config,
                max_steps_this_invocation=1,
            )
            self.assertFalse(first.complete)
            checkpoint = torch.load(
                f"{directory}/checkpoints/latest.pt",
                map_location="cpu",
                weights_only=True,
            )
            self.assertEqual(checkpoint["sampler_state"]["states"].shape, (2, 16))
            resumed = train(
                BinaryBM(4),
                positives,
                LocalGibbsSampler(**settings),
                directory,
                config,
                resume=True,
            )
            self.assertTrue(resumed.complete)
            self.assertEqual([row["step"] for row in resumed.history], [0, 1])
            self.assertEqual(
                resumed.history[1]["sampler"]["warmup_sweeps_executed"], 2
            )


if __name__ == "__main__":
    unittest.main()

import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cram4x4_cim.energy import make_rule_model
from cram4x4_cim.experiment import (
    run_ab_evaluation,
    run_ab_evaluation_and_write,
)
from cram4x4_cim.focused_search import FocusedGibbsConfig
from cram4x4_cim.sampling import SampleBatch


class ExhaustiveReducedSampler:
    """Small deterministic backend used only for one-free-cell test puzzles."""

    def __init__(self):
        self.variable_counts = []

    def sample(self, energy, n_samples, temperature, rng, *, step=0):
        del temperature, rng, step
        self.variable_counts.append(energy.n_variables)
        states = np.asarray(
            list(
                itertools.product(
                    range(energy.n_values), repeat=energy.n_variables
                )
            ),
            dtype=np.int64,
        )
        selected = states[int(np.argmin(energy.evaluate(states)))]
        return SampleBatch(
            np.repeat(selected[None, :], n_samples, axis=0),
            {"sampler": "deterministic_cim_simulator"},
        )


class ABExperimentTests(unittest.TestCase):
    def test_same_suite_and_explicit_simulator_provenance(self):
        sampler = ExhaustiveReducedSampler()
        bundle = run_ab_evaluation(
            make_rule_model().to_categorical(),
            sampler,
            b_backend="deterministic-test-simulator",
            b_evidence="cim-simulator",
            puzzle_count=4,
            target_clues=15,
            suite_seed=17,
            evaluation_seed=23,
            focused_config=FocusedGibbsConfig(
                chains=2,
                max_moves=100,
                temperature_period=100,
                exact_refresh=20,
            ),
            b_samples=3,
            raise_errors=True,
        )

        self.assertEqual(len(bundle.runs), 2)
        focused, global_sampling = bundle.runs
        self.assertEqual(focused.spec.evidence, "software")
        self.assertEqual(global_sampling.spec.evidence, "cim-simulator")
        self.assertFalse(global_sampling.spec.is_real_cim)
        self.assertIn("simulator", global_sampling.spec.display_name.lower())
        self.assertEqual(
            [record.case_id for record in focused.records],
            [record.case_id for record in global_sampling.records],
        )
        self.assertEqual(focused.summary()["success_rate"], 1.0)
        self.assertEqual(global_sampling.summary()["success_rate"], 1.0)
        self.assertEqual(sampler.variable_counts, [1, 1, 1, 1])
        self.assertEqual(global_sampling.summary()["samples_total"], 12)

    def test_validation_rejects_ambiguous_evidence_and_reserved_context(self):
        energy = make_rule_model().to_categorical()
        sampler = ExhaustiveReducedSampler()
        common = dict(
            energy=energy,
            b_sampler=sampler,
            b_backend="test",
            puzzle_count=1,
            target_clues=15,
        )
        with self.assertRaisesRegex(ValueError, "b_evidence"):
            run_ab_evaluation(**common, b_evidence="mock")
        with self.assertRaisesRegex(ValueError, "b_backend"):
            run_ab_evaluation(
                energy,
                sampler,
                b_backend=" ",
                b_evidence="software",
                puzzle_count=1,
                target_clues=15,
            )
        with self.assertRaisesRegex(ValueError, "reserved"):
            run_ab_evaluation(
                **common,
                b_evidence="software",
                context={"experiment": {"b_evidence": "real-cim"}},
            )

    def test_combined_runner_writes_claim_safe_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle, paths = run_ab_evaluation_and_write(
                make_rule_model().to_categorical(),
                ExhaustiveReducedSampler(),
                directory,
                b_backend="local-cim-simulator",
                b_evidence="cim-simulator",
                puzzle_count=1,
                target_clues=15,
                focused_config=FocusedGibbsConfig(
                    chains=1,
                    max_moves=50,
                    temperature_period=50,
                    exact_refresh=10,
                ),
                b_samples=2,
                raise_errors=True,
            )
            self.assertEqual(set(paths), {"json", "csv", "markdown"})
            self.assertTrue(all(Path(path).exists() for path in paths.values()))
            payload = json.loads(paths["json"].read_text(encoding="utf-8"))
            self.assertEqual(payload["context"]["experiment"]["b_evidence"], "cim-simulator")
            report = paths["markdown"].read_text(encoding="utf-8")
            self.assertIn("不能作为真实 CIM", report)
            self.assertIn("不声称完成了真机 CIM", report)
            self.assertEqual(len(bundle.runs), 2)


if __name__ == "__main__":
    unittest.main()

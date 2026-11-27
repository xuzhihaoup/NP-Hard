import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cram4x4_cim.evaluation import (
    EvaluationBundle,
    SolverOutcome,
    SolverSpec,
    evaluate_solver,
    generate_unique_puzzle_suite,
    normalize_solver_outcome,
)
from cram4x4_cim.inference import ConditionalResult
from cram4x4_cim.reporting import (
    bundle_csv,
    render_markdown_report,
    write_evaluation_artifacts,
)
from cram4x4_cim.sudoku import solutions_matching


class EvaluationAndReportingTests(unittest.TestCase):
    def test_suite_is_deterministic_and_every_case_has_one_solution(self):
        first = generate_unique_puzzle_suite(count=8, target_clues=6, seed=19)
        second = generate_unique_puzzle_suite(count=8, target_clues=6, seed=19)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(len(first.cases), 8)
        for case in first.cases:
            self.assertEqual(case.clues, 6)
            matches = solutions_matching(case.puzzle)
            self.assertEqual(len(matches), 1)
            np.testing.assert_array_equal(matches[0], case.solution)

    def test_evaluator_uses_independent_validity_not_reported_flag(self):
        suite = generate_unique_puzzle_suite(count=3, target_clues=6, seed=2)
        spec = SolverSpec("a", "A Focused Gibbs", "numpy", "software")

        def solver(puzzle, seed):
            del seed
            solution = solutions_matching(puzzle)[0]
            return SolverOutcome(
                solution,
                energy=-1.5,
                reported_valid=False,
                work_count=12,
                work_unit="moves",
            )

        run = evaluate_solver(suite, spec, solver, seed=11)
        self.assertEqual(run.summary()["successes"], 3)
        self.assertEqual(run.summary()["work_count_total"], 36.0)
        self.assertTrue(all(record.success for record in run.records))
        self.assertTrue(all(record.reported_valid is False for record in run.records))

    def test_errors_and_wrong_clues_are_recorded_without_aborting_suite(self):
        suite = generate_unique_puzzle_suite(count=2, target_clues=6, seed=3)
        spec = SolverSpec("b", "B CIM", "fake", "mock")
        calls = 0

        def solver(puzzle, seed):
            nonlocal calls
            del puzzle, seed
            calls += 1
            if calls == 1:
                raise RuntimeError("deliberate failure")
            return {"board": np.zeros(16, dtype=np.int64), "valid": True, "samples": 8}

        run = evaluate_solver(suite, spec, solver)
        self.assertEqual(run.summary()["successes"], 0)
        self.assertEqual(run.summary()["errors"], 1)
        self.assertIn("RuntimeError", run.records[0].error)
        self.assertFalse(run.records[1].success)
        self.assertTrue(run.records[1].reported_valid)

    def test_conditional_result_adapter_preserves_sampling_counts(self):
        board = generate_unique_puzzle_suite(count=1).cases[0].solution
        result = ConditionalResult(board, -2.0, True, 64, 7, {"sampler": "fake"})
        outcome = normalize_solver_outcome(result)
        self.assertEqual(outcome.samples, 64)
        self.assertEqual(outcome.valid_samples, 7)
        self.assertEqual(outcome.work_count, 64.0)
        self.assertEqual(outcome.work_unit, "samples")
        self.assertEqual(outcome.metadata["sampler"], "fake")

    def test_artifacts_are_valid_and_mock_is_not_presented_as_real_cim(self):
        suite = generate_unique_puzzle_suite(count=2, target_clues=6, seed=7)

        def exact_solver(puzzle, seed):
            del seed
            return ConditionalResult(solutions_matching(puzzle)[0], 0.0, True, 4, 1)

        run_a = evaluate_solver(
            suite,
            SolverSpec("a", "A Focused Gibbs", "numpy", "software", {"chains": 4}),
            exact_solver,
        )
        run_b = evaluate_solver(
            suite,
            SolverSpec("b", "B CIM", "fake-backend", "mock", {"samples": 4}),
            exact_solver,
        )
        bundle = EvaluationBundle(
            suite,
            (run_a, run_b),
            context={"training": {"steps": 3, "loss": float("nan")}},
            notes=("small deterministic test",),
        )
        markdown = render_markdown_report(bundle)
        self.assertIn("不能作为真实 CIM", markdown)
        self.assertIn("不声称完成了真机 CIM", markdown)
        self.assertNotIn("| B CIM | `fake-backend` | `mock` | 是 |", markdown)

        csv_rows = list(csv.DictReader(io.StringIO(bundle_csv(bundle))))
        self.assertEqual(len(csv_rows), 4)
        self.assertEqual({row["method_id"] for row in csv_rows}, {"a", "b"})

        with tempfile.TemporaryDirectory() as directory:
            paths = write_evaluation_artifacts(bundle, directory)
            payload = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
            self.assertIsNone(payload["context"]["training"]["loss"])
            self.assertEqual(len(payload["runs"]), 2)
            self.assertTrue(Path(paths["csv"]).exists())
            self.assertTrue(Path(paths["markdown"]).exists())


if __name__ == "__main__":
    unittest.main()

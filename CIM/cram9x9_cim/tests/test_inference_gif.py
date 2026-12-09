from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts.render_real_cim_inference_gif import build_frames, main


def _board(shift: int = 0) -> np.ndarray:
    return np.asarray(
        [
            [((row * 3 + row // 3 + col) + shift) % 9 for col in range(9)]
            for row in range(9)
        ],
        dtype=np.int64,
    ).reshape(-1)


def _compact(board: np.ndarray, clue_mask: np.ndarray | None = None) -> str:
    if clue_mask is None:
        clue_mask = np.ones(81, dtype=bool)
    return "".join(
        str(int(value) + 1) if clue else "."
        for value, clue in zip(board, clue_mask, strict=True)
    )


def _evidence() -> tuple[dict, dict]:
    preflight_hash = "5" * 64
    clue_mask = np.zeros(81, dtype=bool)
    clue_mask[:40] = True
    records = []
    for order in range(5):
        solution = _board(order)
        bad = solution.copy()
        bad[40] = bad[41]
        matrix_evidence = {
            "offline_preflight_match": True,
            "preflight_contract_sha256": preflight_hash,
        }
        diagnostics = {
            "sampler": {
                "hardware_generated": True,
                "evidence": "real-cim",
                "tasks": 15,
                "unary_scale": 0.0,
                "pairwise_scale": 0.0,
                "candidate_policy": "blockwise_map",
                "sudoku_oracle_filtering": False,
                "post_cim_gibbs_sweeps": 0,
                "post_cim_local_moves": 0,
            },
            "matrix_hash_evidence": matrix_evidence,
            "selection_policy": "learned_float_energy_only",
            "candidate_generation_policy": (
                "at_most_one_strictly_decoded_integer_MAP_winner_per_"
                "zero_perturbation_replica"
            ),
            "solution_oracle_used_for_selection": False,
            "logical_spins": 369,
            "reference_spins": 8,
            "physical_spins": 377,
            "requested_replicas": 30,
            "retained_replica_candidates": 30,
            "rejected_replica_candidates": 0,
            "candidate_count": 30,
            "unique_candidate_count": 2,
            "selected_unique_index": 0,
            "selected_multiplicity": 29,
            "selected_valid_reporting_only": True,
            "minimum_energy": -3.0,
            "candidate_boards": [solution.tolist(), bad.tolist()],
            "candidate_float_energies": [-3.0, -1.0],
            "candidate_multiplicities": [29, 1],
            "candidate_valid_reporting_only": [True, False],
        }
        records.append(
            {
                "order": order,
                "dataset_index": 17 + order,
                "clues": 40,
                "free_cells": 41,
                "puzzle": _compact(solution, clue_mask),
                "dataset_solution": _compact(solution),
                "prediction": _compact(solution),
                "prediction_energy": -3.0,
                "valid": True,
                "equals_dataset_solution": True,
                "seconds": 1.25,
                "remote_tasks": 15,
                "matrix_hash_evidence": matrix_evidence,
                "diagnostics": diagnostics,
            }
        )
    summary = {
        "experiment": "9x9 frozen CRAM real-CIM conditional inference",
        "checkpoint_sha256": "1" * 64,
        "checkpoint_parameter_sha256": "2" * 64,
        "training_manifest_sha256": "3" * 64,
        "training_subset_sha256": "4" * 64,
        "preflight_contract_sha256": preflight_hash,
        "reviewed_preflight_plan_sha256": "6" * 64,
        "formal_recompilation_matches_reviewed_preflight": True,
        "all_submitted_matrices_match_preflight": True,
        "solution_oracle_used_for_selection": False,
        "perturbation_during_inference": False,
        "selection_policy": (
            "minimum learned float CRAM energy among replica winners"
        ),
        "sampler": {
            "unary_scale": 0.0,
            "pairwise_scale": 0.0,
            "candidate_policy": "blockwise_map",
        },
        "training_evaluation_solution_overlap": 0,
        "selected_dataset_indices": [17, 18, 19, 20, 21],
        "replicas_per_puzzle": 30,
        "planned_remote_tasks": 75,
        "actual_remote_tasks": 75,
        "puzzles": 5,
        "solved": 5,
        "accuracy": 1.0,
        "records": records,
    }
    return summary, records[0]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class InferenceGifTests(unittest.TestCase):
    def test_build_frames_describes_parallel_candidates_not_moves(self) -> None:
        summary, record = _evidence()
        frames, trace = build_frames(summary, record, max_candidates=2)
        self.assertEqual(len(frames), 6)
        self.assertTrue(trace["candidate_frames_are_parallel_not_iterative"])
        self.assertEqual(trace["displayed_candidate_indices_in_energy_order"], [0, 1])
        self.assertEqual(trace["selected_unique_index"], 0)
        self.assertTrue(trace["prediction_is_valid"])
        self.assertTrue(all(frame.size == (1040, 680) for frame in frames))

    def test_main_writes_gif_png_and_hash_trace(self) -> None:
        summary, _ = _evidence()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "results.json"
            results.write_text(json.dumps(summary), encoding="utf-8")
            output = root / "demo.gif"
            argv = [
                "render_real_cim_inference_gif.py",
                "--results",
                str(results),
                "--output",
                str(output),
                "--max-candidates",
                "2",
            ]
            with patch("sys.argv", argv):
                self.assertEqual(main(), 0)
            trace = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
            with Image.open(output) as gif:
                frame_count = int(gif.n_frames)

            self.assertTrue(output.is_file())
            self.assertTrue(output.with_suffix(".png").is_file())
            self.assertEqual(frame_count, 6)
            self.assertEqual(trace["frames"], 6)
            self.assertEqual(len(trace["gif_sha256"]), 64)
            self.assertEqual(len(trace["results_sha256"]), 64)
            self.assertEqual(trace["model_parameter_sha256"], "2" * 64)
            self.assertEqual(trace["training_manifest_sha256"], "3" * 64)
            self.assertEqual(trace["preflight_contract_sha256"], "5" * 64)
            self.assertEqual(
                trace["final_png_sha256"], _sha256(output.with_suffix(".png"))
            )
            verification = trace["verification_conclusions"]
            self.assertTrue(verification["formal_summary_validated"])
            self.assertTrue(verification["no_solution_oracle_used_for_selection"])
            self.assertTrue(verification["no_inference_perturbation"])
            self.assertEqual(len(verification["record_checks"]), 5)

    def test_rejects_nonhardware_result(self) -> None:
        summary, record = _evidence()
        record["diagnostics"]["sampler"]["hardware_generated"] = False
        with self.assertRaisesRegex(ValueError, "real-CIM"):
            build_frames(summary, record, max_candidates=2)

    def test_rejects_incomplete_or_nonformal_summary(self) -> None:
        cases = {
            "duplicate puzzle": lambda summary: summary["records"][4].update(
                {"puzzle": summary["records"][0]["puzzle"]}
            ),
            "wrong task budget": lambda summary: summary.update(
                {"actual_remote_tasks": 74}
            ),
            "missing provenance hash": lambda summary: summary.pop(
                "checkpoint_sha256"
            ),
            "oracle selection": lambda summary: summary.update(
                {"solution_oracle_used_for_selection": True}
            ),
            "inference perturbation": lambda summary: summary.update(
                {"perturbation_during_inference": True}
            ),
        }
        for name, mutate in cases.items():
            with self.subTest(name=name):
                summary, record = _evidence()
                mutate(summary)
                with self.assertRaises(ValueError):
                    build_frames(summary, record, max_candidates=2)

    def test_recomputes_record_and_candidate_evidence(self) -> None:
        def candidate_clue_change(summary: dict, record: dict) -> None:
            record["diagnostics"]["candidate_boards"][1][0] = (
                record["diagnostics"]["candidate_boards"][1][0] + 1
            ) % 9

        def candidate_validity_change(summary: dict, record: dict) -> None:
            record["diagnostics"]["candidate_valid_reporting_only"] = [
                False,
                False,
            ]

        def multiplicity_zero(summary: dict, record: dict) -> None:
            record["diagnostics"]["candidate_multiplicities"] = [29, 0]

        def multiplicity_sum(summary: dict, record: dict) -> None:
            record["diagnostics"]["candidate_multiplicities"] = [28, 1]

        def nonminimum_selection(summary: dict, record: dict) -> None:
            record["diagnostics"]["selected_unique_index"] = 1

        def prediction_mismatch(summary: dict, record: dict) -> None:
            bad = np.asarray(record["diagnostics"]["candidate_boards"][1])
            record["prediction"] = _compact(bad)
            record["valid"] = False

        def prediction_energy_mismatch(summary: dict, record: dict) -> None:
            record["prediction_energy"] = -2.0

        def record_valid_mismatch(summary: dict, record: dict) -> None:
            record["valid"] = False

        cases = {
            "clues": candidate_clue_change,
            "validity": candidate_validity_change,
            "positive multiplicity": multiplicity_zero,
            "multiplicity total": multiplicity_sum,
            "global minimum": nonminimum_selection,
            "prediction": prediction_mismatch,
            "prediction energy": prediction_energy_mismatch,
            "record valid": record_valid_mismatch,
        }
        for name, mutate in cases.items():
            with self.subTest(name=name):
                summary, record = _evidence()
                mutate(summary, record)
                with self.assertRaises(ValueError):
                    build_frames(summary, record, max_candidates=2)

    def test_allows_selected_member_of_an_exact_minimum_tie(self) -> None:
        summary, record = _evidence()
        diagnostics = record["diagnostics"]
        diagnostics["candidate_float_energies"] = [-3.0, -3.0]
        diagnostics["selected_unique_index"] = 1
        diagnostics["selected_multiplicity"] = 1
        diagnostics["selected_valid_reporting_only"] = False
        record["prediction"] = _compact(np.asarray(diagnostics["candidate_boards"][1]))
        record["valid"] = False
        record["equals_dataset_solution"] = False
        frames, trace = build_frames(summary, record, max_candidates=2)
        self.assertEqual(len(frames), 6)
        self.assertEqual(trace["selected_unique_index"], 1)
        self.assertEqual(
            trace["verification_conclusions"]["record_checks"][0][
                "minimum_tie_count"
            ],
            2,
        )

    def test_refuses_to_overwrite_any_output_artifact(self) -> None:
        for suffix in (".gif", ".png", ".json"):
            with self.subTest(suffix=suffix), TemporaryDirectory() as directory:
                root = Path(directory)
                summary, _ = _evidence()
                results = root / "results.json"
                results.write_text(json.dumps(summary), encoding="utf-8")
                output = root / "demo.gif"
                existing = output.with_suffix(suffix)
                existing.write_bytes(b"keep-me")
                argv = [
                    "render_real_cim_inference_gif.py",
                    "--results",
                    str(results),
                    "--output",
                    str(output),
                ]
                with patch("sys.argv", argv), self.assertRaises(SystemExit):
                    main()
                self.assertEqual(existing.read_bytes(), b"keep-me")


if __name__ == "__main__":
    unittest.main()

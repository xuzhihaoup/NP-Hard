from __future__ import annotations

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from nqueens_cim.problem import enumerate_solutions


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_real_cim_training.py"
SPEC = importlib.util.spec_from_file_location("nqueens_training_entry", SCRIPT)
if SPEC is None or SPEC.loader is None:  # pragma: no cover - import guard
    raise RuntimeError("could not load the real-CIM training entry")
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


class TrainingEntrySafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.data = root / "n4.npz"
        self.output = root / "run"
        self.plan_dir = root / "plan"
        solutions = enumerate_solutions(4)
        np.savez_compressed(self.data, n=np.asarray(4), solutions=solutions)
        common = [
            "--data",
            str(self.data),
            "--output",
            str(self.output),
            "--run-id",
            "nq4_entry_test",
            "--n",
            "4",
            "--steps",
            "1",
            "--steps-this-invocation",
            "1",
            "--perturbations",
            "2",
            "--sample-number",
            "10",
            "--reference-spins",
            "2",
            "--maximum-remote-tasks",
            "1",
            "--wandb-mode",
            "disabled",
        ]
        parser = RUNNER.build_parser()
        preflight_args = parser.parse_args(
            [
                "--preflight-only",
                "--preflight-output",
                str(self.plan_dir),
                *common,
            ]
        )
        preflight_args.data = preflight_args.data.expanduser().resolve()
        preflight_args.output = preflight_args.output.expanduser().resolve()
        positives = RUNNER._load_data(preflight_args.data, preflight_args.n)
        with redirect_stdout(io.StringIO()):
            RUNNER._preflight(
                preflight_args,
                positives,
                RUNNER._training_config(preflight_args),
            )
        self.plan = self.plan_dir / "preflight.json"
        self.runtime_tokens = [
            "--confirm-remote",
            "--reviewed-preflight",
            str(self.plan),
            *common,
        ]
        self.runtime_args = parser.parse_args(self.runtime_tokens)
        self.runtime_args.data = self.runtime_args.data.expanduser().resolve()
        self.runtime_args.output = self.runtime_args.output.expanduser().resolve()
        self.positives = RUNNER._load_data(
            self.runtime_args.data, self.runtime_args.n
        )
        self.configuration = RUNNER._configuration(self.runtime_args)
        self.sources = {
            str(path.resolve()): RUNNER._sha256_file(path)
            for path in RUNNER.SOURCE_FILES
        }

    def validate(self):
        return RUNNER._validate_reviewed_preflight(
            self.runtime_args,
            self.positives,
            self.configuration,
            self.sources,
        )

    def test_1000_spin_formal_budget_packs_fourteen_blocks(self) -> None:
        args = RUNNER.build_parser().parse_args(
            [
                "--data",
                str(self.data),
                "--output",
                str(self.output),
                "--run-id",
                "nq8_1000_map104x20_20261209",
                "--n",
                "8",
                "--steps",
                "20",
                "--perturbations",
                "104",
                "--cim-max-spins",
                "1000",
                "--maximum-remote-tasks",
                "160",
            ]
        )

        configuration = RUNNER._configuration(args)
        sampler = RUNNER._sampler(args, backend=object())

        self.assertEqual(configuration["sampler"]["max_physical_spins"], 1000)
        self.assertEqual(
            configuration["sampler"]["requested_device_profile"],
            "spqc-1000",
        )
        self.assertEqual(configuration["budget"]["blocks_per_task"], 14)
        self.assertEqual(configuration["budget"]["tasks_per_step"], 8)
        self.assertEqual(configuration["budget"]["planned_tasks"], 160)
        self.assertEqual(sampler.max_physical_spins, 1000)
        self.assertEqual(sampler.requested_device_profile, "spqc-1000")

    def test_1000_spin_all_returned_budget_uses_two_tasks_per_round(self) -> None:
        args = RUNNER.build_parser().parse_args(
            [
                "--data",
                str(self.data),
                "--output",
                str(self.output),
                "--run-id",
                "nq8_allrows_p15r100x20_20261210",
                "--n",
                "8",
                "--steps",
                "20",
                "--perturbations",
                "15",
                "--sample-number",
                "100",
                "--candidate-policy",
                "all_returned",
                "--cim-max-spins",
                "1000",
                "--maximum-remote-tasks",
                "40",
            ]
        )

        configuration = RUNNER._configuration(args)
        sampler = RUNNER._sampler(args, backend=object())

        self.assertEqual(configuration["sampler"]["candidate_policy"], "all_returned")
        self.assertEqual(configuration["sampler"]["sample_number"], 100)
        self.assertEqual(configuration["budget"]["blocks_per_task"], 14)
        self.assertEqual(configuration["budget"]["tasks_per_step"], 2)
        self.assertEqual(configuration["budget"]["planned_tasks"], 40)
        self.assertEqual(sampler.candidate_policy, "all_returned")
        self.assertEqual(sampler.sample_number, 100)

    def rewrite_plan(self, mutation) -> None:
        payload = json.loads(self.plan.read_text(encoding="utf-8"))
        mutation(payload)
        RUNNER._write_json(self.plan, payload)

    def test_valid_reviewed_preflight_binds_file_and_array_hashes(self) -> None:
        binding = self.validate()
        self.assertEqual(binding["planned_tasks"], 1)
        self.assertEqual(binding["preflight_sha256"], RUNNER._sha256_file(self.plan))
        self.assertEqual(
            binding["integer_blocks_file_sha256"],
            RUNNER._sha256_file(self.plan_dir / "integer_blocks.npz"),
        )

    def test_tampered_contract_fields_fail_closed(self) -> None:
        source_name = next(iter(self.sources))
        cases = {
            "status": lambda value: value.__setitem__("status", "unreviewed"),
            "run-id": lambda value: value.__setitem__(
                "run_id_to_reuse", "another-run"
            ),
            "configuration": lambda value: value["configuration"][
                "training"
            ].__setitem__("learning_rate", 0.5),
            "data": lambda value: value.__setitem__("data_sha256", "0" * 64),
            "positive-hash": lambda value: value.__setitem__(
                "positive_solutions_sha256", "1" * 64
            ),
            "source": lambda value: value["source_sha256"].__setitem__(
                source_name, "2" * 64
            ),
            "npz-hash": lambda value: value.__setitem__(
                "integer_blocks_file_sha256", "3" * 64
            ),
            "budget": lambda value: value.__setitem__(
                "planned_tasks_for_next_step", 2
            ),
        }
        original = self.plan.read_bytes()
        for name, mutate in cases.items():
            with self.subTest(name=name):
                self.plan.write_bytes(original)
                self.rewrite_plan(mutate)
                with self.assertRaises(SystemExit):
                    self.validate()
        self.plan.write_bytes(original)

    def test_changed_integer_archive_fails_hash_validation(self) -> None:
        with (self.plan_dir / "integer_blocks.npz").open("ab") as handle:
            handle.write(b"tamper")
        with self.assertRaisesRegex(SystemExit, "integer_blocks_file_sha256"):
            self.validate()

    def test_missing_reviewed_plan_rejects_before_wandb_or_backend(self) -> None:
        tokens = [
            token
            for index, token in enumerate(self.runtime_tokens)
            if index not in (1, 2)
        ]
        with patch.object(sys, "argv", [str(SCRIPT), *tokens]), patch.object(
            RUNNER, "_validate_wandb_setup"
        ) as wandb_setup, patch.object(RUNNER, "KaiwuBackend") as backend:
            with self.assertRaisesRegex(SystemExit, "reviewed-preflight"):
                RUNNER.main()
        wandb_setup.assert_not_called()
        backend.assert_not_called()

    def test_manifest_only_retry_is_accepted_after_strict_validation(self) -> None:
        binding = self.validate()
        expected = RUNNER._build_manifest(
            self.runtime_args,
            self.positives,
            self.configuration,
            self.sources,
            binding,
        )
        self.output.mkdir()
        RUNNER._write_json(self.output / "run_manifest.json", expected)
        result = SimpleNamespace(history=[], complete=False)
        with patch.object(
            sys, "argv", [str(SCRIPT), *self.runtime_tokens]
        ), patch.object(RUNNER, "KaiwuBackend", return_value=object()), patch.object(
            RUNNER, "train", return_value=result
        ) as train_call, redirect_stdout(io.StringIO()):
            self.assertEqual(RUNNER.main(), 0)
        train_call.assert_called_once()
        self.assertFalse(train_call.call_args.kwargs["resume"])

    def test_manifest_only_retry_rejects_tampered_manifest(self) -> None:
        binding = self.validate()
        expected = RUNNER._build_manifest(
            self.runtime_args,
            self.positives,
            self.configuration,
            self.sources,
            binding,
        )
        expected["run_id"] = "tampered"
        self.output.mkdir()
        RUNNER._write_json(self.output / "run_manifest.json", expected)
        with self.assertRaisesRegex(SystemExit, "saved manifest"):
            RUNNER._load_manifest_only_retry(
                self.output,
                RUNNER._build_manifest(
                    self.runtime_args,
                    self.positives,
                    self.configuration,
                    self.sources,
                    binding,
                ),
            )

    def test_manifest_and_valid_wandb_record_retry_is_accepted(self) -> None:
        binding = self.validate()
        expected = RUNNER._build_manifest(
            self.runtime_args,
            self.positives,
            self.configuration,
            self.sources,
            binding,
        )
        self.output.mkdir()
        RUNNER._write_json(self.output / "run_manifest.json", expected)
        tracking = expected["configuration"]["tracking"]
        RUNNER._write_json(
            self.output / "wandb_run.json",
            {
                "mode": tracking["mode"],
                "project": tracking["project"],
                "entity": tracking["entity"],
                "sdk_version": "test",
                "run_id": tracking["run_id"],
                "name": tracking["run_id"],
                "url": None,
                "sdk_dir": str(
                    (
                        self.output.parent
                        / "_wandb"
                        / tracking["run_id"]
                    ).resolve()
                ),
            },
        )

        loaded = RUNNER._load_manifest_only_retry(self.output, expected)

        self.assertEqual(loaded, expected)


if __name__ == "__main__":
    unittest.main()

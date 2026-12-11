from __future__ import annotations

from argparse import Namespace
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_real_cim_training.py"
SPEC = importlib.util.spec_from_file_location("nqueens_real_cim_runner", SCRIPT)
if SPEC is None or SPEC.loader is None:  # pragma: no cover - import guard
    raise RuntimeError("could not load the real-CIM runner")
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


class FakeRun:
    def __init__(self) -> None:
        self.logged: list[tuple[int, dict[str, float | int]]] = []
        self.defined: list[tuple[tuple, dict]] = []
        self.url = "https://wandb.invalid/test/run"
        self.summary: dict[str, object] = {}

    def log(self, metrics, *, step):
        self.logged.append((int(step), dict(metrics)))

    def define_metric(self, *args, **kwargs):
        self.defined.append((args, kwargs))


class WandbMonitoringTests(unittest.TestCase):
    def test_configuration_does_not_require_imported_wandb_global(self) -> None:
        parser = RUNNER.build_parser()
        args = parser.parse_args(
            [
                "--data",
                "unused.npz",
                "--output",
                "unused-output",
                "--run-id",
                "config_test",
                "--wandb-mode",
                "online",
                "--wandb-project",
                "CIM-NP",
            ]
        )
        configuration = RUNNER._configuration(args)
        self.assertEqual(configuration["tracking"]["project"], "CIM-NP")
        self.assertEqual(configuration["tracking"]["run_id"], "config_test")

    def test_online_mode_requires_environment_key(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(SystemExit, "WANDB_API_KEY"):
                RUNNER._validate_wandb_setup(Namespace(wandb_mode="online"))

    def test_proxy_is_cleared_only_when_handing_off_to_kaiwu(self) -> None:
        proxy_names = (
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
        )
        with patch.dict(
            os.environ,
            {name: "http://127.0.0.1:7897" for name in proxy_names},
            clear=False,
        ):
            RUNNER._clear_proxy_environment_for_kaiwu()
            self.assertTrue(all(name not in os.environ for name in proxy_names))

    def test_sync_cursor_prevents_relogging_committed_steps(self) -> None:
        with TemporaryDirectory() as directory:
            output = Path(directory)
            first_run = FakeRun()
            first = RUNNER.WandbMetricLogger(first_run, output, "stable-run")
            first.log({"metric": 1.5}, step=0)
            self.assertEqual(first_run.logged[0][0], 0)
            self.assertEqual(first_run.logged[0][1]["train/step"], 0)

            second_run = FakeRun()
            second = RUNNER.WandbMetricLogger(second_run, output, "stable-run")
            second.log({"metric": 9.0}, step=0)
            self.assertEqual(second_run.logged, [])
            cursor = json.loads((output / "wandb_sync.json").read_text())
            self.assertEqual(cursor["last_synced_step"], 0)

    def test_init_uses_stable_id_without_persisting_api_key(self) -> None:
        calls: list[dict] = []
        run = FakeRun()

        def fake_init(**kwargs):
            calls.append(kwargs)
            return run

        fake_wandb = SimpleNamespace(
            init=fake_init,
            Settings=lambda **kwargs: SimpleNamespace(**kwargs),
        )
        with TemporaryDirectory() as directory, patch.dict(
            sys.modules, {"wandb": fake_wandb}
        ):
            output = Path(directory) / "formal-output"
            args = Namespace(
                wandb_mode="offline",
                wandb_project="CIM-NP",
                wandb_entity=None,
                run_id="nq8_map104x20_test",
                output=output,
                n=8,
            )
            initialized, logger = RUNNER._init_wandb(args, {"training": {}})
            self.assertIs(initialized, run)
            self.assertIsNotNone(logger)

            self.assertEqual(calls[0]["id"], args.run_id)
            self.assertEqual(calls[0]["resume"], "allow")
            self.assertEqual(calls[0]["mode"], "offline")
            expected_sdk_dir = (
                output.parent / "_wandb" / args.run_id
            ).resolve()
            self.assertEqual(Path(calls[0]["dir"]), expected_sdk_dir)
            record = (output / "wandb_run.json").read_text()
            self.assertNotIn("API_KEY", record)
            self.assertNotIn("api_key", record)
            self.assertEqual(json.loads(record)["sdk_dir"], str(expected_sdk_dir))


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from cram9x9_cim.training import _pre_submit_overflow_replay_is_authorized


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class OverflowRecoveryTests(unittest.TestCase):
    def test_only_hash_bound_pre_submit_overflow_is_authorized(self) -> None:
        with TemporaryDirectory() as directory:
            output = Path(directory)
            checkpoint = output / "checkpoints" / "latest.pt"
            rejection = output / "rejected_steps" / "step_0001.json"
            authorization = (
                output / "overflow_recovery" / "authorize_step_0001.json"
            )
            checkpoint.parent.mkdir(parents=True)
            rejection.parent.mkdir(parents=True)
            authorization.parent.mkdir(parents=True)
            torch.save({"step": 0}, checkpoint)
            checkpoint_sha256 = _sha256(checkpoint)
            rejection.write_text(
                json.dumps(
                    {
                        "status": "quality_rejected_before_update",
                        "step": 1,
                        "reason_type": "OverflowError",
                        "parameters_updated": False,
                        "optimizer_updated": False,
                        "latest_checkpoint_advanced": False,
                        "quality_retry_allowed": False,
                        "checkpoint_step": 0,
                        "latest_checkpoint_sha256": checkpoint_sha256,
                        "task_names": [],
                        "blocks": [],
                    }
                ),
                encoding="utf-8",
            )
            authorization.write_text(
                json.dumps(
                    {
                        "status": "authorized-pre-submit-overflow-replay",
                        "step": 1,
                        "quantization_scale_policy": (
                            "adaptive-under-fixed-ceiling"
                        ),
                        "rejected_step_sha256": _sha256(rejection),
                        "latest_checkpoint_sha256": checkpoint_sha256,
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(
                _pre_submit_overflow_replay_is_authorized(
                    output, 1, checkpoint
                )
            )

            rejected = json.loads(rejection.read_text(encoding="utf-8"))
            rejected["task_names"] = ["already-submitted"]
            rejection.write_text(json.dumps(rejected), encoding="utf-8")
            authorization_payload = json.loads(
                authorization.read_text(encoding="utf-8")
            )
            authorization_payload["rejected_step_sha256"] = _sha256(rejection)
            authorization.write_text(
                json.dumps(authorization_payload), encoding="utf-8"
            )
            self.assertFalse(
                _pre_submit_overflow_replay_is_authorized(
                    output, 1, checkpoint
                )
            )


if __name__ == "__main__":
    unittest.main()

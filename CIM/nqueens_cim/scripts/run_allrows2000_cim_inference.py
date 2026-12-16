#!/usr/bin/env python3
"""Bind the completed 15x2000 all-returned run to formal CIM inference."""

from __future__ import annotations

from pathlib import Path

import run_real_cim_inference as base


PROTOCOL_NAME = "all-returned15x2000x20"
base.TRAINING_PROTOCOLS[PROTOCOL_NAME] = {
    "training_kind": "real-cim",
    "training_run_id": "nq8_allrows_p15r2000x20_20261211",
    "inference_run_id": "nq8_allrows_r2000_zero104_20261214",
    "inference_seed": 20261214,
    "inference_sample_number": 2000,
    "training": {
        "steps": 20,
        "perturbations_per_step": 15,
        "temperature": 1.0,
        "learning_rate": 0.03,
        "l2": 0.0,
        "gradient_clip": 5.0,
        "parameter_clip": 4.0,
        "seed": 20261211,
    },
    "sampler": {
        "reference_spins": 4,
        "synchronization_penalty": 1.984375,
        "unary_scale": 0.2,
        "pairwise_scale": 1.2,
        "quantization_scale_ceiling": 128.0,
        "quantization_scale_policy": "adaptive-under-fixed-ceiling",
        "sample_number": 2000,
        "max_physical_spins": 1000,
        "requested_device_profile": "spqc-1000",
        "candidate_policy": "all_returned",
        "maximum_remote_tasks": 40,
    },
    "budget": {
        "logical_spins_per_block": 64,
        "physical_spins_per_block": 68,
        "blocks_per_task": 14,
        "tasks_per_step": 2,
        "planned_tasks": 40,
        "returned_rows_per_task": 2000,
    },
    "remote_tasks": 40,
}

# Include this protocol-binding wrapper in the reviewed preflight source hash
# without changing the shared runner used by the unfinished Gibbs-CIM inference.
base.SOURCE_FILES = (*base.SOURCE_FILES, Path(__file__).resolve())


if __name__ == "__main__":
    raise SystemExit(base.main())

#!/usr/bin/env python3
"""Bind the completed 50x2000x60 raw-frequency run to CIM inference."""

from __future__ import annotations

from pathlib import Path

import run_real_cim_inference as base


PROTOCOL_NAME = "raw-frequency50x2000x60"
base.TRAINING_PROTOCOLS[PROTOCOL_NAME] = {
    "training_kind": "real-cim",
    "training_run_id": "nq8_rawfreq_p50r2000x60_20261214",
    "inference_run_id": "nq8_rawfreq_zero104r2000_20261215",
    "inference_seed": 20261215,
    "inference_sample_number": 2000,
    "training": {
        "steps": 60,
        "perturbations_per_step": 50,
        "temperature": 1.0,
        "learning_rate": 0.03,
        "l2": 0.0,
        "gradient_clip": 5.0,
        "parameter_clip": 4.0,
        "seed": 20261214,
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
        "maximum_remote_tasks": 240,
    },
    "budget": {
        "logical_spins_per_block": 64,
        "physical_spins_per_block": 68,
        "blocks_per_task": 14,
        "tasks_per_step": 4,
        "planned_tasks": 240,
        "returned_rows_per_task": 2000,
    },
    "negative_phase": {
        "estimator": "factor-perturbed-all-returned-frequency",
        "one_winner_per_independent_perturbation": False,
        "all_reference_aligned_rows_retained": True,
        "all_reference_aligned_unique_states_retained": True,
        "duplicates_preserved": True,
        "duplicates_removed_within_perturbation": False,
        "equal_total_weight_per_perturbation": False,
        "equal_weight_within_each_deduplicated_support": False,
        "reference_misaligned_rows_rejected": True,
        "nqueens_oracle_filtering": False,
        "gibbs_correction": False,
        "local_repair": False,
        "integer_map_selection": None,
    },
    "remote_tasks": 240,
}

# Bind this protocol declaration into the reviewed inference preflight hash.
base.SOURCE_FILES = (*base.SOURCE_FILES, Path(__file__).resolve())


if __name__ == "__main__":
    raise SystemExit(base.main())

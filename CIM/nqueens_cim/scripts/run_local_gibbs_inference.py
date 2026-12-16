#!/usr/bin/env python3
"""Run fixed-temperature or annealed local Gibbs inference."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from nqueens_cim.inference import (
    load_trained_model,
    model_parameter_sha256,
    sha256_file,
)
from nqueens_cim.local_gibbs_inference import (
    run_annealed_gibbs,
    run_fixed_temperature_gibbs,
)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def _validate_training(
    checkpoint: Path,
    manifest_path: Path,
    checkpoint_payload: dict[str, Any],
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    protocols = {
        (
            "nqueens-local-persistent-gibbs-training-v1",
            "nq8_gibbs_pcd15r2000x20_20261211",
        ): 20,
        (
            "nqueens-local-persistent-gibbs-continuation-v1",
            "nq8_gibbs_pcd15r2000x60_20261214",
        ): 60,
    }
    if not isinstance(manifest, dict):
        raise ValueError("local Gibbs manifest must contain one object")
    protocol_key = (manifest.get("schema"), manifest.get("run_id"))
    if protocol_key not in protocols:
        raise ValueError("checkpoint is not from a frozen local Gibbs run")
    expected_steps = protocols[protocol_key]
    metadata = checkpoint_payload.get("metadata")
    history = checkpoint_payload.get("history")
    if (
        int(checkpoint_payload.get("n", 0)) != 8
        or int(checkpoint_payload.get("step", -1)) != expected_steps - 1
        or not isinstance(history, list)
        or len(history) != expected_steps
        or not isinstance(metadata, dict)
        or Path(str(metadata.get("manifest", ""))).resolve() != manifest_path
        or metadata.get("run_id") != manifest.get("run_id")
    ):
        raise ValueError("checkpoint is not the completed local Gibbs model")
    progress_path = checkpoint.parent / "progress.json"
    metrics_path = checkpoint.parent / "metrics.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if (
        progress.get("status") != "complete"
        or progress.get("completed_steps") != expected_steps
        or progress.get("configured_steps") != expected_steps
        or progress.get("remote_tasks_used") != 0
        or metrics.get("status") != "complete"
        or metrics.get("steps") != expected_steps
        or metrics.get("history") != history
    ):
        raise ValueError("Gibbs training progress or metrics are incomplete")
    return {
        "manifest_sha256": sha256_file(manifest_path),
        "progress": str(progress_path.resolve()),
        "progress_sha256": sha256_file(progress_path),
        "metrics": str(metrics_path.resolve()),
        "metrics_sha256": sha256_file(metrics_path),
        "training_steps": expected_steps,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("distribution", "anneal"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chains", type=int, default=104)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--burn-in-sweeps", type=int, default=5000)
    parser.add_argument("--samples-per-chain", type=int, default=2000)
    parser.add_argument("--thinning-sweeps", type=int, default=5)
    parser.add_argument("--sweeps-per-temperature", type=int, default=500)
    parser.add_argument(
        "--temperature-schedule",
        type=float,
        nargs="+",
        default=(1.0, 0.8, 0.6, 0.4, 0.25, 0.15, 0.10, 0.05),
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    manifest_path = args.training_manifest.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not manifest_path.is_file():
        raise SystemExit("training manifest does not exist")
    model, checkpoint_payload = load_trained_model(checkpoint, require_complete=True)
    if model.n != 8:
        raise SystemExit("formal local inference requires an N=8 model")
    training_evidence = _validate_training(
        checkpoint, manifest_path, checkpoint_payload
    )
    results_path = output / "results.json"
    if results_path.is_file():
        payload = json.loads(results_path.read_text(encoding="utf-8"))
        if payload.get("checkpoint_sha256") != sha256_file(checkpoint):
            raise SystemExit("existing local inference used another checkpoint")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    if output.exists() and any(output.iterdir()):
        raise SystemExit("output directory is nonempty but has no completed results")
    output.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    energy = model.to_binary_energy()
    candidates_path = output / "candidates.npz"
    if args.mode == "distribution":
        run = run_fixed_temperature_gibbs(
            energy,
            n=8,
            chains=args.chains,
            temperature=args.temperature,
            burn_in_sweeps=args.burn_in_sweeps,
            samples_per_chain=args.samples_per_chain,
            thinning_sweeps=args.thinning_sweeps,
            seed=args.seed,
        )
        _atomic_npz(
            candidates_path,
            states=run.states,
            source_chain_ids=run.source_chain_ids,
            float_energies=run.energies,
            valid_reporting_only=run.valid,
        )
        diagnostics_path = output / "sampler_diagnostics.json"
        _atomic_json(diagnostics_path, run.sampler_diagnostics)
        summary = run.summary
        method_evidence = {
            "sampler_diagnostics": str(diagnostics_path),
            "sampler_diagnostics_sha256": sha256_file(diagnostics_path),
        }
        schema = "nqueens-local-fixed-temperature-gibbs-inference-v1"
    else:
        run = run_annealed_gibbs(
            energy,
            n=8,
            chains=args.chains,
            temperatures=args.temperature_schedule,
            sweeps_per_temperature=args.sweeps_per_temperature,
            seed=args.seed,
        )
        _atomic_npz(
            candidates_path,
            chain_best_states=run.chain_best_states,
            chain_best_energies=run.chain_best_energies,
            final_states=run.final_states,
            final_energies=run.final_energies,
        )
        stages_path = output / "annealing_stages.json"
        _atomic_json(stages_path, {"stages": run.stages})
        summary = run.summary
        method_evidence = {
            "annealing_stages": str(stages_path),
            "annealing_stages_sha256": sha256_file(stages_path),
        }
        schema = "nqueens-local-annealed-gibbs-inference-v1"

    payload = {
        "schema": schema,
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seconds": float(time.perf_counter() - started),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "model_parameter_sha256": model_parameter_sha256(model),
        "training_manifest": str(manifest_path),
        "training_evidence": training_evidence,
        "candidates": str(candidates_path),
        "candidates_sha256": sha256_file(candidates_path),
        "remote_tasks_used": 0,
        "nqueens_oracle_used_for_selection": False,
        "summary": summary,
        "method_evidence": method_evidence,
    }
    _atomic_json(results_path, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

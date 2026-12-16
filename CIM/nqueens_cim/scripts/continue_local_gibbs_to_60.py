#!/usr/bin/env python3
"""Continue the completed 20-round Gibbs run to 60 parameter updates."""

from __future__ import annotations

from argparse import Namespace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch

import run_local_gibbs_training as base
from nqueens_cim.cardinality_probe import nonattacking_cardinality_probe
from nqueens_cim.energy import BinaryBM
from nqueens_cim.gibbs_sampling import LocalGibbsSampler
from nqueens_cim.training import TrainingConfig, flatten_numeric_metrics, train


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARENT = PROJECT_ROOT / "outputs" / "n8-gibbs-pcd15-r2000-x20-local-20261211"
OUTPUT = PROJECT_ROOT / "outputs" / "n8-gibbs-pcd15-r2000-x60-local-20261214"
RUN_ID = "nq8_gibbs_pcd15r2000x60_20261214"
DATA = PROJECT_ROOT / "data" / "nqueens_n8_all.npz"
SOURCE_FILES = (
    Path(__file__).resolve(),
    PROJECT_ROOT / "scripts" / "run_local_gibbs_training.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "cardinality_probe.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "problem.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "energy.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "gibbs_sampling.py",
    PROJECT_ROOT / "src" / "nqueens_cim" / "training.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_torch(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _atomic_json(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _probe_from_checkpoint(path: Path) -> dict[str, Any]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = BinaryBM(8)
    with torch.no_grad():
        model.K.copy_(saved["K"])
        model.B.copy_(saved["B"])
    return nonattacking_cardinality_probe(model.to_binary_energy(), n=8)


def _probe_metric(probe: dict[str, Any]) -> dict[str, Any]:
    return {
        "nonattacking_state_count": probe["nonattacking_state_count"],
        "minimum_energy_by_queen_count": probe[
            "minimum_energy_by_queen_count"
        ],
        "best_partial_queen_count": probe["best_partial_queen_count"],
        "best_partial_energy": probe["best_partial_energy"],
        "legal_q8_minimum_energy": probe["legal_qn_minimum_energy"],
        "legal_minus_best_partial_margin": probe[
            "legal_minus_best_partial_margin"
        ],
        "legal_below_every_partial": probe["legal_below_every_partial"],
    }


def _configuration() -> dict[str, Any]:
    return {
        "n": 8,
        "training": {
            "steps": 60,
            "continued_from_step": 20,
            "temperature": 1.0,
            "learning_rate": 0.03,
            "l2": 0.0,
            "gradient_clip": 5.0,
            "parameter_clip": 4.0,
            "seed": 20261212,
        },
        "sampler": {
            "type": "persistent-single-site-gibbs",
            "chains": 15,
            "initial_burn_in_sweeps": 1000,
            "adaptation_sweeps": 100,
            "samples_per_chain": 2000,
            "thinning_sweeps": 1,
            "samples_per_step": 30000,
        },
        "monitoring": {
            "exact_nonattacking_partial_boards": 118969,
            "minimum_energy_for_queen_counts": list(range(9)),
            "success_condition": "q8 minimum < every q0..q7 minimum",
        },
        "tracking": {
            "backend": "wandb",
            "mode": "online",
            "project": "CIM-NP",
            "entity": None,
            "run_id": RUN_ID,
        },
    }


def _manifest() -> dict[str, Any]:
    return {
        "schema": "nqueens-local-persistent-gibbs-continuation-v1",
        "run_id": RUN_ID,
        "data": str(DATA.resolve()),
        "data_sha256": _sha256(DATA),
        "configuration": _configuration(),
        "parent": {
            "output": str(PARENT.resolve()),
            "model_sha256": _sha256(PARENT / "model.pt"),
            "latest_checkpoint_sha256": _sha256(
                PARENT / "checkpoints" / "latest.pt"
            ),
            "manifest_sha256": _sha256(PARENT / "run_manifest.json"),
            "completed_steps": 20,
        },
        "source_sha256": {
            str(path.resolve()): _sha256(path) for path in SOURCE_FILES
        },
    }


def _initialize_continuation(manifest: dict[str, Any]) -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise SystemExit("continuation output already exists but has no checkpoint")
    checkpoints = OUTPUT / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    history = list(
        torch.load(
            PARENT / "checkpoints" / "latest.pt",
            map_location="cpu",
            weights_only=True,
        )["history"]
    )
    for step in range(20):
        probe = _probe_from_checkpoint(
            PARENT / "checkpoints" / f"step_{step:04d}.pt"
        )
        history[step]["cardinality_probe_after_update"] = _probe_metric(probe)
    saved = torch.load(
        PARENT / "checkpoints" / "latest.pt",
        map_location="cpu",
        weights_only=True,
    )
    saved["config"] = {**saved["config"], "steps": 60}
    saved["history"] = history
    saved["metadata"] = {
        "run_id": RUN_ID,
        "manifest": str((OUTPUT / "run_manifest.json").resolve()),
        "data_sha256": manifest["data_sha256"],
        "parent_model_sha256": manifest["parent"]["model_sha256"],
        "tracking": manifest["configuration"]["tracking"],
    }
    _atomic_json(
        {"created_utc": datetime.now(timezone.utc).isoformat(), **manifest},
        OUTPUT / "run_manifest.json",
    )
    _atomic_torch(saved, checkpoints / "continuation_start_step_0019.pt")
    _atomic_torch(saved, checkpoints / "latest.pt")
    _atomic_json(
        {
            "status": "checkpointed",
            "completed_steps": 20,
            "configured_steps": 60,
            "latest_checkpoint": str((checkpoints / "latest.pt").resolve()),
            "remote_tasks_used": 0,
            "seconds": float(saved.get("seconds", 0.0)),
        },
        OUTPUT / "progress.json",
    )


def _backfill_missing_probes() -> None:
    latest_path = OUTPUT / "checkpoints" / "latest.pt"
    saved = torch.load(latest_path, map_location="cpu", weights_only=True)
    changed = False
    for step, metric in enumerate(saved["history"]):
        if "cardinality_probe_after_update" in metric:
            continue
        checkpoint = OUTPUT / "checkpoints" / f"step_{step:04d}.pt"
        if not checkpoint.is_file():
            checkpoint = PARENT / "checkpoints" / f"step_{step:04d}.pt"
        metric["cardinality_probe_after_update"] = _probe_metric(
            _probe_from_checkpoint(checkpoint)
        )
        changed = True
        own_checkpoint = OUTPUT / "checkpoints" / f"step_{step:04d}.pt"
        if own_checkpoint.is_file():
            own = torch.load(own_checkpoint, map_location="cpu", weights_only=True)
            own["history"] = saved["history"][: step + 1]
            _atomic_torch(own, own_checkpoint)
    if changed:
        _atomic_torch(saved, latest_path)


def _patch_completed_artifacts(history: list[dict[str, Any]]) -> None:
    metrics_path = OUTPUT / "metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics["history"] = history
        _atomic_json(metrics, metrics_path)
    model_path = OUTPUT / "model.pt"
    if model_path.is_file():
        model = torch.load(model_path, map_location="cpu", weights_only=True)
        model["history"] = history
        _atomic_torch(model, model_path)


def main() -> int:
    if not os.environ.get("WANDB_API_KEY"):
        raise SystemExit("WANDB_API_KEY is required for the continuation run")
    required = (
        PARENT / "model.pt",
        PARENT / "checkpoints" / "latest.pt",
        PARENT / "run_manifest.json",
        DATA,
    )
    if any(not path.is_file() for path in required):
        raise SystemExit("parent Gibbs run or dataset is incomplete")
    manifest = _manifest()
    manifest_path = OUTPUT / "run_manifest.json"
    latest_path = OUTPUT / "checkpoints" / "latest.pt"
    if not latest_path.is_file():
        _initialize_continuation(manifest)
    saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    immutable = {key: value for key, value in saved_manifest.items() if key != "created_utc"}
    if immutable != manifest:
        raise SystemExit("continuation manifest differs from the current source/config")
    _backfill_missing_probes()

    wandb_args = Namespace(
        wandb_mode="online",
        wandb_project="CIM-NP",
        wandb_entity=None,
        run_id=RUN_ID,
        output=OUTPUT,
        n=8,
    )
    wandb_run, logger = base._init_wandb(wandb_args, _configuration())
    if wandb_run is None or logger is None:
        raise RuntimeError("W&B initialization did not return a run and logger")
    positives = base._load_data(DATA, 8)
    config = TrainingConfig(
        steps=60,
        perturbations_per_step=15,
        temperature=1.0,
        learning_rate=0.03,
        l2=0.0,
        gradient_clip=5.0,
        parameter_clip=4.0,
        seed=20261212,
    )
    metadata = torch.load(
        latest_path, map_location="cpu", weights_only=True
    )["metadata"]
    try:
        while True:
            saved = torch.load(latest_path, map_location="cpu", weights_only=True)
            if int(saved["step"]) + 1 >= 60:
                break
            model = BinaryBM(8)
            sampler = LocalGibbsSampler(
                chains=15,
                initial_burn_in_sweeps=1000,
                adaptation_sweeps=100,
                samples_per_chain=2000,
                thinning_sweeps=1,
            )
            result = train(
                model,
                positives,
                sampler,
                OUTPUT,
                config,
                resume=True,
                max_steps_this_invocation=1,
                metadata=metadata,
                metric_logger=None,
            )
            step = len(result.history) - 1
            probe = nonattacking_cardinality_probe(
                model.to_binary_energy(), n=8
            )
            metric = result.history[step]
            metric["cardinality_probe_after_update"] = _probe_metric(probe)
            latest = torch.load(
                latest_path, map_location="cpu", weights_only=True
            )
            latest["history"] = result.history
            step_path = OUTPUT / "checkpoints" / f"step_{step:04d}.pt"
            _atomic_torch(latest, step_path)
            _atomic_torch(latest, latest_path)
            _patch_completed_artifacts(result.history)
            logger.log(flatten_numeric_metrics(metric), step=step)
            print(
                json.dumps(
                    {
                        "step": step,
                        "negative_mean_queen_count": metric[
                            "negative_mean_queen_count"
                        ],
                        "minimum_energy_by_queen_count": probe[
                            "minimum_energy_by_queen_count"
                        ],
                        "legal_minus_best_partial_margin": probe[
                            "legal_minus_best_partial_margin"
                        ],
                        "legal_below_every_partial": probe[
                            "legal_below_every_partial"
                        ],
                    },
                    ensure_ascii=False,
                )
            )
        logger.finish()
        final = torch.load(latest_path, map_location="cpu", weights_only=True)
        wandb_run.summary["completed_steps"] = len(final["history"])
        wandb_run.summary["configured_steps"] = 60
        wandb_run.summary["training_complete"] = len(final["history"]) == 60
        last_probe = final["history"][-1]["cardinality_probe_after_update"]
        wandb_run.summary["legal_below_every_partial"] = last_probe[
            "legal_below_every_partial"
        ]
        wandb_run.summary["legal_minus_best_partial_margin"] = last_probe[
            "legal_minus_best_partial_margin"
        ]
        wandb_run.finish(exit_code=0)
    except BaseException:
        logger.finish()
        wandb_run.finish(exit_code=1)
        raise
    print(
        json.dumps(
            {
                "status": "complete",
                "completed_steps": 60,
                "configured_steps": 60,
                "remote_tasks_used": 0,
                "output": str(OUTPUT),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

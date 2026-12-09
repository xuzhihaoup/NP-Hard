#!/usr/bin/env python3
"""Authorize one audited replay after a pre-submit fixed-scale overflow.

The original rejection record is retained.  This migration only applies when
the rejected step submitted no hardware task and advanced neither parameters
nor optimizer state.  It updates the run manifest to describe scale=48 as a
ceiling and binds an authorization record to the unchanged checkpoint.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from cram9x9_cim.energy import CRAM9x9
from cram9x9_cim.multi_reference_sampling import MultiReferenceCIMFactorSampler
from run_real_cim_training import SOURCE_FILES


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    step = int(args.step)
    manifest_path = run_dir / "run_manifest.json"
    checkpoint_path = run_dir / "checkpoints" / "latest.pt"
    rejected_path = run_dir / "rejected_steps" / f"step_{step:04d}.json"
    recovery_dir = run_dir / "overflow_recovery"
    authorization_path = recovery_dir / f"authorize_step_{step:04d}.json"
    for path in (manifest_path, checkpoint_path, rejected_path):
        _require(path.is_file(), f"missing required artifact: {path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rejected = json.loads(rejected_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint_sha256 = _sha256_file(checkpoint_path)
    rejected_sha256 = _sha256_file(rejected_path)

    _require(rejected.get("reason_type") == "OverflowError", "not an overflow rejection")
    _require(int(rejected.get("step", -1)) == step, "rejected step mismatch")
    _require(rejected.get("task_names") == [], "rejected step submitted remote tasks")
    _require(rejected.get("blocks") == [], "rejected step contains sampled blocks")
    _require(rejected.get("parameters_updated") is False, "parameters were updated")
    _require(rejected.get("optimizer_updated") is False, "optimizer was updated")
    _require(
        rejected.get("latest_checkpoint_advanced") is False,
        "checkpoint advanced during the rejected step",
    )
    _require(
        int(rejected.get("checkpoint_step", -999)) == step - 1,
        "checkpoint is not immediately before the rejected step",
    )
    _require(
        rejected.get("latest_checkpoint_sha256") == checkpoint_sha256,
        "latest checkpoint changed after rejection",
    )
    _require(int(checkpoint["step"]) == step - 1, "checkpoint step mismatch")

    sampler_config = dict(manifest["sampler"])
    ceiling = float(sampler_config["quantization_scale"])
    _require(np.isfinite(ceiling) and ceiling > 0, "missing positive scale ceiling")
    perturbations = int(manifest["training_config"]["perturbations_per_step"])
    temperature = float(manifest["training_config"]["temperature"])

    model = CRAM9x9(dtype=torch.float64)
    with torch.no_grad():
        model.K.copy_(checkpoint["K"])
        model.B.copy_(checkpoint["B"])
    rng = np.random.default_rng()
    rng.bit_generator.state = checkpoint["rng_state"]
    sampler = MultiReferenceCIMFactorSampler(
        backend=None,  # type: ignore[arg-type]
        evidence_dir=run_dir,
        task_prefix=str(manifest["run_id"]),
        reference_spins=int(sampler_config["reference_spins"]),
        synchronization_penalty=float(sampler_config["synchronization_penalty"]),
        onehot_penalty=float(sampler_config["onehot_penalty"]),
        unary_scale=float(sampler_config["unary_scale"]),
        pairwise_scale=float(sampler_config["pairwise_scale"]),
        quantization_scale=ceiling,
        sample_number=int(sampler_config["sample_number"]),
        max_physical_spins=int(sampler_config["max_physical_spins"]),
        requested_device_profile=str(sampler_config["requested_device_profile"]),
        task_mode=str(sampler_config["task_mode"]),
        canonicalize_gauge=bool(sampler_config["canonicalize_gauge"]),
        hardware_repeats_per_perturbation=int(
            sampler_config["hardware_repeats_per_perturbation"]
        ),
    )
    matrices, metadata, _ = sampler._compile_blocks(  # noqa: SLF001
        model.to_categorical(),
        perturbations,
        temperature,
        rng,
    )
    _require(len(matrices) == perturbations, "compile-only replay block count mismatch")
    scales = {float(block["common_step_scale"]) for block in metadata}
    _require(len(scales) == 1, "compile-only replay did not use one common scale")
    effective_scale = scales.pop()
    _require(effective_scale <= ceiling, "effective scale exceeds its ceiling")
    _require(
        all(
            block["quantization_scale_policy"] == "adaptive-under-fixed-ceiling"
            and int(block["integer_minimum"]) >= -128
            and int(block["integer_maximum"]) <= 127
            and int(block["exact_zero_to_nonzero"]) == 0
            for block in metadata
        ),
        "compile-only replay failed the ceiling/zero/int8 checks",
    )

    recovery_dir.mkdir(parents=True, exist_ok=True)
    original_manifest = recovery_dir / "original_run_manifest.json"
    original_rejection = recovery_dir / f"original_step_{step:04d}_rejection.json"
    original_checkpoint = (
        recovery_dir / f"original_latest_step_{step - 1:04d}.pt"
    )
    if not original_manifest.exists():
        shutil.copy2(manifest_path, original_manifest)
    if not original_rejection.exists():
        shutil.copy2(rejected_path, original_rejection)
    if not original_checkpoint.exists():
        shutil.copy2(checkpoint_path, original_checkpoint)
    _require(
        _sha256_file(original_checkpoint) == checkpoint_sha256,
        "frozen pre-recovery checkpoint differs from latest.pt",
    )

    current_source_hashes = {
        str(path.resolve()): _sha256_file(path) for path in SOURCE_FILES
    }
    authorization = {
        "status": "authorized-pre-submit-overflow-replay",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": manifest["run_id"],
        "step": step,
        "reason": (
            "fixed scale overflowed before remote submission; replay uses one "
            "zero-preserving common scale bounded by the configured ceiling"
        ),
        "quantization_scale_policy": "adaptive-under-fixed-ceiling",
        "configured_quantization_scale_ceiling": ceiling,
        "verified_effective_scale": effective_scale,
        "verified_blocks": len(metadata),
        "verified_integer_minimum": min(
            int(block["integer_minimum"]) for block in metadata
        ),
        "verified_integer_maximum": max(
            int(block["integer_maximum"]) for block in metadata
        ),
        "verified_exact_zero_to_nonzero": sum(
            int(block["exact_zero_to_nonzero"]) for block in metadata
        ),
        "rejected_step_path": str(rejected_path),
        "rejected_step_sha256": rejected_sha256,
        "latest_checkpoint_path": str(checkpoint_path),
        "latest_checkpoint_sha256": checkpoint_sha256,
        "frozen_pre_recovery_checkpoint_path": str(original_checkpoint),
        "frozen_pre_recovery_checkpoint_sha256": _sha256_file(
            original_checkpoint
        ),
        "frozen_checkpoint_copy_path": str(original_checkpoint),
        "frozen_checkpoint_copy_sha256": _sha256_file(original_checkpoint),
        "checkpoint_step": int(checkpoint["step"]),
        "remote_tasks_added_by_failed_attempt": 0,
        "parameters_updated_by_failed_attempt": False,
        "optimizer_updated_by_failed_attempt": False,
        "original_manifest_path": str(original_manifest),
        "original_manifest_sha256": _sha256_file(original_manifest),
        "original_rejection_copy_path": str(original_rejection),
        "original_rejection_copy_sha256": _sha256_file(original_rejection),
        "source_sha256_after_migration": current_source_hashes,
    }
    _write_json(authorization_path, authorization)

    manifest["source_sha256"] = current_source_hashes
    negative = manifest["negative_phase"]
    negative["quantization"] = (
        "one common zero-preserving int8 scale per optimizer step, bounded "
        "above by the configured ceiling; no clipping, saturation, or redraw"
    )
    negative["quantization_scale_policy"] = "adaptive-under-fixed-ceiling"
    negative["quantization_scale_ceiling"] = ceiling
    manifest["sampler"]["quantization_scale_semantics"] = (
        "adaptive-under-fixed-ceiling"
    )
    manifest["training_config"]["quantization_scale_semantics"] = (
        "adaptive-under-fixed-ceiling"
    )
    migrations = manifest.setdefault("policy_migrations", [])
    migration_record = {
        "type": "pre-submit-overflow-to-zero-preserving-ceiling",
        "step": step,
        "authorization_path": str(authorization_path),
        "authorization_sha256": _sha256_file(authorization_path),
        "original_manifest_sha256": authorization["original_manifest_sha256"],
        "latest_checkpoint_sha256": checkpoint_sha256,
    }
    migrations[:] = [
        item
        for item in migrations
        if not (
            isinstance(item, dict)
            and item.get("type") == migration_record["type"]
            and int(item.get("step", -1)) == step
        )
    ]
    migrations.append(migration_record)
    _write_json(manifest_path, manifest)

    print(
        json.dumps(
            {
                "status": "authorized",
                "run_dir": str(run_dir),
                "step": step,
                "configured_ceiling": ceiling,
                "effective_scale": effective_scale,
                "authorization": str(authorization_path),
                "manifest_sha256": _sha256_file(manifest_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

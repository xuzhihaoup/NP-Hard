#!/usr/bin/env python3
"""Build the immutable, out-of-run evidence bundle for the step-3 SDK stall.

This script never writes into the formal training output.  It copies stable
artifacts out of that output, reconstructs the two first-pass task records from
pre-restart hashes recorded by the live audit, and emits the exact recovery
attestation consumed by ``finalize_complete_continuation.py``.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any


WORKSPACE = Path("/home/aaa/EBM/NP")
RUN = (
    WORKSPACE
    / "CIM/cram9x9_cim/outputs/"
    "train-cont-s48-r8-p8-n100-r3-lr001-l1-2-20261203a"
)
BUNDLE = Path(__file__).resolve().parent

RUN_ID = "cram9x9_cont_s48_l1_lr001_20261203a"
INCIDENT_ID = "step3-sdk-result-delivery-stall-20261203"
OBSERVED_UTC = "2026-12-03T02:30:08+00:00"
REMOTE_COMPLETED_UTC = "2026-12-03T02:20:30+00:00"

SCHEDULE_SHA256 = (
    "9299da63a6aae878233eccef4af624d28e70440cae6d1acd7226f7f0d3f5f0cc"
)
STEP2_SHA256 = (
    "c8aed5ebf4766144472d96b5555113e7c3a4367edc208708970aa713379b1b3e"
)

SLOTS: dict[str, dict[str, Any]] = {
    "step_0003_repeat_000_task_0000": {
        "classification": "local-checkpoint-takeover",
        "pre_input_sha256": (
            "329b91aa2b5fde8a52f5cce51a7726ff9df9dd84ffe9cb984aed48296b7c3b40"
        ),
        "pre_raw_sha256": (
            "1f288157f94e94b6d9245f1499b7381d9a81a087b863d868474125cfe4e4a03d"
        ),
        "pre_record_sha256": (
            "e984533b903f9802bbe27b744721366856087c462ccead56ee57129bda9d37aa"
        ),
        "pre_elapsed_seconds": 21.211459011305124,
    },
    "step_0003_repeat_000_task_0001": {
        "classification": "local-checkpoint-takeover",
        "pre_input_sha256": (
            "cdfd36a046ebb552c6bb3c17fe8f990f5566d11eca799bdff2edd6033d15ba5d"
        ),
        "pre_raw_sha256": (
            "2f7caefb5a34f09c98a5ae59edab4a86c81715a503881e81ae0e8ae37c988b6a"
        ),
        "pre_record_sha256": (
            "e691f9e20be652da1dbfe7291aa25abf5cf7adb7a28ccf705eebf2efa1a0b8b3"
        ),
        "pre_elapsed_seconds": 22.335839549079537,
    },
    "step_0003_repeat_000_task_0002": {
        "classification": "remote-completed-result-retrieval",
        "pre_input_sha256": (
            "8dc3731391d2ca6a13f6fbc77ad44af9f047d4af09b3921d2318ce298d97c82b"
        ),
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected a JSON object: {path}")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    payload = (
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def checked_copy(source: Path, destination: Path, expected_sha256: str | None = None) -> str:
    if not source.is_file():
        raise RuntimeError(f"source artifact is missing: {source}")
    actual = sha256_file(source)
    if expected_sha256 is not None and actual != expected_sha256:
        raise RuntimeError(
            f"source hash mismatch for {source}: expected {expected_sha256}, got {actual}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    copied = sha256_file(destination)
    if copied != actual:
        raise RuntimeError(f"copy hash mismatch for {destination}")
    return copied


def reconstruct_first_pass_record(stem: str, metadata: dict[str, Any]) -> Path:
    current_path = RUN / "task_records" / f"{stem}.json"
    record = load_json(current_path)
    backend = record.get("backend_record")
    if not isinstance(backend, dict) or backend.get("checkpoint_preexisting") is not True:
        raise RuntimeError(f"{stem} is not a local-checkpoint takeover record")
    backend["checkpoint_preexisting"] = False
    backend["elapsed_seconds"] = metadata["pre_elapsed_seconds"]
    destination = BUNDLE / "pre_restart/task_records" / f"{stem}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, record)
    expected = str(metadata["pre_record_sha256"])
    actual = sha256_file(destination)
    if actual != expected:
        raise RuntimeError(
            f"verified reconstruction failed for {stem}: expected {expected}, got {actual}"
        )
    return destination


def sdk_checkpoint_proof(record: dict[str, Any]) -> tuple[list[str], list[str], dict[str, str]]:
    backend = record["backend_record"]
    filenames = list(backend["checkpoint_result_files"])
    matrix_hashes = list(backend["checkpoint_matrix_hashes"])
    file_hashes: dict[str, str] = {}
    for filename in filenames:
        source = RUN / "kaiwu_checkpoints" / filename
        if not source.is_file():
            raise RuntimeError(f"SDK checkpoint is missing: {source}")
        file_hashes[filename] = sha256_file(source)
    return filenames, matrix_hashes, file_hashes


def main() -> None:
    if not RUN.is_dir():
        raise RuntimeError(f"formal run is missing: {RUN}")
    BUNDLE.mkdir(parents=True, exist_ok=True)

    # Bind the incident to the last durable model state and immutable run metadata.
    checked_copy(
        RUN / "checkpoints/step_0002.pt",
        BUNDLE / "pre_restart/checkpoints/step_0002.pt",
        STEP2_SHA256,
    )
    checked_copy(
        RUN / "run_manifest.json",
        BUNDLE / "pre_restart/run_manifest.json",
    )
    checked_copy(
        RUN / "submission_schedules/step_0003.json",
        BUNDLE / "pre_restart/submission_schedules/step_0003.json",
        SCHEDULE_SHA256,
    )

    attested_slots: list[dict[str, Any]] = []
    for stem, metadata in SLOTS.items():
        input_source = RUN / "inputs" / f"{stem}.npy"
        checked_copy(
            input_source,
            BUNDLE / "pre_restart/inputs" / input_source.name,
            str(metadata["pre_input_sha256"]),
        )
        checked_copy(
            input_source,
            BUNDLE / "post_resume/inputs" / input_source.name,
            str(metadata["pre_input_sha256"]),
        )

        current_record_path = RUN / "task_records" / f"{stem}.json"
        current_record = load_json(current_record_path)
        checked_copy(
            current_record_path,
            BUNDLE / "post_resume/task_records" / current_record_path.name,
        )
        raw_path = RUN / "raw_tasks" / f"{stem}.npz"
        checked_copy(
            raw_path,
            BUNDLE / "post_resume/raw_tasks" / raw_path.name,
        )

        filenames, matrix_hashes, checkpoint_hashes = sdk_checkpoint_proof(
            current_record
        )
        for filename in filenames:
            checked_copy(
                RUN / "kaiwu_checkpoints" / filename,
                BUNDLE / "post_resume/kaiwu_checkpoints" / filename,
                checkpoint_hashes[filename],
            )

        pre_restart: dict[str, Any] = {
            "observed_utc": OBSERVED_UTC,
            "input_file_sha256": metadata["pre_input_sha256"],
            "schedule_file_sha256": SCHEDULE_SHA256,
        }
        if metadata["classification"] == "local-checkpoint-takeover":
            raw_sha256 = checked_copy(
                raw_path,
                BUNDLE / "pre_restart/raw_tasks" / raw_path.name,
                str(metadata["pre_raw_sha256"]),
            )
            for filename in filenames:
                checked_copy(
                    RUN / "kaiwu_checkpoints" / filename,
                    BUNDLE / "pre_restart/kaiwu_checkpoints" / filename,
                    checkpoint_hashes[filename],
                )
            reconstructed = reconstruct_first_pass_record(stem, metadata)
            pre_restart.update(
                {
                    "task_record_existed": True,
                    "raw_file_existed": True,
                    "sdk_checkpoint_existed": True,
                    "raw_file_sha256": raw_sha256,
                    "original_task_record_sha256": metadata[
                        "pre_record_sha256"
                    ],
                    "reconstructed_original_record_path": str(
                        reconstructed.resolve()
                    ),
                    "reconstructed_original_record_sha256": sha256_file(
                        reconstructed
                    ),
                }
            )
        else:
            pre_restart.update(
                {
                    "task_record_existed": False,
                    "raw_file_existed": False,
                    "sdk_checkpoint_existed": False,
                    "remote_status": "completed",
                    "remote_completed_observed_utc": REMOTE_COMPLETED_UTC,
                }
            )

        attested_slots.append(
            {
                "stem": stem,
                "classification": metadata["classification"],
                "task_name": current_record["task_name"],
                "matrix_sha256": current_record["packed_matrix_sha256"],
                "result_sha256": current_record["raw_result_sha256"],
                "checkpoint_result_files": filenames,
                "checkpoint_matrix_hashes": matrix_hashes,
                "checkpoint_file_sha256": checkpoint_hashes,
                "pre_restart_evidence": pre_restart,
            }
        )

    attestation = {
        "schema_version": 1,
        "run_id": RUN_ID,
        "incident_id": INCIDENT_ID,
        "incident_type": "sdk-result-delivery-stall",
        "observed_utc": OBSERVED_UTC,
        "description": (
            "At step 3 repeat 0 task 2, Kaiwu reported the remote task completed "
            "but the SDK call stalled before saving its result. The local process "
            "was stopped and the exact run resumed from durable step 2 with the "
            "same run ID, task names, matrices, RNG state, and SDK checkpoint "
            "directory. Slots 0 and 1 were taken over from local SDK checkpoints; "
            "slot 2 retrieved the already-completed remote result without a second "
            "submission."
        ),
        "last_durable_checkpoint": {
            "step": 2,
            "sha256": STEP2_SHA256,
        },
        "affected_slots": attested_slots,
    }
    attestation_path = BUNDLE / "recovery_attestation.json"
    write_json(attestation_path, attestation)

    log_excerpt = """# Human-observed live SDK session excerpt
# Local timezone: Asia/Shanghai (CST, UTC+08:00)
# These lines were transcribed from the live PTY before and after exact resume.

2026-12-03 10:20:20 CST  Task submit successfully: cram9x9_cont_s48_l1_lr001_20261203a_s0003_r000_p0002_1cb1fc998f99
2026-12-03 10:20:22 CST  Task is still processing: cram9x9_cont_s48_l1_lr001_20261203a_s0003_r000_p0002_1cb1fc998f99
2026-12-03 10:20:25 CST  Task is still processing: cram9x9_cont_s48_l1_lr001_20261203a_s0003_r000_p0002_1cb1fc998f99
2026-12-03 10:20:30 CST  Task completed: cram9x9_cont_s48_l1_lr001_20261203a_s0003_r000_p0002_1cb1fc998f99

No further SDK output or p2 SDK checkpoint/raw/task record appeared before recovery.
The last durable training checkpoint remained step 2.

Exact-resume session around 2026-12-03 10:38 CST:
- p0: Task calculation successful! (local SDK checkpoint; no submission)
- p1: Task calculation successful! (local SDK checkpoint; no submission)
- p2: Task completed (same task name and matrix; no second Task submit successfully line)
"""
    (BUNDLE / "session_log_excerpt.txt").write_text(log_excerpt, encoding="utf-8")

    readme = f"""# Step 3 Kaiwu SDK result-delivery stall incident

This directory is deliberately outside the formal training output. It records a
single SDK delivery stall and the exact deterministic recovery used by run
`{RUN_ID}`. No file in the formal output was edited to create this bundle.

The remote platform reported step 3 / repeat 0 / task 2 as completed at
2026-12-03 10:20:30 CST, but the SDK did not save a local result. The last
durable optimizer/model/RNG checkpoint therefore remained step 2. Exact resume
used the same task names and matrices. Tasks 0 and 1 were read from their local
SDK checkpoints, while task 2 queried and retrieved the already-completed remote
task without a second submission.

`pre_restart/task_records/` contains verified reconstructions of the original
p0/p1 JSON records. Their exact SHA-256 values had been captured before resume;
the reconstructions match those hashes byte-for-byte. The schedule, input, raw,
and SDK-checkpoint copies are also hash-identical to the pre-resume observations.

The finalizer must be called with the SHA-256 of `recovery_attestation.json` and
the following explicit allowlists:

```text
--allow-local-checkpoint-takeover-slot step_0003_repeat_000_task_0000
--allow-local-checkpoint-takeover-slot step_0003_repeat_000_task_0001
--allow-remote-completed-retrieval-slot step_0003_repeat_000_task_0002
```
"""
    (BUNDLE / "README.md").write_text(readme, encoding="utf-8")

    files: list[dict[str, Any]] = []
    for path in sorted(BUNDLE.rglob("*")):
        if (
            path.is_file()
            and path.name != "bundle_manifest.json"
            and "__pycache__" not in path.parts
        ):
            files.append(
                {
                    "path": str(path.relative_to(BUNDLE)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    manifest = {
        "schema_version": 1,
        "incident_id": INCIDENT_ID,
        "formal_run": str(RUN.resolve()),
        "formal_run_modified_by_builder": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "recovery_attestation_sha256": sha256_file(attestation_path),
        "files": files,
    }
    write_json(BUNDLE / "bundle_manifest.json", manifest)
    print(
        json.dumps(
            {
                "bundle": str(BUNDLE),
                "recovery_attestation_sha256": sha256_file(attestation_path),
                "bundle_manifest_sha256": sha256_file(
                    BUNDLE / "bundle_manifest.json"
                ),
                "files": len(files) + 1,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Evaluate a frozen 9x9 real-CIM-trained CRAM on audited Sudoku puzzles.

The default scope is strictly held out.  An explicit training-positive scope is
available only for an in-sample diagnostic and is labelled as non-generalizing
throughout the preflight and result evidence.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import secrets
import time
from typing import Any, BinaryIO, Callable

import numpy as np
import torch

from cram4x4_cim.kaiwu_backend import CIMRequest, KaiwuBackend, normalize_spin_result
from cram9x9_cim.energy import CRAM9x9
from cram9x9_cim.inference import (
    compile_fixed_scale_preflight,
    evaluate_states_chunked,
    solve_with_real_cim,
    validate_runtime_matrix_hashes,
)
from cram9x9_cim.multi_reference_sampling import MultiReferenceCIMFactorSampler
from cram9x9_cim.sudoku import (
    N_CELLS,
    compact_board,
    is_valid_solution,
    load_official_npz,
)


_COMPLETE_SELECTION_STATUS = "complete_with_frozen_development_selection"
_COMPLETE_SELECTION_DATA_SHA256 = (
    "a2a215547ed74ff013db09841392c55472a113713f1484235af3e14a4ed45a35"
)
_COMPLETE_SELECTION_INDICES_SHA256 = (
    "03ac4f7be3e6ae9752167825bf49acbd38a80ceb49d707aee3d6586a29c97ad7"
)
_COMPLETE_SELECTION_SPEC_SHA256 = (
    "752dd7ae30f50cfd4bf3367e1791b4db992620a05009b401b73a462e4f6260ff"
)
_HELD_OUT_SCOPE = "held-out"
_TRAINING_POSITIVE_SCOPE = "training-positive-in-sample-diagnostic"
_EVALUATION_SCOPES = (_HELD_OUT_SCOPE, _TRAINING_POSITIVE_SCOPE)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_array(array: np.ndarray) -> str:
    """Match the dtype/shape-bound array hash stored by training."""

    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


def _sha256_model_parameters(payload: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for name in ("K", "B"):
        values = np.ascontiguousarray(payload[name].detach().cpu().numpy())
        digest.update(name.encode("utf-8"))
        digest.update(str(values.dtype).encode("ascii"))
        digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
        digest.update(values.tobytes())
    return digest.hexdigest()


def _sha256_json(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    encoded = (
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    with temporary.open("wb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    _fsync_directory(path.parent)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read valid JSON from {path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def _sha256_raw_array(array: np.ndarray) -> str:
    """Match the sampler/backend hash of the submitted or returned bytes."""

    return hashlib.sha256(
        np.ascontiguousarray(array).tobytes(order="C")
    ).hexdigest()


def _sha256_tree(root: Path) -> str:
    """Bind every regular file in one completed per-puzzle evidence tree."""

    if not root.is_dir():
        raise ValueError(f"evidence directory does not exist: {root}")
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"evidence directory is empty: {root}")
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(_sha256_file(path)))
    return digest.hexdigest()


def _sha256_task_journals(output: Path, task_names: list[str]) -> str:
    digest = hashlib.sha256()
    journal_root = output / "submission_journal"
    for task_name in task_names:
        path = journal_root / f"{task_name}.json"
        if not path.is_file():
            raise RuntimeError("completed task is missing its submission journal")
        encoded = task_name.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        digest.update(bytes.fromhex(_sha256_file(path)))
    return digest.hexdigest()


def _write_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    _fsync_directory(path.parent)


def _write_npy_atomic(path: Path, array: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, array)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    _fsync_directory(path.parent)


def _fsync_directory(directory: Path) -> None:
    """Make an atomic rename durable before a remote side effect is allowed."""

    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


_FORMAL_LOCK_NAME = ".formal_inference.lock"
_ACTIVE_FORMAL_LOCKS: list[BinaryIO] = []


def _acquire_formal_output_lock(output: Path) -> BinaryIO:
    """Hold one non-blocking writer lock for the lifetime of a formal process."""

    output.mkdir(parents=True, exist_ok=True)
    handle = (output / _FORMAL_LOCK_NAME).open("a+b")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        handle.close()
        raise RuntimeError(
            f"another formal inference process holds the output lock: {output}"
        ) from error
    return handle


def _load_npz_arrays(path: Path) -> dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as payload:
            return {name: np.asarray(payload[name]) for name in payload.files}
    except (OSError, ValueError, EOFError) as error:
        raise ValueError(f"cannot read valid NPZ evidence from {path}") from error


def _arrays_equal(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> bool:
    if set(left) != set(right):
        return False
    return all(
        left[name].dtype == right[name].dtype
        and left[name].shape == right[name].shape
        and np.array_equal(left[name], right[name], equal_nan=True)
        for name in left
    )


def _write_or_validate_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Never overwrite a result artifact left by an interrupted invocation."""

    if path.exists():
        existing = _load_npz_arrays(path)
        if not _arrays_equal(existing, arrays):
            raise RuntimeError(
                f"existing interrupted result differs from deterministic recovery: {path}"
            )
        return
    _write_npz_atomic(path, **arrays)


def _parse_compact_board(text: str) -> np.ndarray:
    if not isinstance(text, str) or len(text) != 81:
        raise ValueError("compact 9x9 board must contain exactly 81 characters")
    values: list[int] = []
    for value in text:
        if value == ".":
            values.append(-1)
        elif value in "123456789":
            values.append(int(value) - 1)
        else:
            raise ValueError("compact board contains an invalid character")
    return np.asarray(values, dtype=np.int64)


def _expected_task_names(
    run_id: str, order: int, packed_hashes: list[str]
) -> list[str]:
    return [
        f"{run_id}_q{order:03d}_s{order:04d}_r000_p{shard:04d}_{value[:12]}"
        for shard, value in enumerate(packed_hashes)
    ]


class _PreflightResumeGate:
    """Bind SDK calls to preflight and make interruption recovery fail closed.

    The wrapped object remains the exact :class:`KaiwuBackend` instance expected by
    the frozen training sampler.  Its instance ``solve`` method is replaced by
    :meth:`solve`, while ``_real_solve`` calls the untouched class implementation.
    Before that method can have a remote side effect, an fsync'd submission intent
    binds the exact task name and packed matrix.  Recovery never re-enters an intent
    whose outcome is ambiguous: it needs a readable SDK ``*_results.pkl`` whose
    normalized bytes agree with all sampler evidence, or it stops for operator
    reconciliation.  Torn sampler input files are reconstructible from preflight;
    torn raw files are reconstructible only from that SDK checkpoint proof.
    """

    def __init__(
        self,
        backend: KaiwuBackend,
        *,
        expected_task_names: list[str],
        expected_packed_hashes: list[str],
        prior_evidence_dirs: list[Path],
        submission_journal_dir: Path,
    ) -> None:
        if len(expected_task_names) != len(expected_packed_hashes):
            raise ValueError("task-name and packed-hash contracts differ in length")
        self.backend = backend
        self.expected_task_names = list(expected_task_names)
        self.expected_packed_hashes = list(expected_packed_hashes)
        self.prior_evidence_dirs = [path.resolve() for path in prior_evidence_dirs]
        self.submission_journal_dir = submission_journal_dir.resolve()
        self.submission_journal_dir.mkdir(parents=True, exist_ok=True)
        self._real_solve: Callable[[CIMRequest], np.ndarray] = (
            KaiwuBackend.solve.__get__(backend, KaiwuBackend)
        )
        self.cursor = 0
        self.artifact_cache_hits = 0
        self.sdk_calls = 0
        self.sdk_checkpoint_recoveries = 0
        self.repaired_input_artifacts = 0
        self.repaired_raw_artifacts = 0
        self.submission_intents_written = 0

    @staticmethod
    def _slot_paths(root: Path, request: CIMRequest) -> tuple[Path, Path, Path] | None:
        match = re.search(
            r"_s(?P<step>\d{4})_r(?P<repeat>\d{3})_p(?P<task>\d{4})_",
            request.task_name,
        )
        if match is None:
            raise RuntimeError("reviewed task name lacks its deterministic slot suffix")
        stem = (
            f"step_{int(match.group('step')):04d}_"
            f"repeat_{int(match.group('repeat')):03d}_"
            f"task_{int(match.group('task')):04d}"
        )
        paths = (
            root / "inputs" / f"{stem}.npy",
            root / "raw_tasks" / f"{stem}.npz",
            root / "task_records" / f"{stem}.json",
        )
        return paths if any(path.exists() for path in paths) else None

    def _intent_path(self, request: CIMRequest) -> Path:
        if re.fullmatch(r"[A-Za-z0-9_-]{1,180}", request.task_name) is None:
            raise RuntimeError("task name is unsafe for the submission journal")
        return self.submission_journal_dir / f"{request.task_name}.json"

    @staticmethod
    def _intent_contract(request: CIMRequest, expected_hash: str) -> dict[str, Any]:
        return {
            "schema": "cram9x9-real-cim-submit-intent-v1",
            "task_name": request.task_name,
            "packed_matrix_sha256": expected_hash,
            "matrix_shape": list(request.matrix.shape),
            "matrix_dtype": str(request.matrix.dtype),
            "sample_number": int(request.sample_number),
            "sort_solutions": bool(request.sort_solutions),
            "max_spins": int(request.max_spins),
            "task_mode": request.task_mode,
            "requested_device_profile": request.requested_device_profile,
        }

    def _load_intent(
        self, request: CIMRequest, expected_hash: str
    ) -> dict[str, Any] | None:
        path = self._intent_path(request)
        if not path.exists():
            return None
        intent = _read_json(path)
        contract = self._intent_contract(request, expected_hash)
        if any(intent.get(key) != value for key, value in contract.items()):
            raise RuntimeError("submission intent differs from the formal task contract")
        if intent.get("status") not in {
            "submit_intent",
            "sdk_checkpoint_verified",
            "adopted_sdk_checkpoint",
        }:
            raise RuntimeError("submission intent has an unknown state")
        return intent

    @staticmethod
    def _checkpoint_hashes(task_name: str, filenames: list[str]) -> list[str]:
        prefix = f"{task_name}_"
        suffix = "_results.pkl"
        hashes: list[str] = []
        for filename in filenames:
            if not filename.startswith(prefix) or not filename.endswith(suffix):
                raise RuntimeError("SDK checkpoint filename differs from the task identity")
            value = filename[len(prefix) : -len(suffix)]
            if not value:
                raise RuntimeError("SDK checkpoint filename omits its matrix hash")
            hashes.append(value)
        return hashes

    def _load_sdk_checkpoint_proof(
        self,
        request: CIMRequest,
        expected_hash: str,
        recorded_backend: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]] | None:
        checkpoint_root = Path(self.backend.checkpoint_dir).resolve()
        files = sorted(checkpoint_root.glob(f"{request.task_name}_*_results.pkl"))
        if not files:
            return None
        filenames = [path.name for path in files]
        if any(
            Path(filename).name != filename or path.resolve().parent != checkpoint_root
            for filename, path in zip(filenames, files, strict=True)
        ):
            raise RuntimeError("SDK checkpoint result path is unsafe")
        arrays: list[np.ndarray] = []
        for path in files:
            try:
                with path.open("rb") as handle:
                    payload = pickle.load(handle)
                arrays.append(
                    normalize_spin_result(payload, request.matrix.shape[0]).copy()
                )
            except Exception as error:
                raise RuntimeError(
                    f"SDK checkpoint result is unreadable; refusing resubmission: {path}"
                ) from error
        raw = arrays[0]
        if any(not np.array_equal(candidate, raw) for candidate in arrays[1:]):
            raise RuntimeError("SDK checkpoint files disagree for one deterministic task")
        raw_hash = _sha256_raw_array(raw)
        checkpoint_hashes = self._checkpoint_hashes(request.task_name, filenames)
        if recorded_backend is not None:
            backend_record = dict(recorded_backend)
            if (
                backend_record.get("source") != "kaiwu.cim.CIMOptimizer.solve"
                or backend_record.get("task_name") != request.task_name
                or backend_record.get("matrix_sha256") != expected_hash
                or backend_record.get("result_sha256") != raw_hash
                or backend_record.get("returned_shape") != list(raw.shape)
                or backend_record.get("checkpoint_result_files") != filenames
            ):
                raise RuntimeError(
                    "recorded backend result disagrees with SDK checkpoint evidence"
                )
        else:
            backend_record = {
                "source": "kaiwu.cim.CIMOptimizer.solve",
                "task_name": request.task_name,
                "task_mode": request.task_mode,
                "project_no": self.backend.project_no,
                "requested_device_profile": request.requested_device_profile,
                "max_spins": request.max_spins,
                "submitted_spins": int(request.matrix.shape[0]),
                "matrix_sha256": expected_hash,
                "matrix_minimum": int(request.matrix.min()),
                "matrix_maximum": int(request.matrix.max()),
                "returned_shape": list(raw.shape),
                "result_sha256": raw_hash,
                "checkpoint_preexisting": True,
                "checkpoint_result_files": filenames,
                "checkpoint_matrix_hashes": checkpoint_hashes,
                "platform_task_ids_from_checkpoint": checkpoint_hashes,
                "platform_task_ids_from_checkpoint_deprecated": True,
                "checkpoint_suffix_semantics": (
                    "SDK MD5 of submitted matrix CSV; not a platform task ID"
                ),
                "elapsed_seconds": 0.0,
                "capacity_over_550_verified_by_result": bool(
                    request.matrix.shape[0] > 550
                ),
                "recovered_from_sdk_checkpoint_after_interruption": True,
            }
        return raw, backend_record

    def _write_verified_intent(
        self,
        request: CIMRequest,
        expected_hash: str,
        raw: np.ndarray,
        backend_record: dict[str, Any],
        *,
        adopted: bool,
    ) -> None:
        path = self._intent_path(request)
        existing = _read_json(path) if path.exists() else None
        status = "adopted_sdk_checkpoint" if adopted else "sdk_checkpoint_verified"
        if existing is not None and existing.get("status") in {
            "sdk_checkpoint_verified",
            "adopted_sdk_checkpoint",
        }:
            status = str(existing["status"])
        payload = {
            **self._intent_contract(request, expected_hash),
            "status": status,
            "raw_result_sha256": _sha256_raw_array(raw),
            "returned_shape": list(raw.shape),
            "backend_record": backend_record,
        }
        if existing is not None and existing.get("status") in {
            "sdk_checkpoint_verified",
            "adopted_sdk_checkpoint",
        }:
            if existing != payload:
                raise RuntimeError("verified submission journal changed on recovery")
            return
        _write_json(path, payload)

    def _validate_cached_slot(
        self,
        root: Path,
        request: CIMRequest,
        expected_hash: str,
        checkpoint_proof: tuple[np.ndarray, dict[str, Any]] | None,
    ) -> tuple[np.ndarray, dict[str, Any]] | None:
        paths = self._slot_paths(root, request)
        if paths is None:
            return None

        input_path, raw_path, record_path = paths
        remote_artifact_exists = raw_path.exists() or record_path.exists()
        if input_path.exists() and not input_path.is_file():
            raise RuntimeError("cached input path is not a regular file")
        if input_path.is_file():
            try:
                cached_input = np.asarray(np.load(input_path, allow_pickle=False))
            except (OSError, ValueError, EOFError):
                _write_npy_atomic(input_path, request.matrix)
                self.repaired_input_artifacts += 1
            else:
                if (
                    _sha256_raw_array(cached_input) != expected_hash
                    or not np.array_equal(cached_input, request.matrix)
                ):
                    raise RuntimeError(
                        "cached input matrix differs from current preflight"
                    )
        elif remote_artifact_exists:
            _write_npy_atomic(input_path, request.matrix)
            self.repaired_input_artifacts += 1

        if not remote_artifact_exists:
            return None
        if checkpoint_proof is None:
            raise RuntimeError(
                "remote sampler evidence has no readable SDK checkpoint proof; "
                "refusing ambiguous resubmission"
            )
        checkpoint_raw, checkpoint_backend = checkpoint_proof
        repair_raw = False
        raw: np.ndarray
        if raw_path.exists() and not raw_path.is_file():
            raise RuntimeError("cached raw-task path is not a regular file")
        if raw_path.is_file():
            try:
                raw_payload = _load_npz_arrays(raw_path)
                if set(raw_payload) != {"raw", "packed_matrix"}:
                    raise ValueError("unexpected raw-task schema")
                if not np.array_equal(raw_payload["packed_matrix"], request.matrix):
                    raise RuntimeError(
                        "cached raw-task packed matrix differs from preflight"
                    )
                raw = normalize_spin_result(
                    raw_payload["raw"], request.matrix.shape[0]
                )
            except (OSError, ValueError, EOFError):
                repair_raw = True
                raw = checkpoint_raw
        else:
            repair_raw = True
            raw = checkpoint_raw
        if not np.array_equal(raw, checkpoint_raw):
            raise RuntimeError("cached raw-task result differs from SDK checkpoint")
        if repair_raw:
            _write_npz_atomic(
                raw_path, raw=checkpoint_raw, packed_matrix=request.matrix
            )
            self.repaired_raw_artifacts += 1
            raw = checkpoint_raw
        if not record_path.exists():
            return raw, checkpoint_backend
        record = _read_json(record_path)
        raw_hash = _sha256_raw_array(raw)
        if (
            record.get("task_name") != request.task_name
            or record.get("packed_matrix_sha256") != expected_hash
            or record.get("raw_result_sha256") != raw_hash
            or record.get("returned_shape") != list(raw.shape)
        ):
            raise RuntimeError("cached task record is inconsistent with raw evidence")
        backend_record = record.get("backend_record")
        if not isinstance(backend_record, dict):
            raise RuntimeError("cached task lacks real-backend evidence")
        if (
            backend_record.get("source") != "kaiwu.cim.CIMOptimizer.solve"
            or backend_record.get("task_name") != request.task_name
            or backend_record.get("matrix_sha256") != expected_hash
            or backend_record.get("result_sha256") != raw_hash
            or backend_record.get("checkpoint_result_files")
            != checkpoint_backend.get("checkpoint_result_files")
        ):
            raise RuntimeError("cached backend record differs from task evidence")
        return raw, dict(backend_record)

    def solve(self, request: CIMRequest) -> np.ndarray:
        if self.cursor >= len(self.expected_task_names):
            raise RuntimeError("sampler attempted more tasks than the reviewed preflight")
        expected_name = self.expected_task_names[self.cursor]
        expected_hash = self.expected_packed_hashes[self.cursor]
        actual_hash = _sha256_raw_array(request.matrix)
        # This check runs before local cache lookup and before the real SDK method.
        if request.task_name != expected_name or actual_hash != expected_hash:
            raise RuntimeError(
                "runtime task name or packed matrix differs from preflight before submission"
            )

        intent = self._load_intent(request, expected_hash)
        recorded_backend = None
        if intent is not None and intent.get("status") in {
            "sdk_checkpoint_verified",
            "adopted_sdk_checkpoint",
        }:
            value = intent.get("backend_record")
            if not isinstance(value, dict):
                raise RuntimeError("verified submission journal lacks backend evidence")
            recorded_backend = value
        checkpoint_proof = self._load_sdk_checkpoint_proof(
            request, expected_hash, recorded_backend
        )
        complete: list[tuple[np.ndarray, dict[str, Any]]] = []
        for root in self.prior_evidence_dirs:
            cached = self._validate_cached_slot(
                root, request, expected_hash, checkpoint_proof
            )
            if cached is not None:
                complete.append(cached)
        if complete:
            hashes = {_sha256_raw_array(raw) for raw, _ in complete}
            if len(hashes) != 1:
                raise RuntimeError("multiple recovery attempts disagree on raw CIM result")
            raw, backend_record = complete[0]
            if checkpoint_proof is None or not np.array_equal(
                checkpoint_proof[0], raw
            ):
                raise RuntimeError("cached result lacks matching SDK checkpoint proof")
            self._write_verified_intent(
                request,
                expected_hash,
                raw,
                backend_record,
                adopted=intent is None,
            )
            self.backend.solve_records.append(dict(backend_record))
            self.artifact_cache_hits += 1
            self.sdk_checkpoint_recoveries += 1
            self.cursor += 1
            return raw.copy()

        if checkpoint_proof is not None:
            raw, backend_record = checkpoint_proof
            self._write_verified_intent(
                request,
                expected_hash,
                raw,
                backend_record,
                adopted=intent is None,
            )
            self.backend.solve_records.append(dict(backend_record))
            self.artifact_cache_hits += 1
            self.sdk_checkpoint_recoveries += 1
            self.cursor += 1
            return raw.copy()

        if intent is not None:
            raise RuntimeError(
                "ambiguous prior submission intent has no readable SDK checkpoint "
                "result; refusing to resubmit this deterministic task"
            )

        _write_json(
            self._intent_path(request),
            {
                **self._intent_contract(request, expected_hash),
                "status": "submit_intent",
            },
        )
        self.submission_intents_written += 1
        self.sdk_calls += 1
        raw = normalize_spin_result(self._real_solve(request), request.matrix.shape[0])
        if not self.backend.solve_records:
            raise RuntimeError("SDK returned without a backend audit record")
        recorded_backend = dict(self.backend.solve_records[-1])
        checkpoint_proof = self._load_sdk_checkpoint_proof(
            request, expected_hash, recorded_backend
        )
        if checkpoint_proof is None:
            raise RuntimeError(
                "SDK returned without durable checkpoint proof; submission is "
                "ambiguous and must not be retried automatically"
            )
        checkpoint_raw, checkpoint_backend = checkpoint_proof
        if not np.array_equal(checkpoint_raw, raw):
            raise RuntimeError("SDK return differs from its checkpoint result")
        self._write_verified_intent(
            request,
            expected_hash,
            raw,
            checkpoint_backend,
            adopted=False,
        )
        self.cursor += 1
        return raw

    def finish(self) -> dict[str, int]:
        if self.cursor != len(self.expected_task_names):
            raise RuntimeError("sampler completed without consuming every planned task slot")
        return {
            "planned_task_slots": len(self.expected_task_names),
            "artifact_cache_hits": self.artifact_cache_hits,
            "sdk_calls": self.sdk_calls,
            "sdk_checkpoint_recoveries": self.sdk_checkpoint_recoveries,
            "repaired_input_artifacts": self.repaired_input_artifacts,
            "repaired_raw_artifacts": self.repaired_raw_artifacts,
            "submission_intents_written": self.submission_intents_written,
        }


def _find_beside_checkpoint(checkpoint: Path, filename: str) -> Path | None:
    """Find a training artifact for either ``model.pt`` or ``checkpoints/*.pt``."""

    candidates = (checkpoint.parent / filename, checkpoint.parent.parent / filename)
    return next((path for path in candidates if path.is_file()), None)


def _load_training_manifest(
    checkpoint: Path, explicit: Path | None
) -> tuple[Path, dict[str, Any]]:
    path = explicit or _find_beside_checkpoint(checkpoint, "run_manifest.json")
    if path is None or not path.is_file():
        raise ValueError(
            "formal inference requires the immutable training run_manifest.json"
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("training manifest must contain one JSON object")
    return path.resolve(), manifest


def _resolve_sampler_configuration(
    args: argparse.Namespace, manifest: dict[str, Any]
) -> dict[str, Any]:
    saved = manifest.get("sampler")
    if not isinstance(saved, dict):
        raise ValueError("training manifest omits sampler configuration")
    required = {
        "implementation": "synchronized-multi-reference",
        "quantization_scale": 48.0,
        "reference_spins": 8,
        "max_physical_spins": 1000,
        "requested_device_profile": "spqc-1000",
        "task_mode": "sampling",
        "canonicalize_gauge": True,
    }
    for key, expected in required.items():
        if key not in saved or saved[key] != expected:
            raise ValueError(
                f"formal inference manifest requires sampler {key}={expected!r}; "
                f"found {saved.get(key)!r}"
            )
    scale_semantics = saved.get("quantization_scale_semantics")
    if scale_semantics not in {None, "adaptive-under-fixed-ceiling"}:
        raise ValueError(
            "formal inference manifest has an unknown quantization-scale "
            f"semantics: {scale_semantics!r}"
        )

    cli_overrides = {
        "onehot_penalty": args.onehot_penalty,
        "reference_spins": args.reference_spins,
        "synchronization_penalty": args.synchronization_penalty,
        "quantization_scale": args.quantization_scale,
        "max_physical_spins": args.max_physical_spins,
    }
    for key, requested in cli_overrides.items():
        if requested is not None and requested != saved[key]:
            raise ValueError(
                f"CLI {key.replace('_', '-')}={requested!r} conflicts with "
                f"the frozen manifest value {saved[key]!r}"
            )
    onehot_penalty = float(saved["onehot_penalty"])
    reference_spins = int(saved["reference_spins"])
    synchronization_penalty = float(saved["synchronization_penalty"])
    quantization_scale = float(saved["quantization_scale"])
    max_physical_spins = int(saved["max_physical_spins"])
    if onehot_penalty <= 0 or not np.isfinite(onehot_penalty):
        raise ValueError("onehot penalty must be finite and positive")
    ceiling_onehot_integer_level = int(
        np.rint(-onehot_penalty * quantization_scale / 4.0)
    )
    if not -128 <= ceiling_onehot_integer_level <= -1:
        raise ValueError(
            "manifest-bound one-hot integer edge at the quantization ceiling "
            "must be in signed int8 negative range [-128,-1]"
        )
    if (
        "requested_onehot_integer_level" in saved
        and saved["requested_onehot_integer_level"] is not None
    ):
        requested_level = saved["requested_onehot_integer_level"]
        if requested_level is not None and (
            isinstance(requested_level, bool)
            or not isinstance(requested_level, (int, np.integer))
            or int(requested_level) != ceiling_onehot_integer_level
        ):
            raise ValueError(
                "manifest requested one-hot integer level differs from the "
                "penalty/scale-derived level"
            )
    if reference_spins != 8 or 81 * 9 + reference_spins > max_physical_spins:
        raise ValueError("formal inference requires exactly 8 reference spins")
    if synchronization_penalty <= 0 or not np.isfinite(synchronization_penalty):
        raise ValueError("synchronization penalty must be finite and positive")
    ceiling_sync_integer_level = int(
        np.rint(synchronization_penalty * quantization_scale / 2.0)
    )
    if ceiling_sync_integer_level != 127:
        raise ValueError(
            "formal inference synchronization integer edge is not 127 at "
            "the quantization ceiling"
        )
    return {
        "implementation": "synchronized-multi-reference",
        "onehot_penalty": onehot_penalty,
        "requested_onehot_integer_level": ceiling_onehot_integer_level,
        "reference_spins": reference_spins,
        "synchronization_penalty": synchronization_penalty,
        "quantization_scale": quantization_scale,
        "quantization_scale_semantics": (
            "adaptive-under-fixed-ceiling"
            if scale_semantics is not None
            else "legacy-fixed-scale-compatible-ceiling"
        ),
        "max_physical_spins": max_physical_spins,
        "requested_device_profile": str(saved["requested_device_profile"]),
        "task_mode": str(saved["task_mode"]),
        "canonicalize_gauge": bool(saved["canonicalize_gauge"]),
        "unary_scale": 0.0,
        "pairwise_scale": 0.0,
        "sample_number": int(args.sample_number),
        "candidate_policy": "blockwise_map",
    }


def _resolve_inference_quantization_gates(
    args: argparse.Namespace, checkpoint_config: dict[str, Any]
) -> dict[str, Any]:
    """Resolve diagnostic-only relaxations of the frozen quantization gates."""

    manifest_maximum = float(checkpoint_config["maximum_nonzero_to_zero_rate"])
    manifest_minimum = float(
        checkpoint_config[
            "minimum_cross_variable_logical_edge_survival_rate"
        ]
    )
    if not 0.0 <= manifest_maximum <= 1.0:
        raise ValueError("checkpoint maximum nonzero-to-zero rate is outside [0,1]")
    if not 0.0 <= manifest_minimum <= 1.0:
        raise ValueError("checkpoint minimum learned-K survival is outside [0,1]")

    maximum_override = args.maximum_nonzero_to_zero_rate
    minimum_override = args.minimum_learned_k_survival_rate
    override_requested = maximum_override is not None or minimum_override is not None
    if override_requested and args.evaluation_scope != _TRAINING_POSITIVE_SCOPE:
        raise ValueError(
            "quantization-gate overrides are allowed only for the explicit "
            "training-positive in-sample diagnostic"
        )

    actual_maximum = (
        manifest_maximum if maximum_override is None else float(maximum_override)
    )
    actual_minimum = (
        manifest_minimum if minimum_override is None else float(minimum_override)
    )
    if not 0.0 <= actual_maximum <= 1.0:
        raise ValueError("maximum nonzero-to-zero rate must be in [0,1]")
    if not 0.0 <= actual_minimum <= 1.0:
        raise ValueError("minimum learned-K survival rate must be in [0,1]")
    if actual_maximum < manifest_maximum:
        raise ValueError(
            "diagnostic maximum nonzero-to-zero rate may only relax upward"
        )
    if actual_minimum > manifest_minimum:
        raise ValueError(
            "diagnostic minimum learned-K survival rate may only relax downward"
        )

    relaxed = (
        actual_maximum > manifest_maximum or actual_minimum < manifest_minimum
    )
    return {
        "scope": "training-positive-in-sample-diagnostic-only",
        "cli_override_requested": override_requested,
        "manifest_maximum_nonzero_to_zero_rate": manifest_maximum,
        "manifest_minimum_learned_k_survival_rate": manifest_minimum,
        "actual_maximum_nonzero_to_zero_rate": actual_maximum,
        "actual_minimum_learned_k_survival_rate": actual_minimum,
        "relaxed": relaxed,
    }


def _training_root(checkpoint: Path) -> Path:
    return (
        checkpoint.parent.parent
        if checkpoint.parent.name == "checkpoints"
        else checkpoint.parent
    )


def _load_safe_checkpoint(path: Path, *, role: str) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"{role} is unavailable: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"{role} cannot be loaded safely: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{role} must contain a mapping: {path}")
    return payload


def _validate_complete_selection_binding(
    *,
    checkpoint: Path,
    payload: dict[str, Any],
    run_root: Path,
    manifest: dict[str, Any],
    checkpoint_sha: str,
    parameter_sha: str,
) -> dict[str, Any]:
    """Verify a development-selected model from a fully completed run."""

    status = _COMPLETE_SELECTION_STATUS
    if checkpoint.name != "selected_model.pt" or payload.get("status") != status:
        raise ValueError("selected continuation model has an invalid name or status")
    paths = {
        "model_sidecar": run_root / "selected_model.sha256",
        "selection": run_root / "continuation_selection.json",
        "selection_sidecar": run_root / "continuation_selection.sha256",
        "finalization": run_root / "continuation_finalization.json",
        "finalization_sidecar": run_root / "continuation_finalization.sha256",
    }
    for role, path in paths.items():
        if not path.is_file():
            raise ValueError(f"selected continuation model lacks {role}: {path}")
    if paths["model_sidecar"].read_text(encoding="utf-8").strip().split() != [
        checkpoint_sha,
        "selected_model.pt",
    ]:
        raise ValueError("selected_model.sha256 does not bind selected_model.pt")
    selection_sha = _sha256_file(paths["selection"])
    if paths["selection_sidecar"].read_text(encoding="utf-8").strip().split() != [
        selection_sha,
        "continuation_selection.json",
    ]:
        raise ValueError("continuation_selection.sha256 is invalid")
    finalization_sha = _sha256_file(paths["finalization"])
    if paths["finalization_sidecar"].read_text(encoding="utf-8").strip().split() != [
        finalization_sha,
        "continuation_finalization.json",
    ]:
        raise ValueError("continuation_finalization.sha256 is invalid")
    selection = _read_json(paths["selection"])
    finalization = _read_json(paths["finalization"])
    embedded = payload.get("selection")
    if not isinstance(embedded, dict):
        raise ValueError("selected model omits embedded selection provenance")
    run_id = manifest.get("run_id")
    selected_step = int(payload.get("step", -2))
    required_embedded = {
        "status": status,
        "run_id": run_id,
        "source_run_complete": True,
        "source_run_accepted_steps": 10,
        "selected_step": selected_step,
        "selection_policy": (
            "maximum held-out conditional top-1 accuracy; then minimum NLL; "
            "then maximum mean true-vs-best-alternative margin; then earliest step"
        ),
        "development_data_sha256": _COMPLETE_SELECTION_DATA_SHA256,
        "development_indices_sha256": _COMPLETE_SELECTION_INDICES_SHA256,
        "development_spec_sha256": _COMPLETE_SELECTION_SPEC_SHA256,
        "minimum_accuracy": 0.5,
        "minimum_mean_margin": 0.0,
        "readiness_gate_passed": True,
    }
    for key, expected in required_embedded.items():
        if embedded.get(key) != expected or selection.get(key) != expected:
            raise ValueError(f"selected checkpoint provenance mismatch for {key}")
    selected_record = selection.get("selected_checkpoint")
    selected_model_record = selection.get("selected_model")
    if not isinstance(selected_record, dict) or not isinstance(selected_model_record, dict):
        raise ValueError("selection document omits selected checkpoint/model records")
    if (
        int(selected_record.get("step", -2)) != selected_step
        or selected_record.get("sha256")
        != embedded.get("selected_source_checkpoint_sha256")
        or selected_record.get("parameter_sha256")
        != embedded.get("selected_source_parameter_sha256")
        or selected_model_record.get("sha256") != checkpoint_sha
        or selected_model_record.get("parameter_sha256") != parameter_sha
    ):
        raise ValueError("selection records do not bind the supplied selected model")
    source_path = Path(str(embedded.get("selected_source_checkpoint", ""))).resolve()
    expected_source = (
        run_root / "checkpoints" / ("initial.pt" if selected_step == -1 else f"step_{selected_step:04d}.pt")
    ).resolve()
    if (
        source_path != expected_source
        or not source_path.is_file()
        or _sha256_file(source_path) != embedded.get("selected_source_checkpoint_sha256")
    ):
        raise ValueError("selected source checkpoint path/hash mismatch")
    source_payload = _load_safe_checkpoint(source_path, role="selected source checkpoint")
    if (
        _sha256_model_parameters(source_payload) != parameter_sha
        or not torch.equal(source_payload["K"], payload["K"])
        or not torch.equal(source_payload["B"], payload["B"])
        or source_payload.get("history") != payload.get("history")
        or source_payload.get("config") != payload.get("config")
        or source_payload.get("metadata") != payload.get("metadata")
    ):
        raise ValueError("selected model differs from its source checkpoint")
    required_finalization = {
        "status": status,
        "run_id": run_id,
        "planned_steps": 10,
        "accepted_steps": 10,
        "last_accepted_step": 9,
        "remote_tasks_used": 240,
    }
    for key, expected in required_finalization.items():
        if finalization.get(key) != expected:
            raise ValueError(f"continuation finalization mismatch for {key}")
    artifacts = finalization.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("continuation finalization omits artifact bindings")
    expected_artifacts = {
        "selected_model.pt": checkpoint_sha,
        "continuation_selection.json": selection_sha,
        "model.pt": _sha256_file(run_root / "model.pt"),
        "metrics.json": _sha256_file(run_root / "metrics.json"),
    }
    for name, expected_sha in expected_artifacts.items():
        if artifacts.get(name, {}).get("sha256") != expected_sha:
            raise ValueError(f"continuation finalization does not bind {name}")
    development = finalization.get("development_selection")
    if (
        not isinstance(development, dict)
        or development.get("selected_step") != selected_step
        or development.get("readiness_gate_passed") is not True
        or development.get("selection_sha256") != selection_sha
    ):
        raise ValueError("continuation finalization selection binding is invalid")
    source_hashes = finalization.get("source_evidence_sha256")
    if not isinstance(source_hashes, dict):
        raise ValueError("continuation finalization omits source evidence")
    source_paths = {
        "run_manifest.json": run_root / "run_manifest.json",
        "progress.json": run_root / "progress.json",
        "metrics.json": run_root / "metrics.json",
        "model.pt": run_root / "model.pt",
        "checkpoints/initial.pt": run_root / "checkpoints" / "initial.pt",
        "checkpoints/latest.pt": run_root / "checkpoints" / "latest.pt",
        "checkpoints/step_0009.pt": run_root / "checkpoints" / "step_0009.pt",
    }
    for name, path in source_paths.items():
        if not path.is_file() or source_hashes.get(name) != _sha256_file(path):
            raise ValueError(f"continuation source evidence changed for {name}")
    if finalization.get("verified_source_sha256") != manifest.get("source_sha256"):
        raise ValueError("continuation frozen-source hash set differs from manifest")
    for path_text, expected_hash in finalization["verified_source_sha256"].items():
        source_path = Path(path_text)
        if not source_path.is_file() or _sha256_file(source_path) != expected_hash:
            raise ValueError(f"frozen continuation source hash changed: {source_path}")
    if embedded.get("training_evidence_statement_sha256") != finalization.get(
        "evidence_statement_sha256"
    ):
        raise ValueError("selected model training-evidence hash mismatch")
    return {
        "mode": "complete_run_frozen_development_selection",
        "selected_step": selected_step,
        "source_run_accepted_steps": 10,
        "source_run_last_accepted_step": 9,
        "selection": str(paths["selection"].resolve()),
        "selection_sha256": selection_sha,
        "finalization": str(paths["finalization"].resolve()),
        "finalization_sha256": finalization_sha,
        "evidence_statement_sha256": finalization["evidence_statement_sha256"],
    }


def _validate_regularization_provenance(
    *,
    checkpoint_config: dict[str, Any],
    metadata: dict[str, Any],
    manifest: dict[str, Any],
    initialization: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Bind continuation regularization to config, metadata, and manifest."""

    regularization = manifest.get("regularization")
    requires_record = (
        initialization is not None
        or "nonpeer_l1" in checkpoint_config
        or "nonpeer_l1_mode" in checkpoint_config
    )
    if regularization is None and not requires_record:
        return None  # Legacy from-zero checkpoints predate this evidence block.
    if not isinstance(regularization, dict):
        raise ValueError("training manifest omits regularization provenance")
    if metadata.get("regularization") != regularization:
        raise ValueError("checkpoint metadata regularization differs from manifest")

    nonpeer_l1 = checkpoint_config.get("nonpeer_l1")
    nonpeer_mode = checkpoint_config.get("nonpeer_l1_mode")
    if nonpeer_l1 != manifest.get("training_config", {}).get("nonpeer_l1"):
        raise ValueError("checkpoint/manifest training config mismatch for nonpeer_l1")
    if nonpeer_mode != manifest.get("training_config", {}).get("nonpeer_l1_mode"):
        raise ValueError(
            "checkpoint/manifest training config mismatch for nonpeer_l1_mode"
        )
    if regularization.get("nonpeer_l1") != nonpeer_l1:
        raise ValueError("regularization nonpeer_l1 differs from training config")
    if regularization.get("nonpeer_l1_mode") != nonpeer_mode:
        raise ValueError("regularization nonpeer_l1_mode differs from training config")
    if nonpeer_mode not in {"elementwise", "table-group"}:
        raise ValueError("unsupported nonpeer_l1_mode in training provenance")
    try:
        strength = float(nonpeer_l1)
        learning_rate = float(checkpoint_config["learning_rate"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid nonpeer regularization hyperparameters") from exc
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("nonpeer_l1 must be finite and nonnegative")
    expected_threshold = strength * learning_rate
    observed_threshold = regularization.get(
        "nonpeer_l1_soft_threshold_per_accepted_update"
    )
    if not isinstance(observed_threshold, (int, float)) or not np.isclose(
        float(observed_threshold), expected_threshold, rtol=0.0, atol=1e-15
    ):
        raise ValueError("regularization soft threshold differs from lr*nonpeer_l1")
    if regularization.get("smooth_l2_on_K_and_B") != checkpoint_config.get("l2"):
        raise ValueError("regularization L2 differs from training config")

    if initialization is not None and initialization.get("mode") == (
        "finalized-parent-K-B-only"
    ):
        if regularization.get("warm_start_initial_nonpeer_soft_threshold") != (
            initialization.get("initial_nonpeer_soft_threshold")
        ):
            raise ValueError("warm-start initial threshold provenance mismatch")
        if regularization.get("warm_start_initial_nonpeer_proximal_mode") != (
            initialization.get("initial_nonpeer_proximal_mode")
        ):
            raise ValueError("warm-start initial proximal-mode provenance mismatch")
    return regularization


def _validate_initialization_provenance(
    *,
    run_root: Path,
    payload: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Any] | None:
    """Verify exact-zero or finalized-parent initialization and its hash chain."""

    manifest_initialization = manifest.get("initialization")
    checkpoint_initialization = payload.get("initialization")
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint metadata is missing")
    if manifest_initialization is None and checkpoint_initialization is None:
        return None  # Legacy finalized runs did not record this block.
    if not isinstance(manifest_initialization, dict):
        raise ValueError("training manifest initialization is missing or invalid")
    if checkpoint_initialization != manifest_initialization:
        raise ValueError("checkpoint initialization differs from manifest")
    if metadata.get("initialization") != manifest_initialization:
        raise ValueError("checkpoint metadata initialization differs from manifest")

    initial_path = run_root / "checkpoints" / "initial.pt"
    initial = _load_safe_checkpoint(initial_path, role="child initial checkpoint")
    if initial.get("initialization") != manifest_initialization:
        raise ValueError("child initial checkpoint initialization differs from manifest")
    if (
        int(initial.get("step", -2)) != -1
        or initial.get("history") != []
        or int(initial.get("remote_tasks_used", -1)) != 0
    ):
        raise ValueError("child initial checkpoint is not a fresh child state")
    optimizer = initial.get("optimizer")
    if not isinstance(optimizer, dict) or optimizer.get("state") != {}:
        raise ValueError("child initial optimizer was not reset")
    child_initial_sha = _sha256_model_parameters(initial)

    mode = manifest_initialization.get("mode")
    if mode == "exact-zero":
        if manifest_initialization.get("optimizer_reset") is not True:
            raise ValueError("exact-zero initialization does not reset optimizer")
        if bool(torch.count_nonzero(initial["K"])) or bool(
            torch.count_nonzero(initial["B"])
        ):
            raise ValueError("run labeled exact-zero has nonzero initial K/B")
        if metadata.get("provenance") != "real-Kaiwu-CIM-only-from-zero":
            raise ValueError("exact-zero run metadata provenance is mislabeled")
        if manifest.get("model", {}).get("initialization") != "exactly zero K and B":
            raise ValueError("exact-zero model initialization description is mislabeled")
        return manifest_initialization
    if mode != "finalized-parent-K-B-only":
        raise ValueError(f"unsupported training initialization mode: {mode!r}")

    required_flags = {
        "loaded_tensors": ["K", "B"],
        "optimizer_state_loaded": False,
        "optimizer_reset": True,
        "rng_reset_to_child_seed": True,
        "history_reset": True,
        "step_reset_to": -1,
        "remote_tasks_reset_to": 0,
    }
    for key, expected in required_flags.items():
        if manifest_initialization.get(key) != expected:
            raise ValueError(f"warm-start initialization mismatch for {key}")
    if metadata.get("provenance") != (
        "real-Kaiwu-CIM-warm-start-finalized-parent-K-B-only"
    ):
        raise ValueError("warm-start run metadata provenance is mislabeled as from-zero")
    if manifest.get("model", {}).get("initialization") != (
        "K/B-only from finalized parent; fresh optimizer and child state"
    ):
        raise ValueError("warm-start model initialization description is mislabeled")
    if manifest_initialization.get("child_initial_model_parameter_sha256") != (
        child_initial_sha
    ):
        raise ValueError("child initial K/B parameter hash mismatch")

    path_fields = {
        "parent_checkpoint_path": "parent checkpoint",
        "parent_manifest_path": "parent manifest",
        "parent_finalization_path": "parent finalization",
    }
    paths: dict[str, Path] = {}
    for field, role in path_fields.items():
        raw = manifest_initialization.get(field)
        if not isinstance(raw, str) or not raw:
            raise ValueError(f"warm-start initialization omits {field}")
        paths[field] = Path(raw).resolve()
        if not paths[field].is_file():
            raise ValueError(f"{role} is unavailable: {paths[field]}")
    parent_checkpoint = paths["parent_checkpoint_path"]
    parent_manifest_path = paths["parent_manifest_path"]
    parent_finalization_path = paths["parent_finalization_path"]
    parent_root = parent_checkpoint.parent
    if (
        parent_manifest_path.parent != parent_root
        or parent_finalization_path.parent != parent_root
        or parent_root == run_root.resolve()
    ):
        raise ValueError("warm-start parent artifacts do not share a distinct run root")

    file_hash_fields = {
        parent_checkpoint: "parent_checkpoint_sha256",
        parent_manifest_path: "parent_manifest_sha256",
        parent_finalization_path: "parent_finalization_sha256",
    }
    for path, field in file_hash_fields.items():
        if _sha256_file(path) != manifest_initialization.get(field):
            raise ValueError(f"warm-start parent hash mismatch for {field}")
    sidecar_path = parent_finalization_path.with_name("finalization.sha256")
    if not sidecar_path.is_file() or _sha256_file(sidecar_path) != (
        manifest_initialization.get("parent_finalization_sidecar_sha256")
    ):
        raise ValueError("warm-start parent finalization sidecar hash mismatch")
    finalization_sha = _sha256_file(parent_finalization_path)
    if sidecar_path.read_text(encoding="utf-8").strip().split() != [
        finalization_sha,
        "finalization.json",
    ]:
        raise ValueError("warm-start parent finalization sidecar is invalid")

    parent_payload = _load_safe_checkpoint(
        parent_checkpoint, role="warm-start parent checkpoint"
    )
    parent_parameter_sha = _sha256_model_parameters(parent_payload)
    if parent_parameter_sha != manifest_initialization.get(
        "parent_model_parameter_sha256"
    ):
        raise ValueError("warm-start parent K/B parameter hash mismatch")
    parent_manifest = json.loads(parent_manifest_path.read_text(encoding="utf-8"))
    parent_finalization = json.loads(
        parent_finalization_path.read_text(encoding="utf-8")
    )
    parent_run_id = manifest_initialization.get("parent_run_id")
    if (
        not isinstance(parent_manifest, dict)
        or not isinstance(parent_finalization, dict)
        or parent_manifest.get("run_id") != parent_run_id
        or parent_finalization.get("run_id") != parent_run_id
        or parent_payload.get("metadata", {}).get("run_id") != parent_run_id
    ):
        raise ValueError("warm-start parent run identity mismatch")
    if parent_finalization.get("status") != manifest_initialization.get(
        "parent_status"
    ):
        raise ValueError("warm-start parent terminal status mismatch")
    if parent_finalization.get("accepted_steps") != manifest_initialization.get(
        "parent_accepted_steps"
    ) or parent_finalization.get("last_accepted_step") != (
        manifest_initialization.get("parent_last_accepted_step")
    ):
        raise ValueError("warm-start parent accepted-step provenance mismatch")
    if parent_finalization.get("evidence_statement_sha256") != (
        manifest_initialization.get("parent_evidence_statement_sha256")
    ):
        raise ValueError("warm-start parent evidence-statement hash mismatch")
    if parent_finalization.get("artifacts", {}).get("model.pt", {}).get(
        "sha256"
    ) != manifest_initialization.get("parent_checkpoint_sha256"):
        raise ValueError("warm-start parent finalization does not bind model.pt")
    source_hashes = parent_finalization.get("source_evidence_sha256", {})
    if (
        source_hashes.get("run_manifest.json")
        != manifest_initialization.get("parent_manifest_sha256")
        or source_hashes.get("accepted_model_parameter_sha256")
        != manifest_initialization.get("parent_model_parameter_sha256")
    ):
        raise ValueError("warm-start parent finalization source chain mismatch")
    return manifest_initialization


def _validate_checkpoint_and_training_provenance(
    *,
    checkpoint: Path,
    payload: dict[str, Any],
    manifest_path: Path,
    manifest: dict[str, Any],
    training_subset_path: Path,
) -> dict[str, Any]:
    """Fail closed unless checkpoint, manifest, subset, and terminal state agree."""

    checkpoint = checkpoint.resolve()
    training_subset_path = training_subset_path.resolve()
    run_root = _training_root(checkpoint)
    run_id = manifest.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("training manifest omits run_id")
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("run_id") != run_id:
        raise ValueError("checkpoint run_id does not match the training manifest")
    recorded_manifest = metadata.get("manifest")
    if not isinstance(recorded_manifest, str) or Path(recorded_manifest).resolve() != manifest_path:
        raise ValueError("checkpoint is not bound to the supplied training manifest")
    if payload.get("K") is None or payload.get("B") is None:
        raise ValueError("checkpoint omits learned K/B parameters")
    if tuple(payload["K"].shape) != (3240, 9, 9) or tuple(payload["B"].shape) != (81, 9):
        raise ValueError("checkpoint K/B dimensions are not the 9x9 CRAM model")

    saved_sampler = manifest.get("sampler")
    checkpoint_sampler = metadata.get("sampler")
    if checkpoint_sampler != saved_sampler:
        migrated_sampler = (
            dict(saved_sampler) if isinstance(saved_sampler, dict) else None
        )
        migrated_semantics = (
            migrated_sampler.pop("quantization_scale_semantics", None)
            if migrated_sampler is not None
            else None
        )
        scale_migrations = [
            item
            for item in manifest.get("policy_migrations", [])
            if isinstance(item, dict)
            and item.get("type")
            == "pre-submit-overflow-to-zero-preserving-ceiling"
        ]
        migration_bound = False
        for item in scale_migrations:
            authorization_path = Path(
                str(item.get("authorization_path", ""))
            )
            if (
                authorization_path.is_file()
                and item.get("authorization_sha256")
                == _sha256_file(authorization_path)
            ):
                migration_bound = True
                break
        if not (
            migrated_sampler == checkpoint_sampler
            and migrated_semantics == "adaptive-under-fixed-ceiling"
            and migration_bound
        ):
            raise ValueError(
                "checkpoint sampler metadata differs from the manifest"
            )
    checkpoint_config = payload.get("config")
    manifest_config = manifest.get("training_config")
    if not isinstance(checkpoint_config, dict) or not isinstance(manifest_config, dict):
        raise ValueError("checkpoint or manifest omits training configuration")
    direct_keys = (
        "steps",
        "perturbations_per_step",
        "hardware_repeats_per_perturbation",
        "temperature",
        "learning_rate",
        "l2",
        "gradient_clip",
        "parameter_clip",
        "seed",
        "minimum_onehot_valid_rate",
        "minimum_block_onehot_valid_rate",
        "minimum_reference_alignment_rate",
        "minimum_block_reference_alignment_rate",
        "minimum_negative_samples",
        "minimum_valid_samples_per_perturbation_cluster",
        "maximum_nonzero_to_zero_rate",
        "quantization_warmup_steps",
        "nonpeer_l1",
        "nonpeer_l1_mode",
    )
    for key in direct_keys:
        if checkpoint_config.get(key) != manifest_config.get(key):
            raise ValueError(f"checkpoint/manifest training config mismatch for {key}")
    # This key was added after the first formal runs. Bind it whenever the
    # manifest was created by the newer runner without invalidating legacy
    # evidence that predates the explicit CLI switch.
    if (
        "digit_permutation_augmentation" in manifest_config
        and checkpoint_config.get("digit_permutation_augmentation")
        != manifest_config["digit_permutation_augmentation"]
    ):
        raise ValueError(
            "checkpoint/manifest training config mismatch for "
            "digit_permutation_augmentation"
        )
    candidate_policy = str(manifest_config.get("candidate_policy", "all_returned"))
    if candidate_policy not in {"all_returned", "blockwise_map"}:
        raise ValueError("training manifest has an unknown candidate policy")
    if (
        "candidate_policy" in checkpoint_config
        and checkpoint_config["candidate_policy"] != candidate_policy
    ):
        raise ValueError(
            "checkpoint/manifest training config mismatch for candidate_policy"
        )
    if (
        isinstance(saved_sampler, dict)
        and "candidate_policy" in saved_sampler
        and saved_sampler["candidate_policy"] != candidate_policy
    ):
        raise ValueError("training sampler candidate policy differs from the manifest")
    manifest_negative_phase = manifest.get("negative_phase")
    if isinstance(manifest_negative_phase, dict):
        if manifest_negative_phase.get("candidate_policy") != candidate_policy:
            raise ValueError(
                "training negative-phase candidate policy differs from the manifest"
            )
        if manifest_negative_phase.get(
            "all_onehot_valid_rows_retained_with_multiplicity"
        ) is not (candidate_policy == "all_returned"):
            raise ValueError("training negative-phase row-retention semantics mismatch")
        if manifest_negative_phase.get(
            "one_integer_map_winner_per_perturbation"
        ) is not (candidate_policy == "blockwise_map"):
            raise ValueError("training negative-phase MAP semantics mismatch")
    renamed_keys = {
        "minimum_pair_perturbation_survival_rate": "minimum_pair_survival_rate",
        "minimum_reference_perturbation_survival_rate": "minimum_reference_survival_rate",
        "minimum_cross_variable_logical_edge_survival_rate": (
            "minimum_cross_variable_edge_survival_rate"
        ),
        "minimum_cross_variable_logical_edge_survival_rate_warmup": (
            "minimum_cross_variable_edge_survival_rate_warmup"
        ),
        "minimum_same_variable_onehot_edge_survival_rate": (
            "minimum_onehot_edge_survival_rate"
        ),
        "minimum_reference_sync_coupling_survival_rate": (
            "minimum_reference_sync_survival_rate"
        ),
        "required_quantization_scale": "quantization_scale",
    }
    for checkpoint_key, manifest_key in renamed_keys.items():
        if checkpoint_config.get(checkpoint_key) != manifest_config.get(manifest_key):
            raise ValueError(
                "checkpoint/manifest training config mismatch for "
                f"{checkpoint_key}/{manifest_key}"
            )

    initialization = _validate_initialization_provenance(
        run_root=run_root,
        payload=payload,
        manifest=manifest,
    )
    regularization = _validate_regularization_provenance(
        checkpoint_config=checkpoint_config,
        metadata=metadata,
        manifest=manifest,
        initialization=initialization,
    )

    step = int(payload.get("step", -2))
    history = payload.get("history")
    if not isinstance(history, list) or len(history) != step + 1:
        raise ValueError("checkpoint history length is inconsistent with checkpoint step")
    if [int(record.get("step", -1)) for record in history] != list(range(step + 1)):
        raise ValueError("checkpoint history is not a contiguous accepted-step sequence")
    configured_steps = int(checkpoint_config["steps"])
    if configured_steps != int(manifest_config["steps"]):
        raise ValueError("checkpoint configured step count differs from manifest")
    expected_tasks_per_step = int(manifest["hardware"]["remote_tasks_per_step"])
    migration_steps = {
        int(item["step"])
        for item in manifest.get("policy_migrations", [])
        if isinstance(item, dict)
        and item.get("type")
        == "pre-submit-overflow-to-zero-preserving-ceiling"
        and isinstance(item.get("step"), int)
    }
    first_ceiling_step = min(migration_steps) if migration_steps else None
    quantization_ceiling = float(saved_sampler["quantization_scale"])
    if quantization_ceiling != 48.0:
        raise ValueError("training sampler quantization ceiling is not 48")
    for record in history:
        sampler_evidence = record.get("sampler")
        if not isinstance(sampler_evidence, dict):
            raise ValueError("accepted history omits sampler evidence")
        required_history_sampler = {
            "evidence": "real-cim",
            "hardware_generated": True,
            "candidate_policy": candidate_policy,
            "all_returned_samples_used": candidate_policy == "all_returned",
            "post_cim_gibbs_sweeps": 0,
            "post_cim_local_moves": 0,
            "sudoku_oracle_filtering": False,
            "tasks": expected_tasks_per_step,
            "configured_quantization_scale": 48.0,
        }
        for key, expected in required_history_sampler.items():
            if sampler_evidence.get(key) != expected:
                raise ValueError(
                    f"accepted history sampler evidence mismatch for {key}"
                )
        if candidate_policy == "blockwise_map":
            perturbations = int(manifest_config["perturbations_per_step"])
            if int(record.get("negative_samples", -1)) != perturbations:
                raise ValueError(
                    "accepted blockwise-MAP history does not contain one winner "
                    "per perturbation"
                )
            if int(sampler_evidence.get("retained_states", -1)) != perturbations:
                raise ValueError(
                    "accepted blockwise-MAP sampler evidence has the wrong winner count"
                )
            estimator = sampler_evidence.get("negative_phase_estimator")
            if (
                not isinstance(estimator, dict)
                or estimator.get("policy") != "one-winner-perturb-and-map"
                or estimator.get("one_integer_map_winner_per_perturbation") is not True
                or estimator.get(
                    "all_valid_rows_within_cluster_retained_with_multiplicity"
                ) is not False
            ):
                raise ValueError(
                    "accepted blockwise-MAP history has invalid estimator evidence"
                )
        common_scale = float(
            record.get("common_quantization_scale", float("nan"))
        )
        if (
            not np.isfinite(common_scale)
            or common_scale <= 0.0
            or common_scale > quantization_ceiling
        ):
            raise ValueError(
                "accepted history effective quantization scale is outside "
                "the declared (0,48] ceiling"
            )
        record_policy = record.get("quantization_scale_policy")
        if record_policy is None and common_scale == quantization_ceiling:
            # Compatibility for immutable pre-migration fixture evidence.
            record_policy = "fixed-across-training"
        if record_policy == "fixed-across-training":
            if common_scale != quantization_ceiling:
                raise ValueError(
                    "legacy fixed-scale history does not use scale 48"
                )
            if (
                first_ceiling_step is not None
                and int(record["step"]) >= first_ceiling_step
            ):
                raise ValueError(
                    "post-migration history falsely claims fixed-scale quantization"
                )
        elif record_policy == "adaptive-under-fixed-ceiling":
            if sampler_evidence.get("quantization_scale_policy") not in {
                None,
                "adaptive-under-fixed-ceiling",
            }:
                raise ValueError(
                    "history metric and sampler quantization policies disagree"
                )
        else:
            raise ValueError(
                "accepted history has an unknown quantization-scale policy"
            )
    accepted_remote_tasks = (step + 1) * expected_tasks_per_step
    if int(payload.get("remote_tasks_used", -1)) != accepted_remote_tasks:
        raise ValueError("checkpoint remote-task count does not match accepted history")

    checkpoint_sha = _sha256_file(checkpoint)
    parameter_sha = _sha256_model_parameters(payload)
    terminal: dict[str, Any]
    finalization_binding: dict[str, Any] | None = None
    if payload.get("status") == _COMPLETE_SELECTION_STATUS:
        finalization_binding = _validate_complete_selection_binding(
            checkpoint=checkpoint,
            payload=payload,
            run_root=run_root,
            manifest=manifest,
            checkpoint_sha=checkpoint_sha,
            parameter_sha=parameter_sha,
        )
        terminal = {
            "mode": "complete_run_frozen_development_selection",
            "accepted_steps_in_selected_checkpoint": len(history),
            "configured_steps": configured_steps,
            "source_run_accepted_steps": configured_steps,
            "source_run_last_accepted_step": configured_steps - 1,
            "selected_step": step,
            "rejected_step": None,
            "rejection_record": None,
            "rejection_record_sha256": None,
            "formal_finalization_binding": finalization_binding,
        }
    elif step + 1 == configured_steps:
        terminal = {
            "mode": "configured_steps_complete",
            "accepted_steps": len(history),
            "configured_steps": configured_steps,
            "rejected_step": None,
            "rejection_record": None,
            "rejection_record_sha256": None,
        }
    else:
        latest_checkpoint = run_root / "checkpoints" / "latest.pt"
        if not latest_checkpoint.is_file():
            raise ValueError("early-stop artifact lacks checkpoints/latest.pt")
        latest_checkpoint_sha = _sha256_file(latest_checkpoint)
        progress_path = run_root / "progress.json"
        if not progress_path.is_file():
            raise ValueError("incomplete checkpoint lacks terminal quality-rejection progress")
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        rejected_step = step + 1
        expected_rejection = run_root / "rejected_steps" / f"step_{rejected_step:04d}.json"
        if (
            progress.get("status") != "quality_rejected_before_update"
            or int(progress.get("rejected_step", -1)) != rejected_step
            or bool(progress.get("parameters_updated", True))
            or Path(str(progress.get("rejection_record", ""))).resolve()
            != expected_rejection.resolve()
            or not expected_rejection.is_file()
        ):
            raise ValueError("checkpoint is not an explicit terminal quality-gated early stop")
        rejection = json.loads(expected_rejection.read_text(encoding="utf-8"))
        required_rejection = {
            "status": "quality_rejected_before_update",
            "step": rejected_step,
            "checkpoint_step": step,
            "parameters_updated": False,
            "optimizer_updated": False,
            "latest_checkpoint_advanced": False,
            "quality_retry_allowed": False,
            "latest_checkpoint_sha256": latest_checkpoint_sha,
            "model_parameter_sha256": parameter_sha,
        }
        for key, expected in required_rejection.items():
            if rejection.get(key) != expected:
                raise ValueError(f"terminal rejection evidence mismatch for {key}")
        if int(rejection.get("remote_tasks_used_observed", -1)) != (
            accepted_remote_tasks + expected_tasks_per_step
        ):
            raise ValueError("terminal rejection task count is inconsistent")
        terminal = {
            "mode": "quality_gated_early_stop",
            "accepted_steps": len(history),
            "configured_steps": configured_steps,
            "rejected_step": rejected_step,
            "rejection_reason_type": rejection.get("reason_type"),
            "rejection_reason": rejection.get("reason"),
            "rejection_record": str(expected_rejection.resolve()),
            "rejection_record_sha256": _sha256_file(expected_rejection),
            "parameters_updated_on_rejected_step": False,
            "source_latest_checkpoint": str(latest_checkpoint.resolve()),
            "source_latest_checkpoint_sha256": latest_checkpoint_sha,
        }
        if checkpoint.name == "model.pt" or payload.get("status") is not None:
            if payload.get("status") != "quality_gated_early_stop":
                raise ValueError("formal early-stop model has an invalid terminal status")
            finalization_path = run_root / "finalization.json"
            sidecar_path = run_root / "finalization.sha256"
            if not finalization_path.is_file() or not sidecar_path.is_file():
                raise ValueError("formal early-stop model lacks finalization evidence")
            finalization = json.loads(finalization_path.read_text(encoding="utf-8"))
            finalization_sha = _sha256_file(finalization_path)
            sidecar_parts = sidecar_path.read_text(encoding="utf-8").strip().split()
            if sidecar_parts != [finalization_sha, "finalization.json"]:
                raise ValueError("finalization.sha256 does not bind finalization.json")
            required_finalization = {
                "status": "quality_gated_early_stop",
                "run_id": run_id,
                "planned_steps": configured_steps,
                "accepted_steps": len(history),
                "last_accepted_step": step,
                "rejected_step": rejected_step,
                "parameters_updated_on_rejected_step": False,
                "quality_retry_allowed": False,
                "initialization": initialization,
                "regularization": regularization,
            }
            for key, expected in required_finalization.items():
                if finalization.get(key) != expected:
                    raise ValueError(f"finalization evidence mismatch for {key}")
            artifact_record = finalization.get("artifacts", {}).get("model.pt", {})
            if artifact_record.get("sha256") != checkpoint_sha:
                raise ValueError("finalization does not bind the supplied model.pt")
            source_hashes = finalization.get("source_evidence_sha256", {})
            actual_sources = {
                "run_manifest.json": _sha256_file(manifest_path),
                "progress.json": _sha256_file(progress_path),
                f"rejected_steps/step_{rejected_step:04d}.json": _sha256_file(
                    expected_rejection
                ),
                "latest_checkpoint_sha256": latest_checkpoint_sha,
                "accepted_model_parameter_sha256": parameter_sha,
            }
            for key, expected in actual_sources.items():
                if source_hashes.get(key) != expected:
                    raise ValueError(f"finalization source hash mismatch for {key}")
            verified_source_hashes = finalization.get("verified_source_sha256")
            if verified_source_hashes != manifest.get("source_sha256"):
                raise ValueError("finalization frozen-source hashes differ from manifest")
            for path_text, expected_hash in verified_source_hashes.items():
                source_path = Path(path_text)
                if not source_path.is_file() or _sha256_file(source_path) != expected_hash:
                    raise ValueError(f"frozen training source hash changed: {source_path}")
            embedded = payload.get("finalization")
            if not isinstance(embedded, dict):
                raise ValueError("model.pt omits embedded finalization evidence")
            embedded_expected = {
                "status": "quality_gated_early_stop",
                "planned_steps": configured_steps,
                "accepted_steps": len(history),
                "last_accepted_step": step,
                "rejected_step": rejected_step,
                "parameters_updated_on_rejected_step": False,
                "quality_retry_allowed": False,
                "evidence_statement_sha256": finalization.get(
                    "evidence_statement_sha256"
                ),
                "source_evidence_sha256": source_hashes,
                "initialization": initialization,
                "regularization": regularization,
            }
            for key, expected in embedded_expected.items():
                if embedded.get(key) != expected:
                    raise ValueError(f"model.pt finalization mismatch for {key}")
            if (
                int(payload.get("accepted_remote_tasks", -1)) != accepted_remote_tasks
                or int(payload.get("rejected_step_remote_tasks", -1))
                != expected_tasks_per_step
                or int(payload.get("remote_tasks_used_observed", -1))
                != accepted_remote_tasks + expected_tasks_per_step
            ):
                raise ValueError("model.pt terminal task counts are inconsistent")
            finalization_binding = {
                "finalization": str(finalization_path.resolve()),
                "finalization_sha256": finalization_sha,
                "finalization_sidecar": str(sidecar_path.resolve()),
                "evidence_statement_sha256": finalization[
                    "evidence_statement_sha256"
                ],
            }
            terminal["formal_finalization_binding"] = finalization_binding

    if not training_subset_path.is_file():
        raise ValueError("training subset is required to prove held-out evaluation")
    with np.load(training_subset_path) as subset:
        if "solutions" not in subset or "indices" not in subset:
            raise ValueError("training subset must contain solutions and source indices")
        subset_solutions = np.asarray(subset["solutions"], dtype=np.int64)
        subset_indices = np.asarray(subset["indices"])
    if len(subset_solutions) != int(manifest.get("training_rows", -1)):
        raise ValueError("training subset row count differs from manifest")
    if _sha256_array(subset_solutions) != manifest.get("positive_solutions_sha256"):
        raise ValueError("training subset solution hash differs from manifest")
    if _sha256_array(subset_indices) != manifest.get("subset_indices_sha256"):
        raise ValueError("training subset index hash differs from manifest")

    training_data_path = Path(str(manifest.get("data_path", "")))
    if not training_data_path.is_file():
        raise ValueError("manifest-bound training data file is unavailable")
    if _sha256_file(training_data_path) != manifest.get("data_file_sha256"):
        raise ValueError("manifest-bound training data hash no longer matches")

    return {
        "training_run_id": run_id,
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_parameter_sha256": parameter_sha,
        "training_manifest_sha256": _sha256_file(manifest_path),
        "training_subset_sha256": _sha256_file(training_subset_path),
        "training_subset_solutions_sha256": _sha256_array(subset_solutions),
        "training_subset_indices_sha256": _sha256_array(subset_indices),
        "training_data_sha256": manifest["data_file_sha256"],
        "finalization_binding": finalization_binding,
        "terminal_training_state": terminal,
        "training_initialization": initialization,
        "training_regularization": regularization,
    }


def _offline_sampler(
    sampler_config: dict[str, Any], evidence_dir: Path, task_prefix: str
) -> MultiReferenceCIMFactorSampler:
    """Construct the compiler object without constructing a remote backend."""

    return MultiReferenceCIMFactorSampler(
        backend=object(),  # _compile_blocks never accesses the backend.
        evidence_dir=evidence_dir,
        task_prefix=task_prefix,
        reference_spins=int(sampler_config["reference_spins"]),
        synchronization_penalty=float(sampler_config["synchronization_penalty"]),
        onehot_penalty=float(sampler_config["onehot_penalty"]),
        unary_scale=0.0,
        pairwise_scale=0.0,
        quantization_scale=float(sampler_config["quantization_scale"]),
        sample_number=int(sampler_config["sample_number"]),
        max_physical_spins=int(sampler_config["max_physical_spins"]),
        requested_device_profile=str(sampler_config["requested_device_profile"]),
        task_mode=str(sampler_config["task_mode"]),
        canonicalize_gauge=bool(sampler_config["canonicalize_gauge"]),
    )


def select_held_out_indices(
    solutions: np.ndarray,
    clue_masks: np.ndarray,
    training_solutions: np.ndarray,
    *,
    count: int,
    minimum_clues: int,
    selection_seed: int,
    requested_indices: list[int] | None = None,
) -> np.ndarray:
    """Select reproducible held-out puzzles before any remote submission."""

    if count < 1:
        raise ValueError("count must be positive")
    training_identities = {board.tobytes() for board in training_solutions}
    clue_eligible = clue_masks.sum(axis=1) >= minimum_clues
    held_out = np.asarray(
        [board.tobytes() not in training_identities for board in solutions],
        dtype=bool,
    )
    eligible = np.flatnonzero(clue_eligible & held_out)
    if requested_indices:
        selected = np.asarray(requested_indices, dtype=np.int64)
        if len(np.unique(selected)) != len(selected):
            raise ValueError("explicit dataset indices must be unique")
        if np.any((selected < 0) | (selected >= len(solutions))):
            raise ValueError("an explicit dataset index is out of range")
        if not np.all(clue_eligible[selected]):
            raise ValueError("an explicit puzzle is below the clue threshold")
        if not np.all(held_out[selected]):
            raise ValueError("an explicit puzzle overlaps the training solutions")
        return selected
    if len(eligible) < count:
        raise ValueError(
            f"only {len(eligible)} held-out puzzles satisfy the clue threshold, "
            f"but {count} were requested"
        )
    order = np.random.default_rng(selection_seed).permutation(eligible)
    return order[:count]


def select_training_positive_indices(
    solutions: np.ndarray,
    clue_masks: np.ndarray,
    training_solutions: np.ndarray,
    training_indices: np.ndarray,
    *,
    minimum_clues: int,
    requested_indices: list[int] | None,
) -> np.ndarray:
    """Validate explicit source rows for a training-positive diagnostic.

    This path is deliberately stricter than held-out selection: it never
    chooses rows implicitly, and it verifies source-index membership together
    with exact solution equality against ``positive_subset.npz``.  The caller
    separately binds the evaluation file hash to the training manifest before
    using the source-file clue masks.
    """

    source_solutions = np.asarray(solutions, dtype=np.int64)
    source_masks = np.asarray(clue_masks, dtype=bool)
    positives = np.asarray(training_solutions, dtype=np.int64)
    source_indices = np.asarray(training_indices, dtype=np.int64).reshape(-1)
    if source_solutions.ndim != 2 or source_solutions.shape[1:] != (N_CELLS,):
        raise ValueError("solutions must have shape (N,81)")
    if source_masks.shape != source_solutions.shape:
        raise ValueError("clue masks must match solutions")
    if positives.ndim != 2 or positives.shape[1:] != (N_CELLS,):
        raise ValueError("training solutions must have shape (N,81)")
    if len(source_indices) != len(positives):
        raise ValueError("training indices must match training solutions")
    if len(np.unique(source_indices)) != len(source_indices):
        raise ValueError("training subset indices must be unique")
    if requested_indices is None or not requested_indices:
        raise ValueError(
            "training-positive diagnostic requires explicit dataset indices"
        )
    selected = np.asarray(requested_indices, dtype=np.int64)
    if len(np.unique(selected)) != len(selected):
        raise ValueError("explicit dataset indices must be unique")
    if np.any((selected < 0) | (selected >= len(source_solutions))):
        raise ValueError("an explicit dataset index is out of range")
    if np.any(source_masks[selected].sum(axis=1) < minimum_clues):
        raise ValueError("an explicit puzzle is below the clue threshold")

    subset_position = {
        int(source_index): position
        for position, source_index in enumerate(source_indices)
    }
    for source_index in selected:
        position = subset_position.get(int(source_index))
        if position is None:
            raise ValueError(
                "an explicit puzzle is not a training positive source row"
            )
        if not np.array_equal(source_solutions[source_index], positives[position]):
            raise ValueError(
                "training positive solution differs from its source dataset row"
            )
    return selected


def _result_npz_arrays(
    puzzle: np.ndarray,
    solution: np.ndarray,
    prediction: np.ndarray,
    diagnostics: dict[str, Any],
    energy: float,
    valid: bool,
) -> dict[str, np.ndarray]:
    return {
        "puzzle": np.asarray(puzzle, dtype=np.int64),
        "dataset_solution": np.asarray(solution, dtype=np.int64),
        "prediction": np.asarray(prediction, dtype=np.int64),
        "raw_candidate_boards": np.asarray(
            diagnostics.get("raw_candidate_boards", [prediction]), dtype=np.int64
        ),
        "raw_candidate_float_energies": np.asarray(
            diagnostics.get("raw_candidate_float_energies", [energy]),
            dtype=np.float64,
        ),
        "raw_candidate_to_unique_index": np.asarray(
            diagnostics.get("raw_candidate_to_unique_index", [0]), dtype=np.int64
        ),
        "unique_candidate_boards": np.asarray(
            diagnostics.get("candidate_boards", [prediction]), dtype=np.int64
        ),
        "unique_candidate_float_energies": np.asarray(
            diagnostics.get("candidate_float_energies", [energy]), dtype=np.float64
        ),
        "unique_candidate_multiplicities": np.asarray(
            diagnostics.get("candidate_multiplicities", [1]), dtype=np.int64
        ),
        "unique_candidate_valid_reporting_only": np.asarray(
            diagnostics.get("candidate_valid_reporting_only", [valid]), dtype=bool
        ),
    }


def _audit_completed_evidence_directory(
    *,
    output: Path,
    evidence_dir: Path,
    sampler: dict[str, Any],
    expected_names: list[str],
    expected_hashes: list[str],
) -> str:
    output = output.resolve()
    evidence_dir = evidence_dir.resolve()
    try:
        evidence_dir.relative_to(output)
    except ValueError as error:
        raise RuntimeError("per-puzzle evidence directory escapes the formal output") from error
    task_records = sampler.get("task_records")
    if not isinstance(task_records, list) or len(task_records) != len(expected_names):
        raise RuntimeError("completed puzzle has an incomplete task journal")
    if int(sampler.get("tasks", -1)) != len(expected_names):
        raise RuntimeError("completed puzzle task count differs from preflight")
    checkpoint_root = output / "kaiwu_checkpoints"
    for slot, (task_record, expected_name, expected_hash) in enumerate(
        zip(task_records, expected_names, expected_hashes, strict=True)
    ):
        if not isinstance(task_record, dict):
            raise RuntimeError("task journal entry is not an object")
        if (
            task_record.get("task_name") != expected_name
            or task_record.get("packed_matrix_sha256") != expected_hash
            or int(task_record.get("task_index", -1)) != slot
        ):
            raise RuntimeError("task journal differs from the formal task contract")
        stem = f"step_{int(task_record['step']):04d}_repeat_{int(task_record['repeat_id']):03d}_task_{int(task_record['round_shard']):04d}"
        input_path = evidence_dir / "inputs" / f"{stem}.npy"
        raw_path = evidence_dir / "raw_tasks" / f"{stem}.npz"
        task_path = evidence_dir / "task_records" / f"{stem}.json"
        if not input_path.is_file() or not raw_path.is_file() or not task_path.is_file():
            raise RuntimeError("completed puzzle is missing per-task evidence")
        matrix = np.asarray(np.load(input_path, allow_pickle=False))
        if _sha256_raw_array(matrix) != expected_hash:
            raise RuntimeError("stored input matrix differs from preflight")
        raw_payload = _load_npz_arrays(raw_path)
        if set(raw_payload) != {"raw", "packed_matrix"}:
            raise RuntimeError("stored raw-task NPZ has an unexpected schema")
        if not np.array_equal(raw_payload["packed_matrix"], matrix):
            raise RuntimeError("raw-task matrix differs from stored input")
        raw = normalize_spin_result(raw_payload["raw"], matrix.shape[0])
        if _sha256_raw_array(raw) != task_record.get("raw_result_sha256"):
            raise RuntimeError("raw-task result hash differs from its journal")
        if _read_json(task_path) != task_record:
            raise RuntimeError("task journal differs from its persisted JSON")
        backend_record = task_record.get("backend_record")
        if not isinstance(backend_record, dict) or (
            backend_record.get("source") != "kaiwu.cim.CIMOptimizer.solve"
            or backend_record.get("task_name") != expected_name
            or backend_record.get("matrix_sha256") != expected_hash
            or backend_record.get("result_sha256") != task_record.get("raw_result_sha256")
        ):
            raise RuntimeError("task lacks matching real-Kaiwu backend evidence")
        journal_path = output / "submission_journal" / f"{expected_name}.json"
        journal = _read_json(journal_path)
        if (
            journal.get("schema") != "cram9x9-real-cim-submit-intent-v1"
            or journal.get("status")
            not in {"sdk_checkpoint_verified", "adopted_sdk_checkpoint"}
            or journal.get("task_name") != expected_name
            or journal.get("packed_matrix_sha256") != expected_hash
            or journal.get("matrix_shape") != list(matrix.shape)
            or journal.get("matrix_dtype") != str(matrix.dtype)
            or journal.get("raw_result_sha256")
            != task_record.get("raw_result_sha256")
            or journal.get("returned_shape") != task_record.get("returned_shape")
            or journal.get("backend_record") != backend_record
        ):
            raise RuntimeError("completed task submission journal is inconsistent")
        checkpoint_files = backend_record.get("checkpoint_result_files")
        if not isinstance(checkpoint_files, list) or not checkpoint_files:
            raise RuntimeError("task lacks its SDK checkpoint result file")
        for filename in checkpoint_files:
            if (
                not isinstance(filename, str)
                or Path(filename).name != filename
                or not (checkpoint_root / filename).is_file()
            ):
                raise RuntimeError("task SDK checkpoint evidence is missing or unsafe")
            try:
                with (checkpoint_root / filename).open("rb") as handle:
                    checkpoint_raw = normalize_spin_result(
                        pickle.load(handle), matrix.shape[0]
                    )
            except Exception as error:
                raise RuntimeError("task SDK checkpoint result is unreadable") from error
            if not np.array_equal(checkpoint_raw, raw):
                raise RuntimeError(
                    "task SDK checkpoint result differs from sampler raw evidence"
                )

    schedule_path = Path(str(sampler.get("pre_registered_schedule_path", ""))).resolve()
    if schedule_path.parent.parent != evidence_dir or not schedule_path.is_file():
        raise RuntimeError("completed puzzle schedule path is outside its evidence tree")
    if _sha256_file(schedule_path) != sampler.get("pre_registered_schedule_sha256"):
        raise RuntimeError("completed puzzle schedule hash changed")
    provenance_path = Path(str(sampler.get("retained_state_source_path", ""))).resolve()
    if provenance_path.parent.parent != evidence_dir or not provenance_path.is_file():
        raise RuntimeError("retained-state provenance is outside its evidence tree")
    source_ids = np.asarray(np.load(provenance_path, allow_pickle=False))
    if _sha256_raw_array(source_ids) != sampler.get("retained_state_source_sha256"):
        raise RuntimeError("retained-state provenance hash changed")
    return _sha256_tree(evidence_dir)


def _validate_completed_record(
    *,
    output: Path,
    record: dict[str, Any],
    order: int,
    index: int,
    puzzle: np.ndarray,
    solution: np.ndarray,
    energy_model: Any,
    puzzle_plan: dict[str, Any],
    task_contract: dict[str, Any],
    preflight_contract_sha256: str,
) -> dict[str, Any]:
    json_path = output / f"puzzle_{index:05d}_result.json"
    npz_path = output / f"puzzle_{index:05d}_result.npz"
    if not json_path.is_file() or not npz_path.is_file():
        raise RuntimeError("committed puzzle is missing JSON or NPZ result evidence")
    if _read_json(json_path) != record:
        raise RuntimeError("progress record differs from its per-puzzle JSON")
    if int(record.get("order", -1)) != order or int(record.get("dataset_index", -1)) != index:
        raise RuntimeError("completed puzzle order/index differs from the reviewed suite")
    if not np.array_equal(_parse_compact_board(record.get("puzzle")), puzzle):
        raise RuntimeError("completed puzzle clues differ from evaluation data")
    if not np.array_equal(_parse_compact_board(record.get("dataset_solution")), solution):
        raise RuntimeError("completed puzzle target differs from evaluation data")
    prediction = _parse_compact_board(record.get("prediction"))
    if np.any(prediction < 0) or not np.array_equal(prediction[puzzle >= 0], puzzle[puzzle >= 0]):
        raise RuntimeError("completed prediction is not a full clue-preserving board")
    prediction_energy = float(np.asarray(energy_model.evaluate(prediction)).reshape(-1)[0])
    if not np.isclose(prediction_energy, float(record.get("prediction_energy", np.nan)), rtol=0.0, atol=1e-9):
        raise RuntimeError("completed prediction energy differs from frozen CRAM")
    valid = bool(is_valid_solution(prediction, puzzle))
    if record.get("valid") is not valid:
        raise RuntimeError("completed prediction validity differs from recomputation")
    if record.get("equals_dataset_solution") is not bool(np.array_equal(prediction, solution)):
        raise RuntimeError("completed exact-match flag differs from recomputation")

    diagnostics = record.get("diagnostics")
    if not isinstance(diagnostics, dict) or not isinstance(diagnostics.get("sampler"), dict):
        raise RuntimeError("completed result lacks sampler diagnostics")
    sampler = diagnostics["sampler"]
    recomputed_hashes = validate_runtime_matrix_hashes(
        puzzle_plan["preflight"], sampler
    )
    recomputed_hashes["preflight_contract_sha256"] = preflight_contract_sha256
    if record.get("matrix_hash_evidence") != recomputed_hashes or diagnostics.get("matrix_hash_evidence") != recomputed_hashes:
        raise RuntimeError("completed matrix evidence differs from offline preflight")
    expected_names = list(task_contract["task_names"])
    expected_hashes = list(task_contract["packed_matrix_sha256"])
    evidence_dir = Path(str(record.get("evidence_directory", "")))
    evidence_tree_hash = _audit_completed_evidence_directory(
        output=output,
        evidence_dir=evidence_dir,
        sampler=sampler,
        expected_names=expected_names,
        expected_hashes=expected_hashes,
    )
    if record.get("evidence_directory_sha256") != evidence_tree_hash:
        raise RuntimeError("completed puzzle evidence-directory hash changed")

    stored_npz = _load_npz_arrays(npz_path)
    expected_npz = _result_npz_arrays(
        puzzle,
        solution,
        prediction,
        diagnostics,
        prediction_energy,
        valid,
    )
    if not _arrays_equal(stored_npz, expected_npz):
        raise RuntimeError("completed result NPZ differs from its JSON diagnostics")
    unique_boards = stored_npz["unique_candidate_boards"]
    if unique_boards.ndim != 2 or unique_boards.shape[1] != 81 or not len(unique_boards):
        raise RuntimeError("completed result contains no valid candidate table")
    recomputed_energies = evaluate_states_chunked(energy_model, unique_boards)
    if not np.allclose(
        recomputed_energies,
        stored_npz["unique_candidate_float_energies"],
        rtol=0.0,
        atol=1e-9,
    ):
        raise RuntimeError("candidate energies differ from frozen CRAM recomputation")
    selected = int(np.argmin(recomputed_energies))
    if not np.array_equal(unique_boards[selected], prediction):
        raise RuntimeError("stored prediction is not the learned-energy minimum candidate")
    target_hit = bool(np.any(np.all(unique_boards == solution[None, :], axis=1)))
    if record.get("dataset_solution_in_replica_winners_reporting_only") is not target_hit:
        raise RuntimeError("candidate target-hit flag differs from recomputation")
    if int(record.get("remote_tasks", -1)) != int(puzzle_plan["planned_remote_tasks"]):
        raise RuntimeError("completed puzzle task count differs from preflight")

    return {
        "order": order,
        "dataset_index": index,
        "result_json_sha256": _sha256_file(json_path),
        "result_npz_sha256": _sha256_file(npz_path),
        "evidence_directory": str(evidence_dir.resolve()),
        "evidence_directory_sha256": evidence_tree_hash,
        "submission_journal_sha256": _sha256_task_journals(
            output, expected_names
        ),
    }


def _progress_payload(
    *,
    status: str,
    plan_sha256: str,
    preflight_contract_sha256: str,
    configured: int,
    records: list[dict[str, Any]],
    artifact_commits: list[dict[str, Any]],
    recovery_attempts: list[dict[str, Any]],
    active_attempt: dict[str, Any] | None = None,
    error: BaseException | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": "cram9x9-real-cim-inference-progress-v2",
        "status": status,
        "inference_plan_sha256": plan_sha256,
        "preflight_contract_sha256": preflight_contract_sha256,
        "completed": len(records),
        "configured": configured,
        "records": records,
        "artifact_commits": artifact_commits,
        "recovery_attempts": recovery_attempts,
        "active_attempt": active_attempt,
    }
    if error is not None:
        payload["error_type"] = type(error).__name__
        payload["error"] = str(error)
    return payload


def _load_resume_state(
    *,
    output: Path,
    plan_sha256: str,
    preflight_contract_sha256: str,
    indices: np.ndarray,
    solutions: np.ndarray,
    clue_masks: np.ndarray,
    energy_model: Any,
    puzzle_plans: list[dict[str, Any]],
    task_contracts: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    progress = _read_json(output / "progress.json")
    if progress.get("status") not in {"running", "failed", "complete"}:
        raise ValueError("resume progress must be running, failed, or complete")
    if (
        progress.get("schema") != "cram9x9-real-cim-inference-progress-v2"
        or progress.get("inference_plan_sha256") != plan_sha256
        or progress.get("preflight_contract_sha256") != preflight_contract_sha256
        or int(progress.get("configured", -1)) != len(indices)
    ):
        raise ValueError("resume progress differs from the immutable formal plan")
    records = progress.get("records")
    commits = progress.get("artifact_commits")
    recoveries = progress.get("recovery_attempts", [])
    if not isinstance(records, list) or not isinstance(commits, list) or not isinstance(recoveries, list):
        raise ValueError("resume progress journals have invalid types")
    if len(records) != len(commits) or int(progress.get("completed", -1)) != len(records):
        raise ValueError("resume completed count/record/commit journals disagree")
    if len(records) > len(indices):
        raise ValueError("resume progress contains more puzzles than the reviewed suite")

    validated_commits: list[dict[str, Any]] = []
    for order, (record, expected_commit) in enumerate(zip(records, commits, strict=True)):
        index = int(indices[order])
        puzzle = np.where(clue_masks[index], solutions[index], -1)
        actual_commit = _validate_completed_record(
            output=output,
            record=record,
            order=order,
            index=index,
            puzzle=puzzle,
            solution=solutions[index],
            energy_model=energy_model,
            puzzle_plan=puzzle_plans[order],
            task_contract=task_contracts[order],
            preflight_contract_sha256=preflight_contract_sha256,
        )
        if actual_commit != expected_commit:
            raise ValueError("resume artifact hashes differ from their committed values")
        validated_commits.append(actual_commit)

    # If the process ended after both result artifacts were atomically written but
    # before progress commit, validate and adopt that single deterministic prefix.
    while len(records) < len(indices):
        order = len(records)
        index = int(indices[order])
        json_path = output / f"puzzle_{index:05d}_result.json"
        npz_path = output / f"puzzle_{index:05d}_result.npz"
        if json_path.exists() and not npz_path.exists():
            raise ValueError("uncommitted result JSON exists without its earlier NPZ")
        if not json_path.exists():
            break
        record = _read_json(json_path)
        puzzle = np.where(clue_masks[index], solutions[index], -1)
        commit = _validate_completed_record(
            output=output,
            record=record,
            order=order,
            index=index,
            puzzle=puzzle,
            solution=solutions[index],
            energy_model=energy_model,
            puzzle_plan=puzzle_plans[order],
            task_contract=task_contracts[order],
            preflight_contract_sha256=preflight_contract_sha256,
        )
        records.append(record)
        validated_commits.append(commit)

    completed_indices = {int(indices[order]) for order in range(len(records))}
    for path in output.glob("puzzle_*_result.json"):
        match = re.fullmatch(r"puzzle_(\d{5})_result\.json", path.name)
        if match and int(match.group(1)) not in completed_indices:
            raise ValueError("a non-prefix puzzle result exists in the resume output")
    return records, validated_commits, recoveries


def _build_results_summary(
    *,
    args: argparse.Namespace,
    created_utc: str,
    provenance: dict[str, Any],
    payload: dict[str, Any],
    manifest_path: Path,
    training_subset_path: Path,
    indices: np.ndarray,
    sampler_config: dict[str, Any],
    preflight_contract_sha256: str,
    reviewed_plan_path: Path,
    plan: dict[str, Any],
    artifact_commits: list[dict[str, Any]],
    recovery_attempts: list[dict[str, Any]],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    actual_remote_tasks = int(sum(record["remote_tasks"] for record in records))
    if actual_remote_tasks != int(plan["total_planned_remote_tasks"]):
        raise RuntimeError("actual remote task count differs from offline preflight")
    evaluation_semantics = plan.get("evaluation_semantics")
    if not isinstance(evaluation_semantics, dict):
        raise RuntimeError("formal plan omits evaluation semantics")
    return {
        "experiment": (
            "9x9 frozen CRAM real-CIM conditional inference"
            + (
                " (training-positive in-sample diagnostic)"
                if evaluation_semantics.get("in_sample_diagnostic")
                else ""
            )
        ),
        "run_id": plan["run_id"],
        "created_utc": created_utc,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": provenance["checkpoint_sha256"],
        "checkpoint_parameter_sha256": provenance[
            "checkpoint_parameter_sha256"
        ],
        "checkpoint_step": int(
            payload.get("step", len(payload.get("history", [])) - 1)
        ),
        "training_terminal_state": provenance["terminal_training_state"],
        "training_manifest": str(manifest_path),
        "training_manifest_sha256": provenance["training_manifest_sha256"],
        "data": str(args.data.resolve()),
        "data_sha256": _sha256_file(args.data),
        "training_subset": str(training_subset_path.resolve()),
        "training_subset_sha256": provenance["training_subset_sha256"],
        "training_subset_solutions_sha256": provenance[
            "training_subset_solutions_sha256"
        ],
        "training_subset_indices_sha256": provenance[
            "training_subset_indices_sha256"
        ],
        "evaluation_semantics": evaluation_semantics,
        "evaluation_scope": evaluation_semantics["scope"],
        "in_sample_diagnostic": evaluation_semantics["in_sample_diagnostic"],
        "generalization_claim_allowed": evaluation_semantics[
            "generalization_claim_allowed"
        ],
        "training_clue_masks_used_during_training": evaluation_semantics[
            "training_clue_masks_used_during_training"
        ],
        "training_evaluation_solution_overlap": evaluation_semantics[
            "training_evaluation_solution_overlap"
        ],
        "inference_quantization_gates": evaluation_semantics[
            "inference_quantization_gates"
        ],
        "evaluation_selection_seed": args.selection_seed,
        "held_out_selection_seed": (
            args.selection_seed
            if evaluation_semantics["scope"] == _HELD_OUT_SCOPE
            else None
        ),
        "selected_dataset_indices": [int(index) for index in indices],
        "sampler": sampler_config,
        "preflight_contract_sha256": preflight_contract_sha256,
        "reviewed_preflight_plan": str(reviewed_plan_path),
        "reviewed_preflight_plan_sha256": _sha256_file(reviewed_plan_path),
        "formal_recompilation_matches_reviewed_preflight": True,
        "all_submitted_matrices_match_preflight": all(
            record["matrix_hash_evidence"]["offline_preflight_match"]
            for record in records
        ),
        "candidate_generation_policy": (
            "at most one strict integer-MAP winner per zero-perturbation replica"
        ),
        "selection_policy": (
            "minimum learned float CRAM energy among replica winners"
        ),
        "solution_oracle_used_for_selection": False,
        "perturbation_during_inference": False,
        "replicas_per_puzzle": args.replicas,
        "sample_number_per_task": args.sample_number,
        "planned_remote_tasks": plan["total_planned_remote_tasks"],
        "actual_remote_tasks": actual_remote_tasks,
        "formal_task_contract_sha256": plan["formal_task_contract_sha256"],
        "artifact_commits": artifact_commits,
        "recovery_attempts": recovery_attempts,
        "puzzles": len(records),
        "solved": int(sum(record["valid"] for record in records)),
        "accuracy": float(np.mean([record["valid"] for record in records])),
        "equals_dataset_solution": int(
            sum(record["equals_dataset_solution"] for record in records)
        ),
        "candidate_hit_count_reporting_only": int(
            sum(
                record["dataset_solution_in_replica_winners_reporting_only"]
                for record in records
            )
        ),
        "rerank_success_given_hit_reporting_only": (
            float(
                np.mean(
                    [
                        record["equals_dataset_solution"]
                        for record in records
                        if record[
                            "dataset_solution_in_replica_winners_reporting_only"
                        ]
                    ]
                )
            )
            if any(
                record["dataset_solution_in_replica_winners_reporting_only"]
                for record in records
            )
            else None
        ),
        "seconds": float(sum(float(record["seconds"]) for record in records)),
        "records": records,
    }


def _finalize_results(
    *,
    args: argparse.Namespace,
    provenance: dict[str, Any],
    payload: dict[str, Any],
    manifest_path: Path,
    training_subset_path: Path,
    indices: np.ndarray,
    sampler_config: dict[str, Any],
    preflight_contract_sha256: str,
    reviewed_plan_path: Path,
    plan: dict[str, Any],
    plan_sha256: str,
    artifact_commits: list[dict[str, Any]],
    recovery_attempts: list[dict[str, Any]],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    if len(records) != len(indices):
        raise RuntimeError("cannot finalize an incomplete formal inference suite")
    results_path = args.output / "results.json"
    existing: dict[str, Any] | None = None
    if results_path.exists():
        existing = _read_json(results_path)
        created_utc = existing.get("created_utc")
        if not isinstance(created_utc, str) or not created_utc:
            raise RuntimeError("existing results omit their creation timestamp")
    else:
        created_utc = datetime.now(timezone.utc).isoformat()
    summary = _build_results_summary(
        args=args,
        created_utc=created_utc,
        provenance=provenance,
        payload=payload,
        manifest_path=manifest_path,
        training_subset_path=training_subset_path,
        indices=indices,
        sampler_config=sampler_config,
        preflight_contract_sha256=preflight_contract_sha256,
        reviewed_plan_path=reviewed_plan_path,
        plan=plan,
        artifact_commits=artifact_commits,
        recovery_attempts=recovery_attempts,
        records=records,
    )
    if existing is not None:
        if existing != summary:
            raise RuntimeError(
                "existing results.json differs from strict deterministic reconstruction"
            )
    else:
        _write_json(results_path, summary)
    results_sha256 = _sha256_file(results_path)
    progress_path = args.output / "progress.json"
    previous_progress = _read_json(progress_path)
    if previous_progress.get("status") == "complete" and (
        previous_progress.get("results_sha256") != results_sha256
        or previous_progress.get("results") != str(results_path.resolve())
    ):
        raise RuntimeError("complete progress disagrees with results.json")
    _write_json(
        progress_path,
        {
            **_progress_payload(
                status="complete",
                plan_sha256=plan_sha256,
                preflight_contract_sha256=preflight_contract_sha256,
                configured=len(indices),
                records=records,
                artifact_commits=artifact_commits,
                recovery_attempts=recovery_attempts,
            ),
            "solved": summary["solved"],
            "accuracy": summary["accuracy"],
            "actual_remote_tasks": summary["actual_remote_tasks"],
            "results": str(results_path.resolve()),
            "results_sha256": results_sha256,
        },
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-remote", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "resume the exact formal run after validating its plan, committed "
            "puzzles, partial evidence, and deterministic SDK task identities"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "validate provenance, compile every matrix, and write the mandatory "
            "offline preflight plan without constructing a backend"
        ),
    )
    parser.add_argument(
        "--preflight-plan",
        type=Path,
        help="dry-run inference_plan.json required by every formal remote run",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-manifest", type=Path)
    parser.add_argument(
        "--training-subset",
        type=Path,
        help="positive_subset.npz used by training; auto-detected beside checkpoint",
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--evaluation-scope",
        choices=_EVALUATION_SCOPES,
        default=_HELD_OUT_SCOPE,
        help=(
            "held-out by default; the training-positive option is an explicit "
            "in-sample conditional-inference diagnostic and cannot support a "
            "generalization claim"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument(
        "--dataset-index",
        type=int,
        action="append",
        help="evaluate this exact 0-based row; repeat for multiple puzzles",
    )
    parser.add_argument("--minimum-clues", type=int, default=33)
    parser.add_argument("--selection-seed", type=int, default=20261204)
    parser.add_argument("--replicas", type=int, default=30)
    parser.add_argument("--sample-number", type=int, default=100)
    parser.add_argument(
        "--maximum-nonzero-to-zero-rate",
        type=float,
        help=(
            "training-positive diagnostic only: relax the checkpoint maximum "
            "quantization zero-loss rate upward, at most to 1"
        ),
    )
    parser.add_argument(
        "--minimum-learned-k-survival-rate",
        type=float,
        help=(
            "training-positive diagnostic only: relax the checkpoint minimum "
            "learned-K edge survival downward, at least to 0"
        ),
    )
    parser.add_argument(
        "--onehot-penalty",
        type=float,
        help="optional assertion; must equal the frozen training manifest",
    )
    parser.add_argument(
        "--reference-spins",
        type=int,
        help="optional assertion; must equal the frozen training manifest",
    )
    parser.add_argument(
        "--synchronization-penalty",
        type=float,
        help="optional assertion; must equal the frozen training manifest",
    )
    parser.add_argument(
        "--quantization-scale",
        type=float,
        help="optional assertion; formal experiment requires manifest value 48",
    )
    parser.add_argument(
        "--max-physical-spins",
        type=int,
        help="optional assertion; must equal the manifest device limit 1000",
    )
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--run-id")
    parser.add_argument("--kaiwu-project-no")
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--max-network-attempts", type=int, default=20)
    return parser


def _main_impl() -> int:
    parser = build_parser()
    args = parser.parse_args()
    formal_lock: BinaryIO | None = None
    if args.replicas < 1:
        parser.error("replicas must be positive")
    if not 10 <= args.sample_number <= 2000:
        parser.error("sample-number must be in [10,2000]")
    if not 0 <= args.minimum_clues <= 81:
        parser.error("minimum-clues must be in [0,81]")
    if not args.checkpoint.is_file() or not args.data.is_file():
        parser.error("checkpoint and data files must exist")
    if args.resume and args.dry_run:
        parser.error("--resume is only valid for a formal remote run")
    if not args.dry_run:
        try:
            formal_lock = _acquire_formal_output_lock(args.output)
            _ACTIVE_FORMAL_LOCKS.append(formal_lock)
        except RuntimeError as error:
            parser.error(str(error))
    existing_formal_plan: dict[str, Any] | None = None
    if args.resume:
        if not args.output.is_dir():
            parser.error("--resume requires an existing formal output directory")
        for required in ("inference_plan.json", "progress.json"):
            if not (args.output / required).is_file():
                parser.error(f"--resume requires {args.output / required}")
        try:
            existing_formal_plan = _read_json(args.output / "inference_plan.json")
        except ValueError as error:
            parser.error(str(error))
    elif args.output.exists() and any(
        path.name != _FORMAL_LOCK_NAME for path in args.output.iterdir()
    ):
        parser.error("output directory must be empty unless --resume is used")
    if not args.dry_run and (
        args.preflight_plan is None or not args.preflight_plan.is_file()
    ):
        parser.error("formal inference requires --preflight-plan from a dry run")
    # Keep the file object strongly referenced until every formal write/SDK call is
    # complete.  The kernel releases flock automatically on return or process death.
    _formal_lock_lifetime_guard = formal_lock

    if existing_formal_plan is not None:
        saved_run_id = existing_formal_plan.get("run_id")
        if not isinstance(saved_run_id, str) or not saved_run_id:
            parser.error("resume inference plan omits its formal run-id")
        if args.run_id is not None and args.run_id != saved_run_id:
            parser.error("--run-id differs from the existing formal inference plan")
        run_id = saved_run_id
    else:
        run_id = args.run_id or (
            "infer9x9_"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")
            + secrets.token_hex(4)
        )
    if re.fullmatch(r"[A-Za-z0-9_-]{1,48}", run_id) is None:
        parser.error("invalid run-id")

    try:
        manifest_path, manifest = _load_training_manifest(
            args.checkpoint, args.training_manifest
        )
        sampler_config = _resolve_sampler_configuration(args, manifest)
    except (ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    training_subset_path = args.training_subset or _find_beside_checkpoint(
        args.checkpoint, "positive_subset.npz"
    )
    if training_subset_path is None or not training_subset_path.is_file():
        parser.error("training subset is required to prove held-out evaluation")

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        parser.error("checkpoint must contain one payload dictionary")
    try:
        provenance = _validate_checkpoint_and_training_provenance(
            checkpoint=args.checkpoint,
            payload=payload,
            manifest_path=manifest_path,
            manifest=manifest,
            training_subset_path=training_subset_path,
        )
    except (ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    model = CRAM9x9()
    with torch.no_grad():
        model.K.copy_(payload["K"])
        model.B.copy_(payload["B"])
    energy = model.to_categorical()
    solutions, clue_masks = load_official_npz(args.data)
    with np.load(training_subset_path) as subset:
        training_solutions = np.asarray(subset["solutions"], dtype=np.int64)
        training_indices = np.asarray(subset["indices"], dtype=np.int64)
    evaluation_data_sha256 = _sha256_file(args.data)
    training_data_sha256 = str(manifest.get("data_file_sha256", ""))
    evaluation_data_matches_training_data = (
        evaluation_data_sha256 == training_data_sha256
    )
    try:
        if args.evaluation_scope == _HELD_OUT_SCOPE:
            indices = select_held_out_indices(
                solutions,
                clue_masks,
                training_solutions,
                count=args.count,
                minimum_clues=args.minimum_clues,
                selection_seed=args.selection_seed,
                requested_indices=args.dataset_index,
            )
        else:
            if not evaluation_data_matches_training_data:
                raise ValueError(
                    "training-positive diagnostic data hash differs from the "
                    "training manifest"
                )
            indices = select_training_positive_indices(
                solutions,
                clue_masks,
                training_solutions,
                training_indices,
                minimum_clues=args.minimum_clues,
                requested_indices=args.dataset_index,
            )
    except ValueError as error:
        parser.error(str(error))

    training_identities = {board.tobytes() for board in training_solutions}
    training_overlap = int(
        sum(solutions[int(index)].tobytes() in training_identities for index in indices)
    )
    in_sample_diagnostic = args.evaluation_scope == _TRAINING_POSITIVE_SCOPE
    expected_overlap = len(indices) if in_sample_diagnostic else 0
    if training_overlap != expected_overlap:
        parser.error(
            "evaluation scope disagrees with the observed training-solution overlap"
        )
    checkpoint_config = payload["config"]
    try:
        quantization_gates = _resolve_inference_quantization_gates(
            args, checkpoint_config
        )
    except (ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    evaluation_semantics = {
        "scope": args.evaluation_scope,
        "in_sample_diagnostic": in_sample_diagnostic,
        "generalization_claim_allowed": not in_sample_diagnostic,
        "training_clue_masks_used_during_training": False,
        "training_evaluation_solution_overlap": training_overlap,
        "evaluation_data_matches_training_data": (
            evaluation_data_matches_training_data
        ),
        "inference_quantization_gates": quantization_gates,
    }

    reference_spins = int(sampler_config["reference_spins"])
    minimum_learned_survival = float(
        quantization_gates["actual_minimum_learned_k_survival_rate"]
    )
    maximum_nonzero_to_zero = float(
        quantization_gates["actual_maximum_nonzero_to_zero_rate"]
    )
    compiler = _offline_sampler(sampler_config, args.output, run_id)
    puzzle_plans: list[dict[str, Any]] = []
    for order, index in enumerate(indices):
        puzzle = np.where(clue_masks[index], solutions[index], -1)
        free = int(np.sum(puzzle < 0))
        if free == 0:
            parser.error("formal inference preflight requires at least one free cell")
        try:
            compiled = compile_fixed_scale_preflight(
                energy,
                puzzle,
                compiler,
                replicas=args.replicas,
                seed=args.seed + order,
                minimum_learned_k_survival_rate=minimum_learned_survival,
                maximum_nonzero_to_zero_rate=maximum_nonzero_to_zero,
            )
        except (ValueError, RuntimeError, OverflowError) as error:
            parser.error(f"puzzle {int(index)} preflight failed: {error}")
        puzzle_plans.append(
            {
                "order": order,
                "dataset_index": int(index),
                "clues": int(np.sum(puzzle >= 0)),
                "free_cells": free,
                "logical_spins_per_replica": compiled[
                    "logical_spins_per_replica"
                ],
                "reference_spins_per_replica": reference_spins,
                "physical_spins_per_replica": compiled[
                    "physical_spins_per_replica"
                ],
                "replicas_per_task": compiled["replicas_per_task"],
                "planned_remote_tasks": compiled["planned_remote_tasks"],
                "puzzle": compact_board(puzzle),
                "preflight": compiled,
            }
        )
    provenance_bindings = {
        **provenance,
        "checkpoint": str(args.checkpoint.resolve()),
        "training_manifest": str(manifest_path),
        "training_subset": str(training_subset_path.resolve()),
        "evaluation_data": str(args.data.resolve()),
        "evaluation_data_sha256": evaluation_data_sha256,
    }
    preflight_contract = {
        "schema": "cram9x9-zero-preserving-ceiling48-inference-preflight-v2",
        "provenance_bindings": provenance_bindings,
        "evaluation_semantics": evaluation_semantics,
        "selected_dataset_indices": [int(index) for index in indices],
        "selection_seed": int(args.selection_seed),
        "solver_seed": int(args.seed),
        "minimum_clues": int(args.minimum_clues),
        "replicas_per_puzzle": int(args.replicas),
        "sampler": sampler_config,
        "puzzles": puzzle_plans,
    }
    preflight_contract_sha256 = _sha256_json(preflight_contract)
    plan = {
        "status": "dry-run" if args.dry_run else "planned",
        "remote_submitted": False,
        "run_id": run_id,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": provenance["checkpoint_sha256"],
        "checkpoint_step": int(payload.get("step", len(payload.get("history", [])) - 1)),
        "training_terminal_state": provenance["terminal_training_state"],
        "training_manifest": str(manifest_path),
        "training_manifest_sha256": provenance["training_manifest_sha256"],
        "training_subset": str(training_subset_path.resolve()),
        "training_subset_sha256": provenance["training_subset_sha256"],
        "data": str(args.data.resolve()),
        "data_sha256": provenance_bindings["evaluation_data_sha256"],
        "evaluation_semantics": evaluation_semantics,
        "selection_seed": args.selection_seed,
        "solver_seed": args.seed,
        "sampler": sampler_config,
        "replicas_per_puzzle": args.replicas,
        "total_planned_remote_tasks": int(
            sum(item["planned_remote_tasks"] for item in puzzle_plans)
        ),
        "puzzles": puzzle_plans,
        "preflight_contract": preflight_contract,
        "preflight_contract_sha256": preflight_contract_sha256,
    }
    if args.dry_run:
        args.output.mkdir(parents=True, exist_ok=True)
        _write_json(args.output / "inference_plan.json", plan)
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    # Formal runs must load the separately persisted dry-run contract, then
    # compare it with the complete recompilation above before credentials or a
    # backend are accessed.
    reviewed_plan_path = args.preflight_plan.resolve()
    try:
        reviewed_plan = json.loads(reviewed_plan_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        parser.error(f"cannot load reviewed preflight plan: {error}")
    if (
        reviewed_plan.get("status") != "dry-run"
        or bool(reviewed_plan.get("remote_submitted", True))
        or reviewed_plan.get("preflight_contract_sha256")
        != preflight_contract_sha256
        or reviewed_plan.get("preflight_contract") != preflight_contract
    ):
        parser.error("formal recompilation differs from the reviewed dry-run preflight")
    plan["reviewed_preflight_plan"] = str(reviewed_plan_path)
    plan["reviewed_preflight_plan_sha256"] = _sha256_file(reviewed_plan_path)
    plan["formal_recompilation_matches_reviewed_preflight"] = True
    task_contracts: list[dict[str, Any]] = []
    all_task_names: list[str] = []
    for order, puzzle_plan in enumerate(puzzle_plans):
        packed_hashes = [
            str(value)
            for value in puzzle_plan["preflight"]["packed_matrix_sha256"]
        ]
        names = _expected_task_names(run_id, order, packed_hashes)
        task_contracts.append(
            {
                "order": order,
                "dataset_index": int(puzzle_plan["dataset_index"]),
                "task_names": names,
                "packed_matrix_sha256": packed_hashes,
            }
        )
        all_task_names.extend(names)
    if len(all_task_names) != len(set(all_task_names)):
        parser.error("formal task names are not globally unique")
    if len(all_task_names) != int(plan["total_planned_remote_tasks"]):
        parser.error("formal task-name contract differs from the reviewed task budget")
    plan["formal_task_contracts"] = task_contracts
    plan["formal_task_contract_sha256"] = _sha256_json(task_contracts)
    if existing_formal_plan is not None and existing_formal_plan != plan:
        parser.error("resume recompilation differs from the immutable formal plan")
    if not args.confirm_remote:
        parser.error("pass --confirm-remote after reviewing the task budget")

    args.output.mkdir(parents=True, exist_ok=True)
    plan_path = args.output / "inference_plan.json"
    if existing_formal_plan is None:
        _write_json(plan_path, plan)
    plan_sha256 = _sha256_file(plan_path)
    if args.resume:
        try:
            records, artifact_commits, recovery_attempts = _load_resume_state(
                output=args.output,
                plan_sha256=plan_sha256,
                preflight_contract_sha256=preflight_contract_sha256,
                indices=indices,
                solutions=solutions,
                clue_masks=clue_masks,
                energy_model=energy,
                puzzle_plans=puzzle_plans,
                task_contracts=task_contracts,
            )
        except (ValueError, RuntimeError, KeyError, TypeError) as error:
            parser.error(f"resume evidence validation failed: {error}")
        if (args.output / "results.json").exists() and len(records) != len(indices):
            parser.error(
                "results.json exists before every reviewed puzzle is complete"
            )
        if len(records) == len(indices):
            try:
                summary = _finalize_results(
                    args=args,
                    provenance=provenance,
                    payload=payload,
                    manifest_path=manifest_path,
                    training_subset_path=training_subset_path,
                    indices=indices,
                    sampler_config=sampler_config,
                    preflight_contract_sha256=preflight_contract_sha256,
                    reviewed_plan_path=reviewed_plan_path,
                    plan=plan,
                    plan_sha256=plan_sha256,
                    artifact_commits=artifact_commits,
                    recovery_attempts=recovery_attempts,
                    records=records,
                )
            except (ValueError, RuntimeError, KeyError, TypeError) as error:
                parser.error(f"resume results validation failed: {error}")
            print(
                json.dumps(
                    {"solved": summary["solved"], "puzzles": summary["puzzles"]},
                    ensure_ascii=False,
                )
            )
            return 0
        # Persist any fully written-but-not-yet-committed puzzle adopted above.
        _write_json(
            args.output / "progress.json",
            _progress_payload(
                status="running",
                plan_sha256=plan_sha256,
                preflight_contract_sha256=preflight_contract_sha256,
                configured=len(indices),
                records=records,
                artifact_commits=artifact_commits,
                recovery_attempts=recovery_attempts,
            ),
        )
    else:
        records = []
        artifact_commits = []
        recovery_attempts = []
        _write_json(
            args.output / "progress.json",
            _progress_payload(
                status="running",
                plan_sha256=plan_sha256,
                preflight_contract_sha256=preflight_contract_sha256,
                configured=len(indices),
                records=records,
                artifact_commits=artifact_commits,
                recovery_attempts=recovery_attempts,
            ),
        )
    if not os.environ.get("LICENSE_USER_ID") or not os.environ.get("LICENSE_SDK_CODE"):
        parser.error("LICENSE_USER_ID and LICENSE_SDK_CODE are required")

    backend = KaiwuBackend(
        checkpoint_dir=args.output / "kaiwu_checkpoints",
        poll_seconds=args.poll_seconds,
        timeout_seconds=args.timeout_seconds,
        max_attempts=args.max_network_attempts,
        project_no=args.kaiwu_project_no,
    )
    for order, index in enumerate(indices[len(records) :], start=len(records)):
        solution = solutions[index]
        puzzle = np.where(clue_masks[index], solution, -1)
        free = int(np.sum(puzzle < 0))
        evidence_prefix = f"puzzle_{int(index):05d}"
        prior_evidence_dirs = sorted(
            path.resolve()
            for path in args.output.glob(f"{evidence_prefix}*")
            if path.is_dir()
        )
        base_evidence_dir = args.output / evidence_prefix
        if not base_evidence_dir.exists():
            evidence_dir = base_evidence_dir
        else:
            recovery_number = 1
            while (
                args.output / f"{evidence_prefix}_recovery_{recovery_number:03d}"
            ).exists():
                recovery_number += 1
            evidence_dir = (
                args.output / f"{evidence_prefix}_recovery_{recovery_number:03d}"
            )
        task_contract = task_contracts[order]
        gate = _PreflightResumeGate(
            backend,
            expected_task_names=list(task_contract["task_names"]),
            expected_packed_hashes=list(task_contract["packed_matrix_sha256"]),
            prior_evidence_dirs=prior_evidence_dirs,
            submission_journal_dir=args.output / "submission_journal",
        )
        # Preserve exact type(backend) for the frozen sampler's real-hardware
        # attestation while interposing the pre-submit/cache gate.
        backend.solve = gate.solve  # type: ignore[method-assign]
        attempt_event: dict[str, Any] = {
            "order": order,
            "dataset_index": int(index),
            "evidence_directory": str(evidence_dir.resolve()),
            "prior_evidence_directories": [str(path) for path in prior_evidence_dirs],
            "status": "running",
        }
        recovery_attempts.append(attempt_event)
        _write_json(
            args.output / "progress.json",
            _progress_payload(
                status="running",
                plan_sha256=plan_sha256,
                preflight_contract_sha256=preflight_contract_sha256,
                configured=len(indices),
                records=records,
                artifact_commits=artifact_commits,
                recovery_attempts=recovery_attempts,
                active_attempt=attempt_event,
            ),
        )
        common_sampler = dict(
            backend=backend,
            evidence_dir=evidence_dir,
            task_prefix=f"{run_id}_q{order:03d}",
            onehot_penalty=float(sampler_config["onehot_penalty"]),
            unary_scale=0.0,
            pairwise_scale=0.0,
            quantization_scale=float(sampler_config["quantization_scale"]),
            sample_number=args.sample_number,
            max_physical_spins=int(sampler_config["max_physical_spins"]),
            requested_device_profile=str(
                sampler_config["requested_device_profile"]
            ),
        )
        sampler = MultiReferenceCIMFactorSampler(
            **common_sampler,
            reference_spins=reference_spins,
            synchronization_penalty=float(
                sampler_config["synchronization_penalty"]
            ),
        )
        puzzle_started = time.perf_counter()
        try:
            result = solve_with_real_cim(
                energy,
                puzzle,
                sampler,
                replicas=args.replicas,
                seed=args.seed + order,
                task_step=order,
            )
            resume_evidence = gate.finish()
            result.diagnostics["resume_evidence"] = resume_evidence
            matrix_hash_evidence = validate_runtime_matrix_hashes(
                puzzle_plans[order]["preflight"], result.diagnostics["sampler"]
            )
            matrix_hash_evidence["preflight_contract_sha256"] = (
                preflight_contract_sha256
            )
            result.diagnostics["matrix_hash_evidence"] = matrix_hash_evidence
        except Exception as error:
            attempt_event["status"] = "failed"
            attempt_event["error_type"] = type(error).__name__
            attempt_event["error"] = str(error)
            _write_json(
                args.output / "progress.json",
                _progress_payload(
                    status="failed",
                    plan_sha256=plan_sha256,
                    preflight_contract_sha256=preflight_contract_sha256,
                    configured=len(indices),
                    records=records,
                    artifact_commits=artifact_commits,
                    recovery_attempts=recovery_attempts,
                    active_attempt=attempt_event,
                    error=error,
                ),
            )
            raise
        replica_candidates = np.asarray(
            result.diagnostics.get("candidate_boards", [result.board]), dtype=np.int64
        )
        target_in_candidates = bool(
            np.any(np.all(replica_candidates == solution[None, :], axis=1))
        )
        evidence_tree_hash = _sha256_tree(evidence_dir)
        attempt_event["status"] = "complete"
        attempt_event["resume_evidence"] = resume_evidence
        attempt_event["evidence_directory_sha256"] = evidence_tree_hash
        record = {
            "order": order,
            "dataset_index": int(index),
            "clues": int(np.sum(puzzle >= 0)),
            "free_cells": free,
            "puzzle": compact_board(puzzle),
            "dataset_solution": compact_board(solution),
            "prediction": compact_board(result.board),
            "prediction_energy": result.energy,
            "valid": result.valid,
            "equals_dataset_solution": bool(np.array_equal(result.board, solution)),
            "dataset_solution_in_replica_winners_reporting_only": target_in_candidates,
            "seconds": time.perf_counter() - puzzle_started,
            "remote_tasks": int(result.diagnostics.get("sampler", {}).get("tasks", 0)),
            "evidence_directory": str(evidence_dir.resolve()),
            "evidence_directory_sha256": evidence_tree_hash,
            "matrix_hash_evidence": matrix_hash_evidence,
            "diagnostics": result.diagnostics,
        }
        diagnostics = result.diagnostics
        result_npz_path = args.output / f"puzzle_{int(index):05d}_result.npz"
        result_json_path = args.output / f"puzzle_{int(index):05d}_result.json"
        result_arrays = _result_npz_arrays(
            puzzle,
            solution,
            result.board,
            diagnostics,
            result.energy,
            result.valid,
        )
        _write_or_validate_npz(result_npz_path, result_arrays)
        if result_json_path.exists():
            if _read_json(result_json_path) != record:
                raise RuntimeError(
                    "existing interrupted result JSON differs from deterministic recovery"
                )
        else:
            _write_json(result_json_path, record)
        artifact_commit = _validate_completed_record(
            output=args.output,
            record=record,
            order=order,
            index=int(index),
            puzzle=puzzle,
            solution=solution,
            energy_model=energy,
            puzzle_plan=puzzle_plans[order],
            task_contract=task_contract,
            preflight_contract_sha256=preflight_contract_sha256,
        )
        records.append(record)
        artifact_commits.append(artifact_commit)
        _write_json(
            args.output / "progress.json",
            _progress_payload(
                status="running",
                plan_sha256=plan_sha256,
                preflight_contract_sha256=preflight_contract_sha256,
                configured=len(indices),
                records=records,
                artifact_commits=artifact_commits,
                recovery_attempts=recovery_attempts,
            ),
        )
        print(
            json.dumps(
                {
                    "dataset_index": int(index),
                    "valid": result.valid,
                    "candidate_count": result.diagnostics["candidate_count"],
                    "unique_candidates": result.diagnostics["unique_candidate_count"],
                    "seconds": record["seconds"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    summary = _finalize_results(
        args=args,
        provenance=provenance,
        payload=payload,
        manifest_path=manifest_path,
        training_subset_path=training_subset_path,
        indices=indices,
        sampler_config=sampler_config,
        preflight_contract_sha256=preflight_contract_sha256,
        reviewed_plan_path=reviewed_plan_path,
        plan=plan,
        plan_sha256=plan_sha256,
        artifact_commits=artifact_commits,
        recovery_attempts=recovery_attempts,
        records=records,
    )
    print(
        json.dumps(
            {"solved": summary["solved"], "puzzles": summary["puzzles"]},
            ensure_ascii=False,
        )
    )
    return 0


def main() -> int:
    try:
        return _main_impl()
    finally:
        while _ACTIVE_FORMAL_LOCKS:
            handle = _ACTIVE_FORMAL_LOCKS.pop()
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                handle.close()


if __name__ == "__main__":
    raise SystemExit(main())

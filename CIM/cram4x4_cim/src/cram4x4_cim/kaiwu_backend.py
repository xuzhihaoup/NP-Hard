"""Kaiwu adapter and factor-perturbed negative-phase sampler.

The module is importable without Kaiwu installed and never reads credentials until a
real ``KaiwuBackend`` is asked to solve a request.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import importlib
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Protocol

import numpy as np

from .encoding import (
    IsingEnergy,
    categorical_to_qubo,
    compile_reference_matrix,
    decode_onehot,
    decode_reference_spin,
    matrix_energy,
    onehot_valid_mask,
    quantize_matrix,
    qubo_to_ising,
    spins_to_binary,
)
from .energy import CategoricalEnergy
from .sampling import SampleBatch
from .sudoku import N_CELLS, N_VALUES, is_valid_solution


class KaiwuUnavailableError(RuntimeError):
    pass


class KaiwuCredentialsError(RuntimeError):
    pass


class KaiwuTaskError(RuntimeError):
    pass


def checkpoint_matrix_hashes(record: Mapping[str, Any]) -> list[str]:
    """Return SDK checkpoint matrix hashes from new or legacy evidence.

    Kaiwu names result files ``<task_name>_<matrix-md5>_results.pkl``.  Older
    versions of this adapter incorrectly called the filename suffix a platform
    task ID.  It is actually the SDK's deterministic MD5 of the submitted
    matrix CSV, so repeated submissions of the same matrix legitimately share
    it.  New evidence uses ``checkpoint_matrix_hashes``; the legacy key remains
    readable so completed experiment artifacts do not need to be rewritten.
    """

    current = record.get("checkpoint_matrix_hashes")
    legacy = record.get("platform_task_ids_from_checkpoint")
    if current is not None and legacy is not None and current != legacy:
        raise ValueError(
            "checkpoint_matrix_hashes disagrees with the deprecated "
            "platform_task_ids_from_checkpoint alias"
        )
    values = current if current is not None else legacy
    if values is None:
        return []
    if not isinstance(values, list) or any(
        not isinstance(value, str) or not value.strip() for value in values
    ):
        raise ValueError("checkpoint matrix hashes must be nonempty strings")
    return list(values)


@dataclass(frozen=True)
class CIMRequest:
    matrix: np.ndarray
    task_name: str
    sample_number: int = 10
    sort_solutions: bool = False
    max_spins: int = 550
    task_mode: str = "sampling"
    requested_device_profile: str = "spqc-550"

    def __post_init__(self) -> None:
        if not 2 <= self.max_spins <= 1000:
            raise ValueError("max_spins must be in [2, 1000]")
        matrix = validate_integer_matrix(self.matrix, max_spins=self.max_spins).copy()
        if not self.task_name.strip():
            raise ValueError("task_name must be nonempty")
        if self.task_mode not in {"sampling", "optimization"}:
            raise ValueError("task_mode must be 'sampling' or 'optimization'")
        if self.task_mode == "sampling" and not 10 <= self.sample_number <= 2000:
            raise ValueError("Kaiwu Sampling sample_number must be in [10, 2000]")
        if not self.requested_device_profile.strip():
            raise ValueError("requested_device_profile must be nonempty")
        known_profiles = {"spqc-550": 550, "spqc-1000": 1000}
        if self.requested_device_profile in known_profiles:
            expected = known_profiles[self.requested_device_profile]
            if self.max_spins != expected:
                raise ValueError(
                    f"profile {self.requested_device_profile!r} requires max_spins={expected}"
                )
        matrix.setflags(write=False)
        object.__setattr__(self, "matrix", matrix)


class CIMBackend(Protocol):
    def solve(self, request: CIMRequest) -> np.ndarray: ...


def validate_integer_matrix(matrix: np.ndarray, *, max_spins: int = 550) -> np.ndarray:
    """Validate the integer matrix contract for an explicit CIM spin capacity."""

    values = np.asarray(matrix)
    if values.ndim != 2 or values.shape[0] != values.shape[1] or values.shape[0] < 2:
        raise ValueError("CIM matrix must be a square matrix with at least two spins")
    if values.shape[0] > max_spins:
        raise ValueError(f"CIM matrix uses {values.shape[0]} spins; maximum is {max_spins}")
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError("CIM matrix must use an integer dtype")
    if values.min(initial=0) < -128 or values.max(initial=0) > 127:
        raise ValueError("CIM matrix coefficients must fit signed 8-bit range")
    if not np.array_equal(values, values.T):
        raise ValueError("CIM matrix must be exactly symmetric")
    if np.any(np.diag(values) != 0):
        raise ValueError("CIM matrix diagonal must be zero")
    if not np.any(values):
        raise ValueError("CIM matrix must not be entirely zero")
    return values.astype(np.int16, copy=False)


def normalize_spin_result(raw: np.ndarray, expected_spins: int) -> np.ndarray:
    """Normalize SDK output without assuming a fixed number of returned rows."""

    states = np.asarray(raw)
    if states.ndim == 1:
        states = states[None, :]
    if states.ndim != 2 or len(states) == 0 or states.shape[1] != expected_spins:
        raise ValueError(
            f"CIM result must have shape (rows, {expected_spins}); got {states.shape}"
        )
    if not np.isfinite(states).all():
        raise ValueError("CIM result contains a non-finite value")
    unique = set(np.unique(states).tolist())
    if unique <= {0, 1}:
        states = states * 2 - 1
    elif not unique <= {-1, 1}:
        raise ValueError(f"CIM result must contain binary/spin values, got {sorted(unique)}")
    return states.astype(np.int8, copy=False)


def pack_blocks(blocks: list[np.ndarray], *, max_spins: int = 550) -> tuple[np.ndarray, list[slice]]:
    """Pack independent integer Hamiltonians into one block-diagonal matrix."""

    if not blocks:
        raise ValueError("at least one block is required")
    normalized = [validate_integer_matrix(block, max_spins=max_spins) for block in blocks]
    total = sum(block.shape[0] for block in normalized)
    if total > max_spins:
        raise ValueError(f"packed matrix uses {total} spins; maximum is {max_spins}")
    packed = np.zeros((total, total), dtype=np.int16)
    slices: list[slice] = []
    start = 0
    for block in normalized:
        stop = start + block.shape[0]
        packed[start:stop, start:stop] = block
        slices.append(slice(start, stop))
        start = stop
    return packed, slices


def select_blockwise_map(
    raw_states: np.ndarray,
    blocks: list[np.ndarray],
    slices: list[slice],
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Choose a separate minimum-energy returned candidate for every packed block."""

    if len(blocks) != len(slices) or not blocks:
        raise ValueError("blocks and slices must be nonempty and aligned")
    expected_spins = slices[-1].stop
    states = normalize_spin_result(raw_states, expected_spins)
    selected: list[np.ndarray] = []
    for block, location in zip(blocks, slices):
        candidates = states[:, location]
        energies = np.asarray(matrix_energy(candidates, block), dtype=np.float64)
        minima = np.flatnonzero(energies == energies.min())
        chosen = int(minima[0] if rng is None else rng.choice(minima))
        selected.append(candidates[chosen].copy())
    return np.stack(selected)


def collect_blockwise_samples(
    raw_states: np.ndarray,
    slices: list[slice],
) -> np.ndarray:
    """Keep every returned row for every packed block.

    A packed CIM row contains one state for each independent block.  If the
    device returns ``R`` rows for ``B`` blocks, this function returns all
    ``R * B`` block states.  It deliberately performs no energy sorting,
    de-duplication, or best-of-N selection so empirical repetition frequencies
    remain available to the negative-phase estimator.
    """

    if not slices:
        raise ValueError("slices must be nonempty")
    expected_spins = slices[-1].stop
    states = normalize_spin_result(raw_states, expected_spins)
    widths = {location.stop - location.start for location in slices}
    if len(widths) != 1:
        raise ValueError("all packed blocks must have the same width")
    return np.concatenate([states[:, location] for location in slices], axis=0)


@dataclass
class FakeCIMBackend:
    """Injectable test backend; callback receives the immutable request object."""

    callback: Callable[[CIMRequest], np.ndarray]
    requests: list[CIMRequest] | None = None

    def __post_init__(self) -> None:
        if self.requests is None:
            self.requests = []

    def solve(self, request: CIMRequest) -> np.ndarray:
        assert self.requests is not None
        self.requests.append(request)
        return normalize_spin_result(self.callback(request), request.matrix.shape[0])


@dataclass
class KaiwuBackend:
    """Thin, lazy Kaiwu 1.4.1 backend with stable-task retry semantics."""

    checkpoint_dir: str | Path = "outputs/kaiwu_checkpoints"
    poll_seconds: float = 5.0
    timeout_seconds: float = 1800.0
    max_attempts: int = 5
    project_no: str | None = None
    solve_records: list[dict[str, Any]] = field(default_factory=list, init=False)
    _kw: Any | None = field(default=None, init=False, repr=False)
    _task_mode: Any | None = field(default=None, init=False, repr=False)

    def _connect(self) -> tuple[Any, Any]:
        if self._kw is not None and self._task_mode is not None:
            return self._kw, self._task_mode
        user_id = os.environ.get("LICENSE_USER_ID")
        sdk_code = os.environ.get("LICENSE_SDK_CODE")
        if not user_id or not sdk_code:
            raise KaiwuCredentialsError(
                "set LICENSE_USER_ID and LICENSE_SDK_CODE in the process environment"
            )
        try:
            kw = importlib.import_module("kaiwu")
            task_mode = importlib.import_module("kaiwu.cim").TaskMode
        except (ImportError, AttributeError) as error:
            raise KaiwuUnavailableError(
                "Kaiwu SDK 1.4.1 is not importable; install the optional kaiwu dependency"
            ) from error
        last_error: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                kw.license.init(user_id, sdk_code)
                break
            except Exception as error:  # SDK license exceptions are not public/stable.
                last_error = error
                if "License download failed" not in str(error) or attempt >= self.max_attempts:
                    raise
                time.sleep(min(5.0 * attempt, 30.0))
        else:  # pragma: no cover - loop either succeeds or raises above.
            raise KaiwuCredentialsError("Kaiwu license initialization failed") from last_error
        checkpoint = Path(self.checkpoint_dir)
        checkpoint.mkdir(parents=True, exist_ok=True)
        kw.common.CheckpointManager.save_dir = str(checkpoint)
        self._kw = kw
        self._task_mode = task_mode
        return kw, task_mode

    def solve(self, request: CIMRequest) -> np.ndarray:
        matrix = validate_integer_matrix(request.matrix, max_spins=request.max_spins)
        if self.poll_seconds <= 0 or self.timeout_seconds <= 0 or self.max_attempts < 1:
            raise ValueError("poll/timeout/max_attempts must be positive")
        kw, task_mode = self._connect()
        started = time.monotonic()
        matrix_hash = hashlib.sha256(matrix.tobytes(order="C")).hexdigest()
        checkpoint = Path(self.checkpoint_dir)
        preexisting_files = sorted(
            path.name for path in checkpoint.glob(f"{request.task_name}_*_results.pkl")
        )
        attempt = 0
        last_error: Exception | None = None
        transient_markers = (
            "SSLError",
            "UNEXPECTED_EOF",
            "Max retries exceeded",
            "ConnectionError",
            "Connection reset",
            "Read timed out",
            "RemoteDisconnected",
        )
        while time.monotonic() - started < self.timeout_seconds:
            try:
                optimizer_kwargs: dict[str, Any] = {
                    "task_name": request.task_name,
                    "wait": False,
                    "task_mode": getattr(task_mode, request.task_mode.upper()),
                }
                if self.project_no is not None:
                    optimizer_kwargs["project_no"] = self.project_no
                if request.task_mode == "sampling":
                    optimizer_kwargs["sample_number"] = request.sample_number
                optimizer = kw.cim.CIMOptimizer(
                    **optimizer_kwargs,
                )
                while time.monotonic() - started < self.timeout_seconds:
                    result = optimizer.solve(
                        matrix,
                        negtail_flip=False,
                        sort_solutions=request.sort_solutions,
                    )
                    if result is not None:
                        normalized = normalize_spin_result(result, matrix.shape[0])
                        result_files = sorted(
                            path.name
                            for path in checkpoint.glob(
                                f"{request.task_name}_*_results.pkl"
                            )
                        )
                        checkpoint_hashes: list[str] = []
                        prefix = f"{request.task_name}_"
                        suffix = "_results.pkl"
                        for filename in result_files:
                            if filename.startswith(prefix) and filename.endswith(suffix):
                                checkpoint_hashes.append(
                                    filename[len(prefix) : -len(suffix)]
                                )
                        self.solve_records.append(
                            {
                                "source": "kaiwu.cim.CIMOptimizer.solve",
                                "task_name": request.task_name,
                                "task_mode": request.task_mode,
                                "project_no": self.project_no,
                                "requested_device_profile": request.requested_device_profile,
                                "max_spins": request.max_spins,
                                "submitted_spins": int(matrix.shape[0]),
                                "matrix_sha256": matrix_hash,
                                "matrix_minimum": int(matrix.min()),
                                "matrix_maximum": int(matrix.max()),
                                "returned_shape": list(normalized.shape),
                                "result_sha256": hashlib.sha256(
                                    np.ascontiguousarray(normalized).tobytes(order="C")
                                ).hexdigest(),
                                "checkpoint_preexisting": bool(preexisting_files),
                                "checkpoint_result_files": result_files,
                                "checkpoint_matrix_hashes": checkpoint_hashes,
                                # Compatibility alias for artifacts/readers created
                                # before the suffix semantics were audited.  These
                                # values are matrix MD5s, never platform task IDs.
                                "platform_task_ids_from_checkpoint": checkpoint_hashes,
                                "platform_task_ids_from_checkpoint_deprecated": True,
                                "checkpoint_suffix_semantics": (
                                    "SDK MD5 of submitted matrix CSV; not a platform "
                                    "task ID"
                                ),
                                "elapsed_seconds": time.monotonic() - started,
                                "capacity_over_550_verified_by_result": bool(
                                    matrix.shape[0] > 550
                                ),
                            }
                        )
                        return normalized
                    remaining = self.timeout_seconds - (time.monotonic() - started)
                    if remaining <= 0:
                        break
                    time.sleep(min(self.poll_seconds, remaining))
            except Exception as error:  # SDK/network exception hierarchy is not stable.
                last_error = error
                message = str(error)
                if "非标准矩阵文件" in message or "Non-standard matrix file" in message:
                    raise KaiwuTaskError("Kaiwu rejected the submitted matrix") from error
                if "补充配额" in message or "资源不足" in message:
                    raise KaiwuTaskError(
                        f"Kaiwu {request.task_mode} quota or resource is unavailable"
                    ) from error
                attempt += 1
                transient = any(marker in message for marker in transient_markers)
                if not transient or attempt >= self.max_attempts:
                    raise
                time.sleep(min(5.0 * attempt, 30.0))
        raise TimeoutError(
            f"Kaiwu task {request.task_name!r} exceeded {self.timeout_seconds:g} seconds"
        ) from last_error


def sample_gumbel(shape: tuple[int, ...], scale: float, rng: np.random.Generator) -> np.ndarray:
    if scale < 0 or not np.isfinite(scale):
        raise ValueError("Gumbel scale must be finite and nonnegative")
    if scale == 0:
        return np.zeros(shape, dtype=np.float64)
    uniform = np.clip(rng.random(shape), 1e-12, 1.0 - 1e-12)
    return -scale * np.log(-np.log(uniform))


def perturb_ising_factors(
    ising: IsingEnergy,
    *,
    unary_scale: float,
    pairwise_scale: float,
    rng: np.random.Generator,
) -> IsingEnergy:
    """Apply unary and pair-factor Gumbel rewards for approximate perturb-and-MAP."""

    if unary_scale < 0 or pairwise_scale < 0:
        raise ValueError("perturbation scales must be nonnegative")
    bias = ising.bias.copy()
    coupling = ising.coupling.copy()
    plus = sample_gumbel((ising.n_spins,), unary_scale, rng)
    minus = sample_gumbel((ising.n_spins,), unary_scale, rng)
    bias += 0.5 * (plus - minus)

    if ising.n_spins > 1 and pairwise_scale:
        edge_scale = pairwise_scale / np.sqrt(ising.n_spins - 1)
        for left in range(ising.n_spins):
            for right in range(left + 1, ising.n_spins):
                pp, pm, mp, mm = sample_gumbel((4,), edge_scale, rng)
                left_linear = (pp + pm - mp - mm) / 4.0
                right_linear = (pp - pm + mp - mm) / 4.0
                pair = (pp - pm - mp + mm) / 4.0
                bias[left] += left_linear
                bias[right] += right_linear
                coupling[left, right] += pair
                coupling[right, left] += pair
    return IsingEnergy(bias, coupling, ising.offset)


@dataclass
class KaiwuPerturbAndMapSampler:
    """Factor-perturbed CIM sampler with an explicit candidate-retention policy.

    ``blockwise_map`` implements the historical perturb-and-MAP behavior: one
    lowest-integer-energy candidate is retained per perturbation block.
    ``all_returned`` keeps every returned candidate for every block and is the
    policy required when CIM Sampling frequencies are used for negative-phase
    moment estimation.
    """

    backend: CIMBackend
    onehot_penalty: float = 4.0
    matrix_scale: float = 32.0
    unary_scale: float = 0.2
    pairwise_scale: float = 0.9
    inner_sample_number: int = 10
    max_physical_spins: int = 550
    requested_device_profile: str = "spqc-550"
    task_mode: str = "sampling"
    candidate_policy: str = "blockwise_map"
    fill_device_capacity: bool = False
    maximum_submission_factor: int = 4
    maximum_remote_tasks: int = 64
    maximum_quantization_resamples: int = 20
    canonicalize_gauge: bool = True
    task_prefix: str = "cram4x4_neg"
    remote_tasks_used: int = field(default=0, init=False)

    def sample(
        self,
        energy: CategoricalEnergy,
        n_samples: int,
        temperature: float,
        rng: np.random.Generator,
        *,
        step: int = 0,
    ) -> SampleBatch:
        if n_samples < 1 or temperature <= 0 or not np.isfinite(temperature):
            raise ValueError("n_samples and temperature must be positive")
        if (
            self.maximum_submission_factor < 1
            or self.maximum_remote_tasks < 1
            or self.maximum_quantization_resamples < 0
        ):
            raise ValueError("submission/task budgets must be positive and resamples nonnegative")
        if not 2 <= self.max_physical_spins <= 1000:
            raise ValueError("max_physical_spins must be in [2, 1000]")
        if self.task_mode not in {"sampling", "optimization"}:
            raise ValueError("task_mode must be 'sampling' or 'optimization'")
        if self.candidate_policy not in {"blockwise_map", "all_returned"}:
            raise ValueError(
                "candidate_policy must be 'blockwise_map' or 'all_returned'"
            )
        if self.candidate_policy == "all_returned" and self.task_mode != "sampling":
            raise ValueError("all_returned candidates require Kaiwu Sampling mode")
        known_profiles = {"spqc-550": 550, "spqc-1000": 1000}
        if self.requested_device_profile in known_profiles:
            expected = known_profiles[self.requested_device_profile]
            if self.max_physical_spins != expected:
                raise ValueError(
                    f"profile {self.requested_device_profile!r} requires "
                    f"max_physical_spins={expected}"
                )
        canonical = energy.canonicalized() if self.canonicalize_gauge else energy
        base = qubo_to_ising(categorical_to_qubo(canonical, self.onehot_penalty))
        try:
            quantize_matrix(compile_reference_matrix(base), self.matrix_scale)
        except OverflowError as error:
            raise OverflowError(
                "the unperturbed model already exceeds the integer coefficient range; "
                "lower matrix_scale or model parameter range"
            ) from error
        physical_per_block = base.n_spins + 1
        blocks_per_task = self.max_physical_spins // physical_per_block
        if blocks_per_task < 1:
            raise ValueError(
                f"one perturbation needs {physical_per_block} physical spins, exceeding "
                f"the {self.max_physical_spins}-spin device limit"
            )
        accepted: list[np.ndarray] = []
        accepted_task_indices: list[int] = []
        submitted = 0
        shard = 0
        task_names: list[str] = []
        packed_matrix_hashes: list[str] = []
        raw_result_hashes: list[str] = []
        backend_task_records: list[dict[str, Any]] = []
        submitted_blocks_per_task: list[int] = []
        quantization_max: list[float] = []
        quantization_resamples = 0
        candidates_per_block = (
            self.inner_sample_number if self.candidate_policy == "all_returned" else 1
        )
        minimum_blocks = max(1, int(np.ceil(n_samples / candidates_per_block)))
        raw_limit = minimum_blocks * self.maximum_submission_factor
        limit = (
            int(np.ceil(raw_limit / blocks_per_task)) * blocks_per_task
            if self.fill_device_capacity
            else raw_limit
        )
        returned_rows_per_task: list[int] = []
        candidate_states_before_onehot = 0
        per_block_sampling: list[dict[str, Any]] = []

        while len(accepted) < n_samples and submitted < limit:
            if self.fill_device_capacity:
                # Extra accepted states are discarded after decoding; this avoids
                # a long tail of one-block tasks when only one sample is missing.
                block_count = min(blocks_per_task, limit - submitted)
            else:
                blocks_needed = max(
                    1,
                    int(
                        np.ceil(
                            (n_samples - len(accepted)) / candidates_per_block
                        )
                    ),
                )
                block_count = min(
                    blocks_per_task,
                    limit - submitted,
                    blocks_needed,
                )
            integer_blocks: list[np.ndarray] = []
            for _ in range(block_count):
                for attempt in range(self.maximum_quantization_resamples + 1):
                    perturbed = perturb_ising_factors(
                        base,
                        unary_scale=self.unary_scale * temperature,
                        pairwise_scale=self.pairwise_scale * temperature,
                        rng=rng,
                    )
                    try:
                        quantized = quantize_matrix(
                            compile_reference_matrix(perturbed), self.matrix_scale
                        )
                        break
                    except OverflowError:
                        if attempt >= self.maximum_quantization_resamples:
                            raise RuntimeError(
                                "factor perturbations repeatedly overflowed the integer range; "
                                "lower perturbation scales or matrix_scale"
                            )
                        quantization_resamples += 1
                integer_blocks.append(quantized.integer)
                quantization_max.append(quantized.maximum_absolute_error)
            packed, slices = pack_blocks(integer_blocks, max_spins=self.max_physical_spins)
            packed_full_hash = hashlib.sha256(packed.tobytes(order="C")).hexdigest()
            packed_hash = packed_full_hash[:12]
            task_name = (
                f"{self.task_prefix}_{self.task_mode}_m{self.max_physical_spins}"
                f"_s{step:04d}_p{shard:04d}"
                f"_n{self.inner_sample_number}_{packed_hash}"
            )
            request = CIMRequest(
                packed,
                task_name,
                sample_number=self.inner_sample_number,
                sort_solutions=False,
                max_spins=self.max_physical_spins,
                task_mode=self.task_mode,
                requested_device_profile=self.requested_device_profile,
            )
            if self.remote_tasks_used >= self.maximum_remote_tasks:
                raise RuntimeError(
                    f"remote task budget exhausted ({self.maximum_remote_tasks}); "
                    "raise the explicit budget only after reviewing cost"
                )
            self.remote_tasks_used += 1
            raw = self.backend.solve(request)
            normalized_raw = normalize_spin_result(raw, packed.shape[0])
            returned_rows_per_task.append(len(normalized_raw))
            raw_result_hashes.append(
                hashlib.sha256(np.ascontiguousarray(raw).tobytes(order="C")).hexdigest()
            )
            if type(self.backend) is KaiwuBackend:
                if not self.backend.solve_records:
                    raise RuntimeError("Kaiwu backend returned without an audit record")
                record = self.backend.solve_records[-1]
                if record.get("task_name") != task_name:
                    raise RuntimeError("Kaiwu backend audit record does not match request")
                backend_task_records.append(dict(record))
            if self.candidate_policy == "all_returned":
                retained_blocks: list[np.ndarray] = []
                for block_in_task, (integer_block, location) in enumerate(
                    zip(integer_blocks, slices)
                ):
                    block_raw = normalized_raw[:, location]
                    block_logical = decode_reference_spin(block_raw)
                    block_binary = spins_to_binary(block_logical)
                    block_valid = onehot_valid_mask(
                        block_binary, energy.n_variables, energy.n_values
                    )
                    block_decoded = decode_onehot(
                        block_binary[block_valid],
                        energy.n_variables,
                        energy.n_values,
                    )
                    block_energies = np.asarray(
                        matrix_energy(block_raw, integer_block), dtype=np.float64
                    )
                    minimum_energy = float(block_energies.min())
                    if len(block_decoded):
                        _, multiplicities = np.unique(
                            block_decoded, axis=0, return_counts=True
                        )
                        unique_valid = int(len(multiplicities))
                        maximum_frequency = float(multiplicities.max() / len(block_decoded))
                        frequency_effective_states = float(
                            len(block_decoded) ** 2
                            / np.square(multiplicities.astype(np.float64)).sum()
                        )
                    else:
                        unique_valid = 0
                        maximum_frequency = 0.0
                        frequency_effective_states = 0.0
                    per_block_sampling.append(
                        {
                            "task_index": shard,
                            "block_in_task": block_in_task,
                            "returned_rows": int(len(block_raw)),
                            "onehot_valid": int(block_valid.sum()),
                            "onehot_invalid": int((~block_valid).sum()),
                            "onehot_valid_rate": float(block_valid.mean()),
                            "unique_valid_states": unique_valid,
                            "duplicate_rate": float(
                                1.0 - unique_valid / len(block_decoded)
                                if len(block_decoded)
                                else 0.0
                            ),
                            "maximum_state_frequency": maximum_frequency,
                            "frequency_effective_states": frequency_effective_states,
                            "integer_energy_minimum": minimum_energy,
                            "integer_energy_mean": float(block_energies.mean()),
                            "integer_energy_standard_deviation": float(
                                block_energies.std()
                            ),
                            "minimum_energy_hit_rate": float(
                                np.mean(block_energies == minimum_energy)
                            ),
                            "unique_integer_energies": int(
                                len(np.unique(block_energies))
                            ),
                        }
                    )
                    retained_blocks.append(block_raw)
                retained_raw = np.concatenate(retained_blocks, axis=0)
            else:
                retained_raw = select_blockwise_map(
                    normalized_raw, integer_blocks, slices, rng=rng
                )
            candidate_states_before_onehot += len(retained_raw)
            logical = decode_reference_spin(retained_raw)
            binary = spins_to_binary(logical)
            valid = onehot_valid_mask(binary, energy.n_variables, energy.n_values)
            if valid.any():
                decoded = decode_onehot(
                    binary[valid], energy.n_variables, energy.n_values
                )
                accepted.extend(decoded)
                if self.candidate_policy == "blockwise_map":
                    accepted_task_indices.extend([shard] * len(decoded))
            submitted += block_count
            submitted_blocks_per_task.append(block_count)
            task_names.append(task_name)
            packed_matrix_hashes.append(packed_full_hash)
            shard += 1

        if len(accepted) < n_samples:
            raise RuntimeError(
                f"only {len(accepted)} valid one-hot states from {submitted} perturbations; "
                "increase onehot_penalty or maximum_submission_factor"
            )
        # For empirical Sampling frequencies, every valid state returned by the
        # final remote task must remain in the estimator.  Truncating here would
        # silently bias frequencies toward earlier rows/blocks.  Historical MAP
        # callers retain the exact-size behavior expected by inference code.
        retained = (
            accepted
            if self.candidate_policy == "all_returned"
            else accepted[:n_samples]
        )
        states = np.asarray(retained, dtype=np.int64)
        retained_task_indices = (
            accepted_task_indices[: len(states)]
            if self.candidate_policy == "blockwise_map"
            else []
        )
        real_hardware_backend = type(self.backend) is KaiwuBackend
        diagnostics: dict[str, Any] = {
            "sampler": (
                "kaiwu_factor_perturbed_sampling"
                if self.candidate_policy == "all_returned"
                else "kaiwu_factor_perturb_and_map"
            ),
            "evidence": "real-cim" if real_hardware_backend else "non-hardware-backend",
            "hardware_generated": real_hardware_backend,
            "approximate_boltzmann": True,
            # Fail-closed provenance: these explicit fields let downstream
            # training/report code prove that no software sampler, fallback,
            # or Sudoku-oracle filtering altered the CIM negative states.
            "fallback_backend": None,
            "software_negative_samples": 0,
            "sudoku_filter_on_negative_states": False,
            "post_cim_gibbs_sweeps": 0,
            "post_cim_local_moves": 0,
            "invalid_encoding_policy": "reject_and_resubmit",
            "requested_samples": n_samples,
            "returned_samples": len(states),
            "candidate_policy": self.candidate_policy,
            "all_returned_samples_used": self.candidate_policy == "all_returned",
            "returned_sample_task_indices": retained_task_indices,
            "submitted_perturbations": submitted,
            "returned_rows_per_task": returned_rows_per_task,
            "candidate_states_before_onehot": candidate_states_before_onehot,
            "independent_factor_perturbations": submitted,
            "per_block_sampling": per_block_sampling,
            "onehot_valid_candidates": len(accepted),
            "onehot_invalid_candidates": candidate_states_before_onehot - len(accepted),
            "discarded_valid_candidates": (
                0
                if self.candidate_policy == "all_returned"
                else len(accepted) - len(states)
            ),
            "onehot_valid_rate": len(accepted) / candidate_states_before_onehot,
            "tasks": len(task_names),
            "cumulative_remote_tasks": self.remote_tasks_used,
            "task_names": task_names,
            "submitted_blocks_per_task": submitted_blocks_per_task,
            "packed_matrix_sha256": packed_matrix_hashes,
            "raw_result_sha256": raw_result_hashes,
            "backend_task_records": backend_task_records,
            "task_mode": self.task_mode,
            "fill_device_capacity": self.fill_device_capacity,
            "requested_device_profile": self.requested_device_profile,
            # The SDK has no device selector.  A requested profile becomes verified
            # only after the platform task metadata/console identifies the resource.
            "device_resource_verified": False,
            "logical_spins_per_block": base.n_spins,
            "physical_spins_per_block": physical_per_block,
            "blocks_per_task": blocks_per_task,
            "matrix_scale": self.matrix_scale,
            "gauge_canonicalized": self.canonicalize_gauge,
            "quantization_resamples": quantization_resamples,
            "maximum_quantization_error": float(max(quantization_max, default=0.0)),
            "unique_states": int(len(np.unique(states, axis=0))),
        }
        if energy.n_variables == N_CELLS and energy.n_values == N_VALUES:
            diagnostics["sudoku_valid_rate"] = float(
                np.mean([is_valid_solution(state) for state in states])
            )
        return SampleBatch(states, diagnostics)

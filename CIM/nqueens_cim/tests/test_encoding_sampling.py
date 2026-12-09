from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from cram4x4_cim.encoding import QUBO, binary_to_spins
from cram4x4_cim.kaiwu_backend import FakeCIMBackend, pack_blocks

from nqueens_cim.encoding import binary_energy_to_ising, encode_binary_energy
from nqueens_cim.sampling import BinaryCIMSampler


@dataclass(frozen=True)
class StubBinaryEnergy:
    qubo: QUBO

    def to_qubo(self) -> QUBO:
        return self.qubo


def _zero_energy(bits: int) -> StubBinaryEnergy:
    return StubBinaryEnergy(
        QUBO(
            linear=np.zeros(bits, dtype=np.float64),
            quadratic=np.zeros((bits, bits), dtype=np.float64),
        )
    )


def _physical(binary: np.ndarray, references: int, gauge: int = 1) -> np.ndarray:
    logical = binary_to_spins(np.asarray(binary, dtype=np.int8)) * gauge
    refs = np.full(references, gauge, dtype=np.int8)
    return np.concatenate([logical, refs])


def test_binary_qubo_ising_multireference_energy_identity() -> None:
    rng = np.random.default_rng(17)
    linear = rng.normal(size=5)
    upper = np.triu(rng.normal(size=(5, 5)), 1)
    quadratic = upper + upper.T
    energy = StubBinaryEnergy(QUBO(linear=linear, quadratic=quadratic, offset=1.3))
    ising = binary_energy_to_ising(energy)
    encoded = encode_binary_energy(
        energy,
        reference_spins=4,
        synchronization_penalty=1.25,
    )
    for _ in range(20):
        binary = rng.integers(0, 2, size=5, dtype=np.int8)
        for gauge in (-1, 1):
            physical = _physical(binary, 4, gauge)
            assert encoded.energy(physical) == pytest.approx(
                energy.qubo.energy(binary), abs=1e-12
            )
            assert ising.energy(binary_to_spins(binary)) == pytest.approx(
                energy.qubo.energy(binary), abs=1e-12
            )


def test_n8_four_reference_blocks_fill_550_capacity() -> None:
    sampler = BinaryCIMSampler(
        backend=FakeCIMBackend(lambda request: np.ones((10, request.matrix.shape[0]))),
        evidence_dir="unused",
        task_prefix="capacity",
        reference_spins=4,
        unary_scale=0.0,
        pairwise_scale=0.0,
        sample_number=10,
    )
    blocks, metadata, logical = sampler._compile_blocks(
        _zero_energy(64),
        perturbations=9,
        temperature=1.0,
        rng=np.random.default_rng(5),
    )
    assert logical == 64
    assert all(block.shape == (68, 68) for block in blocks)
    assert len(metadata) == 9
    packed, slices = pack_blocks(blocks[:8], max_spins=550)
    assert packed.shape == (544, 544)
    assert len(slices) == 8
    with pytest.raises(ValueError, match="maximum"):
        pack_blocks(blocks[:9], max_spins=550)


def test_pairwise_factor_gumbel_is_recorded_and_survives() -> None:
    sampler = BinaryCIMSampler(
        backend=FakeCIMBackend(lambda request: np.ones((10, request.matrix.shape[0]))),
        evidence_dir="unused",
        task_prefix="pairwise",
        reference_spins=4,
        unary_scale=0.0,
        pairwise_scale=0.5,
        quantization_scale_ceiling=128.0,
        sample_number=10,
    )
    _, metadata, _ = sampler._compile_blocks(
        _zero_energy(6),
        perturbations=3,
        temperature=1.0,
        rng=np.random.default_rng(8),
    )
    assert all(
        record["pairwise_perturbations_nonzero_before_quantization"] == 15
        for record in metadata
    )
    assert all(
        record["pairwise_perturbations_nonzero_after_quantization"] > 0
        for record in metadata
    )
    assert all(record["unary_scale"] == 0.0 for record in metadata)
    assert all(record["pairwise_scale"] == 0.5 for record in metadata)


def test_blockwise_map_keeps_illegal_empty_board_without_oracle_replacement() -> None:
    n = 4
    bits = n * n
    energy = StubBinaryEnergy(
        QUBO(
            linear=np.full(bits, 4.0, dtype=np.float64),
            quadratic=np.zeros((bits, bits), dtype=np.float64),
        )
    )
    empty = np.zeros(bits, dtype=np.int8)
    valid = np.zeros(bits, dtype=np.int8)
    valid[np.arange(n) * n + np.asarray([1, 3, 0, 2])] = 1
    empty_physical = _physical(empty, 4)
    valid_physical = _physical(valid, 4)

    def callback(request):
        assert request.matrix.shape == (20, 20)
        return np.stack([empty_physical] * 5 + [valid_physical] * 5)

    with TemporaryDirectory() as directory:
        sampler = BinaryCIMSampler(
            backend=FakeCIMBackend(callback),
            evidence_dir=directory,
            task_prefix="no_oracle",
            reference_spins=4,
            unary_scale=0.0,
            pairwise_scale=0.0,
            sample_number=10,
        )
        batch = sampler.sample(
            energy,
            perturbations=1,
            temperature=1.0,
            rng=np.random.default_rng(11),
            step=0,
        )
        record = batch.diagnostics["task_records"][0]["blocks"][0]
        assert Path(batch.diagnostics["pre_registered_schedule_path"]).is_file()

    np.testing.assert_array_equal(batch.states[0], empty)
    assert batch.states[0].sum() == 0
    assert record["selected_row_index"] == 0
    assert record["selected_reference_aligned"] is True
    assert batch.diagnostics["nqueens_oracle_filtering"] is False
    assert batch.diagnostics["post_cim_gibbs_sweeps"] == 0
    assert batch.diagnostics["post_cim_local_moves"] == 0


def test_104_n8_perturbations_use_13_full_550_tasks() -> None:
    def callback(request):
        block_count = request.matrix.shape[0] // 68
        one_block = _physical(np.zeros(64, dtype=np.int8), 4)
        row = np.tile(one_block, block_count)
        return np.repeat(row[None, :], 10, axis=0)

    backend = FakeCIMBackend(callback)
    with TemporaryDirectory() as directory:
        sampler = BinaryCIMSampler(
            backend=backend,
            evidence_dir=directory,
            task_prefix="n8_104",
            reference_spins=4,
            unary_scale=0.0,
            pairwise_scale=0.0,
            sample_number=10,
        )
        batch = sampler.sample(
            _zero_energy(64),
            perturbations=104,
            temperature=1.0,
            rng=np.random.default_rng(19),
            step=2,
        )

    assert len(backend.requests) == 13
    assert {request.matrix.shape for request in backend.requests} == {(544, 544)}
    assert batch.states.shape == (104, 64)
    assert batch.diagnostics["tasks"] == 13
    assert batch.diagnostics["blocks_per_task"] == 8
    np.testing.assert_array_equal(
        batch.source_perturbation_ids, np.arange(104)
    )


def test_complete_task_cache_is_recomputed_and_never_resubmitted() -> None:
    calls = 0

    def callback(request):
        nonlocal calls
        calls += 1
        row = _physical(np.zeros(16, dtype=np.int8), 4)
        return np.repeat(row[None, :], 10, axis=0)

    backend = FakeCIMBackend(callback)
    with TemporaryDirectory() as directory:
        first = BinaryCIMSampler(
            backend=backend,
            evidence_dir=directory,
            task_prefix="cache",
            reference_spins=4,
            unary_scale=0.0,
            pairwise_scale=0.0,
            sample_number=10,
            maximum_remote_tasks=2,
        )
        first_batch = first.sample(
            _zero_energy(16),
            perturbations=1,
            temperature=1.0,
            rng=np.random.default_rng(31),
            step=0,
        )
        second = BinaryCIMSampler(
            backend=backend,
            evidence_dir=directory,
            task_prefix="cache",
            reference_spins=4,
            unary_scale=0.0,
            pairwise_scale=0.0,
            sample_number=10,
            maximum_remote_tasks=2,
        )
        replay = second.sample(
            _zero_energy(16),
            perturbations=1,
            temperature=1.0,
            rng=np.random.default_rng(31),
            step=0,
        )

    assert calls == 1
    assert len(backend.requests) == 1
    assert replay.diagnostics["fresh_submissions"] == 0
    assert replay.diagnostics["complete_cache_reuses"] == 1
    assert replay.diagnostics["remote_tasks_used"] == 1
    np.testing.assert_array_equal(replay.states, first_batch.states)


def test_cached_raw_tamper_fails_closed_without_backend_call() -> None:
    def callback(request):
        row = _physical(np.zeros(16, dtype=np.int8), 4)
        return np.repeat(row[None, :], 10, axis=0)

    backend = FakeCIMBackend(callback)
    with TemporaryDirectory() as directory:
        sampler = BinaryCIMSampler(
            backend=backend,
            evidence_dir=directory,
            task_prefix="tamper",
            reference_spins=4,
            unary_scale=0.0,
            pairwise_scale=0.0,
            sample_number=10,
        )
        sampler.sample(
            _zero_energy(16),
            perturbations=1,
            temperature=1.0,
            rng=np.random.default_rng(37),
            step=0,
        )
        raw_path = Path(directory) / "raw_tasks" / "step_0000_task_0000.npz"
        with np.load(raw_path) as archive:
            raw = np.asarray(archive["spins"]).copy()
        raw[0, 0] *= -1
        np.savez_compressed(raw_path, spins=raw)
        replay = BinaryCIMSampler(
            backend=backend,
            evidence_dir=directory,
            task_prefix="tamper",
            reference_spins=4,
            unary_scale=0.0,
            pairwise_scale=0.0,
            sample_number=10,
        )
        with pytest.raises(RuntimeError, match="raw_result_sha256"):
            replay.sample(
                _zero_energy(16),
                perturbations=1,
                temperature=1.0,
                rng=np.random.default_rng(37),
                step=0,
            )

    assert len(backend.requests) == 1


def test_remote_task_budget_prevents_submitting_more_than_authorized() -> None:
    def callback(request):
        block_count = request.matrix.shape[0] // 68
        row = np.tile(_physical(np.zeros(64, dtype=np.int8), 4), block_count)
        return np.repeat(row[None, :], 10, axis=0)

    backend = FakeCIMBackend(callback)
    with TemporaryDirectory() as directory:
        sampler = BinaryCIMSampler(
            backend=backend,
            evidence_dir=directory,
            task_prefix="budget",
            reference_spins=4,
            unary_scale=0.0,
            pairwise_scale=0.0,
            sample_number=10,
            maximum_remote_tasks=1,
        )
        with pytest.raises(RuntimeError, match="budget exhausted"):
            sampler.sample(
                _zero_energy(64),
                perturbations=9,
                temperature=1.0,
                rng=np.random.default_rng(41),
                step=0,
            )

    assert len(backend.requests) == 0
    assert sampler.remote_tasks_used == 0


def test_input_only_interruption_recovers_with_same_task_identity() -> None:
    def fail_after_input(request):
        raise ConnectionError("simulated interruption before result commit")

    with TemporaryDirectory() as directory:
        failed_backend = FakeCIMBackend(fail_after_input)
        failed = BinaryCIMSampler(
            backend=failed_backend,
            evidence_dir=directory,
            task_prefix="input_recovery",
            reference_spins=4,
            unary_scale=0.0,
            pairwise_scale=0.0,
            sample_number=10,
        )
        with pytest.raises(ConnectionError):
            failed.sample(
                _zero_energy(16),
                perturbations=1,
                temperature=1.0,
                rng=np.random.default_rng(43),
                step=0,
            )
        assert (
            Path(directory) / "inputs" / "step_0000_task_0000.npy"
        ).is_file()
        assert not (
            Path(directory) / "raw_tasks" / "step_0000_task_0000.npz"
        ).exists()

        def callback(request):
            row = _physical(np.zeros(16, dtype=np.int8), 4)
            return np.repeat(row[None, :], 10, axis=0)

        recovered_backend = FakeCIMBackend(callback)
        recovered = BinaryCIMSampler(
            backend=recovered_backend,
            evidence_dir=directory,
            task_prefix="input_recovery",
            reference_spins=4,
            unary_scale=0.0,
            pairwise_scale=0.0,
            sample_number=10,
        )
        batch = recovered.sample(
            _zero_energy(16),
            perturbations=1,
            temperature=1.0,
            rng=np.random.default_rng(43),
            step=0,
        )

    assert len(recovered_backend.requests) == 1
    assert (
        batch.diagnostics["task_records"][0]["recovery_classification"]
        == "input-only-recovery"
    )
    assert batch.diagnostics["input_only_recoveries"] == 1

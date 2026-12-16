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


def test_learned_K_survival_excludes_pairwise_gumbel_noise() -> None:
    quadratic = np.zeros((6, 6), dtype=np.float64)
    quadratic[0, 1] = quadratic[1, 0] = 1.0
    # This is a genuinely learned, nonzero K coefficient, but at scale 128
    # its encoded logical-logical matrix entry rounds to zero.
    quadratic[2, 3] = quadratic[3, 2] = 0.004
    energy = StubBinaryEnergy(
        QUBO(linear=np.zeros(6), quadratic=quadratic)
    )
    sampler = BinaryCIMSampler(
        backend=FakeCIMBackend(
            lambda request: np.ones((10, request.matrix.shape[0]))
        ),
        evidence_dir="unused",
        task_prefix="learned_k",
        unary_scale=0.0,
        # Nonzero factor noise must not inflate the learned-K denominator.
        pairwise_scale=0.5,
        sample_number=10,
    )
    _, metadata, _ = sampler._compile_blocks(
        energy,
        perturbations=3,
        temperature=1.0,
        rng=np.random.default_rng(91),
    )

    assert all(
        record["learned_K_nonzero_before_quantization"] == 2
        for record in metadata
    )
    assert all(
        record["learned_K_nonzero_after_quantization"] == 1
        for record in metadata
    )
    assert all(record["learned_K_survival_rate"] == 0.5 for record in metadata)
    assert all(
        record["pairwise_perturbations_nonzero_before_quantization"] == 15
        for record in metadata
    )


def test_zero_learned_K_has_vacuous_full_survival() -> None:
    sampler = BinaryCIMSampler(
        backend=FakeCIMBackend(
            lambda request: np.ones((10, request.matrix.shape[0]))
        ),
        evidence_dir="unused",
        task_prefix="zero_learned_k",
        unary_scale=0.0,
        pairwise_scale=0.5,
        sample_number=10,
    )
    _, metadata, _ = sampler._compile_blocks(
        _zero_energy(6),
        perturbations=2,
        temperature=1.0,
        rng=np.random.default_rng(92),
    )

    assert all(
        record["learned_K_nonzero_before_quantization"] == 0
        for record in metadata
    )
    assert all(
        record["learned_K_nonzero_after_quantization"] == 0
        for record in metadata
    )
    assert all(record["learned_K_survival_rate"] == 1.0 for record in metadata)


def test_step_diagnostics_aggregate_quantization_metrics() -> None:
    quadratic = np.zeros((6, 6), dtype=np.float64)
    quadratic[0, 1] = quadratic[1, 0] = 1.0
    energy = StubBinaryEnergy(
        QUBO(linear=np.linspace(-0.2, 0.2, 6), quadratic=quadratic)
    )

    def callback(request):
        return np.ones((10, request.matrix.shape[0]), dtype=np.int8)

    with TemporaryDirectory() as directory:
        sampler = BinaryCIMSampler(
            backend=FakeCIMBackend(callback),
            evidence_dir=directory,
            task_prefix="aggregate_quantization",
            unary_scale=0.2,
            pairwise_scale=0.5,
            sample_number=10,
        )
        batch = sampler.sample(
            energy,
            perturbations=3,
            temperature=1.0,
            rng=np.random.default_rng(93),
            step=0,
        )

    blocks = [
        block
        for task in batch.diagnostics["task_records"]
        for block in task["blocks"]
    ]
    diagnostics = batch.diagnostics
    assert diagnostics["integer_minimum"] == min(
        block["integer_minimum"] for block in blocks
    )
    assert diagnostics["integer_maximum"] == max(
        block["integer_maximum"] for block in blocks
    )
    assert diagnostics["total_nonzero_coefficients"] == sum(
        block["nonzero_coefficients"] for block in blocks
    )
    assert diagnostics["total_nonzero_to_zero"] == sum(
        block["nonzero_to_zero"] for block in blocks
    )
    assert diagnostics["total_nonzero_to_zero_rate"] == pytest.approx(
        diagnostics["total_nonzero_to_zero"]
        / diagnostics["total_nonzero_coefficients"]
    )
    unary_rates = [
        block["unary_reference_perturbation_survival_rate"]
        for block in blocks
    ]
    pair_rates = [
        block["pairwise_perturbation_survival_rate"] for block in blocks
    ]
    assert diagnostics["minimum_unary_perturbation_survival_rate"] == min(
        unary_rates
    )
    assert diagnostics["mean_unary_perturbation_survival_rate"] == pytest.approx(
        np.mean(unary_rates)
    )
    assert diagnostics["minimum_pairwise_perturbation_survival_rate"] == min(
        pair_rates
    )
    assert diagnostics["mean_pairwise_perturbation_survival_rate"] == pytest.approx(
        np.mean(pair_rates)
    )
    assert diagnostics["learned_K_nonzero_before_quantization"] == 1
    assert diagnostics["learned_K_nonzero_after_quantization"] == 1
    assert diagnostics["learned_K_survival_rate"] == 1.0
    assert diagnostics["exact_zero_to_nonzero"] == 0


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


def test_all_returned_keeps_every_aligned_row_with_duplicates() -> None:
    bits = 16
    empty = np.zeros(bits, dtype=np.int8)
    full = np.ones(bits, dtype=np.int8)

    def callback(request):
        assert request.sample_number == 10
        assert request.sort_solutions is False
        assert request.matrix.shape == (40, 40)
        rows = []
        for row_index in range(10):
            first = _physical(empty if row_index < 4 else full, 4)
            second = _physical(empty, 4)
            if row_index == 0:
                second = second.copy()
                second[-1] *= -1
            rows.append(np.concatenate([first, second]))
        return np.stack(rows)

    with TemporaryDirectory() as directory:
        sampler = BinaryCIMSampler(
            backend=FakeCIMBackend(callback),
            evidence_dir=directory,
            task_prefix="all_returned",
            reference_spins=4,
            unary_scale=0.0,
            pairwise_scale=0.0,
            sample_number=10,
            candidate_policy="all_returned",
        )
        batch = sampler.sample(
            _zero_energy(bits),
            perturbations=2,
            temperature=1.0,
            rng=np.random.default_rng(12),
            step=0,
        )

    assert batch.states.shape == (19, bits)
    assert sorted(np.bincount(batch.source_perturbation_ids).tolist()) == [9, 10]
    assert int(np.sum(batch.states.sum(axis=1) == 0)) == 13
    diagnostics = batch.diagnostics
    assert diagnostics["candidate_policy"] == "all_returned"
    assert diagnostics["all_returned_samples_used"] is True
    assert diagnostics["returned_block_rows"] == 20
    assert diagnostics["reference_aligned_candidates"] == 19
    assert diagnostics["reference_misaligned_candidates"] == 1
    assert diagnostics["discarded_aligned_candidates"] == 0
    assert diagnostics["retained_states"] == 19
    assert diagnostics["all_zero_retained_count"] == 13
    blocks = diagnostics["task_records"][0]["blocks"]
    assert sorted(block["retained_rows"] for block in blocks) == [9, 10]
    assert all(block["discarded_aligned_rows"] == 0 for block in blocks)


def test_deduplicated_all_returned_averages_block_supports() -> None:
    """A^8 B^2 and A C^9 must produce A=.5, B=.25, C=.25."""

    bits = 16
    state_a = np.zeros(bits, dtype=np.int8)
    state_b = np.ones(bits, dtype=np.int8)
    state_c = np.zeros(bits, dtype=np.int8)
    state_c[0] = 1

    def callback(request):
        assert request.sample_number == 10
        rows = []
        for row_index in range(10):
            first = _physical(state_a if row_index < 8 else state_b, 4)
            second = _physical(state_a if row_index == 0 else state_c, 4)
            rows.append(np.concatenate([first, second]))
        return np.stack(rows)

    with TemporaryDirectory() as directory:
        sampler = BinaryCIMSampler(
            backend=FakeCIMBackend(callback),
            evidence_dir=directory,
            task_prefix="deduplicated_all_returned",
            reference_spins=4,
            unary_scale=0.0,
            pairwise_scale=0.0,
            sample_number=10,
            candidate_policy="deduplicated_all_returned",
        )
        batch = sampler.sample(
            _zero_energy(bits),
            perturbations=2,
            temperature=1.0,
            rng=np.random.default_rng(1214),
            step=0,
        )

    assert batch.states.shape == (4, bits)
    np.testing.assert_array_equal(
        np.bincount(batch.source_perturbation_ids), [2, 2]
    )
    np.testing.assert_allclose(batch.sample_weights, np.full(4, 0.25))
    probabilities = {}
    for state, weight in zip(
        batch.states, batch.sample_weights, strict=True
    ):
        key = state.tobytes()
        probabilities[key] = probabilities.get(key, 0.0) + float(weight)
    assert probabilities == {
        state_a.tobytes(): 0.5,
        state_b.tobytes(): 0.25,
        state_c.tobytes(): 0.25,
    }
    diagnostics = batch.diagnostics
    assert diagnostics["duplicates_removed_within_perturbation"] is True
    assert diagnostics["duplicates_preserved"] is False
    assert diagnostics["retained_states"] == 4
    assert diagnostics["reference_aligned_candidates"] == 20
    assert diagnostics["discarded_aligned_candidates"] == 16
    assert diagnostics["within_perturbation_duplicate_rows"] == 16
    assert diagnostics["within_perturbation_duplicate_rate"] == 0.8
    assert diagnostics["all_zero_distribution_mass"] == 0.5
    blocks = diagnostics["task_records"][0]["blocks"]
    assert [block["training_retained_rows"] for block in blocks] == [2, 2]


def test_n8_all_returned_15_by_100_produces_1500_negative_rows() -> None:
    def callback(request):
        block_count = request.matrix.shape[0] // 68
        one_block = _physical(np.zeros(64, dtype=np.int8), 4)
        row = np.tile(one_block, block_count)
        return np.repeat(row[None, :], 100, axis=0)

    backend = FakeCIMBackend(callback)
    with TemporaryDirectory() as directory:
        sampler = BinaryCIMSampler(
            backend=backend,
            evidence_dir=directory,
            task_prefix="n8_allrows_15x100",
            reference_spins=4,
            unary_scale=0.0,
            pairwise_scale=0.0,
            sample_number=100,
            max_physical_spins=1000,
            requested_device_profile="spqc-1000",
            candidate_policy="all_returned",
            maximum_remote_tasks=2,
        )
        batch = sampler.sample(
            _zero_energy(64),
            perturbations=15,
            temperature=1.0,
            rng=np.random.default_rng(1210),
            step=0,
        )

    assert len(backend.requests) == 2
    assert [request.matrix.shape for request in backend.requests] == [
        (952, 952),
        (68, 68),
    ]
    assert batch.states.shape == (1500, 64)
    np.testing.assert_array_equal(
        np.bincount(batch.source_perturbation_ids), np.full(15, 100)
    )
    assert batch.diagnostics["tasks"] == 2
    assert batch.diagnostics["returned_block_rows"] == 1500
    assert batch.diagnostics["reference_aligned_candidates"] == 1500
    assert batch.diagnostics["all_zero_retained_count"] == 1500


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

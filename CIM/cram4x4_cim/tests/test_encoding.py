import unittest
import itertools

import numpy as np
import torch

from cram4x4_cim.encoding import (
    binary_to_spins,
    categorical_to_qubo,
    compile_reference_matrix,
    decode_onehot,
    decode_reference_spin,
    eliminate_fixed_bits,
    encode_onehot,
    matrix_energy,
    onehot_valid_mask,
    quantize_matrix,
    qubo_to_ising,
    QUBO,
)
from cram4x4_cim.energy import CRAM4x4, CategoricalEnergy, all_pairs


class EncodingTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(11)
        torch.manual_seed(11)
        self.model = CRAM4x4()
        with torch.no_grad():
            self.model.K.normal_(0, 0.05)
            self.model.B.normal_(0, 0.05)
        self.energy = self.model.to_categorical()
        self.qubo = categorical_to_qubo(self.energy, 4.0)
        self.ising = qubo_to_ising(self.qubo)

    def test_onehot_round_trip_and_strict_rejection(self):
        states = self.rng.integers(0, 4, size=(10, 16))
        encoded = encode_onehot(states, 4)
        np.testing.assert_array_equal(decode_onehot(encoded, 16, 4), states)
        encoded[0, :4] = 0
        encoded[1, :2] = 1
        valid = onehot_valid_mask(encoded, 16, 4)
        self.assertFalse(valid[0])
        self.assertFalse(valid[1])
        with self.assertRaises(ValueError):
            decode_onehot(encoded, 16, 4)

    def test_energy_identity_on_valid_and_arbitrary_binary_states(self):
        boards = self.rng.integers(0, 4, size=(200, 16))
        binary = encode_onehot(boards, 4)
        spins = binary_to_spins(binary)
        np.testing.assert_allclose(self.energy.evaluate(boards), self.qubo.energy(binary), atol=1e-12)
        np.testing.assert_allclose(self.qubo.energy(binary), self.ising.energy(spins), atol=1e-12)
        arbitrary = self.rng.integers(0, 2, size=(200, 64), dtype=np.int8)
        np.testing.assert_allclose(
            self.qubo.energy(arbitrary),
            self.ising.energy(binary_to_spins(arbitrary)),
            atol=1e-12,
        )

    def test_toy_mapping_is_exhaustive(self):
        rng = np.random.default_rng(19)
        pairs = all_pairs(3)
        energy = CategoricalEnergy(
            rng.normal(size=(len(pairs), 2, 2)),
            rng.normal(size=(3, 2)),
            pairs,
            offset=0.7,
        )
        qubo = categorical_to_qubo(energy, 2.3)
        ising = qubo_to_ising(qubo)
        categorical_states = np.asarray(list(itertools.product(range(2), repeat=3)))
        valid_binary = encode_onehot(categorical_states, 2)
        np.testing.assert_allclose(energy.evaluate(categorical_states), qubo.energy(valid_binary), atol=1e-12)
        all_binary = np.asarray(list(itertools.product(range(2), repeat=6)), dtype=np.int8)
        grouped = all_binary.reshape(len(all_binary), 3, 2)
        manual = np.full(len(all_binary), energy.offset, dtype=np.float64)
        manual += np.einsum("bvc,vc->b", grouped, energy.unary)
        for edge, (left, right) in enumerate(energy.pairs):
            manual += np.einsum(
                "ba,ac,bc->b",
                grouped[:, left],
                energy.pair_costs[edge],
                grouped[:, right],
            )
        manual += 2.3 * np.square(grouped.sum(axis=2) - 1).sum(axis=1)
        np.testing.assert_allclose(qubo.energy(all_binary), manual, atol=1e-12)
        np.testing.assert_allclose(
            qubo.energy(all_binary),
            ising.energy(binary_to_spins(all_binary)),
            atol=1e-12,
        )

    def test_reference_spin_gauge_and_energy(self):
        binary = self.rng.integers(0, 2, size=(100, 64), dtype=np.int8)
        spins = binary_to_spins(binary)
        raw = np.concatenate((spins, np.ones((len(spins), 1), dtype=np.int8)), axis=1)
        matrix = compile_reference_matrix(self.ising)
        np.testing.assert_array_equal(decode_reference_spin(raw), spins)
        np.testing.assert_array_equal(decode_reference_spin(-raw), spins)
        expected = self.ising.energy(spins)
        np.testing.assert_allclose(matrix_energy(raw, matrix) + self.ising.offset, expected, atol=1e-12)
        np.testing.assert_allclose(matrix_energy(-raw, matrix), matrix_energy(raw, matrix), atol=1e-12)
        self.assertEqual(matrix.shape, (65, 65))

    def test_quantization_and_overflow(self):
        matrix = compile_reference_matrix(self.ising)
        quantized = quantize_matrix(matrix, 16.0)
        self.assertEqual(quantized.integer.dtype, np.int16)
        np.testing.assert_array_equal(quantized.integer, quantized.integer.T)
        with self.assertRaises(OverflowError):
            quantize_matrix(matrix, 10_000.0)

    def test_binary_elimination_preserves_energy(self):
        fixed = {0: 1, 3: 0, 12: 1}
        reduced, free = eliminate_fixed_bits(self.qubo, fixed)
        reduced_state = self.rng.integers(0, 2, size=(50, len(free)), dtype=np.int8)
        full = np.zeros((len(reduced_state), self.qubo.n_bits), dtype=np.int8)
        full[:, free] = reduced_state
        for index, value in fixed.items():
            full[:, index] = value
        np.testing.assert_allclose(self.qubo.energy(full), reduced.energy(reduced_state), atol=1e-12)

    def test_nonfinite_offsets_are_rejected(self):
        with self.assertRaises(ValueError):
            QUBO(np.zeros(2), np.zeros((2, 2)), offset=float("nan"))
        with self.assertRaises(ValueError):
            CategoricalEnergy(
                np.zeros((1, 2, 2)),
                np.zeros((2, 2)),
                np.array([[0, 1]]),
                offset=float("inf"),
            )


if __name__ == "__main__":
    unittest.main()

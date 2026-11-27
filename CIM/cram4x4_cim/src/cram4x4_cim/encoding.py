"""Exact categorical CRAM -> one-hot QUBO -> Ising -> CIM matrix conversion."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np

from .energy import CategoricalEnergy


@dataclass(frozen=True)
class QUBO:
    """E(y)=offset+linear@y+0.5*y.T@quadratic@y.

    ``quadratic`` is symmetric with a zero diagonal.  Consequently an off-diagonal
    coefficient appears twice in the matrix product and the factor 0.5 restores the
    intended single ``u < v`` contribution.
    """

    linear: np.ndarray
    quadratic: np.ndarray
    offset: float = 0.0

    def __post_init__(self) -> None:
        linear = np.array(self.linear, dtype=np.float64, copy=True).reshape(-1)
        quadratic = np.array(self.quadratic, dtype=np.float64, copy=True)
        if quadratic.shape != (len(linear), len(linear)):
            raise ValueError("quadratic must be square and match linear")
        if not np.allclose(quadratic, quadratic.T, atol=0, rtol=0):
            raise ValueError("quadratic must be exactly symmetric")
        if np.any(np.diag(quadratic) != 0):
            raise ValueError("quadratic diagonal must be zero")
        if (
            not np.isfinite(linear).all()
            or not np.isfinite(quadratic).all()
            or not np.isfinite(self.offset)
        ):
            raise ValueError("QUBO coefficients must be finite")
        linear.setflags(write=False)
        quadratic.setflags(write=False)
        object.__setattr__(self, "linear", linear)
        object.__setattr__(self, "quadratic", quadratic)
        object.__setattr__(self, "offset", float(self.offset))

    @property
    def n_bits(self) -> int:
        return len(self.linear)

    def energy(self, binary: np.ndarray) -> np.ndarray | float:
        states = np.asarray(binary, dtype=np.float64)
        single = states.ndim == 1
        if single:
            states = states[None, :]
        if states.ndim != 2 or states.shape[1] != self.n_bits:
            raise ValueError(f"binary states must have shape (batch, {self.n_bits})")
        if np.any((states != 0) & (states != 1)):
            raise ValueError("QUBO states must contain only 0 and 1")
        result = self.offset + states @ self.linear
        result += 0.5 * np.einsum("bi,ij,bj->b", states, self.quadratic, states)
        return float(result[0]) if single else result


@dataclass(frozen=True)
class IsingEnergy:
    """E(s)=offset-bias@s-0.5*s.T@coupling@s for spins in {-1,+1}."""

    bias: np.ndarray
    coupling: np.ndarray
    offset: float = 0.0

    def __post_init__(self) -> None:
        bias = np.array(self.bias, dtype=np.float64, copy=True).reshape(-1)
        coupling = np.array(self.coupling, dtype=np.float64, copy=True)
        if coupling.shape != (len(bias), len(bias)):
            raise ValueError("coupling must be square and match bias")
        if not np.allclose(coupling, coupling.T, atol=0, rtol=0):
            raise ValueError("coupling must be exactly symmetric")
        if np.any(np.diag(coupling) != 0):
            raise ValueError("coupling diagonal must be zero")
        if (
            not np.isfinite(bias).all()
            or not np.isfinite(coupling).all()
            or not np.isfinite(self.offset)
        ):
            raise ValueError("Ising coefficients must be finite")
        bias.setflags(write=False)
        coupling.setflags(write=False)
        object.__setattr__(self, "bias", bias)
        object.__setattr__(self, "coupling", coupling)
        object.__setattr__(self, "offset", float(self.offset))

    @property
    def n_spins(self) -> int:
        return len(self.bias)

    def energy(self, spins: np.ndarray) -> np.ndarray | float:
        states = np.asarray(spins, dtype=np.float64)
        single = states.ndim == 1
        if single:
            states = states[None, :]
        if states.ndim != 2 or states.shape[1] != self.n_spins:
            raise ValueError(f"spins must have shape (batch, {self.n_spins})")
        if np.any((states != -1) & (states != 1)):
            raise ValueError("Ising states must contain only -1 and +1")
        result = self.offset - states @ self.bias
        result -= 0.5 * np.einsum("bi,ij,bj->b", states, self.coupling, states)
        return float(result[0]) if single else result


@dataclass(frozen=True)
class QuantizedMatrix:
    integer: np.ndarray
    scale: float
    maximum_absolute_error: float
    root_mean_square_error: float
    sha256: str


def encode_onehot(states: np.ndarray, n_values: int) -> np.ndarray:
    """Encode categorical states, preserving an optional leading batch dimension."""

    values = np.asarray(states, dtype=np.int64)
    if values.ndim not in (1, 2) or np.any((values < 0) | (values >= n_values)):
        raise ValueError("states must be rank 1/2 and contain valid categorical values")
    encoded = np.eye(n_values, dtype=np.int8)[values]
    return encoded.reshape(*values.shape[:-1], values.shape[-1] * n_values)


def onehot_valid_mask(binary: np.ndarray, n_variables: int, n_values: int) -> np.ndarray:
    """Return one boolean per state indicating exactly one active bit per variable."""

    states = np.asarray(binary)
    if states.ndim == 1:
        states = states[None, :]
    if states.ndim != 2 or states.shape[1] != n_variables * n_values:
        raise ValueError("binary states have the wrong one-hot width")
    binary_values = np.all((states == 0) | (states == 1), axis=1)
    grouped = states.reshape(len(states), n_variables, n_values)
    return binary_values & np.all(grouped.sum(axis=2) == 1, axis=1)


def decode_onehot(binary: np.ndarray, n_variables: int, n_values: int) -> np.ndarray:
    """Strictly decode valid one-hot states; reject every zero-hot or multi-hot row."""

    states = np.asarray(binary)
    single = states.ndim == 1
    if single:
        states = states[None, :]
    valid = onehot_valid_mask(states, n_variables, n_values)
    if not valid.all():
        bad = np.flatnonzero(~valid)
        raise ValueError(f"invalid one-hot encoding at batch rows {bad[:8].tolist()}")
    decoded = states.reshape(len(states), n_variables, n_values).argmax(axis=2).astype(np.int64)
    return decoded[0] if single else decoded


def binary_to_spins(binary: np.ndarray) -> np.ndarray:
    values = np.asarray(binary)
    if np.any((values != 0) & (values != 1)):
        raise ValueError("binary values must be 0 or 1")
    return values.astype(np.int8) * 2 - 1


def spins_to_binary(spins: np.ndarray) -> np.ndarray:
    values = np.asarray(spins)
    if np.any((values != -1) & (values != 1)):
        raise ValueError("spins must be -1 or +1")
    return ((values + 1) // 2).astype(np.int8)


def categorical_to_qubo(energy: CategoricalEnergy, onehot_penalty: float) -> QUBO:
    """Compile the full categorical energy plus one-hot penalties into a QUBO."""

    if onehot_penalty <= 0 or not np.isfinite(onehot_penalty):
        raise ValueError("onehot_penalty must be finite and positive")
    n_bits = energy.n_variables * energy.n_values
    linear = energy.unary.reshape(-1).copy() - onehot_penalty
    quadratic = np.zeros((n_bits, n_bits), dtype=np.float64)
    offset = energy.offset + energy.n_variables * onehot_penalty

    for variable in range(energy.n_variables):
        start = variable * energy.n_values
        for first in range(energy.n_values):
            for second in range(first + 1, energy.n_values):
                left, right = start + first, start + second
                quadratic[left, right] += 2.0 * onehot_penalty
                quadratic[right, left] += 2.0 * onehot_penalty

    for edge, (left_variable, right_variable) in enumerate(energy.pairs):
        for left_value in range(energy.n_values):
            left = int(left_variable) * energy.n_values + left_value
            for right_value in range(energy.n_values):
                right = int(right_variable) * energy.n_values + right_value
                coefficient = energy.pair_costs[edge, left_value, right_value]
                quadratic[left, right] += coefficient
                quadratic[right, left] += coefficient
    return QUBO(linear=linear, quadratic=quadratic, offset=offset)


def qubo_to_ising(qubo: QUBO) -> IsingEnergy:
    """Apply y=(1+s)/2 while preserving the complete additive offset."""

    upper_sum = float(np.triu(qubo.quadratic, 1).sum())
    offset = qubo.offset + 0.5 * qubo.linear.sum() + 0.25 * upper_sum
    linear_cost = 0.5 * qubo.linear + 0.25 * qubo.quadratic.sum(axis=1)
    pair_cost = 0.25 * qubo.quadratic
    return IsingEnergy(bias=-linear_cost, coupling=-pair_cost, offset=offset)


def compile_reference_matrix(ising: IsingEnergy) -> np.ndarray:
    """Encode linear fields with one reference spin for device E=-x.T M x."""

    matrix = np.zeros((ising.n_spins + 1, ising.n_spins + 1), dtype=np.float64)
    matrix[:-1, :-1] = ising.coupling / 2.0
    matrix[:-1, -1] = ising.bias / 2.0
    matrix[-1, :-1] = ising.bias / 2.0
    return matrix


def decode_reference_spin(raw_spins: np.ndarray) -> np.ndarray:
    """Remove reference-spin gauge: logical s = physical s * reference."""

    raw = np.asarray(raw_spins)
    single = raw.ndim == 1
    if single:
        raw = raw[None, :]
    if raw.ndim != 2 or raw.shape[1] < 2 or np.any((raw != -1) & (raw != 1)):
        raise ValueError("raw reference states must be a nonempty +/-1 matrix")
    logical = raw[:, :-1] * raw[:, -1:]
    return logical[0] if single else logical


def matrix_energy(states: np.ndarray, matrix: np.ndarray) -> np.ndarray | float:
    """Evaluate the Kaiwu-side convention E=-x.T M x."""

    raw = np.asarray(states, dtype=np.float64)
    single = raw.ndim == 1
    if single:
        raw = raw[None, :]
    coefficients = np.asarray(matrix, dtype=np.float64)
    if raw.ndim != 2 or coefficients.shape != (raw.shape[1], raw.shape[1]):
        raise ValueError("state width and matrix shape do not match")
    result = -np.einsum("bi,ij,bj->b", raw, coefficients, raw)
    return float(result[0]) if single else result


def quantize_matrix(
    matrix: np.ndarray,
    scale: float,
    *,
    minimum: int = -128,
    maximum: int = 127,
) -> QuantizedMatrix:
    """Round a finite symmetric float matrix and reject signed-8-bit overflow."""

    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("matrix must be square")
    if not np.isfinite(values).all() or not np.allclose(values, values.T, atol=0, rtol=0):
        raise ValueError("matrix must be finite and exactly symmetric")
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("scale must be finite and positive")
    integer = np.rint(values * scale)
    if integer.min(initial=0) < minimum or integer.max(initial=0) > maximum:
        raise OverflowError(
            f"quantized coefficients exceed [{minimum}, {maximum}]; "
            f"observed [{integer.min():g}, {integer.max():g}]"
        )
    integer = integer.astype(np.int16)
    reconstructed = integer.astype(np.float64) / scale
    error = reconstructed - values
    digest = hashlib.sha256(integer.tobytes(order="C")).hexdigest()
    return QuantizedMatrix(
        integer=integer,
        scale=float(scale),
        maximum_absolute_error=float(np.max(np.abs(error), initial=0.0)),
        root_mean_square_error=float(np.sqrt(np.mean(error**2))),
        sha256=digest,
    )


def eliminate_fixed_bits(qubo: QUBO, fixed: dict[int, int]) -> tuple[QUBO, np.ndarray]:
    """Substitute fixed binary values and return the reduced QUBO plus free bit ids."""

    if any(index < 0 or index >= qubo.n_bits or value not in (0, 1) for index, value in fixed.items()):
        raise ValueError("fixed bits must map valid indices to 0/1")
    fixed_ids = np.asarray(sorted(fixed), dtype=np.int64)
    free_ids = np.asarray([index for index in range(qubo.n_bits) if index not in fixed], dtype=np.int64)
    fixed_values = np.asarray([fixed[int(index)] for index in fixed_ids], dtype=np.float64)
    offset = qubo.offset
    if len(fixed_ids):
        offset += float(qubo.linear[fixed_ids] @ fixed_values)
        offset += 0.5 * float(
            fixed_values @ qubo.quadratic[np.ix_(fixed_ids, fixed_ids)] @ fixed_values
        )
    linear = qubo.linear[free_ids].copy()
    if len(fixed_ids):
        linear += qubo.quadratic[np.ix_(free_ids, fixed_ids)] @ fixed_values
    quadratic = qubo.quadratic[np.ix_(free_ids, free_ids)].copy()
    return QUBO(linear, quadratic, offset), free_ids

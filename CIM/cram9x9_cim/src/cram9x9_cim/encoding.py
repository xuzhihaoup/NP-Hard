"""9x9 hardware compilation helpers, including adaptive zero-preserving int8 mapping."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np

from cram4x4_cim.encoding import (
    IsingEnergy,
    QUBO,
    binary_to_spins,
    categorical_to_qubo,
    compile_reference_matrix,
    decode_onehot,
    decode_reference_spin,
    matrix_energy,
    onehot_valid_mask,
    qubo_to_ising,
    spins_to_binary,
)


@dataclass(frozen=True)
class ZeroPreservingQuantization:
    integer: np.ndarray
    scale: float
    maximum_absolute_error: float
    root_mean_square_error: float
    nonzero_to_zero: int
    nonzero_coefficients: int
    sha256: str


@dataclass(frozen=True)
class MultiReferenceEncoding:
    """A reference-spin embedding with an explicit synchronization offset.

    ``matrix`` follows the Kaiwu convention ``E=-x.T@matrix@x``.  The
    additive ``offset`` includes the constant part of the ferromagnetic
    synchronization penalty, so :meth:`energy` is exactly equal to the source
    Ising energy whenever all reference spins are aligned.
    """

    matrix: np.ndarray
    offset: float
    logical_spins: int
    reference_spins: int
    synchronization_penalty: float

    def __post_init__(self) -> None:
        matrix = np.array(self.matrix, dtype=np.float64, copy=True)
        expected = self.logical_spins + self.reference_spins
        if self.logical_spins < 1 or self.reference_spins < 2:
            raise ValueError(
                "multi-reference encoding needs logical spins and at least two refs"
            )
        if matrix.shape != (expected, expected):
            raise ValueError("matrix shape does not match logical/reference spin counts")
        if not np.array_equal(matrix, matrix.T) or np.any(np.diag(matrix) != 0.0):
            raise ValueError("matrix must be exactly symmetric with a zero diagonal")
        if (
            not np.isfinite(matrix).all()
            or not np.isfinite(self.offset)
            or not np.isfinite(self.synchronization_penalty)
            or self.synchronization_penalty <= 0.0
        ):
            raise ValueError(
                "encoding coefficients must be finite and synchronization positive"
            )
        matrix.setflags(write=False)
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "offset", float(self.offset))
        object.__setattr__(self, "logical_spins", int(self.logical_spins))
        object.__setattr__(self, "reference_spins", int(self.reference_spins))
        object.__setattr__(
            self, "synchronization_penalty", float(self.synchronization_penalty)
        )

    def energy(self, raw_spins: np.ndarray) -> np.ndarray | float:
        """Evaluate the complete embedded energy, including its constant."""

        return self.offset + matrix_energy(raw_spins, self.matrix)


def compile_multi_reference_encoding(
    ising: IsingEnergy,
    *,
    reference_spins: int,
    synchronization_penalty: float,
) -> MultiReferenceEncoding:
    r"""Split every Ising field over synchronized reference spins.

    For source energy ``E(z)=c-b.T@z-0.5*z.T@W@z`` this constructs

    ``E_R(s,r)=c+gamma*C(R,2)-0.5*s.T@W@s``
    ``          -(b.T@s/R)*sum(r)-gamma*sum_{k<l}(r_k*r_l)``.

    If all references equal ``r``, decoding ``z=s*r`` gives the exact source
    energy.  Equal field splitting also makes the reference subsystem a
    ferromagnet in one uniform field, so every global minimum has aligned
    references for any positive ``synchronization_penalty``.
    """

    if not isinstance(reference_spins, (int, np.integer)) or reference_spins < 2:
        raise ValueError("reference_spins must be an integer >= 2")
    gamma = float(synchronization_penalty)
    if not np.isfinite(gamma) or gamma <= 0.0:
        raise ValueError("synchronization_penalty must be finite and positive")
    references = int(reference_spins)
    logical = ising.n_spins
    matrix = np.zeros(
        (logical + references, logical + references), dtype=np.float64
    )
    matrix[:logical, :logical] = ising.coupling / 2.0

    # Each symmetric matrix edge contributes twice to -x.T@M@x.  Summing the
    # R identical b_i/(2R) edges therefore restores -b_i*s_i*r when aligned.
    split_fields = ising.bias[:, None] / (2.0 * references)
    matrix[:logical, logical:] = split_fields
    matrix[logical:, :logical] = split_fields.T

    # gamma*(1-r_k*r_l) has variable part -gamma*r_k*r_l, hence M=gamma/2.
    synchronization = np.full((references, references), gamma / 2.0)
    np.fill_diagonal(synchronization, 0.0)
    matrix[logical:, logical:] = synchronization
    offset = ising.offset + gamma * references * (references - 1) / 2.0
    return MultiReferenceEncoding(
        matrix=matrix,
        offset=offset,
        logical_spins=logical,
        reference_spins=references,
        synchronization_penalty=gamma,
    )


def multi_reference_alignment_mask(
    raw_spins: np.ndarray, reference_spins: int
) -> np.ndarray | bool:
    """Return whether every reference spin is identical in each raw row."""

    if not isinstance(reference_spins, (int, np.integer)) or reference_spins < 2:
        raise ValueError("reference_spins must be an integer >= 2")
    raw = np.asarray(raw_spins)
    single = raw.ndim == 1
    if single:
        raw = raw[None, :]
    references = int(reference_spins)
    if (
        raw.ndim != 2
        or raw.shape[1] <= references
        or np.any((raw != -1) & (raw != 1))
    ):
        raise ValueError(
            "raw spins must contain logical spins followed by +/-1 references"
        )
    refs = raw[:, -references:]
    aligned = np.all(refs == refs[:, :1], axis=1)
    return bool(aligned[0]) if single else aligned


def decode_multi_reference_spins(
    raw_spins: np.ndarray, reference_spins: int
) -> np.ndarray:
    """Strictly gauge-decode aligned references and reject every defect row."""

    raw = np.asarray(raw_spins)
    single = raw.ndim == 1
    rows = raw[None, :] if single else raw
    aligned = np.asarray(
        multi_reference_alignment_mask(rows, reference_spins), dtype=bool
    )
    if not aligned.all():
        bad = np.flatnonzero(~aligned)
        raise ValueError(f"unaligned reference spins at batch rows {bad[:8].tolist()}")
    references = int(reference_spins)
    logical_width = rows.shape[1] - references
    logical = rows[:, :logical_width] * rows[:, logical_width : logical_width + 1]
    return logical[0] if single else logical


def maximum_zero_preserving_scale(matrix: np.ndarray) -> float:
    """Largest positive global scale whose rounded values fit signed int8."""

    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim not in (2, 3) or values.shape[-2] != values.shape[-1]:
        raise ValueError("matrix or matrix bank must be square")
    transposed = values.T if values.ndim == 2 else values.swapaxes(-1, -2)
    if not np.isfinite(values).all() or not np.array_equal(values, transposed):
        raise ValueError("matrix bank must be finite and exactly symmetric")
    maximum = float(values.max(initial=0.0))
    minimum = float(values.min(initial=0.0))
    candidates: list[float] = []
    if maximum > 0:
        candidates.append(127.0 / maximum)
    if minimum < 0:
        candidates.append(128.0 / abs(minimum))
    if not candidates:
        raise ValueError("matrix must contain a nonzero coefficient")
    return float(min(candidates))


def quantize_zero_preserving(
    matrix: np.ndarray, *, scale: float | None = None
) -> ZeroPreservingQuantization:
    """Map the complete Hamiltonian with one positive scale and exact zero point."""

    values = np.asarray(matrix, dtype=np.float64)
    if scale is None:
        scale = maximum_zero_preserving_scale(values)
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("scale must be finite and positive")
    rounded = np.rint(values * scale)
    if rounded.min(initial=0.0) < -128 or rounded.max(initial=0.0) > 127:
        raise OverflowError(
            "requested zero-preserving scale overflowed signed int8"
        )
    integer = rounded.astype(np.int16)
    if np.any(integer[values == 0.0] != 0):
        raise AssertionError("an exact zero coefficient became nonzero")
    reconstructed = integer.astype(np.float64) / scale
    error = reconstructed - values
    nonzero = values != 0.0
    return ZeroPreservingQuantization(
        integer=integer,
        scale=scale,
        maximum_absolute_error=float(np.max(np.abs(error), initial=0.0)),
        root_mean_square_error=float(np.sqrt(np.mean(error**2))),
        nonzero_to_zero=int(np.sum(nonzero & (integer == 0))),
        nonzero_coefficients=int(nonzero.sum()),
        sha256=hashlib.sha256(integer.tobytes(order="C")).hexdigest(),
    )


__all__ = [
    "IsingEnergy",
    "MultiReferenceEncoding",
    "QUBO",
    "binary_to_spins",
    "categorical_to_qubo",
    "compile_reference_matrix",
    "decode_onehot",
    "decode_reference_spin",
    "matrix_energy",
    "onehot_valid_mask",
    "qubo_to_ising",
    "spins_to_binary",
    "maximum_zero_preserving_scale",
    "quantize_zero_preserving",
    "ZeroPreservingQuantization",
    "compile_multi_reference_encoding",
    "multi_reference_alignment_mask",
    "decode_multi_reference_spins",
]

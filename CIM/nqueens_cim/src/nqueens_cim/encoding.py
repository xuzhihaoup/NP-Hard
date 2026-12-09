"""Binary Boltzmann energy -> Ising -> synchronized-reference CIM encoding."""

from __future__ import annotations

from typing import Protocol

from cram4x4_cim.encoding import IsingEnergy, QUBO, qubo_to_ising
from cram9x9_cim.encoding import (
    MultiReferenceEncoding,
    compile_multi_reference_encoding,
    decode_multi_reference_spins,
    maximum_zero_preserving_scale,
    multi_reference_alignment_mask,
    quantize_zero_preserving,
)


class BinaryEnergyLike(Protocol):
    """Small structural protocol used to avoid coupling encoding to PyTorch."""

    def to_qubo(self) -> QUBO: ...


def binary_energy_to_ising(energy: BinaryEnergyLike) -> IsingEnergy:
    """Convert a visible binary pair energy exactly to Ising form."""

    qubo = energy.to_qubo()
    if not isinstance(qubo, QUBO):
        raise TypeError("BinaryEnergy.to_qubo() must return a QUBO")
    return qubo_to_ising(qubo)


def encode_binary_energy(
    energy: BinaryEnergyLike,
    *,
    reference_spins: int,
    synchronization_penalty: float,
) -> MultiReferenceEncoding:
    """Compile one unperturbed binary energy into a reference-spin matrix."""

    return compile_multi_reference_encoding(
        binary_energy_to_ising(energy),
        reference_spins=reference_spins,
        synchronization_penalty=synchronization_penalty,
    )


__all__ = [
    "BinaryEnergyLike",
    "MultiReferenceEncoding",
    "binary_energy_to_ising",
    "decode_multi_reference_spins",
    "encode_binary_energy",
    "maximum_zero_preserving_scale",
    "multi_reference_alignment_mask",
    "quantize_zero_preserving",
]

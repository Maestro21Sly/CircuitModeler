"""Two-port network parameter extraction (Z, Y, H, S-parameters).

All AC signal sources are replaced with their 1 TΩ Norton equivalents (opened)
before computing the Z-matrix, so the measurement reflects the true device
impedances rather than the zero output resistance of ideal voltage sources.

Z11 = V₁/I₁|I₂=0    Z12 = V₁/I₂|I₁=0
Z21 = V₂/I₁|I₂=0    Z22 = V₂/I₂|I₁=0

S-parameters use the power-wave convention with Z₀ = 50 Ω.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False


@dataclass
class TwoPortResult:
    frequencies: list[float]
    Z: list[tuple[complex, complex, complex, complex]] = field(default_factory=list)
    z0: float = 50.0

    def _S(self, idx: int):
        z11, z12, z21, z22 = self.Z[idx]
        z0 = self.z0
        denom = (z11 + z0) * (z22 + z0) - z12 * z21
        if abs(denom) < 1e-30:
            return (0j, 0j, 0j, 0j)
        s11 = ((z11 - z0) * (z22 + z0) - z12 * z21) / denom
        s12 = 2.0 * z12 * z0 / denom
        s21 = 2.0 * z21 * z0 / denom
        s22 = ((z11 + z0) * (z22 - z0) - z12 * z21) / denom
        return (s11, s12, s21, s22)

    def s21_db(self) -> list[float]:
        return [20 * math.log10(max(abs(self._S(i)[2]), 1e-15))
                for i in range(len(self.frequencies))]

    def s11_db(self) -> list[float]:
        return [20 * math.log10(max(abs(self._S(i)[0]), 1e-15))
                for i in range(len(self.frequencies))]

    def s11_return_loss_db(self) -> list[float]:
        return [-v for v in self.s11_db()]

    def midband_s21_db(self) -> float:
        vals = self.s21_db()
        return max(vals) if vals else 0.0

    def midband_s11_db(self) -> float:
        vals = self.s11_db()
        return min(vals) if vals else 0.0   # most negative = best match


def extract_twoport(solver, frequencies: list[float],
                    port1_node: str = "vin", port2_node: str = "vout",
                    z0: float = 50.0) -> TwoPortResult | None:
    """Compute Z-matrix via two test-current injections per frequency.

    All AC signal sources are opened (1 TΩ) so the network impedances
    are correctly captured without source loading.
    """
    if not _HAS_NUMPY:
        return None

    open_srcs = solver._ac_vsrc_names()
    Z_all: list[tuple[complex, complex, complex, complex]] = []

    for freq in frequencies:
        omega = 2.0 * math.pi * freq

        v1_p1, v2_p1 = _inject(solver, omega, port1_node,
                                 port1_node, port2_node, open_srcs)
        v1_p2, v2_p2 = _inject(solver, omega, port2_node,
                                 port1_node, port2_node, open_srcs)

        Z_all.append((v1_p1, v1_p2, v2_p1, v2_p2))

    return TwoPortResult(frequencies=frequencies, Z=Z_all, z0=z0)


def _inject(solver, omega: float, inject_node: str,
            read1: str, read2: str, open_srcs) -> tuple[complex, complex]:
    A = np.zeros((solver._size, solver._size), dtype=complex)
    z = np.zeros(solver._size, dtype=complex)
    solver._build_ac_impedance_matrix(A, z, omega, open_vsrc_names=open_srcs)

    i_idx = solver._ni(inject_node) - 1
    if i_idx >= 0:
        z[i_idx] += 1.0 + 0j

    try:
        x = np.linalg.solve(A, z)
    except np.linalg.LinAlgError:
        x = np.linalg.lstsq(A, z, rcond=None)[0]

    r1_idx = solver._ni(read1) - 1
    r2_idx = solver._ni(read2) - 1
    v1 = complex(x[r1_idx]) if r1_idx >= 0 else 0j
    v2 = complex(x[r2_idx]) if r2_idx >= 0 else 0j
    return v1, v2

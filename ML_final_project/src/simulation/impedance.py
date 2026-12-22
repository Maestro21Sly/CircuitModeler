"""Input / output impedance extraction via small-signal test-current injection.

For Zin: open all AC signal sources (replace with 1 TΩ), inject 1 A at the
         input node, read V_in → Zin = V_in / 1 A.
For Zout: short all V sources (classical noise-matrix convention), inject 1 A
          at the output node → Zout = V_out / 1 A.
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
class ImpedanceResult:
    frequencies: list[float]
    zin: list[complex] = field(default_factory=list)
    zout: list[complex] = field(default_factory=list)

    def zin_mag(self) -> list[float]:
        return [abs(z) for z in self.zin]

    def zout_mag(self) -> list[float]:
        return [abs(z) for z in self.zout]

    def zin_phase_deg(self) -> list[float]:
        return [math.degrees(math.atan2(z.imag, z.real)) for z in self.zin]

    def zout_phase_deg(self) -> list[float]:
        return [math.degrees(math.atan2(z.imag, z.real)) for z in self.zout]

    def zin_midband(self) -> float | None:
        if not self.zin:
            return None
        return abs(self.zin[len(self.zin) // 2])

    def zout_midband(self) -> float | None:
        if not self.zout:
            return None
        return abs(self.zout[len(self.zout) // 2])


class ImpedanceAnalyzer:
    """Compute Zin(f) and Zout(f) by test-current injection."""

    def __init__(self, netlist, solver=None) -> None:
        self.netlist = netlist
        if solver is None:
            from .mna import MNASolver
            self.solver = MNASolver(netlist)
        else:
            self.solver = solver

    def analyze(self, frequencies: list[float],
                input_node: str = "vin",
                output_node: str = "vout") -> ImpedanceResult:
        if not _HAS_NUMPY:
            return ImpedanceResult(frequencies=frequencies)

        # AC signal source names (will be opened for Zin measurement)
        open_srcs = self.solver._ac_vsrc_names()

        zin_list: list[complex] = []
        zout_list: list[complex] = []

        for freq in frequencies:
            omega = 2.0 * math.pi * freq

            # Zin: open the driving AC source so we see the true input impedance
            zin_list.append(
                self._inject(omega, input_node, input_node, open_srcs=open_srcs)
            )
            # Zout: short all V sources (classical definition)
            zout_list.append(
                self._inject(omega, output_node, output_node, open_srcs=None)
            )

        return ImpedanceResult(frequencies=frequencies, zin=zin_list, zout=zout_list)

    def _inject(self, omega: float, inject_node: str, read_node: str,
                open_srcs=None) -> complex:
        A = np.zeros((self.solver._size, self.solver._size), dtype=complex)
        z = np.zeros(self.solver._size, dtype=complex)

        if open_srcs is not None:
            self.solver._build_ac_impedance_matrix(A, z, omega,
                                                    open_vsrc_names=open_srcs)
        else:
            self.solver._build_ac_noise_matrix(A, z, omega)

        i_idx = self.solver._ni(inject_node) - 1
        if i_idx >= 0:
            z[i_idx] += 1.0 + 0j

        try:
            x = np.linalg.solve(A, z)
        except np.linalg.LinAlgError:
            x = np.linalg.lstsq(A, z, rcond=None)[0]

        r_idx = self.solver._ni(read_node) - 1
        return complex(x[r_idx]) if r_idx >= 0 else 0j

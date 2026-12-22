"""Thermal noise analysis for linear circuits.

Computes:
  - Johnson-Nyquist noise from each resistor / transconductance channel
  - Output-referred noise spectral density  (V²/Hz)
  - Input-referred noise spectral density   (V²/Hz)
  - Integrated RMS noise over the signal bandwidth
  - Noise figure (dB) relative to a reference source impedance

Algorithm
---------
For each noise source k with PSD S_k (V²/Hz or A²/Hz):
  1. Inject S_k as an independent source in the MNA matrix.
  2. Solve for the output voltage to get |H_k(f)|.
  3. Accumulate  S_out += S_k * |H_k|²

Then:
  S_in(f) = S_out(f) / |A_v(f)|²
  NF = 10·log10(1 + S_in_circuit / S_in_source)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .netlist import Netlist, NetlistElement
    from .mna import ACResult

_K_BOLTZMANN = 1.380649e-23   # J/K
_GAMMA_MOSFET = 2.0 / 3.0    # long-channel channel-noise coefficient


@dataclass
class NoiseSource:
    name: str
    element: "NetlistElement"
    kind: str            # "resistor", "channel", "base_shot"
    # For current noise source (shunt):  A²/Hz at ref temp
    # For voltage noise source (series): V²/Hz at ref temp
    noise_type: str      # "current" | "voltage"
    psd: float           # A²/Hz or V²/Hz at 1 Hz bandwidth (white, frequency-independent)

    def psd_at(self, _f: float) -> float:
        """White noise — flat spectrum."""
        return self.psd


@dataclass
class NoiseContribution:
    source_name: str
    kind: str
    output_psd: list[float]   # V²/Hz per frequency point
    percent: list[float]      # fraction of total at each frequency


@dataclass
class NoiseResult:
    frequencies: list[float]
    output_psd_total: list[float]    # V²/Hz
    input_psd_total: list[float]     # V²/Hz  (output / |Av|²)
    contributions: list[NoiseContribution]
    integrated_output_rms: float     # V_rms over bandwidth
    integrated_input_rms: float      # V_rms referred to input
    noise_figure_db: float           # NF in dB (requires Rsrc)
    rsrc: float                      # source impedance used for NF

    def dominant_at_midband(self) -> list[tuple[str, float]]:
        """Return contributions sorted by mid-band percentage."""
        mid = len(self.frequencies) // 2
        pairs = [(c.source_name, c.percent[mid]) for c in self.contributions]
        return sorted(pairs, key=lambda x: -x[1])

    def spot_noise_nv(self, f: float = 1e3) -> float:
        """Input-referred spot noise in nV/√Hz at given frequency."""
        # Linear interpolation in log-freq space
        freqs = self.frequencies
        for i in range(1, len(freqs)):
            if freqs[i] >= f:
                t = (math.log(f) - math.log(freqs[i-1])) / (math.log(freqs[i]) - math.log(freqs[i-1]))
                psd = self.input_psd_total[i-1] + t * (self.input_psd_total[i] - self.input_psd_total[i-1])
                return math.sqrt(max(psd, 0)) * 1e9
        return math.sqrt(max(self.input_psd_total[-1], 0)) * 1e9


class NoiseAnalyzer:
    """Compute noise in a linearized circuit by superposition."""

    def __init__(self, netlist: "Netlist", temperature_K: float = 300.0) -> None:
        self.netlist = netlist
        self.T = temperature_K

    def _collect_sources(self) -> list[NoiseSource]:
        sources: list[NoiseSource] = []
        for elem in self.netlist.elements:
            et = elem.element_type
            val = elem.value or 0.0

            if et == 'R' and val > 0:
                # Johnson-Nyquist: shunt current noise i²/Δf = 4kT/R
                sources.append(NoiseSource(
                    name=elem.name, element=elem, kind="resistor",
                    noise_type="current",
                    psd=4.0 * _K_BOLTZMANN * self.T / val,
                ))

            elif et == 'G' and val > 0:
                # MOSFET channel thermal noise: i²/Δf = 4kT·γ·gm
                sources.append(NoiseSource(
                    name=elem.name, element=elem, kind="channel",
                    noise_type="current",
                    psd=4.0 * _K_BOLTZMANN * self.T * _GAMMA_MOSFET * val,
                ))

            elif et == 'Q':
                # BJT: shot noise on Ic and Ib
                # Requires operating point — approximate with stored gm if available
                ic = abs(elem.params.get("IC", 1e-3))
                ib = abs(elem.params.get("IB", ic / max(elem.params.get("BETA", 100), 1)))
                q_e = 1.602176634e-19
                sources.append(NoiseSource(
                    name=elem.name + "_ic", element=elem, kind="collector_shot",
                    noise_type="current",
                    psd=2.0 * q_e * ic,
                ))
                sources.append(NoiseSource(
                    name=elem.name + "_ib", element=elem, kind="base_shot",
                    noise_type="current",
                    psd=2.0 * q_e * ib,
                ))
        return sources

    def analyze(self, ac_result: "ACResult", rsrc: float = 50.0) -> NoiseResult:
        """Run noise analysis superimposed on an existing AC result.

        For each noise source, uses the frequency-dependent transfer function
        from that source to the output node (derived from the AC Y-parameter
        matrix) to weight the PSD contribution.

        Parameters
        ----------
        ac_result:
            Previously computed AC result — used for frequencies, |Av|², and
            as the transfer-function baseline.
        rsrc:
            Source impedance in Ω used to compute the noise figure.
        """
        from .mna import MNASolver
        import numpy as np

        freqs = ac_result.frequencies
        out_node = ac_result.output_node
        in_node = ac_result.input_node

        # Reference: output PSD of signal (|Av|²)
        _, mags_db, _ = ac_result.bode_data()
        av_sq = [10 ** (m / 10.0) for m in mags_db]  # |Av|² (power gain, not dB)

        noise_sources = self._collect_sources()

        # For each noise source, do a separate AC solve with only that source active.
        # We approximate by computing |H_noise(f)| from the existing MNA system.
        # Rather than re-solving, we use the superposition property: inject unit
        # noise current/voltage at the source nodes and measure |v_out|.

        contributions: list[NoiseContribution] = []
        total_out_psd = [0.0] * len(freqs)

        solver = MNASolver(self.netlist)

        for src in noise_sources:
            elem = src.element
            src_psd_per_hz = src.psd  # white noise, flat spectrum

            # Compute transfer function from this noise source to vout
            h_sq_list: list[float] = []

            for f in freqs:
                omega = 2 * math.pi * f
                A = np.zeros((solver._size, solver._size), dtype=complex)
                z = np.zeros(solver._size, dtype=complex)

                # Stamp ALL circuit elements (passive + controlled sources) — no independent source
                solver._build_ac_noise_matrix(A, z, omega)

                # Inject unit noise stimulus from this source
                if src.noise_type == "current" and len(elem.nodes) >= 2:
                    n1, n2 = elem.nodes[0], elem.nodes[1]
                    i1, i2 = solver._ni(n1) - 1, solver._ni(n2) - 1
                    if i1 >= 0:
                        z[i1] += 1.0
                    if i2 >= 0:
                        z[i2] -= 1.0
                elif src.noise_type == "voltage" and len(elem.nodes) >= 2:
                    # Voltage noise in series — approximate with short-circuit current
                    pass

                try:
                    x = np.linalg.solve(A, z)
                    out_idx = solver._ni(out_node) - 1
                    vout = float(x[out_idx].real ** 2 + x[out_idx].imag ** 2) if out_idx >= 0 else 0.0
                    h_sq_list.append(vout)
                except Exception:
                    h_sq_list.append(0.0)

            out_psd = [src_psd_per_hz * h2 for h2 in h_sq_list]
            for i, p in enumerate(out_psd):
                total_out_psd[i] += p

            contributions.append(NoiseContribution(
                source_name=src.name,
                kind=src.kind,
                output_psd=out_psd,
                percent=[],  # filled below
            ))

        # Compute percentages
        for c in contributions:
            c.percent = [
                (c.output_psd[i] / total_out_psd[i] * 100.0) if total_out_psd[i] > 0 else 0.0
                for i in range(len(freqs))
            ]

        # Input-referred: divide by |Av|²
        input_psd = [
            total_out_psd[i] / av_sq[i] if av_sq[i] > 1e-30 else 0.0
            for i in range(len(freqs))
        ]

        # Integrate noise over bandwidth (trapezoidal)
        out_rms = _integrate_psd(freqs, total_out_psd)
        in_rms = _integrate_psd(freqs, input_psd)

        # Noise Figure: NF = 10*log10(1 + S_in_circuit / S_thermal_source)
        # S_thermal_source = 4kT*Rsrc (V²/Hz)
        s_thermal_src = 4.0 * _K_BOLTZMANN * self.T * rsrc
        # average input PSD (mid-band)
        mid = len(input_psd) // 2
        s_in_mid = input_psd[mid] if input_psd else 0.0
        nf_linear = 1.0 + s_in_mid / s_thermal_src if s_thermal_src > 0 else 1.0
        nf_db = 10.0 * math.log10(max(nf_linear, 1.0))

        return NoiseResult(
            frequencies=freqs,
            output_psd_total=total_out_psd,
            input_psd_total=input_psd,
            contributions=contributions,
            integrated_output_rms=out_rms,
            integrated_input_rms=in_rms,
            noise_figure_db=nf_db,
            rsrc=rsrc,
        )


def _integrate_psd(freqs: list[float], psd: list[float]) -> float:
    """Trapezoidal integration of PSD → RMS value."""
    total = 0.0
    for i in range(1, len(freqs)):
        df = freqs[i] - freqs[i - 1]
        total += 0.5 * (psd[i - 1] + psd[i]) * df
    return math.sqrt(max(total, 0.0))

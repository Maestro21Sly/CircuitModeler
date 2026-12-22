"""Component sensitivity analysis.

Computes the logarithmic sensitivity of mid-band gain to each circuit element:

    S_xi = ∂(ln|H|) / ∂(ln xi)  ≈  (ΔGain_dB / Gain_dB) / (Δxi / xi)

A ±1% perturbation is applied to each element; the resulting gain change gives
the normalized sensitivity.  |S| = 1 means a 1% change in xi causes ≈ 1% change
in gain.  Sign indicates direction (+: increasing xi increases gain).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False


@dataclass
class SensitivityResult:
    sensitivities: dict[str, float] = field(default_factory=dict)
    nominal_gain_db: float = 0.0

    def sorted_by_impact(self) -> list[tuple[str, float]]:
        return sorted(self.sensitivities.items(), key=lambda kv: abs(kv[1]), reverse=True)

    def summary_lines(self) -> list[str]:
        lines = [f"Nominal gain: {self.nominal_gain_db:.2f} dB",
                 "Component sensitivity (S = ΔGain% / ΔComponent%)  — top contributors:"]
        for name, s in self.sorted_by_impact()[:8]:
            bar = "█" * min(20, int(abs(s) * 10))
            lines.append(f"  {name:8s}  S = {s:+.3f}  {bar}")
        return lines


def analyze_sensitivity(netlist, solver, frequencies: list[float],
                        input_node: str = "vin", output_node: str = "vout",
                        delta: float = 0.01, dc_result=None) -> SensitivityResult | None:
    """Run +Δ perturbation on each element, measure gain change.

    Parameters
    ----------
    delta : float
        Fractional perturbation magnitude (default 1%).
    dc_result : DCResult | None
        DC operating point needed by the AC matrix builder.
    """
    if not _HAS_NUMPY:
        return None

    from .mna import MNASolver

    # Nominal mid-band gain
    nom_gain = _midband_gain(solver, frequencies, input_node, output_node, dc_result)
    if nom_gain is None or abs(nom_gain) < 1e-20:
        return None

    nom_db = 20.0 * math.log10(abs(nom_gain))
    sensitivities: dict[str, float] = {}

    for elem in netlist.elements:
        pert_val, field_name = _perturb_info(elem)
        if pert_val is None:
            continue

        new_netlist = copy.deepcopy(netlist)
        for e in new_netlist.elements:
            if e.name == elem.name:
                setattr(e, field_name, pert_val * (1.0 + delta))
                break

        try:
            pert_solver = MNASolver(new_netlist)
            # Re-run DC on perturbed netlist so AC matrix is consistent
            pert_dc = None
            if dc_result is not None:
                try:
                    pert_dc = pert_solver.solve_dc()
                except Exception:
                    pert_dc = dc_result  # fallback to nominal DC
            pert_gain = _midband_gain(pert_solver, frequencies, input_node, output_node, pert_dc)
            if pert_gain is None or abs(pert_gain) < 1e-20:
                continue
            pert_db = 20.0 * math.log10(abs(pert_gain))
            delta_rel_gain = (pert_db - nom_db) / max(abs(nom_db), 1e-3)
            s = delta_rel_gain / delta
            sensitivities[elem.name] = round(s, 4)
        except Exception:
            pass

    return SensitivityResult(
        sensitivities=sensitivities,
        nominal_gain_db=nom_db,
    )


def _midband_gain(solver, frequencies: list[float],
                  input_node: str, output_node: str,
                  dc_result=None) -> float | None:
    """Return the mid-band linear voltage gain magnitude."""
    if not frequencies:
        return None
    mid_freq = frequencies[len(frequencies) // 2]
    omega = 2.0 * math.pi * mid_freq

    A = np.zeros((solver._size, solver._size), dtype=complex)
    z = np.zeros(solver._size, dtype=complex)
    solver._build_ac_matrix(A, z, omega, dc_result)

    try:
        x = np.linalg.solve(A, z)
    except np.linalg.LinAlgError:
        x = np.linalg.lstsq(A, z, rcond=None)[0]

    ni = solver._ni
    in_idx = ni(input_node) - 1
    out_idx = ni(output_node) - 1
    if in_idx < 0 or out_idx < 0:
        return None

    vin = complex(x[in_idx]) if abs(complex(x[in_idx])) > 1e-20 else None
    vout = complex(x[out_idx])
    if vin is None:
        return None
    return abs(vout / vin)


def _perturb_info(elem) -> tuple:
    """Return (current_value, attribute_name) to perturb, or (None, None)."""
    et = elem.element_type
    if et == 'R' and elem.value:
        return elem.value, 'value'
    if et == 'C' and elem.value:
        return elem.value, 'value'
    if et == 'L' and elem.value:
        return elem.value, 'value'
    if et == 'G' and elem.value:
        return elem.value, 'value'
    return None, None

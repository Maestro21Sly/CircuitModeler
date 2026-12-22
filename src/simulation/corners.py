"""Worst-case corner analysis (Fast / Typical / Slow).

Evaluates the circuit at the three standard manufacturing corners:
  - Typical (T): nominal component values
  - Fast (F): all parameters shifted to increase gain (±3σ direction)
  - Slow (S): all parameters shifted to decrease gain

Unlike Monte Carlo (random Gaussian samples), corners give deterministic
bounds at the 3σ confidence level, matching the method used in IC design
(SS / TT / FF corners).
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

# ±3σ: 99.73% of parts are within these bounds for each element
_SIGMA = 3.0

# Default 1σ tolerances (same as Monte Carlo module)
_DEFAULT_TOLS = {"R": 0.05, "C": 0.10, "L": 0.05, "G": 0.15}


@dataclass
class CornerResult:
    topology: str = ""
    typical_gain_db: float = 0.0
    fast_gain_db: float = 0.0
    slow_gain_db: float = 0.0
    typical_f3db_hz: float | None = None
    fast_f3db_hz: float | None = None
    slow_f3db_hz: float | None = None
    worst_case_spread_db: float = 0.0  # fast - slow

    def summary_lines(self) -> list[str]:
        f3_str = ""
        if self.typical_f3db_hz is not None:
            f3_str = (f"  f₋₃dB: Slow={_fmtf(self.slow_f3db_hz or 0)}, "
                      f"Typ={_fmtf(self.typical_f3db_hz)}, "
                      f"Fast={_fmtf(self.fast_f3db_hz or 0)}")
        return [
            f"Corner analysis  (±{_SIGMA}σ bounds):",
            f"  Gain: Slow = {self.slow_gain_db:.2f} dB, "
            f"Typ = {self.typical_gain_db:.2f} dB, "
            f"Fast = {self.fast_gain_db:.2f} dB",
            f"  Worst-case spread = {self.worst_case_spread_db:.2f} dB  "
            f"(Δ = ±{self.worst_case_spread_db/2:.2f} dB from typical)" + f3_str,
        ]


def run_corner_analysis(netlist, solver, frequencies: list[float],
                        input_node: str = "vin", output_node: str = "vout",
                        nominal_ac=None, dc_result=None,
                        tolerances: dict | None = None,
                        topology: str = "") -> CornerResult | None:
    """Evaluate Fast/Typical/Slow corners.

    The "Fast" corner sets each G/gm element to +3σ and each load R/C/L
    to the direction that maximises gain.  The "Slow" corner does the opposite.
    """
    if not _HAS_NUMPY:
        return None

    from .mna import MNASolver

    tols = dict(_DEFAULT_TOLS)
    if tolerances:
        tols.update(tolerances)

    # Typical (nominal) gain
    typ_gain = _eval_gain(solver, frequencies, input_node, output_node, dc_result)
    typ_f3db = nominal_ac.f3db() if nominal_ac else None
    if typ_gain is None:
        return None
    typ_db = 20.0 * math.log10(max(typ_gain, 1e-20))

    # Determine "fast" direction per element: perturb each element by +delta and
    # check if gain increases → that's the fast direction for that element.
    elem_directions: dict[str, int] = {}   # +1 = increase for fast, -1 = decrease
    for elem in netlist.elements:
        et = elem.element_type
        if et not in ("R", "C", "L", "G"):
            continue
        if not elem.value:
            continue
        delta = tols.get(et, 0.05)
        pert_nl = copy.deepcopy(netlist)
        for e in pert_nl.elements:
            if e.name == elem.name and e.value:
                e.value = e.value * (1 + delta)
                break
        try:
            ps = MNASolver(pert_nl)
            pdc = None
            if dc_result is not None:
                try:
                    pdc = ps.solve_dc()
                except Exception:
                    pdc = dc_result
            pg = _eval_gain(ps, frequencies, input_node, output_node, pdc)
            if pg is None:
                elem_directions[elem.name] = 1
            else:
                # Positive direction = direction that increases gain
                elem_directions[elem.name] = 1 if pg > typ_gain else -1
        except Exception:
            elem_directions[elem.name] = 1

    def _corner_gain(sign: int):
        """sign=+1 → fast (max gain), sign=-1 → slow (min gain)."""
        new_netlist = copy.deepcopy(netlist)
        for e in new_netlist.elements:
            et = e.element_type
            if et not in ("R", "C", "L", "G") or not e.value:
                continue
            delta = tols.get(et, 0.05)
            direction = elem_directions.get(e.name, 1) * sign
            e.value = e.value * (1 + _SIGMA * delta * direction)
            if et in ("C", "L"):
                e.value = abs(e.value)
        try:
            cs = MNASolver(new_netlist)
            cdc = None
            if dc_result is not None:
                try:
                    cdc = cs.solve_dc()
                except Exception:
                    cdc = dc_result
            g = _eval_gain(cs, frequencies, input_node, output_node, cdc)
            f3 = None
            if g is not None and nominal_ac is not None:
                try:
                    ac_corner = cs.solve_ac(frequencies, input_node, output_node, dc_result=cdc)
                    f3 = ac_corner.f3db()
                except Exception:
                    pass
            return g, f3
        except Exception:
            return None, None

    fast_gain_lin, fast_f3 = _corner_gain(+1)
    slow_gain_lin, slow_f3 = _corner_gain(-1)

    fast_db = 20.0 * math.log10(max(fast_gain_lin, 1e-20)) if fast_gain_lin else typ_db
    slow_db = 20.0 * math.log10(max(slow_gain_lin, 1e-20)) if slow_gain_lin else typ_db

    return CornerResult(
        topology=topology,
        typical_gain_db=typ_db,
        fast_gain_db=fast_db,
        slow_gain_db=slow_db,
        typical_f3db_hz=typ_f3db,
        fast_f3db_hz=fast_f3,
        slow_f3db_hz=slow_f3,
        worst_case_spread_db=abs(fast_db - slow_db),
    )


def _eval_gain(solver, frequencies: list[float],
               input_node: str, output_node: str, dc_result) -> float | None:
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

    in_idx = solver._ni(input_node) - 1
    out_idx = solver._ni(output_node) - 1
    if in_idx < 0 or out_idx < 0:
        return None

    vin = complex(x[in_idx])
    vout = complex(x[out_idx])
    if abs(vin) < 1e-20:
        return None
    return abs(vout / vin)


def _fmtf(f: float) -> str:
    if f >= 1e9: return f"{f/1e9:.3g} GHz"
    if f >= 1e6: return f"{f/1e6:.3g} MHz"
    if f >= 1e3: return f"{f/1e3:.3g} kHz"
    return f"{f:.3g} Hz"

"""Parameter sweep analysis.

Varies a single component value over a range and records how key metrics
(midband gain, -3 dB bandwidth, DC node voltages) change.  Used to answer
questions like "how sensitive is my gain to RD?" or "what C value gives
f₃dB = 10 kHz?".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False


@dataclass
class SweepPoint:
    param_value: float
    midband_db: float | None
    f3db_hz: float | None
    dc_voltages: dict[str, float] = field(default_factory=dict)


@dataclass
class SweepResult:
    param_name: str
    param_unit: str
    values: list[float]
    points: list[SweepPoint]
    output_node: str
    topology: str

    def gain_values(self) -> list[float | None]:
        return [p.midband_db for p in self.points]

    def f3db_values(self) -> list[float | None]:
        return [p.f3db_hz for p in self.points]

    def sensitivity_db_per_decade(self) -> float | None:
        """Gain change in dB per decade of parameter change."""
        vals = [(p.param_value, p.midband_db) for p in self.points
                if p.midband_db is not None and p.param_value > 0]
        if len(vals) < 2:
            return None
        x0, y0 = vals[0]
        x1, y1 = vals[-1]
        if x0 <= 0 or x1 <= 0:
            return None
        decades = math.log10(x1 / x0)
        return (y1 - y0) / decades if decades != 0 else 0.0


def sweep_parameter(
    netlist_factory,
    param_name: str,
    values: list[float],
    output_node: str = "vout",
    input_node: str = "vin",
    topology: str = "",
    n_freqs: int = 60,
) -> SweepResult:
    """Run AC + DC analysis for each value of a named parameter.

    Parameters
    ----------
    netlist_factory:
        Callable that takes (param_name, value) → Netlist, or a dict
        {param_name: value, ...} template that gets param_name overridden.
    param_name:
        The parameter key in the netlist_factory dict.
    values:
        List of parameter values to sweep.
    output_node:
        Node at which to measure gain and bandwidth.
    """
    from .mna import MNASolver

    if not _HAS_NUMPY:
        raise ImportError("numpy required for parameter sweep")

    freqs = list(np.logspace(1, 9, n_freqs))
    points: list[SweepPoint] = []
    param_unit = _guess_unit(param_name)

    for v in values:
        try:
            nl = netlist_factory(param_name, v)
            solver = MNASolver(nl)
            dc = solver.solve_dc()

            ac = None
            if nl.has_ac_source() or nl.has_reactive():
                try:
                    ac = solver.solve_ac(freqs, input_node=input_node, output_node=output_node)
                except Exception:
                    pass

            midband = ac.midband_gain_db() if ac else None
            f3 = ac.f3db() if ac else None
            dc_v = dict(dc.node_voltages)
        except Exception:
            midband = None
            f3 = None
            dc_v = {}

        points.append(SweepPoint(
            param_value=v,
            midband_db=midband,
            f3db_hz=f3,
            dc_voltages=dc_v,
        ))

    return SweepResult(
        param_name=param_name,
        param_unit=param_unit,
        values=values,
        points=points,
        output_node=output_node,
        topology=topology,
    )


def auto_sweep(params: dict, topology: str, extractor) -> list[SweepResult]:
    """Automatically choose the most interesting parameters to sweep.

    Returns up to 3 SweepResult objects for the most impactful parameters.
    """
    candidates = _pick_sweep_candidates(params, topology)
    results: list[SweepResult] = []

    for pname, values in candidates[:3]:
        def factory(name: str, val: float, _p=params, _t=topology, _e=extractor) -> Any:
            new_p = dict(_p)
            new_p[name] = val
            return _e.build_netlist(_t, new_p)

        try:
            res = sweep_parameter(factory, pname, values, topology=topology)
            results.append(res)
        except Exception:
            pass

    return results


def _pick_sweep_candidates(params: dict, topology: str) -> list[tuple[str, list[float]]]:
    """Return (param_name, values_list) pairs worth sweeping."""
    import numpy as np

    cands: list[tuple[str, list[float]]] = []

    gm = params.get("gm")
    RD = params.get("RD")
    RC = params.get("RC")
    ro = params.get("ro")
    C = params.get("C")
    R1 = params.get("R1") or params.get("R")
    Rf = params.get("Rf")
    RS = params.get("RS")
    L = params.get("L")

    if topology in ("cs_amp", "cascode") and gm:
        # Sweep RD: 1 kΩ → 100 kΩ
        if RD:
            cands.append(("RD", list(np.logspace(
                math.log10(RD / 10), math.log10(RD * 10), 25))))
        # Sweep gm: 0.1× → 10×
        cands.append(("gm", list(np.logspace(
            math.log10(max(gm / 10, 1e-5)), math.log10(gm * 10), 25))))

    elif topology == "ce_amp" and RC:
        cands.append(("RC", list(np.logspace(
            math.log10(RC / 10), math.log10(RC * 10), 25))))

    elif topology == "follower_mos":
        if RS:
            cands.append(("RS", list(np.logspace(
                math.log10(max(RS / 20, 10)), math.log10(RS * 20), 25))))
        if gm:
            cands.append(("gm", list(np.logspace(
                math.log10(max(gm / 10, 1e-5)), math.log10(gm * 10), 25))))

    elif topology in ("rc_lp", "rc_hp") and R1 and C:
        cands.append(("C", list(np.logspace(
            math.log10(C / 100), math.log10(C * 100), 25))))
        cands.append(("R1", list(np.logspace(
            math.log10(max(R1 / 100, 10)), math.log10(R1 * 100), 25))))

    elif topology in ("op_inv", "op_noninv") and Rf and R1:
        cands.append(("Rf", list(np.logspace(
            math.log10(max(Rf / 100, 100)), math.log10(Rf * 100), 25))))

    else:
        # Generic: sweep the first numeric param we find
        for key in ("RD", "RC", "RS", "R1", "gm", "C", "L"):
            v = params.get(key)
            if v and v > 0:
                cands.append((key, list(np.logspace(
                    math.log10(max(v / 20, 1e-9)), math.log10(v * 20), 25))))
                break

    return cands


_UNIT_MAP = {
    "gm": "A/V", "RD": "Ω", "RC": "Ω", "RS": "Ω", "RL": "Ω",
    "R1": "Ω", "R2": "Ω", "Rf": "Ω", "ro": "Ω",
    "C": "F", "L": "H", "VDD": "V", "IBIAS": "A",
}


def _guess_unit(name: str) -> str:
    return _UNIT_MAP.get(name, "")

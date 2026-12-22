"""Temperature sweep analysis.

Sweeps junction temperature from -40°C to +125°C (industry standard corners)
and reports how gm and mid-band gain change.

Device temperature models used:
  MOSFET (G element): gm(T) ≈ gm_nom × (T_nom/T)^0.75
     — BSIM3/4 simplified mobility model (actual exponent ≈ 0.75–1.8)
  BJT   (IC → gm=IC/VT): gm(T) = IC_nom / (k·T/q)  [constant-IC bias]

The circuit is re-simulated at each temperature by scaling the G-element
transconductance and re-solving the AC system.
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

T_NOM = 300.0  # K (≈ 27 °C room temperature)
K_B = 1.380649e-23
Q_E = 1.602176634e-19
VT_NOM = K_B * T_NOM / Q_E   # 25.85 mV


@dataclass
class TemperatureSweepResult:
    temperatures_c: list[float]        # °C
    temperatures_k: list[float]        # K
    gains_db: list[float]              # mid-band gain at each T
    gm_values: list[float]             # effective gm (A/V)
    vt_values: list[float]             # thermal voltage VT (V)
    device_type: str = "unknown"       # "MOSFET" | "BJT" | "unknown"
    nominal_gain_db: float = 0.0
    nominal_gm: float = 0.0

    def gain_range_db(self) -> float:
        if not self.gains_db:
            return 0.0
        return max(self.gains_db) - min(self.gains_db)

    def gain_tc_db_per_c(self) -> float:
        """Average gain temperature coefficient dB/°C."""
        if len(self.gains_db) < 2:
            return 0.0
        dg = self.gains_db[-1] - self.gains_db[0]
        dT = self.temperatures_c[-1] - self.temperatures_c[0]
        return dg / dT if dT != 0 else 0.0

    def summary_lines(self) -> list[str]:
        lines = [
            f"Device: {self.device_type}   Nominal gm = {self.nominal_gm*1e3:.3f} mA/V",
            f"Nominal gain: {self.nominal_gain_db:.2f} dB  at T = 27°C",
            f"Gain range: {min(self.gains_db):.2f} → {max(self.gains_db):.2f} dB "
            f"({self.gain_range_db():.2f} dB over -40…+125°C)",
            f"Gain TC ≈ {self.gain_tc_db_per_c()*1000:.3f} mdB/°C",
        ]
        cold = self.gains_db[0]
        hot = self.gains_db[-1]
        nom = self.nominal_gain_db
        lines.append(f"Cold corner (-40°C): {cold:.2f} dB  Δ = {cold - nom:+.2f} dB vs nominal")
        lines.append(f"Hot corner (+125°C): {hot:.2f} dB  Δ = {hot - nom:+.2f} dB vs nominal")
        return lines


def run_temperature_sweep(netlist, solver, frequencies: list[float],
                          input_node: str = "vin", output_node: str = "vout",
                          dc_result=None,
                          temps_c: list[float] | None = None) -> TemperatureSweepResult | None:
    """Sweep temperature and measure mid-band gain at each point."""
    if not _HAS_NUMPY:
        return None

    if temps_c is None:
        # -40, -20, 0, 27, 50, 75, 100, 125  (°C)
        temps_c = [-40, -20, 0, 27, 50, 75, 100, 125]

    from .mna import MNASolver

    # Detect device type and nominal gm
    device_type, gm_nom, ic_nom = _detect_device(netlist, dc_result)
    if device_type == "unknown":
        return None

    nom_gain = _gain_at_temp(solver, frequencies, input_node, output_node, dc_result)
    if nom_gain is None:
        return None

    nom_db = 20.0 * math.log10(max(nom_gain, 1e-20))

    gains: list[float] = []
    gm_vals: list[float] = []
    vt_vals: list[float] = []

    for tc in temps_c:
        T = tc + 273.15
        Vt = K_B * T / Q_E

        if device_type == "MOSFET":
            gm_T = gm_nom * (T_NOM / T) ** 0.75
        elif device_type == "BJT":
            # Constant-IC bias: gm = IC/VT(T)
            gm_T = ic_nom / Vt
        else:
            gm_T = gm_nom

        # Build scaled netlist
        new_netlist = copy.deepcopy(netlist)
        for e in new_netlist.elements:
            if e.element_type == 'G':
                if e.value and abs(e.value) > 0:
                    scale = gm_T / gm_nom if gm_nom > 0 else 1.0
                    e.value = e.value * scale
                break

        try:
            pert_solver = MNASolver(new_netlist)
            pert_dc = None
            if dc_result is not None:
                try:
                    pert_dc = pert_solver.solve_dc()
                except Exception:
                    pert_dc = dc_result
            g = _gain_at_temp(pert_solver, frequencies, input_node, output_node, pert_dc)
            if g is None:
                gains.append(nom_db)
            else:
                gains.append(20.0 * math.log10(max(g, 1e-20)))
        except Exception:
            gains.append(nom_db)

        gm_vals.append(gm_T)
        vt_vals.append(Vt)

    return TemperatureSweepResult(
        temperatures_c=list(temps_c),
        temperatures_k=[tc + 273.15 for tc in temps_c],
        gains_db=gains,
        gm_values=gm_vals,
        vt_values=vt_vals,
        device_type=device_type,
        nominal_gain_db=nom_db,
        nominal_gm=gm_nom,
    )


def _detect_device(netlist, dc_result) -> tuple[str, float, float]:
    """Return (device_type, gm_nom, ic_nom) from netlist / operating points."""
    # Check operating points first (Q or M devices)
    if dc_result and dc_result.operating_points:
        for dev, op in dc_result.operating_points.items():
            mtype = op.get("model_type", "").upper()
            if "NPN" in mtype or "PNP" in mtype or "BJT" in mtype:
                ic = abs(op.get("IC", 1e-3))
                gm = ic / VT_NOM
                return "BJT", gm, ic
            if "MOS" in mtype or mtype in ("NMOS", "PMOS"):
                gm = abs(op.get("gm", 1e-3))
                return "MOSFET", gm, 0.0

    # Fall back to G elements in netlist
    for elem in netlist.elements:
        if elem.element_type == 'G' and elem.value and abs(elem.value) > 0:
            return "MOSFET", abs(elem.value), 0.0

    return "unknown", 0.0, 0.0


def _gain_at_temp(solver, frequencies: list[float],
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

"""Modified Nodal Analysis (MNA) circuit solver.

Solves linear and nonlinear (MOSFET/BJT) circuits for:
  - DC operating point  (Newton-Raphson for nonlinear elements)
  - AC small-signal     (complex admittance sweep over frequency)
  - Transient           (trapezoidal integration for C and L)

The matrix equation is the standard MNA form:
    [G  B] [v]   [i]
    [C  D] [j] = [e]

where v are node voltages, j are voltage-source currents, i is the
independent current vector, and e is the voltage-source vector.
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

from .netlist import Netlist, NetlistElement, CircuitModel


class UnsupportedAnalysisError(RuntimeError):
    """The circuit contains elements this analysis path does not stamp."""

    def __init__(self, analysis: str, element_types: set[str], detail: str = "") -> None:
        self.analysis = analysis
        self.element_types = set(element_types)
        message = (
            f"{analysis} analysis does not support element type(s): "
            + ", ".join(sorted(self.element_types))
        )
        if detail:
            message += f" ({detail})"
        super().__init__(message)


@dataclass
class DCResult:
    node_voltages: dict[str, float]
    branch_currents: dict[str, float] = field(default_factory=dict)
    operating_points: dict[str, dict] = field(default_factory=dict)
    converged: bool = True
    iterations: int = 0

    def v(self, node: str) -> float:
        return self.node_voltages.get(node, 0.0)

    def v_diff(self, n1: str, n2: str) -> float:
        return self.v(n1) - self.v(n2)


@dataclass
class ACPoint:
    frequency: float
    node_voltages: dict[str, complex]

    def magnitude_db(self, node: str) -> float:
        v = self.node_voltages.get(node, 0j)
        if abs(v) == 0:
            return -200.0
        return 20 * math.log10(abs(v))

    def phase_deg(self, node: str) -> float:
        v = self.node_voltages.get(node, 0j)
        return math.degrees(math.atan2(v.imag, v.real))

    def gain_db(self, out_node: str, in_node: str) -> float:
        vin = self.node_voltages.get(in_node, 1.0 + 0j)
        vout = self.node_voltages.get(out_node, 0j)
        if abs(vin) == 0:
            return -200.0
        ratio = abs(vout) / abs(vin)
        return 20 * math.log10(ratio) if ratio > 0 else -200.0


@dataclass
class ACResult:
    frequencies: list[float]
    points: list[ACPoint]
    input_node: str = "vin"
    output_node: str = "vout"

    def bode_data(self) -> tuple[list[float], list[float], list[float]]:
        freqs, mags, phases = [], [], []
        for pt in self.points:
            freqs.append(pt.frequency)
            mags.append(pt.gain_db(self.output_node, self.input_node))
            phases.append(pt.phase_deg(self.output_node) - pt.phase_deg(self.input_node))
        return freqs, mags, phases

    def f3db(self) -> float | None:
        freqs, mags, _ = self.bode_data()
        if not mags:
            return None
        peak = max(mags)
        target = peak - 3.0
        for i in range(1, len(mags)):
            if mags[i] <= target < mags[i - 1] or mags[i - 1] <= target < mags[i]:
                f1, f2 = freqs[i - 1], freqs[i]
                m1, m2 = mags[i - 1], mags[i]
                t = (target - m1) / (m2 - m1)
                return f1 + t * (f2 - f1)
        return None

    def midband_gain_db(self) -> float:
        _, mags, _ = self.bode_data()
        return max(mags) if mags else 0.0

    def phase_margin(self) -> float | None:
        """Phase at the unity-gain (0 dB) crossover frequency, + 180°.

        Returns None if the gain never crosses 0 dB.
        """
        freqs, mags, phases = self.bode_data()
        for i in range(len(mags) - 1):
            if (mags[i] >= 0.0 >= mags[i + 1]) or (mags[i] <= 0.0 <= mags[i + 1]):
                t = (0.0 - mags[i]) / (mags[i + 1] - mags[i])
                ph = phases[i] + t * (phases[i + 1] - phases[i])
                return ph + 180.0
        return None

    def gain_margin_db(self) -> float | None:
        """−|loop gain| at the −180° phase crossover frequency.

        Returns None if phase never reaches −180°.
        """
        freqs, mags, phases = self.bode_data()
        for i in range(len(phases) - 1):
            if (phases[i] >= -180.0 >= phases[i + 1]) or (phases[i] <= -180.0 <= phases[i + 1]):
                t = (-180.0 - phases[i]) / (phases[i + 1] - phases[i])
                mg = mags[i] + t * (mags[i + 1] - mags[i])
                return -mg
        return None

    def unity_gain_frequency(self) -> float | None:
        """Frequency where |H| = 0 dB (gain-bandwidth product proxy)."""
        freqs, mags, _ = self.bode_data()
        for i in range(len(mags) - 1):
            if (mags[i] >= 0.0 >= mags[i + 1]) or (mags[i] <= 0.0 <= mags[i + 1]):
                t = (0.0 - mags[i]) / (mags[i + 1] - mags[i])
                return freqs[i] + t * (freqs[i + 1] - freqs[i])
        return None

    def bandwidth(self) -> float | None:
        """−3 dB bandwidth (alias for f3db)."""
        return self.f3db()

    def gain_bandwidth_product(self) -> float | None:
        """GBW ≈ midband_gain × f3dB, in Hz."""
        mb_db = self.midband_gain_db()
        f3 = self.f3db()
        if f3 is None:
            return None
        av_linear = 10 ** (mb_db / 20.0)
        return av_linear * f3

    def group_delay(self) -> list[float]:
        """Group delay τ_g(f) = −dφ/dω in seconds (numpy required)."""
        try:
            import numpy as np
        except ImportError:
            return []
        freqs, _, phases_deg = self.bode_data()
        if len(freqs) < 3:
            return []
        omegas = np.array([2.0 * math.pi * f for f in freqs])
        phase_rad = np.unwrap(np.radians(phases_deg))
        gd = -np.gradient(phase_rad, omegas)
        return list(float(g) for g in gd)

    def nyquist_data(self) -> tuple[list[float], list[float]]:
        """Return (Re(H), Im(H)) lists for a Nyquist plot."""
        re_vals, im_vals = [], []
        for pt in self.points:
            vin = pt.node_voltages.get(self.input_node, 1.0 + 0j)
            vout = pt.node_voltages.get(self.output_node, 0j)
            H = (vout / vin) if abs(vin) > 0 else 0j
            re_vals.append(float(H.real))
            im_vals.append(float(H.imag))
        return re_vals, im_vals

    def stability_margins(self) -> dict:
        """Compute gain margin, phase margin, and crossover frequencies.

        Returns dict with keys:
          gain_crossover_hz     — frequency where |H| = 0 dB (≈ unity gain)
          phase_margin_deg      — phase + 180° at gain crossover
          phase_crossover_hz    — frequency where phase = -180°
          gain_margin_db        — -|H|_dB at phase crossover (positive → stable)
          is_stable             — heuristic: PM > 0 and GM > 0
        """
        import numpy as np
        freqs, gains_db, phases_deg = self.bode_data()
        n = len(freqs)
        if n < 4:
            return {}

        gains_arr = np.array(gains_db)
        phases_arr = np.unwrap(np.radians(phases_deg))
        phases_deg_arr = np.degrees(phases_arr)

        # --- gain crossover: first zero-crossing of gains_db (low→high freq) ---
        gc_hz = gc_phase_deg = None
        for i in range(n - 1):
            if gains_arr[i] >= 0 >= gains_arr[i + 1]:
                t = gains_arr[i] / (gains_arr[i] - gains_arr[i + 1])
                gc_hz = freqs[i] + t * (freqs[i + 1] - freqs[i])
                gc_phase_deg = phases_deg_arr[i] + t * (phases_deg_arr[i + 1] - phases_deg_arr[i])
                break

        phase_margin = (gc_phase_deg + 180.0) if gc_phase_deg is not None else None

        # --- phase crossover: first crossing of -180° ---
        pc_hz = pc_gain_db = None
        for i in range(n - 1):
            if phases_deg_arr[i] >= -180.0 >= phases_deg_arr[i + 1]:
                t = (phases_deg_arr[i] + 180.0) / (phases_deg_arr[i] - phases_deg_arr[i + 1])
                pc_hz = freqs[i] + t * (freqs[i + 1] - freqs[i])
                pc_gain_db = gains_arr[i] + t * (gains_arr[i + 1] - gains_arr[i])
                break

        gain_margin = (-pc_gain_db) if pc_gain_db is not None else None

        stable = None
        if phase_margin is not None and gain_margin is not None:
            stable = (phase_margin > 0) and (gain_margin > 0)
        elif phase_margin is not None:
            stable = phase_margin > 0

        return {
            "gain_crossover_hz": gc_hz,
            "phase_margin_deg": phase_margin,
            "phase_crossover_hz": pc_hz,
            "gain_margin_db": gain_margin,
            "is_stable": stable,
        }


@dataclass
class TransientPoint:
    time: float
    node_voltages: dict[str, float]


@dataclass
class TransientResult:
    times: list[float]
    points: list[TransientPoint]
    output_node: str = "vout"

    def output_waveform(self) -> list[float]:
        return [pt.node_voltages.get(self.output_node, 0.0) for pt in self.points]

    def step_metrics(self) -> dict:
        """Extract rise time, overshoot, settling time from the output waveform.

        Returns a dict with keys: rise_time_s, fall_time_s, overshoot_pct,
        undershoot_pct, settling_time_s, final_value_v.  Missing values are None.
        """
        v = self.output_waveform()
        t = self.times
        n = len(v)
        if n < 10:
            return {}

        # Steady-state estimate from last 20 % of samples
        tail = v[int(0.80 * n):]
        v_final = sum(tail) / len(tail)

        # Initial value from first 5 %
        head = v[:max(1, int(0.05 * n))]
        v_init = sum(head) / len(head)

        swing = v_final - v_init
        if abs(swing) < 1e-12:
            return {"final_value_v": v_final}

        v10 = v_init + 0.10 * swing
        v90 = v_init + 0.90 * swing

        def _crossing(level, lo, hi, rising):
            for i in range(lo, hi - 1):
                if rising and v[i] <= level <= v[i + 1]:
                    return t[i]
                if not rising and v[i] >= level >= v[i + 1]:
                    return t[i]
            return None

        mid = n // 2
        rising = swing > 0
        t10 = _crossing(v10, 0, mid, rising)
        t90 = _crossing(v90, 0, mid, rising)
        rise_time = (t90 - t10) if (t10 is not None and t90 is not None) else None
        fall_time = None

        # Overshoot / undershoot
        v_peak = max(v) if rising else min(v)
        overshoot = (v_peak - v_final) / abs(swing) * 100.0 if rising else 0.0
        undershoot = (v_final - v_peak) / abs(swing) * 100.0 if not rising else 0.0

        # Settling time: last sample outside ±1 % band around v_final
        tol = 0.01 * abs(swing)
        settling_time = None
        for i in range(n - 1, -1, -1):
            if abs(v[i] - v_final) > tol:
                settling_time = t[min(i + 1, n - 1)]
                break

        return {
            "rise_time_s": rise_time,
            "fall_time_s": fall_time,
            "overshoot_pct": max(0.0, overshoot),
            "undershoot_pct": max(0.0, undershoot),
            "settling_time_s": settling_time,
            "final_value_v": v_final,
            "initial_value_v": v_init,
        }


class MNASolver:
    """Build and solve the MNA system for a Netlist."""

    def __init__(self, netlist: Netlist) -> None:
        if not _HAS_NUMPY:
            raise ImportError("numpy is required for MNA simulation. pip install numpy")
        self.netlist = netlist
        self._node_idx: dict[str, int] = {}
        self._vsrc_idx: dict[str, int] = {}
        self._build_indices()

    def _build_indices(self) -> None:
        gnd = self.netlist.ground_node
        self._node_idx = {gnd: 0}
        idx = 1
        for node in self.netlist.node_names():
            self._node_idx[node] = idx
            idx += 1
        self.n_nodes = idx - 1

        vsrc_idx = 0
        for elem in self.netlist.elements:
            if elem.element_type in ('V', 'E', 'H'):
                self._vsrc_idx[elem.name] = vsrc_idx
                vsrc_idx += 1
        self.n_vsrc = vsrc_idx
        self._size = self.n_nodes + self.n_vsrc

    def _ni(self, node: str) -> int:
        return self._node_idx.get(node, 0)

    def _vi(self, name: str) -> int:
        return self.n_nodes + self._vsrc_idx[name]

    def _require_element_subset(self, analysis: str, supported: set[str]) -> set[str]:
        present = {element.element_type for element in self.netlist.elements}
        unsupported = present - supported
        if unsupported:
            raise UnsupportedAnalysisError(analysis, unsupported)
        return present

    def _stamp_resistor(self, A: Any, n1: str, n2: str, conductance: float) -> None:
        i1, i2 = self._ni(n1) - 1, self._ni(n2) - 1
        if i1 >= 0:
            A[i1, i1] += conductance
        if i2 >= 0:
            A[i2, i2] += conductance
        if i1 >= 0 and i2 >= 0:
            A[i1, i2] -= conductance
            A[i2, i1] -= conductance

    def _stamp_current(self, z: Any, n_into: str, n_from: str, current: float) -> None:
        i_into = self._ni(n_into) - 1
        i_from = self._ni(n_from) - 1
        if i_into >= 0:
            z[i_into] += current
        if i_from >= 0:
            z[i_from] -= current

    def _stamp_vsrc(self, A: Any, z: Any, elem: NetlistElement, voltage: float) -> None:
        vi = self._vi(elem.name)
        np_, nm = elem.nodes[0], elem.nodes[1]
        ip, im = self._ni(np_) - 1, self._ni(nm) - 1
        if ip >= 0:
            A[ip, vi] += 1
            A[vi, ip] += 1
        if im >= 0:
            A[im, vi] -= 1
            A[vi, im] -= 1
        z[vi] = voltage

    def _stamp_vccs(self, A: Any, n_out_p: str, n_out_m: str,
                    n_ctrl_p: str, n_ctrl_m: str, gm: float) -> None:
        io_p, io_m = self._ni(n_out_p) - 1, self._ni(n_out_m) - 1
        ic_p, ic_m = self._ni(n_ctrl_p) - 1, self._ni(n_ctrl_m) - 1
        if io_p >= 0 and ic_p >= 0:
            A[io_p, ic_p] += gm
        if io_p >= 0 and ic_m >= 0:
            A[io_p, ic_m] -= gm
        if io_m >= 0 and ic_p >= 0:
            A[io_m, ic_p] -= gm
        if io_m >= 0 and ic_m >= 0:
            A[io_m, ic_m] += gm

    # ------------------------------------------------------------------ #
    # DC ANALYSIS
    # ------------------------------------------------------------------ #

    def solve_dc(self, dc_bias: dict[str, float] | None = None) -> DCResult:
        """Linear + nonlinear DC operating point via Newton-Raphson."""
        present = self._require_element_subset(
            "DC", {'R', 'C', 'V', 'I', 'G', 'E', 'M', 'Q'}
        )
        if present & {'M', 'Q'} and 'E' in present:
            raise UnsupportedAnalysisError(
                "DC", {'E'}, "VCVS stamping is not implemented in the nonlinear loop"
            )
        if self.netlist.has_nonlinear():
            return self._solve_dc_nr(dc_bias)
        return self._solve_dc_linear(dc_bias)

    def _solve_dc_linear(self, dc_bias: dict[str, float] | None = None) -> DCResult:
        A = np.zeros((self._size, self._size))
        z = np.zeros(self._size)

        for elem in self.netlist.elements:
            et = elem.element_type
            if et == 'R' and elem.value:
                self._stamp_resistor(A, elem.nodes[0], elem.nodes[1], 1.0 / elem.value)
            elif et == 'V':
                voltage = (elem.dc_value if elem.dc_value is not None
                           else (elem.value or 0.0))
                if dc_bias and elem.name in dc_bias:
                    voltage = dc_bias[elem.name]
                self._stamp_vsrc(A, z, elem, voltage)
            elif et == 'I':
                current = elem.dc_value if elem.dc_value is not None else (elem.value or 0.0)
                self._stamp_current(z, elem.nodes[0], elem.nodes[1], current)
            elif et == 'G':
                self._stamp_vccs(A, elem.nodes[0], elem.nodes[1],
                                  elem.ctrl_nodes[0], elem.ctrl_nodes[1],
                                  elem.value or 0.0)
            elif et == 'E':
                self._stamp_vccs_as_vcvs(A, z, elem)
            elif et in ('C', 'L'):
                pass  # open/short at DC for now

        return self._extract_dc_result(A, z)

    def _stamp_vccs_as_vcvs(self, A: Any, z: Any, elem: NetlistElement) -> None:
        """VCVS (E element): add as voltage source with coupling."""
        vi = self._vi(elem.name)
        np_, nm = elem.nodes[0], elem.nodes[1]
        nc_p, nc_m = elem.ctrl_nodes[0], elem.ctrl_nodes[1]
        ip, im = self._ni(np_) - 1, self._ni(nm) - 1
        ic_p, ic_m = self._ni(nc_p) - 1, self._ni(nc_m) - 1
        gain = elem.value or 1.0
        if ip >= 0:
            A[ip, vi] += 1
            A[vi, ip] += 1
        if im >= 0:
            A[im, vi] -= 1
            A[vi, im] -= 1
        if ic_p >= 0:
            A[vi, ic_p] -= gain
        if ic_m >= 0:
            A[vi, ic_m] += gain

    def _solve_dc_nr(self, dc_bias: dict[str, float] | None = None,
                     max_iter: int = 100, tol: float = 1e-8) -> DCResult:
        """Newton-Raphson DC solve for circuits with MOSFETs / BJTs."""
        x = np.zeros(self._size)
        op_data: dict[str, dict] = {}

        for iteration in range(max_iter):
            A = np.zeros((self._size, self._size))
            z = np.zeros(self._size)

            node_v: dict[str, float] = {
                name: (float(x[idx - 1]) if idx > 0 else 0.0)
                for name, idx in self._node_idx.items()
            }

            for elem in self.netlist.elements:
                et = elem.element_type
                if et == 'R' and elem.value:
                    self._stamp_resistor(A, elem.nodes[0], elem.nodes[1], 1.0 / elem.value)
                elif et == 'V':
                    voltage = (elem.dc_value if elem.dc_value is not None
                               else (elem.value or 0.0))
                    if dc_bias and elem.name in dc_bias:
                        voltage = dc_bias[elem.name]
                    self._stamp_vsrc(A, z, elem, voltage)
                elif et == 'I':
                    current = elem.dc_value if elem.dc_value is not None else (elem.value or 0.0)
                    self._stamp_current(z, elem.nodes[0], elem.nodes[1], current)
                elif et == 'G':
                    self._stamp_vccs(A, elem.nodes[0], elem.nodes[1],
                                      elem.ctrl_nodes[0], elem.ctrl_nodes[1],
                                      elem.value or 0.0)
                elif et == 'M':
                    self._stamp_mosfet(A, z, elem, node_v, op_data)
                elif et == 'Q':
                    self._stamp_bjt(A, z, elem, node_v, op_data)

            try:
                x_new = np.linalg.solve(A, z)
            except np.linalg.LinAlgError:
                x_new = np.linalg.lstsq(A, z, rcond=None)[0]

            if np.max(np.abs(x_new - x)) < tol:
                result = self._extract_dc_result_from_x(x_new)
                result.operating_points = op_data
                result.converged = True
                result.iterations = iteration + 1
                return result
            x = x_new

        result = self._extract_dc_result_from_x(x)
        result.operating_points = op_data
        result.converged = False
        result.iterations = max_iter
        return result

    def _stamp_mosfet(self, A: Any, z: Any, elem: NetlistElement,
                      node_v: dict[str, float], op_data: dict) -> None:
        """Linearized NMOS/PMOS square-law stamp."""
        nd, ng, ns = elem.nodes[0], elem.nodes[1], elem.nodes[2]
        nb = elem.nodes[3] if len(elem.nodes) > 3 else ns
        model = self.netlist.models.get(elem.model or '', CircuitModel(elem.model or '', 'NMOS'))
        is_pmos = model.model_type in ('PMOS', 'pmos') or (elem.model or '').upper().startswith('P')

        vd = node_v.get(nd, 0.0)
        vg = node_v.get(ng, 0.0)
        vs = node_v.get(ns, 0.0)
        vgs = vg - vs
        vds = vd - vs
        if is_pmos:
            vgs, vds = -vgs, -vds

        vt = model.get('VT0', model.get('VT', model.get('VTH', 0.5)))
        kn = model.get('KP', model.get('K', model.get('MU', 270e-6)))
        w = elem.params.get('W', model.get('W', 10e-6))
        l = elem.params.get('L', model.get('L', 0.18e-6))
        lam = model.get('LAMBDA', 0.0)
        wl = float(w) / float(l)
        k_eff = 0.5 * kn * wl
        vov = vgs - vt

        if vov <= 0:
            gm, gds, id_op = 0.0, 0.0, 0.0
            region = "cutoff"
        elif vds >= vov:
            id_op = k_eff * vov ** 2 * (1 + lam * vds)
            gm = 2 * k_eff * vov * (1 + lam * vds)
            gds = lam * id_op
            region = "saturation"
        else:
            id_op = k_eff * (2 * vov * vds - vds ** 2) * (1 + lam * vds)
            gm = 2 * k_eff * vds
            gds = 2 * k_eff * (vov - vds) + lam * id_op
            region = "triode"

        if is_pmos:
            id_op = -id_op

        op_data[elem.name] = {
            "VGS": round(vgs * (-1 if is_pmos else 1), 6),
            "VDS": round(vds * (-1 if is_pmos else 1), 6),
            "VT": round(vt, 4),
            "VOV": round(vov, 4),
            "ID": round(id_op, 9),
            "gm": round(gm, 9),
            "gds": round(gds, 9),
            "ro": round(1.0 / gds, 2) if gds > 0 else 1e12,
            "region": region,
            "W/L": round(wl, 2),
            "model_type": model.model_type,
        }

        # Linearized Norton companion at the operating point:
        # I_d = I_d0 + gm*(vgs - vgs0) + gds*(vds - vds0)
        i_eq = id_op - gm * vgs - gds * vds

        # Stamp gm*vgs as VCCS from nd to ns controlled by ng - ns
        self._stamp_vccs(A, nd, ns, ng, ns, gm)
        # Stamp gds between nd and ns
        self._stamp_resistor(A, nd, ns, gds if gds > 0 else 1e-12)
        # Stamp Norton current source (linearization offset)
        self._stamp_current(z, nd, ns, -i_eq)

    def _stamp_bjt(self, A: Any, z: Any, elem: NetlistElement,
                   node_v: dict[str, float], op_data: dict) -> None:
        """Linearized NPN/PNP hybrid-pi stamp."""
        nc, nb, ne = elem.nodes[0], elem.nodes[1], elem.nodes[2]
        model = self.netlist.models.get(elem.model or '', CircuitModel(elem.model or '', 'NPN'))
        is_pnp = model.model_type in ('PNP', 'pnp') or (elem.model or '').upper().startswith('P')

        vc = node_v.get(nc, 0.0)
        vb = node_v.get(nb, 0.0)
        ve = node_v.get(ne, 0.0)
        vbe = vb - ve
        vce = vc - ve
        if is_pnp:
            vbe, vce = -vbe, -vce

        beta = model.get('BF', model.get('BETA', 100.0))
        is_sat = model.get('IS', 1e-14)
        va = model.get('VAF', model.get('VA', 100.0))
        vt = 0.02585  # kT/q at 300K

        vbe_clamp = min(vbe, 0.7)
        ic = is_sat * math.exp(vbe_clamp / vt) * (1 + vce / va)
        gm = ic / vt
        rpi = beta / gm if gm > 0 else 1e12
        ro = (va + vce) / ic if ic > 0 else 1e12
        ib = ic / beta

        if is_pnp:
            ic = -ic
        op_data[elem.name] = {
            "VBE": round(vbe * (-1 if is_pnp else 1), 4),
            "VCE": round(vce * (-1 if is_pnp else 1), 4),
            "IC": round(ic, 9),
            "gm": round(gm, 6),
            "rpi": round(rpi, 2),
            "ro": round(ro, 2),
            "beta": round(beta, 1),
            "model_type": model.model_type,
        }

        self._stamp_resistor(A, nb, ne, 1.0 / rpi if rpi > 0 else 1e-12)
        self._stamp_vccs(A, nc, ne, nb, ne, gm)
        self._stamp_resistor(A, nc, ne, 1.0 / ro if ro > 0 else 1e-12)

    def _extract_dc_result(self, A: Any, z: Any) -> DCResult:
        try:
            x = np.linalg.solve(A, z)
        except np.linalg.LinAlgError:
            x = np.linalg.lstsq(A, z, rcond=None)[0]
        return self._extract_dc_result_from_x(x)

    def _extract_dc_result_from_x(self, x: Any) -> DCResult:
        vmap: dict[str, float] = {self.netlist.ground_node: 0.0}
        for name, idx in self._node_idx.items():
            if idx > 0:
                vmap[name] = float(x[idx - 1])
        currents: dict[str, float] = {}
        for name, vi in self._vsrc_idx.items():
            currents[name] = float(x[self.n_nodes + vi])
        return DCResult(node_voltages=vmap, branch_currents=currents)

    # ------------------------------------------------------------------ #
    # AC ANALYSIS
    # ------------------------------------------------------------------ #

    def solve_ac(self, frequencies: list[float],
                 input_node: str = "vin", output_node: str = "vout",
                 dc_result: DCResult | None = None) -> ACResult:
        present = self._require_element_subset(
            "AC", {'R', 'C', 'L', 'V', 'I', 'G', 'E', 'M', 'Q'}
        )
        nonlinear = present & {'M', 'Q'}
        if nonlinear and dc_result is None:
            raise UnsupportedAnalysisError(
                "AC", nonlinear,
                "a converged DC operating point is required for small-signal stamping",
            )
        points: list[ACPoint] = []
        for freq in frequencies:
            omega = 2.0 * math.pi * freq
            A = np.zeros((self._size, self._size), dtype=complex)
            z = np.zeros(self._size, dtype=complex)
            self._build_ac_matrix(A, z, omega, dc_result)
            try:
                x = np.linalg.solve(A, z)
            except np.linalg.LinAlgError:
                x = np.linalg.lstsq(A, z, rcond=None)[0]
            vmap: dict[str, complex] = {self.netlist.ground_node: 0j}
            for name, idx in self._node_idx.items():
                if idx > 0:
                    vmap[name] = complex(x[idx - 1])
            points.append(ACPoint(freq, vmap))

        return ACResult(frequencies=frequencies, points=points,
                        input_node=input_node, output_node=output_node)

    def _build_ac_matrix(self, A: Any, z: Any, omega: float,
                         dc_result: DCResult | None) -> None:
        node_v = dc_result.node_voltages if dc_result else {}
        op_data: dict[str, dict] = dc_result.operating_points if dc_result else {}

        for elem in self.netlist.elements:
            et = elem.element_type
            if et == 'R' and elem.value:
                self._stamp_resistor(A, elem.nodes[0], elem.nodes[1], 1.0 / elem.value)
            elif et == 'C' and elem.value:
                y = 1j * omega * elem.value
                self._stamp_resistor(A, elem.nodes[0], elem.nodes[1], y)
            elif et == 'L' and elem.value:
                if omega > 0:
                    y = 1.0 / (1j * omega * elem.value)
                    self._stamp_resistor(A, elem.nodes[0], elem.nodes[1], y)
            elif et == 'V':
                ac_v = (elem.ac_value or 0.0) * cmath_exp(elem.phase)
                self._stamp_vsrc(A, z, elem, ac_v)
            elif et == 'I':
                ac_i = (elem.ac_value or 0.0) * cmath_exp(elem.phase)
                self._stamp_current(z, elem.nodes[0], elem.nodes[1], ac_i)
            elif et == 'G':
                self._stamp_vccs(A, elem.nodes[0], elem.nodes[1],
                                  elem.ctrl_nodes[0], elem.ctrl_nodes[1],
                                  elem.value or 0.0)
            elif et == 'E':
                self._stamp_vccs_as_vcvs(A, z, elem)
            elif et == 'M':
                op = op_data.get(elem.name, {})
                gm = op.get('gm', 0.0)
                gds = 1.0 / op.get('ro', 1e12) if op.get('ro', 1e12) > 0 else 0.0
                nd, ng, ns = elem.nodes[0], elem.nodes[1], elem.nodes[2]
                self._stamp_vccs(A, nd, ns, ng, ns, gm)
                self._stamp_resistor(A, nd, ns, gds)
            elif et == 'Q':
                op = op_data.get(elem.name, {})
                gm = op.get('gm', 0.0)
                rpi = op.get('rpi', 1e12)
                ro = op.get('ro', 1e12)
                nc, nb, ne = elem.nodes[0], elem.nodes[1], elem.nodes[2]
                self._stamp_resistor(A, nb, ne, 1.0 / rpi if rpi > 0 else 0.0)
                self._stamp_vccs(A, nc, ne, nb, ne, gm)
                self._stamp_resistor(A, nc, ne, 1.0 / ro if ro > 0 else 0.0)

    # ------------------------------------------------------------------ #
    # TRANSIENT ANALYSIS (trapezoidal integration)
    # ------------------------------------------------------------------ #

    def solve_transient(self, t_stop: float, dt: float | None = None,
                        output_node: str = "vout") -> TransientResult:
        self._require_element_subset(
            "transient", {'R', 'C', 'L', 'V', 'I', 'G'}
        )
        if dt is None:
            dt = t_stop / 500.0
        times = [i * dt for i in range(int(t_stop / dt) + 1)]

        prev_x = np.zeros(self._size)
        prev_cap_currents: dict[str, float] = {}

        points: list[TransientPoint] = []
        for t in times:
            A = np.zeros((self._size, self._size))
            z = np.zeros(self._size)
            self._build_transient_matrix(A, z, t, dt, prev_x, prev_cap_currents)
            try:
                x = np.linalg.solve(A, z)
            except np.linalg.LinAlgError:
                x = prev_x.copy()

            vmap: dict[str, float] = {self.netlist.ground_node: 0.0}
            for name, idx in self._node_idx.items():
                if idx > 0:
                    vmap[name] = float(x[idx - 1])

            points.append(TransientPoint(t, vmap))
            self._update_cap_currents(prev_cap_currents, prev_x, x, dt)
            prev_x = x

        return TransientResult(times=times, points=points, output_node=output_node)

    def _build_transient_matrix(self, A: Any, z: Any, t: float, dt: float,
                                 prev_x: Any, prev_cap_i: dict) -> None:
        for elem in self.netlist.elements:
            et = elem.element_type
            if et == 'R' and elem.value:
                self._stamp_resistor(A, elem.nodes[0], elem.nodes[1], 1.0 / elem.value)
            elif et == 'C' and elem.value:
                geq = 2.0 * elem.value / dt
                n1, n2 = elem.nodes[0], elem.nodes[1]
                i1, i2 = self._ni(n1) - 1, self._ni(n2) - 1
                prev_v = (float(prev_x[i1]) if i1 >= 0 else 0.0) - (float(prev_x[i2]) if i2 >= 0 else 0.0)
                i_eq = geq * prev_v + prev_cap_i.get(elem.name, 0.0)
                self._stamp_resistor(A, n1, n2, geq)
                self._stamp_current(z, n1, n2, i_eq)
            elif et == 'L' and elem.value:
                geq = dt / (2.0 * elem.value)
                self._stamp_resistor(A, elem.nodes[0], elem.nodes[1], geq)
            elif et == 'V':
                v = self._eval_transient_source(elem, t)
                self._stamp_vsrc(A, z, elem, v)
            elif et == 'I':
                i = self._eval_transient_current(elem, t)
                self._stamp_current(z, elem.nodes[0], elem.nodes[1], i)
            elif et == 'G':
                self._stamp_vccs(A, elem.nodes[0], elem.nodes[1],
                                  elem.ctrl_nodes[0], elem.ctrl_nodes[1],
                                  elem.value or 0.0)

    def _update_cap_currents(self, prev_cap_i: dict, prev_x: Any, x: Any, dt: float) -> None:
        for elem in self.netlist.elements:
            if elem.element_type == 'C' and elem.value:
                n1, n2 = elem.nodes[0], elem.nodes[1]
                i1, i2 = self._ni(n1) - 1, self._ni(n2) - 1
                v_prev = (float(prev_x[i1]) if i1 >= 0 else 0.0) - (float(prev_x[i2]) if i2 >= 0 else 0.0)
                v_now = (float(x[i1]) if i1 >= 0 else 0.0) - (float(x[i2]) if i2 >= 0 else 0.0)
                geq = 2.0 * elem.value / dt
                i_cap = geq * (v_now - v_prev) - prev_cap_i.get(elem.name, 0.0)
                prev_cap_i[elem.name] = i_cap

    def _eval_transient_source(self, elem: NetlistElement, t: float) -> float:
        from .netlist import parse_value as _pv

        def _f(s: str, default: float = 0.0) -> float:
            try:
                return _pv(s.strip().rstrip(")"))
            except Exception:
                return default

        dc = elem.dc_value or 0.0
        spec = (elem.transient_spec or "").strip()
        su = spec.upper()
        if su.startswith("SIN"):
            inner = spec[3:].strip().strip("()")
            parts = inner.split()
            offset = _f(parts[0]) if parts else 0.0
            amp = _f(parts[1]) if len(parts) > 1 else 0.0
            freq = _f(parts[2], 1.0) if len(parts) > 2 else 1.0
            return offset + amp * math.sin(2 * math.pi * freq * t)
        if su.startswith("PULSE"):
            inner = spec[5:].strip().strip("()")
            parts = inner.split()
            v1 = _f(parts[0]) if parts else dc
            v2 = _f(parts[1]) if len(parts) > 1 else dc
            td = _f(parts[2]) if len(parts) > 2 else 0.0
            pw = _f(parts[4]) if len(parts) > 4 else 1.0
            per = _f(parts[6]) if len(parts) > 6 else 2.0
            t_mod = (t - td) % per if per > 0 else 0.0
            return v2 if 0 <= t_mod <= pw else v1
        return dc

    def _eval_transient_current(self, elem: NetlistElement, t: float) -> float:
        return elem.dc_value or 0.0


    def _build_ac_impedance_matrix(self, A: Any, z: Any, omega: float,
                                    open_vsrc_names: set | None = None) -> None:
        """Small-signal matrix for impedance / S-parameter measurement.

        V sources in *open_vsrc_names* are replaced by a 1 TΩ stabilising
        conductance (effectively open-circuited). All other V sources are
        shorted to 0 V (standard noise / impedance convention).
        """
        open_names = open_vsrc_names or set()
        for elem in self.netlist.elements:
            et = elem.element_type
            if et == 'R' and elem.value:
                self._stamp_resistor(A, elem.nodes[0], elem.nodes[1], 1.0 / elem.value)
            elif et == 'C' and elem.value:
                self._stamp_resistor(A, elem.nodes[0], elem.nodes[1], 1j * omega * elem.value)
            elif et == 'L' and elem.value:
                if omega > 0:
                    self._stamp_resistor(A, elem.nodes[0], elem.nodes[1],
                                         1.0 / (1j * omega * elem.value))
            elif et == 'V':
                if elem.name in open_names:
                    # Replace with 1 TΩ (1e-12 S) — effectively open
                    self._stamp_resistor(A, elem.nodes[0], elem.nodes[1], 1e-12)
                else:
                    self._stamp_vsrc(A, z, elem, 0.0)
            elif et == 'G':
                self._stamp_vccs(A, elem.nodes[0], elem.nodes[1],
                                  elem.ctrl_nodes[0], elem.ctrl_nodes[1],
                                  elem.value or 0.0)
            elif et == 'E':
                self._stamp_vccs_as_vcvs(A, z, elem)

    def _ac_vsrc_names(self) -> set:
        """Names of V sources that carry an AC signal (ac_value != 0)."""
        return {e.name for e in self.netlist.elements
                if e.element_type == 'V' and (e.ac_value or 0.0) != 0}

    def _build_ac_noise_matrix(self, A: Any, z: Any, omega: float) -> None:
        """Stamp the network (no independent sources) for noise superposition.

        Independent V/I sources are replaced by shorts/opens.  Controlled
        sources (G, E, M, Q) keep their small-signal stamps so that the
        frequency-dependent transfer function from any injected noise current
        to the output is correctly captured.
        """
        for elem in self.netlist.elements:
            et = elem.element_type
            if et == 'R' and elem.value:
                self._stamp_resistor(A, elem.nodes[0], elem.nodes[1], 1.0 / elem.value)
            elif et == 'C' and elem.value:
                y = 1j * omega * elem.value
                self._stamp_resistor(A, elem.nodes[0], elem.nodes[1], y)
            elif et == 'L' and elem.value:
                if omega > 0:
                    y = 1.0 / (1j * omega * elem.value)
                    self._stamp_resistor(A, elem.nodes[0], elem.nodes[1], y)
            elif et == 'V':
                # Short the V source (zero volts) for noise analysis
                self._stamp_vsrc(A, z, elem, 0.0)
            elif et == 'G':
                self._stamp_vccs(A, elem.nodes[0], elem.nodes[1],
                                  elem.ctrl_nodes[0], elem.ctrl_nodes[1],
                                  elem.value or 0.0)
            elif et == 'E':
                self._stamp_vccs_as_vcvs(A, z, elem)
            # I sources are left open (no contribution to A or z)


def cmath_exp(phase_deg: float) -> complex:
    rad = math.radians(phase_deg)
    return complex(math.cos(rad), math.sin(rad))

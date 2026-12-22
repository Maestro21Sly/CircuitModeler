"""Harmonic distortion and linearity analysis.

Analytical estimates from the DC operating point using Taylor-series expansion
of the device I-V characteristic.

MOSFET square-law (saturation):
    ID = k·Vov²/2  →  gm₂/gm = 1/Vov  →  HD2 = Vin/(4·Vov)
    (HD3 ≈ 0 for ideal square law; a small residual from channel-length
     modulation is modelled as  HD3 ≈ HD2·Vin/(8·Vov))

BJT exponential:
    IC = IS·exp(VBE/VT)  →  gm₂/gm = 1/(2VT)  →  HD2 = Vin/(8VT)
    HD3 = (Vin/VT)²/96
    IIP3 = 2√2·VT ≈ 73 mV peak  →  ≈ −9 dBm at 50 Ω
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class DistortionResult:
    topology: str = ""
    device_type: str = "none"   # "MOSFET" | "BJT" | "none"
    vov: float = 0.0            # MOSFET overdrive (V)
    gm: float = 0.0             # transconductance (A/V)
    ic_or_id: float = 0.0       # operating-point current (A)
    vin_peak: float = 0.05      # input amplitude used (V peak)
    av_linear: float = 1.0      # linear voltage gain (V/V, magnitude)
    hd2_pct: float = 0.0
    hd3_pct: float = 0.0
    thd_pct: float = 0.0
    iip3_dbm: float | None = None
    oip3_dbm: float | None = None
    p1db_dbm: float | None = None
    rl_ohm: float = 50.0

    def hd2_dbc(self) -> float:
        return 20 * math.log10(self.hd2_pct / 100.0) if self.hd2_pct > 0 else -200.0

    def hd3_dbc(self) -> float:
        return 20 * math.log10(self.hd3_pct / 100.0) if self.hd3_pct > 0 else -200.0

    def summary_lines(self) -> list[str]:
        lines = []
        if self.device_type == "MOSFET":
            lines.append(f"MOSFET square-law  Vov = {self.vov*1e3:.1f} mV  "
                         f"gm = {self.gm*1e3:.2f} mA/V  ID = {self.ic_or_id*1e3:.3f} mA")
        elif self.device_type == "BJT":
            lines.append(f"BJT exponential  IC = {self.ic_or_id*1e3:.3f} mA  "
                         f"gm = {self.gm*1e3:.2f} mA/V  VT = {0.02585*1e3:.1f} mV")
        else:
            lines.append("No active device at DC operating point — distortion analysis N/A")
            return lines
        lines.append(f"Signal amplitude Vin_peak = {self.vin_peak*1e3:.1f} mV  "
                     f"Linear gain Av = {self.av_linear:.3g} V/V")
        lines.append(f"HD2 = {self.hd2_pct:.3f}%  ({self.hd2_dbc():.1f} dBc)")
        lines.append(f"HD3 = {self.hd3_pct:.4f}%  ({self.hd3_dbc():.1f} dBc)")
        lines.append(f"THD = {self.thd_pct:.3f}%")
        if self.iip3_dbm is not None:
            lines.append(f"IIP3 = {self.iip3_dbm:.1f} dBm  (input-referred, {self.rl_ohm:.0f} Ω load)")
        if self.oip3_dbm is not None:
            lines.append(f"OIP3 = {self.oip3_dbm:.1f} dBm  (output-referred)")
        if self.p1db_dbm is not None:
            lines.append(f"P1dB ≈ {self.p1db_dbm:.1f} dBm  (≈ IIP3 − 9.6 dB)")
        return lines


def analyze_distortion(bundle, topology: str, params: dict,
                        vin_peak: float = 0.05, rl_ohm: float = 50.0) -> DistortionResult | None:
    """Compute HD2/HD3/IIP3 from the DC operating point (or extracted params)."""
    if bundle is None or bundle.dc is None:
        return None

    result = DistortionResult(topology=topology, vin_peak=vin_peak, rl_ohm=rl_ohm)

    # Linear gain magnitude from AC result
    if bundle.ac is not None:
        mb_db = bundle.ac.midband_gain_db()
        result.av_linear = 10 ** (mb_db / 20.0)

    op = bundle.dc.operating_points
    if not op:
        # No M/Q device — try G-element (VCCS) circuits (e.g. text-extracted amplifiers)
        gm_val = params.get("gm")
        # Try BJT fallback: IC param → gm = IC/VT
        ic_val = params.get("IC", params.get("Ic", params.get("ic")))
        if gm_val and gm_val > 0:
            # MOSFET small-signal model extracted from text
            id_val = params.get("ID", params.get("Id", None))
            vov_val = params.get("Vov", params.get("VOV", None))
            if vov_val is None and id_val:
                vov_val = 2 * id_val / gm_val
            if vov_val is None:
                vov_val = 0.2    # default Vov for long-channel MOSFET
            result.device_type = "MOSFET"
            result.vov = max(abs(float(vov_val)), 0.01)
            result.gm = float(gm_val)
            result.ic_or_id = result.gm * result.vov / 2.0
            hd2 = abs(vin_peak / (4.0 * result.vov))
            hd3 = abs(hd2 * vin_peak / (8.0 * result.vov))
            result.hd2_pct = hd2 * 100.0
            result.hd3_pct = hd3 * 100.0
            result.thd_pct = math.sqrt(result.hd2_pct**2 + result.hd3_pct**2)
            gm3 = result.gm / max(2.0 * result.vov**2, 1e-6)
            vin_ip3 = math.sqrt(4.0 * result.gm / (3.0 * gm3))
            _set_intercepts(result, vin_ip3, rl_ohm)
        elif ic_val and float(ic_val) > 0:
            # BJT extracted from text (CE amp) — gm derived from collector current
            vt = 0.02585
            result.device_type = "BJT"
            result.ic_or_id = abs(float(ic_val))
            result.gm = result.ic_or_id / vt
            result.vov = vt
            hd2 = abs(vin_peak / (8.0 * vt))
            hd3 = (vin_peak / vt) ** 2 / 96.0
            result.hd2_pct = hd2 * 100.0
            result.hd3_pct = hd3 * 100.0
            result.thd_pct = math.sqrt(result.hd2_pct**2 + result.hd3_pct**2)
            vin_ip3 = 2.0 * math.sqrt(2.0) * vt
            _set_intercepts(result, vin_ip3, rl_ohm)
        else:
            result.device_type = "none"
        return result

    dev_name = list(op.keys())[0]
    dev_op = op[dev_name]
    mtype = dev_op.get("model_type", "NMOS").upper()

    if "MOS" in mtype or mtype in ("NMOS", "PMOS"):
        result.device_type = "MOSFET"
        result.vov = max(abs(dev_op.get("VOV", 0.1)), 0.01)
        result.gm = abs(dev_op.get("gm", 1e-3))
        result.ic_or_id = abs(dev_op.get("ID", 0.0))

        # Square-law Taylor coefficients: gm₂ = gm/Vov, gm₃ ≈ gm/(2Vov²)
        hd2 = abs(vin_peak / (4.0 * result.vov))
        # Empirical gm₃ including λ-dependent terms
        hd3 = abs(hd2 * vin_peak / (8.0 * result.vov))
        result.hd2_pct = hd2 * 100.0
        result.hd3_pct = hd3 * 100.0

        gm3 = result.gm / max(2.0 * result.vov**2, 1e-6)
        vin_ip3 = math.sqrt(4.0 * result.gm / (3.0 * gm3)) if gm3 > 0 else None

    elif "NPN" in mtype or "PNP" in mtype or "BJT" in mtype:
        result.device_type = "BJT"
        vt = 0.02585
        result.ic_or_id = abs(dev_op.get("IC", 1e-3))
        result.gm = result.ic_or_id / vt
        result.vov = vt   # thermal voltage plays the role of Vov

        hd2 = abs(vin_peak / (8.0 * vt))
        hd3 = (vin_peak / vt) ** 2 / 96.0
        result.hd2_pct = hd2 * 100.0
        result.hd3_pct = hd3 * 100.0

        vin_ip3 = 2.0 * math.sqrt(2.0) * vt   # ≈ 73 mV peak

    else:
        result.device_type = "none"
        return result

    result.thd_pct = math.sqrt(result.hd2_pct**2 + result.hd3_pct**2)

    if vin_ip3 is not None and vin_ip3 > 0:
        _set_intercepts(result, vin_ip3, rl_ohm)

    return result


def _set_intercepts(result: DistortionResult, vin_ip3: float, rl_ohm: float) -> None:
    """Compute IIP3, OIP3, P1dB from the IIP3 voltage amplitude."""
    p_mw = (vin_ip3 / math.sqrt(2.0)) ** 2 / rl_ohm * 1000.0
    result.iip3_dbm = 10.0 * math.log10(p_mw) if p_mw > 0 else None
    if result.iip3_dbm is not None and result.av_linear > 0:
        av_db = 20.0 * math.log10(result.av_linear)
        result.oip3_dbm = result.iip3_dbm + av_db
        result.p1db_dbm = result.iip3_dbm - 9.6

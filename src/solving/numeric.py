"""Deterministic numeric closed-form solving from extracted quantities.

Given a typed question with real numbers, compute the actual answers using the
established square-law / small-signal relations. Grounded and exact: every value
comes from a textbook equation applied to the extracted parameters. Returns None
when there aren't enough numbers (the caller then falls back to symbolic output).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .quantities import extract_quantities

VT_THERMAL = 0.025852  # kT/q at ~300 K, volts


@dataclass
class NumericSolution:
    family: str
    headline: str
    answers: list[dict] = field(default_factory=list)   # {label, value, detail}
    steps: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)


def _eng(value: float, unit: str) -> str:
    """Engineering-notation formatting, e.g. 5e-4 A/V^2 -> '0.5 mA/V^2'."""
    if value == 0:
        return f"0 {unit}"
    if not math.isfinite(value):
        return f"∞ {unit}"
    for scale, pre in ((1e9, "G"), (1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"), (1e-12, "p")):
        if abs(value) >= scale:
            return f"{value / scale:.4g} {pre}{unit}"
    return f"{value:.4g} {unit}"


def solve_numeric(text: str) -> NumericSolution | None:
    q = extract_quantities(text)
    sol = _solve_device_extraction(q)
    if sol is not None:
        return sol
    return _solve_amplifier(q, text)


def _solve_device_extraction(q: dict) -> NumericSolution | None:
    """MOS square-law parameter extraction / sizing (C_ox, K, W, g_m, design)."""
    have_cox = "t_ox" in q and "eps_ox" in q
    have_bias = "I_D" in q and "V_OV" in q
    is_device = have_cox and ("mu" in q) and ("I_D" in q or "V_OV" in q or "target_g_m" in q)
    if not is_device:
        return None

    steps: list[str] = []
    answers: list[dict] = []
    head: list[str] = []

    C_ox = q["eps_ox"] / q["t_ox"]                         # F/m^2
    steps.append(f"Oxide capacitance: C_ox = ε_ox / t_ox = {_eng(C_ox*1e-4, 'F/cm²')} ({_eng(C_ox,'F/m²')}).")
    answers.append({"label": "Oxide capacitance C_ox", "value": _eng(C_ox * 1e-4, "F/cm²"),
                    "detail": "C_ox = ε_ox / t_ox"})

    kprime = None
    if "mu" in q:
        kprime = q["mu"] * C_ox                            # A/V^2  (k' = µ·C_ox)
        steps.append(f"Process transconductance: k' = µ·C_ox = {_eng(kprime, 'A/V²')}.")
        answers.append({"label": "Process transconductance k' (µ·C_ox)", "value": _eng(kprime, "A/V²"),
                        "detail": "k' = µ·C_ox"})

    K = None
    if have_bias:
        K = 2 * q["I_D"] / (q["V_OV"] ** 2)                # A/V^2 (device K from i_D = K·Vov²/2)
        steps.append(f"(a) From i_D = K·(V_GS−V_T)²/2 with I_D = {_eng(q['I_D'],'A')} and V_OV = {q['V_OV']:.3g} V:  "
                     f"K = 2·I_D / V_OV² = {_eng(K, 'A/V²')}.")
        answers.append({"label": "Device transconductance K", "value": _eng(K, "A/V²"),
                        "detail": "K = 2·I_D / (V_GS−V_T)²"})
        head.append(f"K ≈ {_eng(K, 'A/V²')}")

    if K is not None and kprime is not None and "L" in q:
        WL = K / kprime
        W = WL * q["L"]
        steps.append(f"(b) K = k'·(W/L)  ⇒  W/L = K/k' = {WL:.4g};  W = (W/L)·L = {_eng(W, 'm')}.")
        answers.append({"label": "Transistor width W", "value": _eng(W, "m"),
                        "detail": f"W = (K/k')·L,  W/L = {WL:.4g}"})
        head.append(f"W ≈ {_eng(W, 'm')}")

    if K is not None and have_bias:
        gm = K * q["V_OV"]                                 # = sqrt(2·K·I_D)
        steps.append(f"(c) g_m = K·V_OV = √(2·K·I_D) = {_eng(gm, 'S')}.")
        answers.append({"label": "Transconductance g_m", "value": _eng(gm, "S"),
                        "detail": "g_m = K·(V_GS−V_T) = √(2·K·I_D)"})
        head.append(f"g_m ≈ {_eng(gm, 'S')}")
        I_C = q.get("I_C", q.get("I_D"))
        gm_bjt = I_C / VT_THERMAL
        ratio = gm_bjt / gm if gm else float("inf")
        steps.append(f"    A BJT at I_C = {_eng(I_C,'A')} has g_m = I_C/V_T = {_eng(gm_bjt,'S')} "
                     f"(≈{ratio:.0f}× the MOSFET) — bipolar transconductance is much higher for the same current.")
        answers.append({"label": "BJT g_m (same current)", "value": _eng(gm_bjt, "S"),
                        "detail": "g_m,BJT = I_C / V_T,  ≈%.0f× the MOSFET" % ratio})

    if "target_g_m" in q and "I_D" in q:
        tgm = q["target_g_m"]
        Kd = tgm ** 2 / (2 * q["I_D"])
        steps.append(f"(d.i) Design g_m = {_eng(tgm,'S')} at I_D = {_eng(q['I_D'],'A')}:  "
                     f"g_m = √(2·K·I_D) ⇒ K = g_m²/(2·I_D) = {_eng(Kd,'A/V²')}.")
        answers.append({"label": "Design K (for target g_m)", "value": _eng(Kd, "A/V²"),
                        "detail": "K = g_m² / (2·I_D)"})
        if kprime is not None and "L" in q:
            WLd = Kd / kprime
            Wd = WLd * q["L"]
            steps.append(f"(d.ii) W/L = K/k' = {WLd:.4g};  W = {_eng(Wd,'m')} (a very wide device).")
            answers.append({"label": "Design width W", "value": _eng(Wd, "m"),
                            "detail": f"W = (K/k')·L,  W/L = {WLd:.4g}"})
        Vovd = 2 * q["I_D"] / tgm
        steps.append(f"(d.iii) V_OV = 2·I_D/g_m = {_eng(Vovd,'V')}; vs kT/q = {_eng(VT_THERMAL,'V')} "
                     f"(≈{Vovd/VT_THERMAL:.1f}× the thermal voltage).")
        answers.append({"label": "Design overdrive V_OV", "value": _eng(Vovd, "V"),
                        "detail": "V_OV = 2·I_D/g_m,  compare to kT/q ≈ 25.9 mV"})

    if not answers:
        return None
    return NumericSolution(
        family="mos_device_parameter_extraction",
        headline="  ·  ".join(head) if head else "MOS device parameters computed",
        answers=answers,
        steps=steps,
        assumptions=["Long-channel square-law model, device in saturation.",
                     "kT/q ≈ 25.9 mV at room temperature."],
    )


def _parallel(*rs: float) -> float:
    rs = [r for r in rs if r is not None and r > 0 and math.isfinite(r)]
    if not rs:
        return float("inf")
    return 1.0 / sum(1.0 / r for r in rs)


def _solve_amplifier(q: dict, text: str) -> NumericSolution | None:
    """Numeric small-signal gain/resistance for a single-stage amp when g_m + a load are given."""
    if "g_m" not in q:
        return None
    load = q.get("R_D") or q.get("R_C") or q.get("R_L")
    if load is None:
        return None
    gm = q["g_m"]
    lower = text.lower()
    bjt = ("bjt" in lower or "npn" in lower or "bipolar" in lower or "collector" in lower or "R_C" in q)
    fam = "single_transistor_common_emitter" if bjt else "single_transistor_common_source"

    # output resistance r_o, if derivable
    ro = None
    if "V_A" in q and ("I_C" in q or "I_D" in q):
        ro = q["V_A"] / (q.get("I_C") or q["I_D"])
    elif "lambda" in q and "I_D" in q and q["lambda"] > 0:
        ro = 1.0 / (q["lambda"] * q["I_D"])

    steps: list[str] = []
    answers: list[dict] = []
    Rout = _parallel(load, ro)
    if ro is not None:
        steps.append(f"Output resistance: R_out = R_load || r_o = {_eng(load,'Ω')} || {_eng(ro,'Ω')} = {_eng(Rout,'Ω')}.")
    else:
        Rout = load
        steps.append(f"Output resistance: R_out ≈ R_load = {_eng(load,'Ω')} (r_o not given → treated as ∞).")
    answers.append({"label": "Output resistance R_out", "value": _eng(Rout, "Ω"), "detail": "R_out = R_load || r_o"})

    Av = -gm * Rout
    sign = "−" if Av < 0 else "+"
    steps.append(f"Voltage gain: A_v = −g_m·R_out = −({_eng(gm,'S')})·({_eng(Rout,'Ω')}) = {Av:.4g} "
                 f"({sign}{abs(Av):.4g}, inverting).")
    answers.append({"label": "Voltage gain A_v", "value": f"{Av:.4g}", "detail": "A_v = −g_m·(R_load || r_o)"})

    if "R_sig" in q or "R_G" in q:
        rin = q.get("R_G") or q.get("R_sig")
        answers.append({"label": "Input resistance R_in", "value": _eng(rin, "Ω"),
                        "detail": "bias network (MOS gate draws no current)"})

    return NumericSolution(
        family=fam,
        headline=f"A_v ≈ {Av:.3g}  ·  R_out ≈ {_eng(Rout, 'Ω')}",
        answers=answers,
        steps=steps,
        assumptions=["Mid-band small-signal model.", "Inverting common-source/emitter stage."],
    )

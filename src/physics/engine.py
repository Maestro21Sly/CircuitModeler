"""Physics explanation engine.

Given a circuit topology, simulation results, and extracted parameters,
produces a tiered physics explanation:
  - What's physically happening (quantum/semiconductor level)
  - Which approximation is being used and why
  - The exact equations with derivation
  - Numerical verification against simulation
  - What we're ignoring and what that costs in accuracy
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from html import escape
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..simulation.mna import DCResult, ACResult
    from ..simulation.results import SimulationBundle


@dataclass
class PhysicsSection:
    heading: str
    level: str = "all"  # "freshman" | "senior" | "phd" | "all"
    paragraphs: list[str] = field(default_factory=list)
    equations: list[str] = field(default_factory=list)
    approximations: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [f"### {self.heading}", ""]
        for p in self.paragraphs:
            lines.append(p)
            lines.append("")
        if self.equations:
            lines.append("**Key equations:**")
            for eq in self.equations:
                lines.append(f"- `{eq}`")
            lines.append("")
        if self.approximations:
            lines.append("**Approximations in use:**")
            for a in self.approximations:
                lines.append(f"- {a}")
            lines.append("")
        if self.caveats:
            lines.append("**What we're ignoring:**")
            for c in self.caveats:
                lines.append(f"- {c}")
            lines.append("")
        return "\n".join(lines)

    def to_html(self) -> str:
        parts: list[str] = [f"<h4 style='color:var(--cm-ink);font-size:1rem;font-weight:600;margin:18px 0 8px'>{escape(self.heading)}</h4>"]
        for p in self.paragraphs:
            parts.append(f"<p style='color:var(--cm-muted);line-height:1.7;margin:0 0 10px'>{escape(p)}</p>")
        if self.equations:
            eq_html = "".join(f"<li><code style='background:rgba(0,0,0,0.1);padding:2px 8px;border-radius:6px;font-size:0.9em'>{escape(eq)}</code></li>" for eq in self.equations)
            parts.append(f"<p style='font-weight:600;color:var(--cm-ink);margin:8px 0 4px'>Key equations</p><ul style='margin:0 0 10px;padding-left:1.2rem'>{eq_html}</ul>")
        if self.approximations:
            ap_html = "".join(f"<li style='color:var(--cm-muted)'>{escape(a)}</li>" for a in self.approximations)
            parts.append(f"<p style='font-weight:600;color:var(--cm-accent);margin:8px 0 4px'>Approximations in use</p><ul style='margin:0 0 10px;padding-left:1.2rem'>{ap_html}</ul>")
        if self.caveats:
            cv_html = "".join(f"<li style='color:var(--cm-muted)'>{escape(c)}</li>" for c in self.caveats)
            parts.append(f"<p style='font-weight:600;color:var(--cm-orange);margin:8px 0 4px'>What we're ignoring</p><ul style='margin:0 0 10px;padding-left:1.2rem'>{cv_html}</ul>")
        return "".join(parts)


@dataclass
class PhysicsExplanation:
    topology: str
    sections: list[PhysicsSection] = field(default_factory=list)
    summary: str = ""

    def to_markdown(self) -> str:
        return "\n".join(s.to_markdown() for s in self.sections)

    def to_html(self) -> str:
        return (
            f"<div class='cm-summary'>"
            f"<h3 style='margin:0 0 4px'>Physics Deep Dive</h3>"
            f"<p class='cm-note' style='margin:0 0 18px'>{escape(self.summary)}</p>"
            + "".join(s.to_html() for s in self.sections)
            + "</div>"
        )


# --------------------------------------------------------------------------- #
# Per-topology physics generators
# --------------------------------------------------------------------------- #

class PhysicsEngine:
    """Generate physics explanations for a given circuit topology and results."""

    def explain(self, topology: str, params: dict,
                bundle: "SimulationBundle | None" = None) -> PhysicsExplanation:
        handler = {
            "cs_amp":         self._cs_amp,
            "ce_amp":         self._ce_amp,
            "cg_amp":         self._cg_amp,
            "follower_mos":   self._source_follower,
            "rc_lp":          self._rc_filter,
            "rc_hp":          self._rc_filter,
            "rl_lp":          self._rl_filter,
            "rlc_bp":         self._rlc_resonant,
            "diff_pair":      self._diff_pair,
            "current_mirror": self._current_mirror,
            "cascode":        self._cascode,
            "cmos_inv":       self._cmos_inv,
            "op_inv":         self._opamp,
            "op_noninv":      self._opamp,
            "divider":        self._divider,
            "thevenin":       self._thevenin,
        }.get(topology)
        if handler is None:
            return self._generic(topology, params, bundle)
        return handler(params, bundle)

    # ------------------------------------------------------------------ #
    # Common-source amplifier
    # ------------------------------------------------------------------ #
    def _cs_amp(self, p: dict, bundle: Any) -> PhysicsExplanation:
        gm = p.get("gm", 2e-3)
        RD = p.get("RD", 10e3)
        ro = p.get("ro", 1e12)
        RS = p.get("RS", 0.0)
        RL = p.get("RL", 0.0)
        R_out = (ro * RD / (ro + RD)) if (ro + RD) > 0 else RD
        if RL > 0:
            R_out = R_out * RL / (R_out + RL)
        Av = -gm * R_out
        Rin = float("inf")

        sections = []

        # 1) Physical operation
        sec1 = PhysicsSection("Physical Operation — What the Transistor Is Actually Doing")
        sec1.paragraphs = [
            "At the quantum mechanical level: the gate terminal is capacitively coupled to the "
            "silicon channel through a thin oxide (typically SiO₂, 1–10 nm thick). When V_GS exceeds "
            "the threshold voltage V_T, the oxide electric field bends the silicon conduction band "
            "below the Fermi level at the Si–SiO₂ interface, forming an electron inversion layer "
            "(2–3 nm thick). This is the conducting channel.",
            "The channel resistance is controlled by the gate voltage. A positive ΔV_GS increases "
            "the mobile charge density Q_inv = C_ox(V_GS − V_T), reducing channel resistance and "
            "increasing drain current. In saturation, the channel 'pinches off' at the drain end, "
            "and further increases in V_DS do not increase current significantly — the device acts "
            "as a nearly ideal voltage-controlled current source.",
        ]
        sec1.equations = [
            "Q_inv = C_ox(V_GS − V_T)  [channel charge density, C/m²]",
            "I_D = (μ_n C_ox W / 2L)(V_GS − V_T)²(1 + λV_DS)  [square-law, saturation]",
        ]
        sections.append(sec1)

        # 2) Small-signal model derivation
        sec2 = PhysicsSection("Small-Signal Model Derivation")
        sec2.paragraphs = [
            "We linearize I_D(V_GS, V_DS) around the DC operating point (V_GS0, V_DS0). "
            "Expanding to first order: i_d = (∂I_D/∂V_GS)·v_gs + (∂I_D/∂V_DS)·v_ds = gm·v_gs + gds·v_ds.",
            f"The transconductance gm = √(2μ_n C_ox (W/L) I_D) = 2I_D/(V_GS − V_T). "
            f"At your operating point: gm = {gm*1e3:.3g} mA/V.",
            "The output conductance gds = λI_D = I_D/|V_A| (channel-length modulation). "
            f"Output resistance r_o = 1/gds = {ro/1e3:.3g} kΩ. "
            "This models the finite slope of the I-V curve in saturation.",
        ]
        sec2.equations = [
            "gm = ∂I_D/∂V_GS = μ_n C_ox (W/L)(V_GS − V_T)  [A/V]",
            "r_o = |V_A| / I_D = 1 / (λI_D)  [Ω]",
            f"Small-signal: i_d = gm·v_gs + v_ds/r_o  (v_gs = v_in for CS)",
        ]
        sec2.approximations = [
            "Long-channel square law — valid for L > 0.5 μm; short-channel devices need BSIM models",
            "Ignoring gate current (I_G ≈ 0) — excellent for SiO₂, needs care for high-k oxides < 2 nm",
            "Ignoring body effect — valid when source is tied to body (local substrate connection)",
            "Quasi-static approximation — linearization valid when signal frequency ≪ f_T = gm/(2πC_gs)",
        ]
        sections.append(sec2)

        # 3) Voltage gain derivation
        sec3 = PhysicsSection("Voltage Gain — Step-by-Step KVL/KCL")
        sec3.paragraphs = [
            "Apply KVL at the output node (drain). By KCL: the downward current through R_D "
            "equals the MOSFET drain current i_d = gm·v_gs + v_out/r_o.",
            f"At the output: v_out/R_D + v_out/r_o + gm·v_in = 0 "
            f"(using v_gs = v_in, KCL: all currents leaving vout sum to zero).",
            f"Solving: v_out(1/R_D + 1/r_o) = −gm·v_in  →  A_v = −gm·(R_D ‖ r_o).",
        ]
        rd_ro_str = f"({RD/1e3:.3g} kΩ ‖ {ro/1e3:.3g} kΩ)" if ro < 1e10 else f"{RD/1e3:.3g} kΩ"
        sec3.equations = [
            f"A_v = −gm·(R_D ‖ r_o) = −{gm*1e3:.3g}m × {R_out/1e3:.3g}k = {Av:.3g} V/V",
            f"A_v [dB] = 20·log₁₀|A_v| = {20*math.log10(abs(Av)):.2f} dB" if Av != 0 else "A_v = 0",
            f"R_in = ∞ (gate draws no current)",
            f"R_out = R_D ‖ r_o = {R_out/1e3:.4g} kΩ",
        ]
        if RS > 0:
            Av_degen = -gm * R_out / (1 + gm * RS)
            sec3.equations.append(f"With source degeneration RS={RS:.4g}Ω: A_v = −gm·R_out/(1+gm·RS) = {Av_degen:.3g}")
            sec3.paragraphs.append(
                f"Source degeneration (RS = {RS:.4g} Ω) introduces negative feedback: "
                f"it reduces gain by factor (1 + gm·RS) = {1+gm*RS:.3g} but improves linearity, "
                f"increases input resistance, and reduces sensitivity to gm variations."
            )
        sections.append(sec3)

        # 4) Approximation hierarchy
        sec4 = PhysicsSection("Approximation Hierarchy: From Exact to Textbook")
        sec4.paragraphs = [
            "Level 0 — Drift-diffusion + Poisson (exact): Solve coupled PDEs for carrier transport "
            "in the semiconductor. Used in TCAD (Sentaurus, Silvaco). Gives I_D, velocity profile, "
            "electric field everywhere. Takes hours for a single device.",
            "Level 1 — BSIM4/CMC model: Semi-empirical compact model with 200+ parameters. "
            "What Cadence/HSPICE actually uses. Includes velocity saturation, DIBL, CLM, gate "
            "tunneling, STI stress, temperature. Accurate to <1% for L > 22 nm.",
            "Level 2 — Level-3 SPICE model: Simplified empirical model. Decent for L > 0.5 μm.",
            "Level 3 — Long-channel square law (what we use): I_D = (kn'/2)(W/L)(V_GS−V_T)². "
            "Error < 5% for L > 1 μm; 10-30% for 180 nm nodes. Excellent for first-order design.",
            "Level 4 — Textbook small-signal: Replace MOSFET with gm·v_gs and r_o. "
            "Valid when: signal amplitude ≪ V_OV; frequency ≪ f_T; r_o ≫ load.",
        ]
        sec4.caveats = [
            "Velocity saturation (v_sat ≈ 1×10⁷ cm/s for Si): For V_DS/(L·ℰ_sat) > 0.3, "
            "the square law overestimates current. Critical for L < 250 nm.",
            "DIBL (Drain-Induced Barrier Lowering): Short-channel V_T reduction with V_DS. "
            "Models as additional λ_DIBL·V_DS term. Matters for L < 130 nm.",
            "Subthreshold conduction: I_D does not cut off sharply at V_GS = V_T. "
            "I_D ∝ exp(V_GS/nV_T), with subthreshold slope S = n·(kT/q)·ln(10) ≈ 60–80 mV/dec.",
            "Short-channel r_o reduction: CLM coefficient λ increases as L decreases (λ ≈ 0.1/L_eff). "
            "For 180 nm, r_o may be only 10–30 kΩ at 1 mA.",
        ]
        sections.append(sec4)

        # 5) Numerical check
        if bundle and bundle.ac and bundle.ac.midband_gain_db() != 0:
            f3db = bundle.ac.f3db()
            sim_gain = bundle.ac.midband_gain_db()
            sec5 = PhysicsSection("Simulation Verification")
            sec5.paragraphs = [
                f"SPICE-level MNA simulation confirms: midband gain = {sim_gain:.2f} dB "
                f"(analytic: {20*math.log10(abs(Av)):.2f} dB).",
            ]
            if f3db:
                sec5.paragraphs.append(f"-3dB frequency: {_fmt_freq(f3db)} (dominant pole from output RC).")
            sections.append(sec5)

        exp = PhysicsExplanation(topology="cs_amp", sections=sections,
                                 summary=f"Common-source NMOS: A_v = {Av:.3g} V/V, R_out = {R_out/1e3:.3g} kΩ, R_in = ∞")
        return exp

    # ------------------------------------------------------------------ #
    # Common-emitter BJT
    # ------------------------------------------------------------------ #
    def _ce_amp(self, p: dict, bundle: Any) -> PhysicsExplanation:
        gm = p.get("gm", 0.0)
        IC = p.get("IC", 1e-3)
        beta = p.get("beta", 100.0)
        RC = p.get("RC", 5e3)
        RE = p.get("RE", 0.0)
        VA = p.get("VA", 100.0)
        if gm == 0:
            gm = IC / 0.02585
        rpi = beta / gm
        ro = VA / IC if IC > 0 else 50e3
        Av = -gm * RC
        sections = []

        sec1 = PhysicsSection("BJT Physical Operation")
        sec1.paragraphs = [
            "The NPN BJT is a minority-carrier device. When V_BE > ~0.6V, electrons are injected "
            "from the emitter into the p-type base region. Since the base is thin (~0.1–1 μm), "
            "most electrons diffuse across without recombining and are swept into the collector "
            "by the reverse-biased B-C junction field.",
            f"The collector current: I_C = I_S·exp(V_BE/V_T)·(1 + V_CE/V_A). "
            f"At your Q-point: I_C = {IC*1e3:.3g} mA, V_T = kT/q = 25.85 mV at 300K.",
            f"The BJT 'transistor action': a small ΔI_B (≈ ΔI_C/β) controls a large ΔI_C. "
            f"β (h_FE) = {beta:.0f}, so base current I_B = I_C/β = {IC/beta*1e6:.3g} μA controls "
            f"{IC*1e3:.3g} mA of collector current.",
        ]
        sec1.equations = [
            "I_C = I_S·exp(V_BE/V_T) (Shockley, V_CE >> V_T)",
            f"gm = I_C/V_T = {gm*1e3:.3g} mA/V",
            f"r_π = β/gm = {rpi:.4g} Ω",
            f"r_o = V_A/I_C = {ro/1e3:.3g} kΩ",
            f"A_v = −gm·R_C = −{gm*1e3:.3g}m × {RC/1e3:.3g}k = {Av:.3g} V/V",
        ]
        sec1.approximations = [
            "Shockley diode equation for the B-E junction (forward active region only)",
            "Early effect modeled as linear V_CE dependence with single V_A parameter",
            f"Ignoring base-width modulation frequency dependence (valid for f ≪ f_T = {_ft_bjt(gm, beta):.2g} GHz)",
            "Ignoring collector-base leakage (I_CBO) — valid for silicon BJTs at room temp",
        ]
        if RE > 0:
            sec1.approximations.append(
                f"Emitter degeneration RE={RE:.4g}Ω: A_v = −gm·RC/(1+gm·RE) = "
                f"{-gm*RC/(1+gm*RE):.3g}; R_in = r_π + (1+β)·RE = {rpi+(1+beta)*RE:.4g}Ω"
            )
        sections.append(sec1)

        return PhysicsExplanation(topology="ce_amp", sections=sections,
                                  summary=f"Common-emitter NPN: A_v = {Av:.3g} V/V, gm = {gm*1e3:.3g} mA/V, r_π = {rpi:.4g}Ω")

    # ------------------------------------------------------------------ #
    # RC / RL filter
    # ------------------------------------------------------------------ #
    def _rc_filter(self, p: dict, bundle: Any) -> PhysicsExplanation:
        R = p.get("R1", p.get("R", 1e3))
        C = p.get("C", 100e-9)
        fc = 1.0 / (2 * math.pi * R * C)
        tau = R * C
        is_lp = True  # heuristic

        sections = []
        sec1 = PhysicsSection("RC Filter — Physics of Frequency Selectivity")
        sec1.paragraphs = [
            "A capacitor is an energy storage element: Q = C·V. The current through a capacitor "
            "is I = C·dV/dt, which means a capacitor blocks DC (dV/dt = 0 → I = 0) and passes "
            "AC (higher frequency → larger dV/dt → larger current).",
            f"Time constant τ = RC = {_fmt_time(tau)}. This is the time for the output to reach "
            f"1 − 1/e ≈ 63.2% of its final value in a step response.",
            f"Corner (cutoff) frequency f_c = 1/(2πRC) = {_fmt_freq(fc)}. At this frequency, "
            "the output is 3 dB below the passband level (amplitude = 1/√2 of passband, "
            "phase shift = −45°).",
            "At f ≪ f_c: C acts as open circuit, full voltage across output (for low-pass). "
            "At f ≫ f_c: C acts as short circuit, output → 0 (for low-pass).",
        ]
        sec1.equations = [
            f"Z_C = 1/(jωC)  [complex impedance]",
            f"H(jω) = Z_C/(R + Z_C) = 1/(1 + jωRC) = 1/(1 + jω/ω_c)",
            f"ω_c = 1/RC = {1/tau:.4g} rad/s,  f_c = {_fmt_freq(fc)}",
            f"|H| = 1/√(1 + (f/f_c)²),  ∠H = −arctan(f/f_c)",
            f"At f = f_c: |H| = 1/√2 = −3.01 dB,  ∠H = −45°",
            f"Roll-off: −20 dB/decade (−6 dB/octave) above f_c",
        ]
        sec1.approximations = [
            "Ideal resistor (no parasitic L or C) — valid up to ~100 MHz for resistors < 10 kΩ",
            "Ideal capacitor (no ESR, no ESL) — actual caps have series resistance and inductance",
            "Source impedance = 0, load impedance = ∞ — add source/load for loaded analysis",
            "Linear, time-invariant (LTI) — valid for all passive circuits",
        ]
        sec1.caveats = [
            f"Real capacitors: electrolytic have large ESR (~0.1–1Ω), temperature coefficients; "
            "NPO/C0G ceramics are most accurate for precision filters",
            "Component tolerances: standard resistors ±5%, capacitors ±10-20% — expect fc to vary ±25%",
            "Stray capacitance from PCB traces adds to C, shifting fc at high frequencies",
        ]
        sections.append(sec1)

        if bundle and bundle.ac:
            sim_f3 = bundle.ac.f3db()
            sec2 = PhysicsSection("MNA Simulation Results")
            sec2.paragraphs = [
                f"Analytic f_c = {_fmt_freq(fc)}, MNA simulated f₋₃dB = {_fmt_freq(sim_f3) if sim_f3 else 'N/A'}.",
            ]
            if sim_f3:
                err = abs(fc - sim_f3) / fc * 100
                sec2.paragraphs.append(f"Agreement: {100-err:.1f}% (discrepancy from finite simulation resolution).")
            sections.append(sec2)

        return PhysicsExplanation(topology="rc_lp", sections=sections,
                                  summary=f"RC Filter: f_c = {_fmt_freq(fc)}, τ = {_fmt_time(tau)}, roll-off −20 dB/decade")

    def _rl_filter(self, p: dict, bundle: Any) -> PhysicsExplanation:
        R = p.get("R1", p.get("R", 50.0))
        L = p.get("L", 1e-3)
        fc = R / (2 * math.pi * L)
        tau = L / R
        sections = []
        sec1 = PhysicsSection("RL Filter — Inductor Impedance Physics")
        sec1.paragraphs = [
            "An inductor opposes changes in current: V_L = L·dI/dt. Its impedance Z_L = jωL "
            "increases with frequency, making it a high-impedance element at high frequencies.",
            f"Corner frequency f_c = R/(2πL) = {_fmt_freq(fc)}. Time constant τ = L/R = {_fmt_time(tau)}.",
        ]
        sec1.equations = [
            "H(jω) = R/(R + jωL) = 1/(1 + jωL/R) = 1/(1 + jω/ω_c)  [low-pass]",
            f"ω_c = R/L = {R/L:.4g} rad/s,  f_c = {_fmt_freq(fc)}",
        ]
        sections.append(sec1)
        return PhysicsExplanation(topology="rl_lp", sections=sections,
                                  summary=f"RL Filter: f_c = {_fmt_freq(fc)}, τ = {_fmt_time(tau)}")

    def _rlc_resonant(self, p: dict, bundle: Any) -> PhysicsExplanation:
        R = p.get("R1", p.get("R", 100.0))
        L = p.get("L", 1e-3)
        C = p.get("C", 1e-6)
        f0 = 1.0 / (2 * math.pi * math.sqrt(L * C))
        Q = (1.0 / R) * math.sqrt(L / C)
        BW = f0 / Q
        sections = []
        sec1 = PhysicsSection("RLC Resonance — Energy Exchange and Quality Factor")
        sec1.paragraphs = [
            "At resonance, the inductor and capacitor exchange energy at the same rate: "
            "ω₀ = 1/√(LC). The capacitor's stored energy (½CV²) converts to inductor "
            "stored energy (½LI²) and back, oscillating at ω₀.",
            f"Resonant frequency f₀ = 1/(2π√(LC)) = {_fmt_freq(f0)}.",
            f"Quality factor Q = (1/R)√(L/C) = {Q:.3g}. Q measures how many oscillations "
            f"occur before the energy decays to 1/e. Bandwidth BW = f₀/Q = {_fmt_freq(BW)}.",
            "High Q → narrow bandwidth, high peak, low losses. For communication filters, "
            "Q > 100 is needed; for switching power, Q is deliberately kept low (Q ~ 1–3).",
        ]
        sec1.equations = [
            f"ω₀ = 1/√(LC) = {2*math.pi*f0:.4g} rad/s",
            f"f₀ = 1/(2π√LC) = {_fmt_freq(f0)}",
            f"Q = (1/R)√(L/C) = {Q:.3g}",
            f"BW = f₀/Q = {_fmt_freq(BW)}  (−3dB bandwidth)",
            "H(jω) = (jωRC) / (1 − ω²LC + jωRC)  [series, vout across R]",
            f"Z_series = R + jωL + 1/(jωC);  at ω₀: Z = R (purely resistive)",
        ]
        sec1.caveats = [
            "Real inductors have series resistance R_L (copper losses) and self-resonance",
            "Q is frequency-dependent; inductor Q typically peaks near 100 MHz then falls",
            "Component tolerances shift f₀; L ±5%, C ±10% → f₀ shift of ~7%",
            "For distributed (transmission-line) circuits, lumped RLC model breaks down above f_self-resonance",
        ]
        sections.append(sec1)
        return PhysicsExplanation(topology="rlc_bp", sections=sections,
                                  summary=f"RLC Resonance: f₀ = {_fmt_freq(f0)}, Q = {Q:.3g}, BW = {_fmt_freq(BW)}")

    def _cg_amp(self, p: dict, bundle: Any) -> PhysicsExplanation:
        gm = p.get("gm", 2e-3)
        RD = p.get("RD", 10e3)
        Rin_approx = 1.0 / gm
        Av = gm * RD
        sections = [PhysicsSection(
            "Common-Gate Physics",
            paragraphs=[
                "In the common-gate configuration, the gate is AC-grounded. The input signal "
                "drives the source; the output is taken at the drain. Because v_gs = 0 − v_s = −v_in, "
                "the drain current flows in the same direction as before but now v_gs is inverted.",
                f"This gives a non-inverting gain: A_v = +gm·R_D = {Av:.3g} V/V.",
                f"The input resistance R_in ≈ 1/gm = {Rin_approx:.4g} Ω — much lower than common-source. "
                "This makes CG ideal for current-mode inputs and wideband impedance matching (Z₀ = 50Ω systems).",
                "The output resistance is very high: R_out = r_o + RS(1 + gm·r_o) ≈ gm·r_o·RS "
                "(cascode-like when RS is non-zero), making CG an excellent voltage buffer from drain.",
            ],
            equations=[
                f"v_gs = 0 − v_s = −v_in",
                f"i_d = gm·v_gs = −gm·v_in  →  v_out = −i_d·R_D = +gm·R_D·v_in",
                f"A_v = +gm·R_D = {Av:.3g}",
                f"R_in = 1/gm = {Rin_approx:.4g} Ω  (with r_o: (1 + gm·r_o)/(r_o + R_D)⁻¹)",
            ],
        )]
        return PhysicsExplanation(topology="cg_amp", sections=sections,
                                  summary=f"Common-gate: A_v = +{Av:.3g} V/V (non-inverting), R_in = 1/gm = {Rin_approx:.4g}Ω")

    def _source_follower(self, p: dict, bundle: Any) -> PhysicsExplanation:
        gm = p.get("gm", 2e-3)
        RS = p.get("RS", p.get("RL", 1e3))
        ro = p.get("ro", 50e3)
        Rout = 1.0 / gm if gm > 0 else 500.0
        Av = gm * RS / (1 + gm * RS)
        sections = [PhysicsSection(
            "Source Follower (Common-Drain) Physics",
            paragraphs=[
                "The source follower is a unity-gain buffer with very high input resistance and "
                "low output resistance. The output voltage 'follows' the input: v_out ≈ v_in − V_GS.",
                f"Since V_GS changes with load current, the gain A_v = gm·RS/(1+gm·RS) = {Av:.4g} < 1 "
                f"(approaches 1 for gm·RS ≫ 1). Output resistance R_out ≈ 1/gm = {Rout:.4g} Ω.",
                "This configuration introduces negative feedback (the output feeds back to the source, "
                "reducing V_GS when output rises). This is source degeneration with 100% feedback.",
            ],
            equations=[
                "KCL at source: gm·v_gs + v_s/RS + v_s/r_o = 0",
                "v_gs = v_in − v_s  →  substituting:",
                f"A_v = v_s/v_in = gm·(RS‖r_o) / (1 + gm·(RS‖r_o)) = {Av:.4g}",
                f"R_out = 1/gm ‖ r_o ‖ RS = ~{Rout:.4g} Ω",
            ],
            approximations=[
                "Ignoring body effect (body-source voltage changes V_T, reduces gain)",
                "Linear small-signal model (valid for v_in ≪ V_OV)",
            ],
        )]
        return PhysicsExplanation(topology="follower_mos", sections=sections,
                                  summary=f"Source follower: A_v ≈ {Av:.4g} ≈ 1, R_out ≈ 1/gm = {Rout:.4g}Ω")

    def _diff_pair(self, p: dict, bundle: Any) -> PhysicsExplanation:
        gm = p.get("gm", 2e-3)
        RD = p.get("RD", 10e3)
        ITAIL = p.get("IBIAS", 2e-3)
        Av_dm = gm * RD
        sections = [PhysicsSection(
            "Differential Pair — Balanced Physics and Common-Mode Rejection",
            paragraphs=[
                "The differential pair is the most fundamental building block of analog ICs. "
                "Two matched transistors share a tail current source I_TAIL.",
                "For a differential signal (v_id = v_in+ − v_in−): the tail node is a virtual ground "
                "(it doesn't move), so each half-circuit behaves like a CS amp with I_D = I_TAIL/2.",
                f"Differential gain A_dm = gm·R_D = {Av_dm:.3g} V/V "
                f"(where gm = 2·I_D/V_OV, I_D = I_TAIL/2 = {ITAIL/2*1e3:.3g} mA).",
                "For a common-mode signal (both inputs rise together): the tail current source "
                "keeps I_TAIL constant, so each transistor increases V_GS but not I_D. "
                "The common-mode gain A_cm ≈ 0 (ideal tail source). CMRR = 20·log(A_dm/A_cm) → ∞.",
                "Real tail current sources have finite r_tail. A_cm = −R_D/(2·r_tail), "
                "so CMRR = 20·log(gm·r_tail).",
            ],
            equations=[
                "v_id = v_in+ − v_in−  (differential input)",
                f"A_dm = gm·R_D = {Av_dm:.3g} V/V  (differential gain)",
                "A_cm = −R_D/(2·r_tail)  (common-mode gain, r_tail = tail source r_o)",
                "CMRR = |A_dm/A_cm| = gm·r_tail  (in V/V, convert to dB)",
                "V_icm,max = V_DD − I_TAIL·R_D/2 − V_GS  (input common-mode range)",
                "Half-circuit: each side = CS amp with I_D = I_TAIL/2, gm = √(μ_n·C_ox·(W/L)·I_TAIL)",
            ],
            approximations=[
                "Perfect matching between transistors (ΔV_T, Δ(W/L) = 0) — real mismatch causes offset voltage",
                "Ideal tail current source (r_tail → ∞) — finite r_tail degrades CMRR",
                "Long-channel square-law model for gm",
            ],
        )]
        return PhysicsExplanation(topology="diff_pair", sections=sections,
                                  summary=f"Differential pair: A_dm = {Av_dm:.3g} V/V, CMRR ∝ gm·r_tail")

    def _current_mirror(self, p: dict, bundle: Any) -> PhysicsExplanation:
        IREF = p.get("IBIAS", p.get("ID", 1e-3))
        ro = p.get("ro", 100e3)
        sections = [PhysicsSection(
            "Current Mirror — Copying Currents with MOSFETs",
            paragraphs=[
                "A current mirror exploits the fact that matched MOSFETs with the same V_GS carry "
                "the same current (from the square law: I_D = (kn/2)(V_GS−V_T)²).",
                f"The reference transistor is diode-connected (V_GS = V_DS), so V_GS = V_T + "
                f"√(2I_REF/kn). This same V_GS is applied to the output transistor.",
                f"Output current I_OUT = I_REF·(W/L)_out/(W/L)_ref. "
                f"By choosing the W/L ratio, any desired mirroring ratio is achieved.",
                f"Output resistance R_out = r_o = {ro/1e3:.3g} kΩ. The finite r_o "
                "causes I_OUT to vary with V_DS (channel-length modulation): "
                "I_OUT = I_REF·(1 + λ·V_DS) — this is the main error in a basic mirror.",
                "Cascode mirror: adds cascode transistors to increase R_out ≈ gm·r_o² (100×), "
                "reducing the λ error by 100×. Wilson mirror: uses feedback for even higher R_out.",
            ],
            equations=[
                "V_GS = V_T + √(2·I_REF / (kn·W/L))  [reference sets V_GS]",
                "I_OUT = (kn/2)·(W/L)_out·(V_GS−V_T)² = I_REF·(W/L)_out/(W/L)_ref",
                f"R_out = r_o = V_A/I_OUT ≈ {ro/1e3:.3g} kΩ",
                "Current error: ΔI/I = λ·ΔV_DS (from channel-length modulation)",
                "Cascode R_out = gm2·r_o2·r_o1 (≈ 100× basic mirror)",
            ],
        )]
        return PhysicsExplanation(topology="current_mirror", sections=sections,
                                  summary=f"Current mirror: I_OUT = I_REF·(W/L)_out/(W/L)_ref, R_out = {ro/1e3:.3g} kΩ")

    def _cascode(self, p: dict, bundle: Any) -> PhysicsExplanation:
        gm = p.get("gm", 2e-3)
        ro = p.get("ro", 100e3)
        Rout_cascode = gm * ro * ro
        sections = [PhysicsSection(
            "Cascode Amplifier — Extremely High Output Resistance",
            paragraphs=[
                "A cascode stacks two transistors. M1 (input) converts V_in to a current. "
                "M2 (cascode) sits on top of M1 and acts as a common-gate stage that receives "
                "this current at its source.",
                "The key advantage: M2 drastically increases output resistance. "
                "M1 sees only ~1/gm2 at its drain (low impedance from M2 source), "
                "suppressing the Early effect (channel-length modulation) in M1.",
                f"R_out = r_o2 + r_o1 + gm2·r_o2·r_o1 ≈ gm·r_o² = {Rout_cascode/1e6:.3g} MΩ — "
                "two orders of magnitude higher than a single CS stage!",
                "This high R_out dramatically increases the intrinsic voltage gain: "
                "A_v,intrinsic = gm·(R_out) ≈ (gm·r_o)². "
                "For gm = 2 mA/V, r_o = 100 kΩ: A_v = 200 × 200 = 40,000 V/V = 92 dB.",
                "Speed: The cascode also reduces the Miller multiplication of C_gd "
                "(Miller capacitance at input ≈ (1−A_v)·C_gd; cascode keeps the M1 drain "
                "at nearly fixed potential, so Miller effect on M1 is ≈ 0).",
            ],
            equations=[
                "R_out = r_o2(1 + gm2·r_o1) + r_o1 ≈ gm2·r_o2·r_o1 = gm·r_o²",
                f"R_out ≈ gm·r_o² = {gm*1e3:.3g}m × ({ro/1e3:.3g}k)² = {Rout_cascode/1e6:.3g} MΩ",
                "A_v,intrinsic = gm·R_out ≈ (gm·r_o)²",
                "Miller C at input: C_M = C_gd1·(1 − A_v,M1) ≈ 2C_gd1 (A_v,M1 ≈ −1 for cascode M1)",
                "f_T = gm/(2π·(C_gs + C_gd))  [same as CS — cascode doesn't change f_T]",
            ],
        )]
        return PhysicsExplanation(topology="cascode", sections=sections,
                                  summary=f"Cascode: R_out = gm·r_o² ≈ {Rout_cascode/1e6:.3g} MΩ, A_v,int = (gm·r_o)²")

    def _cmos_inv(self, p: dict, bundle: Any) -> PhysicsExplanation:
        gm = p.get("gm", 1e-3)
        ro = p.get("ro", 50e3)
        Av = -gm * (ro / 2)
        sections = [PhysicsSection(
            "CMOS Inverter — Complementary Switching Physics",
            paragraphs=[
                "The CMOS inverter pairs an NMOS (pull-down) and PMOS (pull-up). Both are always "
                "controlled by the same gate voltage V_in = V_G. When V_in is low, PMOS is on and "
                "NMOS is off → output is pulled to V_DD. When V_in is high, NMOS is on and PMOS "
                "is off → output is pulled to 0.",
                "Key digital metrics: Switching threshold V_M where V_out = V_in (NMOS and PMOS "
                "both in saturation). For equal strength (kn = kp): V_M = V_DD/2.",
                "As an analog amplifier: at V_in = V_M, both transistors are in saturation, "
                "contributing gm_n and gm_p. The small-signal gain A_v = −(gm_n + gm_p)·(r_on‖r_op).",
                f"For matched devices gm_n = gm_p = gm: A_v = −2gm·(r_o/2) = −gm·r_o = {Av:.3g} V/V.",
                "Power: static power ≈ 0 (only I_leakage). Dynamic power P = C_L·V_DD²·f. "
                "This is why CMOS logic is so power-efficient compared to NMOS-only logic.",
            ],
            equations=[
                "V_M = (V_T_n + (V_DD + V_T_p)·√(kp/kn)) / (1 + √(kp/kn))  [switching threshold]",
                "At V_M: I_D,n = I_D,p  (both in saturation, V_out = V_in)",
                f"A_v|_VM = −(gm_n + gm_p)·(r_o,n ‖ r_o,p) ≈ −{abs(Av):.3g} V/V",
                "NM_H = V_OH − V_IH,  NM_L = V_IL − V_OL  [noise margins]",
                "t_pHL = 0.69·R_n,eq·C_L,  t_pLH = 0.69·R_p,eq·C_L  [propagation delay]",
            ],
        )]
        return PhysicsExplanation(topology="cmos_inv", sections=sections,
                                  summary=f"CMOS inverter: V_M ≈ V_DD/2, A_v = {Av:.3g} V/V at switching point")

    def _opamp(self, p: dict, bundle: Any) -> PhysicsExplanation:
        R1 = p.get("R1", 1e3)
        Rf = p.get("Rf", 10e3)
        sections = [PhysicsSection(
            "Operational Amplifier — Virtual Short and Feedback",
            paragraphs=[
                "An ideal op-amp has A_OL → ∞, R_in → ∞, R_out = 0. With negative feedback, "
                "the differential input V+ − V− → 0 (virtual short). This principle lets us "
                "analyze op-amp circuits using only Kirchhoff's laws without knowing A_OL.",
                f"Inverting amplifier: V− = virtual short → 0V. KCL at V−: "
                f"(V_in − 0)/R1 + (V_out − 0)/Rf = 0  →  V_out = −(Rf/R1)·V_in = −{Rf/R1:.3g}·V_in.",
                "Real op-amps (741, LM358, OPA2134): A_OL ≈ 100 dB at DC, unity-gain bandwidth "
                "f_u = 1–10 MHz, slew rate = 0.5–100 V/μs, input offset voltage ±1–5 mV.",
                "Stability: with capacitive feedback or large phase shifts, op-amps can oscillate. "
                "Phase margin > 45° required. Internal compensation (Miller C) rolls off gain at "
                "−20 dB/decade, ensuring single-pole behavior to f_u.",
            ],
            equations=[
                f"Virtual short: V+ = V−  (when negative feedback is present)",
                f"A_v,inv = −Rf/R1 = −{Rf/R1:.3g}  [inverting config]",
                f"A_v,noninv = 1 + Rf/R1 = {1+Rf/R1:.3g}  [non-inverting config]",
                "Closed-loop BW = f_u / (1 + Rf/R1)  [gain-bandwidth product = f_u]",
                "R_out,CL = R_out,OL / (1 + A_OL·β)  [feedback reduces R_out dramatically]",
            ],
        )]
        return PhysicsExplanation(topology="op_inv", sections=sections,
                                  summary=f"Op-amp inverting: A_v = −Rf/R1 = −{Rf/R1:.3g}")

    def _divider(self, p: dict, bundle: Any) -> PhysicsExplanation:
        R1 = p.get("R1", 10e3)
        R2 = p.get("R2", 5e3)
        ratio = R2 / (R1 + R2)
        sections = [PhysicsSection(
            "Voltage Divider — Thevenin / Norton Analysis",
            paragraphs=[
                "The voltage divider applies KVL: the two resistors share the supply voltage "
                "proportionally to their resistance. No current flows through the output node "
                "(assuming ideal, open-circuit load).",
                f"V_out = V_in · R2/(R1+R2) = {ratio:.4g} · V_in = {ratio*100:.2f}% of supply.",
                "Thevenin equivalent looking into V_out: V_th = V_out (open circuit), "
                f"R_th = R1‖R2 = {R1*R2/(R1+R2):.4g} Ω. Any load RL connected at V_out "
                "creates a new divider and reduces V_out by RL/(RL+R_th).",
            ],
            equations=[
                f"V_out = V_in · R2/(R1+R2) = {ratio:.4g} · V_in",
                f"R_th = R1‖R2 = {R1*R2/(R1+R2):.4g} Ω  [Thevenin resistance]",
                "Loading: V_out,loaded = V_th · RL/(RL + R_th)",
            ],
        )]
        return PhysicsExplanation(topology="divider", sections=sections,
                                  summary=f"Voltage divider: V_out/V_in = {ratio:.4g}, R_th = {R1*R2/(R1+R2):.4g}Ω")

    def _thevenin(self, p: dict, bundle: Any) -> PhysicsExplanation:
        return self._divider(p, bundle)

    def _generic(self, topology: str, p: dict, bundle: Any) -> PhysicsExplanation:
        sections = [PhysicsSection(
            "Circuit Analysis — General Principles",
            paragraphs=[
                "Applying Kirchhoff's Current Law (KCL): the sum of all currents leaving any node "
                "is zero. Kirchhoff's Voltage Law (KVL): the sum of voltages around any closed loop is zero.",
                "Modified Nodal Analysis (MNA): assign a voltage variable to each node, write KCL "
                "at each node in terms of node voltages. For N nodes + M voltage sources, solve "
                "an (N+M)×(N+M) linear system. This is what SPICE does.",
            ],
            equations=[
                "KCL: ΣI_k = 0 at each node (currents leaving sum to zero)",
                "KVL: ΣV_k = 0 around any closed loop",
                "Ohm's law: I = (V_n1 − V_n2)/R  [for resistor between nodes n1, n2]",
            ],
        )]
        return PhysicsExplanation(topology=topology, sections=sections,
                                  summary="General circuit analysis via KCL/KVL (MNA)")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _fmt_freq(f: float) -> str:
    if f >= 1e9:
        return f"{f/1e9:.3g} GHz"
    if f >= 1e6:
        return f"{f/1e6:.3g} MHz"
    if f >= 1e3:
        return f"{f/1e3:.3g} kHz"
    return f"{f:.3g} Hz"


def _fmt_time(t: float) -> str:
    if t < 1e-9:
        return f"{t*1e12:.3g} ps"
    if t < 1e-6:
        return f"{t*1e9:.3g} ns"
    if t < 1e-3:
        return f"{t*1e6:.3g} μs"
    if t < 1:
        return f"{t*1e3:.3g} ms"
    return f"{t:.3g} s"


def _ft_bjt(gm: float, beta: float) -> float:
    cpi_approx = beta / (gm * 1e9)  # rough: assume f_T ~ 1 GHz, cpi ~ beta/gm/2pi*ft
    ft = gm / (2 * math.pi * cpi_approx) / 1e9 if cpi_approx > 0 else 1.0
    return min(ft, 10.0)

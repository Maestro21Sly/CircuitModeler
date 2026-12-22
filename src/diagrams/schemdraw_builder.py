"""schemdraw-based circuit schematic builder.

Returns a self-contained SVG string for each supported circuit topology.
This module is intentionally standalone: it imports only schemdraw and
matplotlib (Agg back-end), making it safe to use in any server / headless
context.

Usage::

    from src.diagrams.schemdraw_builder import build_schematic
    svg = build_schematic('cs_amp', {'gm': 2e-3, 'RD': 10e3})
    # svg is a '<svg …>…</svg>' string ready for direct HTML embedding.
"""

from __future__ import annotations

import math

# ── matplotlib Agg back-end MUST be set before any schemdraw / pyplot import ─
import matplotlib
matplotlib.use("Agg")  # noqa: E402

import schemdraw                    # noqa: E402
import schemdraw.elements as elm    # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# SI / value formatting utilities
# ─────────────────────────────────────────────────────────────────────────────

def _si(value: float | None, unit: str = "") -> str:
    """Format *value* with an SI prefix (e.g. 10 000 → '10 kΩ')."""
    if value is None:
        return ""
    prefixes = [
        (1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k"),
        (1.0,  ""),  (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"), (1e-12, "p"),
    ]
    for scale, prefix in prefixes:
        if abs(value) >= scale:
            v = value / scale
            return f"{v:g} {prefix}{unit}".strip()
    return f"{value:g} {unit}".strip()


def _lbl(name: str, params: dict, key: str, unit: str = "") -> str:
    """Return 'name' or 'name\\nvalue unit' when *key* is in *params*."""
    val = params.get(key)
    return f"{name}\n{_si(val, unit)}" if val is not None else name


def _fmt_r(r: float) -> str:
    if r >= 1e6:
        return f"{r/1e6:.3g} MΩ"
    if r >= 1e3:
        return f"{r/1e3:.3g} kΩ"
    return f"{r:.3g} Ω"


def _fmt_c(c: float) -> str:
    if c >= 1e-6:
        return f"{c*1e6:.3g} µF"
    if c >= 1e-9:
        return f"{c*1e9:.3g} nF"
    return f"{c*1e12:.3g} pF"


def _fmt_l(l: float) -> str:
    if l >= 1.0:
        return f"{l:.3g} H"
    if l >= 1e-3:
        return f"{l*1e3:.3g} mH"
    return f"{l*1e6:.3g} µH"


def _fmt_f(f: float) -> str:
    if f >= 1e9:
        return f"{f/1e9:.3g} GHz"
    if f >= 1e6:
        return f"{f/1e6:.3g} MHz"
    if f >= 1e3:
        return f"{f/1e3:.3g} kHz"
    return f"{f:.3g} Hz"


# ─────────────────────────────────────────────────────────────────────────────
# SVG extraction helper
# ─────────────────────────────────────────────────────────────────────────────

def _get_svg(d: schemdraw.Drawing) -> str:
    """Extract the <svg> fragment from a Drawing (no window opened)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # suppress Agg non-interactive warnings
        raw = d._repr_svg_()
    # Strip XML declaration / DOCTYPE so the fragment embeds cleanly in HTML.
    if "<svg" in raw:
        raw = raw[raw.index("<svg"):]
    return raw


def _fallback_svg(topology: str, note: str = "") -> str:
    """Plain SVG placeholder for unknown topologies or drawing errors."""
    label = topology.replace("_", " ").upper()
    body = (f'<text x="160" y="38" font-size="13" font-weight="bold" '
            f'text-anchor="middle" fill="#444">{label}</text>')
    if note:
        body += (f'<text x="160" y="60" font-size="10" '
                 f'text-anchor="middle" fill="#c00">{note[:80]}</text>')
    h = 80 if not note else 96
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="320" height="{h}">'
        f'<rect width="320" height="{h}" fill="white" stroke="#ccc" '
        f'stroke-width="1" rx="6"/>'
        f'{body}'
        f'</svg>'
    )


# ─────────────────────────────────────────────────────────────────────────────
# NFet orientation note
# ─────────────────────────────────────────────────────────────────────────────
# schemdraw NFet anchor layout (confirmed experimentally):
#   .flip().left()  → drain at (0,0), source at (0,−1.5), gate at (−1.37,−0.75)
# This gives the standard textbook NMOS symbol:
#   drain on top, source below, gate to the LEFT.
# All CS-family circuits use this orientation.

_NFET = lambda: elm.NFet().flip().left()


# ─────────────────────────────────────────────────────────────────────────────
# Topology builders
# ─────────────────────────────────────────────────────────────────────────────

def _cs_amp(params: dict) -> str:
    """Common-source NMOS: VIN → gate, VDD → RD → drain, source → GND."""
    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        # VDD rail → RD → drain
        d.add(elm.Vdd().label("$V_{DD}$"))
        rd = d.add(elm.Resistor().down()
                   .label(_lbl("$R_D$", params, "RD", "Ω"), loc="right"))

        # NMOS: drain at bottom of RD, gate to the left
        m1 = d.add(_NFET().anchor("drain").at(rd.end).label("$M_1$", loc="right"))

        # Source → GND
        d.add(elm.Ground().at(m1.source))

        # VOUT tap at drain node
        d.add(elm.Dot().at(m1.drain))
        d.add(elm.Line().right(1.5).at(m1.drain))
        d.add(elm.Label().label("$V_{OUT}$"))

        # Gate ← wire ← VIN source
        d.add(elm.Line().left(1.5).at(m1.gate))
        d.add(elm.Dot())
        d.add(elm.SourceV().down()
              .label(_lbl("$V_{IN}$", params, "vin", "V"), loc="right"))
        d.add(elm.Ground())

        return _get_svg(d)


def _ce_amp(params: dict) -> str:
    """Common-emitter NPN: VIN → base, VCC → RC → collector, emitter → GND."""
    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        # VCC → RC → collector
        d.add(elm.Vdd().label("$V_{CC}$"))
        rc = d.add(elm.Resistor().down()
                   .label(_lbl("$R_C$", params, "RC", "Ω"), loc="right"))

        # NPN BJT: collector anchored at bottom of RC
        # BjtNpn local: base(0,0), collector(0.75,0.70), emitter(0.75,−0.70)
        q1 = d.add(elm.BjtNpn().anchor("collector").at(rc.end)
                   .label("$Q_1$", loc="right"))

        # Emitter → GND
        d.add(elm.Line().down(0.4).at(q1.emitter))
        d.add(elm.Ground())

        # VOUT at collector
        d.add(elm.Dot().at(q1.collector))
        d.add(elm.Line().right(1.5).at(q1.collector))
        d.add(elm.Label().label("$V_{OUT}$"))

        # Base ← optional RB ← VIN
        if params.get("RB"):
            d.add(elm.Resistor().left()
                  .anchor("end").at(q1.base)
                  .label(_lbl("$R_B$", params, "RB", "Ω"), loc="top"))
            d.add(elm.SourceV().down()
                  .label(_lbl("$V_{IN}$", params, "vin", "V"), loc="right"))
            d.add(elm.Ground())
        else:
            d.add(elm.Line().left(1.5).at(q1.base))
            d.add(elm.SourceV().down()
                  .label(_lbl("$V_{IN}$", params, "vin", "V"), loc="right"))
            d.add(elm.Ground())

        return _get_svg(d)


def _follower_mos(params: dict) -> str:
    """Source follower (common-drain): VIN → gate, drain → VDD, source → RS → GND."""
    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        # VDD directly to drain (short spacing wire)
        d.add(elm.Vdd().label("$V_{DD}$"))
        d.add(elm.Line().down(0.5))

        # NMOS: drain connected to VDD
        m1 = d.add(_NFET().anchor("drain").label("$M_1$", loc="right"))

        # Source → RS → GND
        d.add(elm.Dot().at(m1.source))
        d.add(elm.Resistor().down().at(m1.source)
              .label(_lbl("$R_S$", params, "RS", "Ω"), loc="right"))
        d.add(elm.Ground())

        # VOUT at source
        d.add(elm.Line().right(1.5).at(m1.source))
        d.add(elm.Label().label("$V_{OUT}$"))

        # Gate ← VIN
        d.add(elm.Line().left(1.5).at(m1.gate))
        d.add(elm.SourceV().down()
              .label(_lbl("$V_{IN}$", params, "vin", "V"), loc="right"))
        d.add(elm.Ground())

        return _get_svg(d)


def _rc_lp(params: dict) -> str:
    """RC low-pass: VIN → R → node → C → GND, VOUT at node."""
    R = params.get("R", params.get("R1", 1e3))
    C = params.get("C", 100e-9)
    try:
        fc = 1.0 / (2 * math.pi * R * C)
        fc_note = f"\n$f_c$ = {_fmt_f(fc)}"
    except Exception:
        fc_note = ""

    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        # VIN source going up (+ at top)
        vin = d.add(elm.SourceV().up()
                    .label(_lbl("$V_{IN}$", params, "vin", "V"), loc="right"))
        d.add(elm.Ground().at(vin.start))

        # R going right from top of VIN
        r1 = d.add(elm.Resistor().right().at(vin.end)
                   .label(_lbl("R", params, "R", "Ω") + fc_note, loc="top"))

        # Output node
        node = d.add(elm.Dot())

        # C from node to GND
        d.add(elm.Capacitor().down().at(node.end)
              .label(_lbl("C", params, "C", "F"), loc="right"))
        d.add(elm.Ground())

        # VOUT label to the right
        d.add(elm.Line().right(1.0).at(node.end))
        d.add(elm.Label().label("$V_{OUT}$"))

        return _get_svg(d)


def _rc_hp(params: dict) -> str:
    """RC high-pass: VIN → C → node → R → GND, VOUT at node."""
    R = params.get("R", params.get("R1", 1e3))
    C = params.get("C", 100e-9)
    try:
        fc = 1.0 / (2 * math.pi * R * C)
        fc_note = f"\n$f_c$ = {_fmt_f(fc)}"
    except Exception:
        fc_note = ""

    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        vin = d.add(elm.SourceV().up()
                    .label(_lbl("$V_{IN}$", params, "vin", "V"), loc="right"))
        d.add(elm.Ground().at(vin.start))

        # C going right first (high-pass: C before R)
        c1 = d.add(elm.Capacitor().right().at(vin.end)
                   .label(_lbl("C", params, "C", "F") + fc_note, loc="top"))

        node = d.add(elm.Dot())

        # R from node to GND
        d.add(elm.Resistor().down().at(node.end)
              .label(_lbl("R", params, "R", "Ω"), loc="right"))
        d.add(elm.Ground())

        # VOUT
        d.add(elm.Line().right(1.0).at(node.end))
        d.add(elm.Label().label("$V_{OUT}$"))

        return _get_svg(d)


def _rlc_bp(params: dict) -> str:
    """Series RLC band-pass: VIN → R → L → C → GND, VOUT between L and C."""
    R = params.get("R", 50.0)
    L = params.get("L", 1e-3)
    C = params.get("C", 10e-9)
    try:
        f0 = 1.0 / (2 * math.pi * math.sqrt(L * C))
        bw_note = f"$f_0$ = {_fmt_f(f0)}"
    except Exception:
        bw_note = ""

    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        vin = d.add(elm.SourceV().up()
                    .label(_lbl("$V_{IN}$", params, "vin", "V"), loc="right"))
        d.add(elm.Ground().at(vin.start))

        # R → L in series (horizontal)
        d.add(elm.Resistor().right().at(vin.end)
              .label(_lbl("R", params, "R", "Ω"), loc="top"))
        d.add(elm.Inductor2().right()
              .label(_lbl("L", params, "L", "H"), loc="top"))

        # VOUT node between L and C
        node = d.add(elm.Dot())
        d.add(elm.Line().right(1.0).at(node.end))
        d.add(elm.Label().label("$V_{OUT}$" + (f"\n{bw_note}" if bw_note else "")))

        # C from node to GND
        d.add(elm.Capacitor().down().at(node.end)
              .label(_lbl("C", params, "C", "F"), loc="right"))
        d.add(elm.Ground())

        return _get_svg(d)


def _op_inv(params: dict) -> str:
    """Inverting op-amp: R1 from VIN to v−, Rf from v− to VOUT, v+ to GND."""
    R1 = params.get("R1", 1e3)
    Rf = params.get("Rf", 10e3)
    try:
        gain_note = f"$A_v$ = −{Rf/R1:.3g}"
    except Exception:
        gain_note = ""

    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        # Op-amp body
        oa = d.add(elm.Opamp().right())

        # Non-inverting input (in1 = upper-left in schemdraw) → GND
        d.add(elm.Line().left(0.5).at(oa.in1))
        d.add(elm.Ground())

        # Inverting input node (in2 = lower-left)
        # Wire left from in2, then VIN via R1
        d.add(elm.Line().left(1.2).at(oa.in2))
        vminus = d.here
        d.add(elm.Dot().at(vminus))

        r1_elem = d.add(elm.Resistor().left().at(vminus)
                        .label(_lbl("$R_1$", params, "R1", "Ω"), loc="top"))
        d.add(elm.SourceV().down()
              .label(_lbl("$V_{IN}$", params, "vin", "V"), loc="right"))
        d.add(elm.Ground())

        # Feedback Rf: vminus → up → right over op-amp → down to output
        d.add(elm.Line().up(1.8).at(vminus))
        top_left = d.here
        d.add(elm.Resistor().right(d.unit * 3.0)
              .label(_lbl("$R_f$", params, "Rf", "Ω"), loc="top"))
        d.add(elm.Line().down().to(oa.out))

        # VOUT at op-amp output
        d.add(elm.Dot().at(oa.out))
        d.add(elm.Line().right(1.0).at(oa.out))
        d.add(elm.Label().label("$V_{OUT}$" + (f"\n{gain_note}" if gain_note else "")))

        return _get_svg(d)


def _op_noninv(params: dict) -> str:
    """Non-inverting op-amp: VIN to v+, R1 from v− to GND, Rf from v− to VOUT."""
    R1 = params.get("R1", 1e3)
    Rf = params.get("Rf", 9e3)
    try:
        gain_note = f"$A_v$ = {1 + Rf/R1:.3g}"
    except Exception:
        gain_note = ""

    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        # Op-amp body
        oa = d.add(elm.Opamp().right())

        # Non-inverting input (in1 = upper-left) ← VIN
        d.add(elm.Line().left(1.5).at(oa.in1))
        d.add(elm.SourceV().down()
              .label(_lbl("$V_{IN}$", params, "vin", "V"), loc="right"))
        d.add(elm.Ground())

        # Inverting input (in2 = lower-left): R1 to GND, Rf feedback
        d.add(elm.Line().left(1.2).at(oa.in2))
        vminus = d.here
        d.add(elm.Dot().at(vminus))

        # R1 to GND
        d.add(elm.Resistor().down().at(vminus)
              .label(_lbl("$R_1$", params, "R1", "Ω"), loc="right"))
        d.add(elm.Ground())

        # Rf: vminus → up → right → down to output
        d.add(elm.Line().up(1.8).at(vminus))
        d.add(elm.Resistor().right(d.unit * 3.0)
              .label(_lbl("$R_f$", params, "Rf", "Ω"), loc="top"))
        d.add(elm.Line().down().to(oa.out))

        # VOUT
        d.add(elm.Dot().at(oa.out))
        d.add(elm.Line().right(1.0).at(oa.out))
        d.add(elm.Label().label("$V_{OUT}$" + (f"\n{gain_note}" if gain_note else "")))

        return _get_svg(d)


def _cascode(params: dict) -> str:
    """Cascode NMOS: M1 (CS) stacked under M2 (CG), RD load on top."""
    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        # VDD → RD
        d.add(elm.Vdd().label("$V_{DD}$"))
        rd = d.add(elm.Resistor().down()
                   .label(_lbl("$R_D$", params, "RD", "Ω"), loc="right"))

        # M2 (cascode / common-gate): drain at bottom of RD
        m2 = d.add(_NFET().anchor("drain").at(rd.end).label("$M_2$", loc="right"))

        # M2 gate → V_B2 (bias / AC ground)
        d.add(elm.Line().left(0.8).at(m2.gate))
        d.add(elm.SourceV().down(1.5)
              .label("$V_{B2}$", loc="right"))
        d.add(elm.Ground())

        # VOUT at M2 drain
        d.add(elm.Dot().at(m2.drain))
        d.add(elm.Line().right(1.5).at(m2.drain))
        d.add(elm.Label().label("$V_{OUT}$"))

        # Internal node (M2 source = M1 drain)
        d.add(elm.Dot().at(m2.source))

        # M1 (input device / common-source): drain at M2 source
        m1 = d.add(_NFET().anchor("drain").at(m2.source).label("$M_1$", loc="right"))

        # M1 source → GND
        d.add(elm.Ground().at(m1.source))

        # M1 gate ← VIN
        d.add(elm.Line().left(1.5).at(m1.gate))
        d.add(elm.SourceV().down()
              .label(_lbl("$V_{IN}$", params, "vin", "V"), loc="right"))
        d.add(elm.Ground())

        return _get_svg(d)


def _diff_pair(params: dict) -> str:
    """Differential pair: two matched NMOS, RD loads, shared tail current source."""
    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        # ── Left half ─────────────────────────────────────────────────────
        d.add(elm.Vdd().label("$V_{DD}$").at((0, 0)))
        rd1 = d.add(elm.Resistor().down().at((0, 0))
                    .label(_lbl("$R_D$", params, "RD", "Ω"), loc="right"))

        m1 = d.add(_NFET().anchor("drain").at(rd1.end).label("$M_1$", loc="right"))

        # Left output
        d.add(elm.Dot().at(m1.drain))
        d.add(elm.Line().left(1.0).at(m1.drain))
        d.add(elm.Label().label("$V_{O1}$"))

        # Left gate ← VIN+
        d.add(elm.Line().left(0.6).at(m1.gate))
        d.add(elm.Label().label("$V_{IN+}$"))

        # ── Right half ────────────────────────────────────────────────────
        x_r = m1.absanchors["drain"].x + 3.5
        d.add(elm.Vdd().label("$V_{DD}$").at((x_r, 0)))
        rd2 = d.add(elm.Resistor().down().at((x_r, 0))
                    .label(_lbl("$R_D$", params, "RD", "Ω"), loc="right"))

        m2 = d.add(_NFET().anchor("drain").at(rd2.end).label("$M_2$", loc="right"))

        # Right output
        d.add(elm.Dot().at(m2.drain))
        d.add(elm.Line().right(1.0).at(m2.drain))
        d.add(elm.Label().label("$V_{O2}$"))

        # Right gate ← VIN−
        d.add(elm.Line().right(0.6).at(m2.gate))
        d.add(elm.Label().label("$V_{IN-}$"))

        # ── Tail current source ───────────────────────────────────────────
        src1 = m1.absanchors["source"]
        src2 = m2.absanchors["source"]
        mid_x = (src1.x + src2.x) / 2
        src_y = src1.y

        d.add(elm.Line().at(m1.source).to((mid_x, src_y)))
        d.add(elm.Line().at(m2.source).to((mid_x, src_y)))
        d.add(elm.Dot().at((mid_x, src_y)))
        d.add(elm.SourceI().down().at((mid_x, src_y))
              .label(_lbl("$I_{SS}$", params, "ISS", "A"), loc="right"))
        d.add(elm.Ground())

        return _get_svg(d)


def _divider(params: dict) -> str:
    """Voltage divider: VIN/VDD → R1 → node → R2 → GND, VOUT at node."""
    R1 = params.get("R1", 10e3)
    R2 = params.get("R2", 10e3)
    vin = params.get("vin")
    try:
        vout_note = f"\n$V_{{OUT}}$ = {_si(vin * R2 / (R1 + R2), 'V')}" if vin else ""
    except Exception:
        vout_note = ""

    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        # Supply at top
        d.add(elm.Vdd().label(_lbl("$V_{IN}$", params, "vin", "V")))

        # R1 going down
        d.add(elm.Resistor().down()
              .label(_lbl("$R_1$", params, "R1", "Ω"), loc="right"))

        # Output node
        node = d.add(elm.Dot())
        d.add(elm.Line().right(1.5).at(node.end))
        d.add(elm.Label().label("$V_{OUT}$" + vout_note))

        # R2 to GND
        d.add(elm.Resistor().down().at(node.end)
              .label(_lbl("$R_2$", params, "R2", "Ω"), loc="right"))
        d.add(elm.Ground())

        return _get_svg(d)


def _current_mirror(params: dict) -> str:
    """NMOS current mirror: diode-connected M1 (reference), M2 with RD load."""
    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        # ── Reference branch: IREF into M1 drain ─────────────────────────
        # IREF source: top = drain of M1, bottom = GND
        iref = d.add(elm.SourceI().down().at((0, 0))
                     .label(_lbl("$I_{REF}$", params, "IREF", "A"), loc="right"))
        d.add(elm.Ground().at(iref.end))

        # M1 (diode-connected): drain at top of IREF
        m1 = d.add(_NFET().anchor("drain").at(iref.start).label("$M_1$", loc="right"))
        d.add(elm.Ground().at(m1.source))

        # Diode connection: gate tied to drain
        # Gate is at m1.gate; draw a short wire from gate back to drain
        d.add(elm.Line().at(m1.gate).to(m1.drain))
        d.add(elm.Dot().at(m1.drain))

        # Shared gate line will run from m1.gate → m2.gate (drawn after m2 placed)
        gate_y = m1.absanchors["gate"].y

        # ── Mirror branch: M2 with RD load ───────────────────────────────
        drain_y = m1.absanchors["drain"].y
        x_m2 = m1.absanchors["drain"].x + 3.5

        # VDD → RD → M2 drain
        d.add(elm.Vdd().label("$V_{DD}$").at((x_m2, drain_y + 4.0)))
        rd = d.add(elm.Resistor().down().at((x_m2, drain_y + 4.0))
                   .label(_lbl("$R_D$", params, "RD", "Ω"), loc="right"))

        m2 = d.add(_NFET().anchor("drain").at(rd.end).label("$M_2$", loc="right"))
        d.add(elm.Ground().at(m2.source))

        # VOUT at M2 drain
        d.add(elm.Dot().at(m2.drain))
        d.add(elm.Line().right(1.5).at(m2.drain))
        d.add(elm.Label().label("$V_{OUT}$"))

        # Shared gate wire: M1.gate → horizontal → M2.gate
        m2_gate = m2.absanchors["gate"]
        d.add(elm.Line().at(m1.gate).to((m2_gate.x, gate_y)))
        d.add(elm.Line().at((m2_gate.x, gate_y)).to(m2_gate))

        return _get_svg(d)


# ── Common-gate NMOS ─────────────────────────────────────────────────────────

def _cg_amp(params: dict) -> str:
    """Common-gate NMOS: VIN at source, gate AC-grounded, RD → drain, VOUT at drain."""
    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        # VDD → RD → drain
        d.add(elm.Vdd().label("$V_{DD}$"))
        rd = d.add(elm.Resistor().down()
                   .label(_lbl("$R_D$", params, "RD", "Ω"), loc="right"))

        # NMOS (same orientation: drain top, source below, gate left)
        m1 = d.add(_NFET().anchor("drain").at(rd.end).label("$M_1$", loc="right"))

        # Gate → V_BIAS (AC ground) — common-gate bias
        d.add(elm.Line().left(0.8).at(m1.gate))
        d.add(elm.SourceV().down(1.5)
              .label("$V_{BIAS}$\n(AC gnd)", loc="right"))
        d.add(elm.Ground())

        # VOUT at drain
        d.add(elm.Dot().at(m1.drain))
        d.add(elm.Line().right(1.5).at(m1.drain))
        d.add(elm.Label().label("$V_{OUT}$"))

        # Source ← VIN (input at source node — common-gate topology)
        d.add(elm.Dot().at(m1.source))
        d.add(elm.Line().left(1.5).at(m1.source))
        d.add(elm.SourceV().down()
              .label(_lbl("$V_{IN}$", params, "vin", "V"), loc="right"))
        d.add(elm.Ground())

        return _get_svg(d)


# ── Common-base NPN BJT ───────────────────────────────────────────────────────

def _cb_amp(params: dict) -> str:
    """Common-base NPN: VIN at emitter, base AC-grounded, VCC → RC → collector."""
    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        # VCC → RC → collector
        d.add(elm.Vdd().label("$V_{CC}$"))
        rc = d.add(elm.Resistor().down()
                   .label(_lbl("$R_C$", params, "RC", "Ω"), loc="right"))

        # NPN: collector at bottom of RC
        q1 = d.add(elm.BjtNpn().anchor("collector").at(rc.end)
                   .label("$Q_1$", loc="right"))

        # Base → V_BIAS (AC ground)
        d.add(elm.Line().left(0.8).at(q1.base))
        d.add(elm.SourceV().down(1.5)
              .label("$V_{BIAS}$", loc="right"))
        d.add(elm.Ground())

        # VOUT at collector
        d.add(elm.Dot().at(q1.collector))
        d.add(elm.Line().right(1.5).at(q1.collector))
        d.add(elm.Label().label("$V_{OUT}$"))

        # VIN at emitter (common-base: input at emitter)
        d.add(elm.Line().down(0.4).at(q1.emitter))
        d.add(elm.Dot())
        vin_node = d.here
        d.add(elm.Line().left(1.5).at(vin_node))
        d.add(elm.SourceV().down()
              .label(_lbl("$V_{IN}$", params, "vin", "V"), loc="right"))
        d.add(elm.Ground())

        return _get_svg(d)


# ── Emitter follower (common-collector BJT) ───────────────────────────────────

def _follower_bjt(params: dict) -> str:
    """Emitter follower (common-collector): VIN → base, VCC → collector, RE → GND."""
    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        # VCC directly to collector (short wire)
        d.add(elm.Vdd().label("$V_{CC}$"))
        d.add(elm.Line().down(0.5))
        collector_pos = d.here

        # NPN BJT anchored at collector
        q1 = d.add(elm.BjtNpn().anchor("collector").at(collector_pos)
                   .label("$Q_1$", loc="right"))

        # Emitter → RE → GND
        d.add(elm.Dot().at(q1.emitter))
        d.add(elm.Resistor().down().at(q1.emitter)
              .label(_lbl("$R_E$", params, "RS", "Ω") if params.get("RS") else
                     _lbl("$R_E$", params, "RE", "Ω"), loc="right"))
        d.add(elm.Ground())

        # VOUT at emitter
        d.add(elm.Line().right(1.5).at(q1.emitter))
        d.add(elm.Label().label("$V_{OUT}$"))

        # Base ← VIN
        d.add(elm.Line().left(1.5).at(q1.base))
        d.add(elm.SourceV().down()
              .label(_lbl("$V_{IN}$", params, "vin", "V"), loc="right"))
        d.add(elm.Ground())

        return _get_svg(d)


# ── CMOS inverter ─────────────────────────────────────────────────────────────

def _cmos_inv(params: dict) -> str:
    """CMOS inverter: PMOS (source→VDD) stacked over NMOS (source→GND), shared gate = VIN."""
    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        # VDD at top
        d.add(elm.Vdd().label("$V_{DD}$"))

        # PMOS: source at VDD, drain below = output node
        # PFet.flip().left(): source(0,0)[top], drain(0,-1.5)[below], gate(-1.37,-0.75)[left]
        pmos = d.add(elm.PFet().flip().left()
                     .anchor("source")
                     .label("$M_p$", loc="right"))

        # NMOS: drain at PMOS drain (shared output node), source below = GND
        # NFet.flip().left(): drain(0,0)[top], source(0,-1.5)[below], gate(-1.37,-0.75)[left]
        nmos = d.add(_NFET().anchor("drain").at(pmos.drain)
                     .label("$M_n$", loc="right"))

        # Source of NMOS → GND
        d.add(elm.Ground().at(nmos.source))

        # VOUT at shared drain node (PMOS drain = NMOS drain)
        d.add(elm.Dot().at(pmos.drain))
        d.add(elm.Line().right(1.5).at(pmos.drain))
        d.add(elm.Label().label("$V_{OUT}$"))

        # Gate wire: connect PMOS gate → NMOS gate (vertical)
        pmos_g = pmos.absanchors["gate"]
        nmos_g = nmos.absanchors["gate"]
        # Both are to the left; PMOS gate is higher, NMOS gate is lower
        d.add(elm.Line().at(pmos_g).to((pmos_g.x, nmos_g.y)))
        d.add(elm.Line().at((pmos_g.x, nmos_g.y)).to(nmos_g))
        d.add(elm.Dot().at(pmos_g))
        d.add(elm.Dot().at(nmos_g))

        # VIN from the left to the midpoint of the gate wire
        mid_y = (pmos_g.y + nmos_g.y) / 2
        d.add(elm.Line().left(1.5).at((pmos_g.x, mid_y)))
        d.add(elm.SourceV().down()
              .label(_lbl("$V_{IN}$", params, "vin", "V"), loc="right"))
        d.add(elm.Ground())

        return _get_svg(d)


# ── RL low-pass filter ────────────────────────────────────────────────────────

def _rl_lp(params: dict) -> str:
    """RL low-pass: VIN → L (series) → node → R (shunt) → GND, VOUT at node."""
    R = params.get("R", params.get("R1", 50.0))
    L = params.get("L", 1e-3)
    try:
        fc = R / (2 * math.pi * L)
        fc_note = f"\n$f_c$ = {_fmt_f(fc)}"
    except Exception:
        fc_note = ""

    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        vin = d.add(elm.SourceV().up()
                    .label(_lbl("$V_{IN}$", params, "vin", "V"), loc="right"))
        d.add(elm.Ground().at(vin.start))

        # L in series (horizontal)
        d.add(elm.Inductor2().right().at(vin.end)
              .label(_lbl("L", params, "L", "H") + fc_note, loc="top"))

        # Output node
        node = d.add(elm.Dot())

        # R in shunt to GND
        d.add(elm.Resistor().down().at(node.end)
              .label(_lbl("R", params, "R", "Ω"), loc="right"))
        d.add(elm.Ground())

        # VOUT label
        d.add(elm.Line().right(1.0).at(node.end))
        d.add(elm.Label().label("$V_{OUT}$"))

        return _get_svg(d)


# ── RL high-pass filter ───────────────────────────────────────────────────────

def _rl_hp(params: dict) -> str:
    """RL high-pass: VIN → R (series) → node → L (shunt) → GND, VOUT at node."""
    R = params.get("R", params.get("R1", 50.0))
    L = params.get("L", 1e-3)
    try:
        fc = R / (2 * math.pi * L)
        fc_note = f"\n$f_c$ = {_fmt_f(fc)}"
    except Exception:
        fc_note = ""

    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        vin = d.add(elm.SourceV().up()
                    .label(_lbl("$V_{IN}$", params, "vin", "V"), loc="right"))
        d.add(elm.Ground().at(vin.start))

        # R in series (horizontal)
        d.add(elm.Resistor().right().at(vin.end)
              .label(_lbl("R", params, "R", "Ω") + fc_note, loc="top"))

        # Output node
        node = d.add(elm.Dot())

        # L in shunt to GND
        d.add(elm.Inductor2().down().at(node.end)
              .label(_lbl("L", params, "L", "H"), loc="right"))
        d.add(elm.Ground())

        # VOUT label
        d.add(elm.Line().right(1.0).at(node.end))
        d.add(elm.Label().label("$V_{OUT}$"))

        return _get_svg(d)


# ── Op-amp integrator ─────────────────────────────────────────────────────────

def _op_int(params: dict) -> str:
    """Op-amp integrator: R1 from VIN to v−, C feedback from v− to VOUT, v+ → GND."""
    R1 = params.get("R1", params.get("R", 1e3))
    C  = params.get("C", 10e-9)
    try:
        f_unity = 1.0 / (2 * math.pi * R1 * C)
        note = f"$f_{{unity}}$ = {_fmt_f(f_unity)}"
    except Exception:
        note = ""

    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        # Op-amp body
        oa = d.add(elm.Opamp().right())

        # Non-inverting input (in1) → GND
        d.add(elm.Line().left(0.5).at(oa.in1))
        d.add(elm.Ground())

        # Inverting input (in2): R1 from VIN
        d.add(elm.Line().left(1.2).at(oa.in2))
        vminus = d.here
        d.add(elm.Dot().at(vminus))

        d.add(elm.Resistor().left().at(vminus)
              .label(_lbl("$R_1$", params, "R1", "Ω"), loc="top"))
        d.add(elm.SourceV().down()
              .label(_lbl("$V_{IN}$", params, "vin", "V"), loc="right"))
        d.add(elm.Ground())

        # Feedback: C from vminus over the op-amp to output
        d.add(elm.Line().up(1.8).at(vminus))
        d.add(elm.Capacitor().right(d.unit * 3.0)
              .label(_lbl("C", params, "C", "F"), loc="top"))
        d.add(elm.Line().down().to(oa.out))

        # VOUT
        d.add(elm.Dot().at(oa.out))
        d.add(elm.Line().right(1.0).at(oa.out))
        d.add(elm.Label().label("$V_{OUT}$" + (f"\n{note}" if note else "")))

        return _get_svg(d)


# ── Op-amp differentiator ─────────────────────────────────────────────────────

def _op_diff(params: dict) -> str:
    """Op-amp differentiator: C from VIN to v−, Rf from v− to VOUT, v+ → GND."""
    C  = params.get("C", 10e-9)
    Rf = params.get("Rf", params.get("R1", 10e3))

    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        # Op-amp body
        oa = d.add(elm.Opamp().right())

        # Non-inverting input (in1) → GND
        d.add(elm.Line().left(0.5).at(oa.in1))
        d.add(elm.Ground())

        # Inverting input (in2): C series from VIN
        d.add(elm.Line().left(1.2).at(oa.in2))
        vminus = d.here
        d.add(elm.Dot().at(vminus))

        d.add(elm.Capacitor().left().at(vminus)
              .label(_lbl("C", params, "C", "F"), loc="top"))
        d.add(elm.SourceV().down()
              .label(_lbl("$V_{IN}$", params, "vin", "V"), loc="right"))
        d.add(elm.Ground())

        # Feedback: Rf from vminus to output
        d.add(elm.Line().up(1.8).at(vminus))
        d.add(elm.Resistor().right(d.unit * 3.0)
              .label(_lbl("$R_f$", params, "Rf", "Ω"), loc="top"))
        d.add(elm.Line().down().to(oa.out))

        # VOUT
        d.add(elm.Dot().at(oa.out))
        d.add(elm.Line().right(1.0).at(oa.out))
        d.add(elm.Label().label("$V_{OUT}$"))

        return _get_svg(d)


# ── Thévenin equivalent ───────────────────────────────────────────────────────

def _thevenin(params: dict) -> str:
    """Thévenin equivalent: VTH series with RTH, optional RL load, VOUT at terminals."""
    VTH = params.get("VTH", params.get("Vsrc", params.get("VDD")))
    RTH = params.get("RTH", params.get("R1", params.get("R", 1e3)))
    RL  = params.get("RL")

    vth_lbl = f"$V_{{TH}}$" + (f"\n{_si(VTH, 'V')}" if VTH else "")
    rth_lbl = f"$R_{{TH}}$" + (f"\n{_si(RTH, 'Ω')}" if RTH else "")

    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        # VTH source going up (+ at top)
        vth = d.add(elm.SourceV().up().label(vth_lbl, loc="right"))
        d.add(elm.Ground().at(vth.start))

        # RTH in series (to the right)
        d.add(elm.Resistor().right().at(vth.end).label(rth_lbl, loc="top"))

        # Open terminal / VOUT node
        term = d.add(elm.Dot())

        # Optional RL load
        if RL:
            d.add(elm.Resistor().down().at(term.end)
                  .label(_lbl("$R_L$", params, "RL", "Ω"), loc="right"))
            d.add(elm.Ground())

        # VOUT label
        d.add(elm.Line().right(1.0).at(term.end))
        d.add(elm.Label().label("$V_{OUT}$"))

        # Norton note
        if RTH and VTH:
            try:
                I_N = VTH / RTH
                d.add(elm.Label().at(term.end).label(
                    f"$I_{{SC}}$ = {_si(I_N, 'A')}", loc="bottom"))
            except Exception:
                pass

        return _get_svg(d)


# ── Two-stage NMOS amplifier ──────────────────────────────────────────────────

def _two_stage(params: dict) -> str:
    """Two-stage CS NMOS amplifier: VIN → M1 → (drain₁=gate₂) → M2 → VOUT."""
    with schemdraw.Drawing(backend="svg") as d:
        d.config(fontsize=11)

        # ── Stage 1 ───────────────────────────────────────────────────────
        d.add(elm.Vdd().label("$V_{DD}$").at((0, 0)))
        rd1 = d.add(elm.Resistor().down().at((0, 0))
                    .label(_lbl("$R_{D1}$", params, "RD", "Ω"), loc="right"))

        m1 = d.add(_NFET().anchor("drain").at(rd1.end).label("$M_1$", loc="right"))
        d.add(elm.Ground().at(m1.source))

        # VIN → gate1
        d.add(elm.Line().left(1.5).at(m1.gate))
        d.add(elm.SourceV().down()
              .label(_lbl("$V_{IN}$", params, "vin", "V"), loc="right"))
        d.add(elm.Ground())

        # Interstage dot
        d.add(elm.Dot().at(m1.drain))

        # ── Stage 2 ───────────────────────────────────────────────────────
        drain1 = m1.absanchors["drain"]
        x2 = drain1.x + 4.0

        d.add(elm.Vdd().label("$V_{DD}$").at((x2, 0)))
        rd2 = d.add(elm.Resistor().down().at((x2, 0))
                    .label(_lbl("$R_{D2}$", params, "RD2", "Ω") if params.get("RD2")
                           else "$R_{D2}$", loc="right"))

        m2 = d.add(_NFET().anchor("drain").at(rd2.end).label("$M_2$", loc="right"))
        d.add(elm.Ground().at(m2.source))

        # VOUT at drain2
        d.add(elm.Dot().at(m2.drain))
        d.add(elm.Line().right(1.5).at(m2.drain))
        d.add(elm.Label().label("$V_{OUT}$"))

        # Interstage wire: drain1 → gate2 (two L-shaped segments)
        gate2 = m2.absanchors["gate"]
        d.add(elm.Line().at(drain1).to((gate2.x, drain1.y)))
        d.add(elm.Line().at((gate2.x, drain1.y)).to(gate2))

        return _get_svg(d)


# ─────────────────────────────────────────────────────────────────────────────
# Dispatch table and public entry point
# ─────────────────────────────────────────────────────────────────────────────

_BUILDERS: dict[str, object] = {
    # Amplifier topologies
    "cs_amp":         _cs_amp,
    "ce_amp":         _ce_amp,
    "cg_amp":         _cg_amp,
    "cb_amp":         _cb_amp,
    "follower_mos":   _follower_mos,
    "follower_bjt":   _follower_bjt,
    "cascode":        _cascode,
    "diff_pair":      _diff_pair,
    "two_stage":      _two_stage,
    # Logic
    "cmos_inv":       _cmos_inv,
    # Passive filters
    "rc_lp":          _rc_lp,
    "rc_hp":          _rc_hp,
    "rl_lp":          _rl_lp,
    "rl_hp":          _rl_hp,
    "rlc_bp":         _rlc_bp,
    # Op-amp circuits
    "op_inv":         _op_inv,
    "op_noninv":      _op_noninv,
    "op_int":         _op_int,
    "op_diff":        _op_diff,
    # Bias / utility
    "divider":        _divider,
    "current_mirror": _current_mirror,
    "thevenin":       _thevenin,
}


def build_schematic(topology: str, params: dict | None = None) -> str:
    """Return a self-contained ``<svg>`` string for *topology*.

    Parameters
    ----------
    topology:
        One of the registered topology keys, e.g. ``'cs_amp'``, ``'rc_lp'``.
    params:
        Optional component-value dict used for labels, e.g.
        ``{'RD': 10e3, 'gm': 2e-3}``.  Unknown keys are silently ignored.

    Returns
    -------
    str
        An ``<svg …>…</svg>`` fragment ready for embedding in HTML.
        Returns a plain-text placeholder SVG for unknown topologies.
    """
    if params is None:
        params = {}

    builder = _BUILDERS.get(topology)
    if builder is None:
        return _fallback_svg(topology)

    try:
        return builder(params)
    except Exception as exc:  # pragma: no cover – keep callers safe
        return _fallback_svg(topology, note=str(exc)[:120])

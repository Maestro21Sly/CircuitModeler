"""Per-family circuit schematics and their established small/large-signal models.

Each diagram is deterministic and grounded in the standard textbook model
(Sedra & Smith, Razavi, Jaeger/Blalock, Fonstad). Labels use the same symbols
the symbolic solver uses (g_m, r_o, R_D, ...), so the picture and the equations
describe the same circuit. Diagrams adapt to light/dark mode.
"""

from __future__ import annotations

from . import primitives as p

W = 680  # shared canvas width


# --------------------------------------------------------------------------- #
# Common source (NMOS)
# --------------------------------------------------------------------------- #
def _cs_schematic() -> str:
    b = []
    b.append(p.rail(140, 540, 40, "V_DD"))
    b.append(p.resistor(440, 40, 80, "R_D"))                 # VDD -> drain
    drain = (440, 120)
    b.append(p.dot(*drain))
    b.append(p.nmos(440, 154, "M1"))
    t = p.nmos_terminals(440, 154)
    b.append(p.wire(t["source"], (440, 210)))
    b.append(p.ground(440, 224))
    b.append(p.wire(t["gate"], (210, 154)))                  # gate input
    b.append(p.dot(210, 154))
    b.append(p.wire((210, 154), (110, 154)))
    b.append(p.label(100, 154, "v_in", anchor="end", accent=True))
    b.append(p.wire(drain, (600, 120)))                      # output
    b.append(p.label(610, 120, "v_out", anchor="start", accent=True))
    b.append(p.dot(600, 120))
    return p.canvas(W, 250, "".join(b), title="Common-source amplifier schematic")


def _cs_model() -> str:
    b = []
    gy, ry = 120, 240                                        # node rail, ground rail
    b.append(p.wire((150, ry), (560, ry)))                   # source/reference rail
    b.append(p.ground(170, ry))
    # input port: v_in = v_gs at the gate, which draws no current (open)
    b.append(p.wire((90, gy), (190, gy)))
    b.append(p.label(82, gy, "v_in", anchor="end", accent=True))
    b.append(p.dot(190, gy))
    b.append(p.label(196, gy - 14, "g", anchor="start", size=12))
    b.append(f'<line x1="190" y1="{gy+6}" x2="190" y2="{ry-6}" stroke="currentColor" stroke-dasharray="4 4"/>')
    b.append(p.label(214, (gy + ry) / 2, "v_gs", anchor="start", italic=True, size=13))
    b.append(p.label(200, gy + 14, "+", anchor="start", size=13))
    b.append(p.label(200, ry - 14, "−", anchor="start", size=13))
    # output node rail with three parallel branches to the reference
    b.append(p.wire((300, gy), (520, gy)))
    b.append(p.dot(430, gy))
    b.append(p.vccs(300, gy, ry - gy, "g_m·v_gs", current_down=True))
    b.append(p.resistor(410, gy, ry - gy, "r_o"))
    b.append(p.resistor(520, gy, ry - gy, "R_D"))
    b.append(p.wire((520, gy), (600, gy)))
    b.append(p.label(610, gy, "v_out", anchor="start", accent=True))
    b.append(p.dot(600, gy))
    return p.canvas(W, 280, "".join(b), title="Common-source small-signal model")


# --------------------------------------------------------------------------- #
# Common emitter (NPN, hybrid-pi)
# --------------------------------------------------------------------------- #
def _ce_schematic() -> str:
    b = []
    b.append(p.rail(140, 540, 40, "V_CC"))
    b.append(p.resistor(440, 40, 80, "R_C"))
    coll = (440, 120)
    b.append(p.dot(*coll))
    b.append(p.npn(440, 154, "Q1"))
    t = p.npn_terminals(440, 154)
    b.append(p.wire(t["emitter"], (442, 210)))
    b.append(p.ground(442, 224))
    b.append(p.wire(t["base"], (210, 154)))
    b.append(p.dot(210, 154))
    b.append(p.wire((210, 154), (110, 154)))
    b.append(p.label(100, 154, "v_in", anchor="end", accent=True))
    b.append(p.wire(coll, (600, 120)))
    b.append(p.label(610, 120, "v_out", anchor="start", accent=True))
    b.append(p.dot(600, 120))
    return p.canvas(W, 250, "".join(b), title="Common-emitter amplifier schematic")


def _ce_model() -> str:
    b = []
    gy, ry = 120, 240
    b.append(p.wire((150, ry), (560, ry)))
    b.append(p.ground(170, ry))
    b.append(p.wire((90, gy), (190, gy)))
    b.append(p.label(82, gy, "v_in", anchor="end", accent=True))
    b.append(p.dot(190, gy))
    b.append(p.label(196, gy - 14, "b", anchor="start", size=12))
    b.append(p.resistor(190, gy, ry - gy, "r_π", label_side="left"))   # finite base input
    b.append(p.label(214, (gy + ry) / 2 + 18, "v_be", anchor="start", italic=True, size=13))
    b.append(p.wire((300, gy), (520, gy)))
    b.append(p.dot(430, gy))
    b.append(p.vccs(300, gy, ry - gy, "g_m·v_be", current_down=True))
    b.append(p.resistor(410, gy, ry - gy, "r_o"))
    b.append(p.resistor(520, gy, ry - gy, "R_C"))
    b.append(p.wire((520, gy), (600, gy)))
    b.append(p.label(610, gy, "v_out", anchor="start", accent=True))
    b.append(p.dot(600, gy))
    return p.canvas(W, 280, "".join(b), title="Common-emitter hybrid-π small-signal model")


# --------------------------------------------------------------------------- #
# Common gate / base (NMOS)
# --------------------------------------------------------------------------- #
def _cg_schematic() -> str:
    b = []
    b.append(p.rail(140, 540, 40, "V_DD"))
    b.append(p.resistor(440, 40, 80, "R_D"))
    drain = (440, 120)
    b.append(p.dot(*drain))
    b.append(p.nmos(440, 154, "M1"))
    t = p.nmos_terminals(440, 154)
    # gate AC-grounded (fixed DC bias)
    b.append(p.wire(t["gate"], (360, 154), (360, 210)))
    b.append(p.ground(360, 224))
    b.append(p.label(352, 200, "V_BIAS (AC gnd)", anchor="end", size=12))
    # input at the source
    b.append(p.wire(t["source"], (440, 210)))
    b.append(p.dot(440, 210))
    b.append(p.wire((440, 210), (110, 210)))
    b.append(p.label(100, 210, "v_in", anchor="end", accent=True))
    b.append(p.wire(drain, (600, 120)))
    b.append(p.label(610, 120, "v_out", anchor="start", accent=True))
    b.append(p.dot(600, 120))
    return p.canvas(W, 250, "".join(b), title="Common-gate amplifier schematic")


def _cg_model() -> str:
    b = []
    dy, sy = 110, 230                                        # drain rail, source/input rail
    # source/input node (low impedance ~1/g_m)
    b.append(p.wire((90, sy), (300, sy)))
    b.append(p.label(82, sy, "v_in", anchor="end", accent=True))
    b.append(p.dot(300, sy))
    b.append(p.label(300, sy + 18, "s", anchor="middle", size=12))
    # device branch: r_o from drain to source, and g_m v_gs (v_gs = -v_s) source-controlled
    b.append(p.vccs(300, dy, sy - dy, "g_m·v_gs", current_down=False))
    b.append(p.resistor(400, dy, sy - dy, "r_o"))
    b.append(p.wire((300, sy), (400, sy)))                   # tie g_m source-side + r_o bottom to the source node
    b.append(p.wire((300, dy), (520, dy)))
    b.append(p.dot(430, dy))
    # drain load to AC ground
    b.append(p.resistor(520, dy, sy - dy, "R_D"))
    b.append(p.ground(520, sy + 14))
    b.append(p.wire((520, dy), (600, dy)))
    b.append(p.label(610, dy, "v_out", anchor="start", accent=True))
    b.append(p.dot(600, dy))
    b.append(p.label(300, dy - 14, "non-inverting; R_in ≈ 1/g_m", anchor="start", size=12))
    return p.canvas(W, 280, "".join(b), title="Common-gate small-signal model")


# --------------------------------------------------------------------------- #
# Source/emitter follower (common drain)
# --------------------------------------------------------------------------- #
def _follower_schematic() -> str:
    b = []
    b.append(p.rail(140, 540, 40, "V_DD"))
    b.append(p.wire((440, 40), (440, 120)))                  # drain tied to VDD
    b.append(p.nmos(440, 154, "M1"))
    t = p.nmos_terminals(440, 154)
    b.append(p.wire((440, 120), t["drain"]))
    b.append(p.wire(t["gate"], (210, 154)))
    b.append(p.dot(210, 154))
    b.append(p.wire((210, 154), (110, 154)))
    b.append(p.label(100, 154, "v_in", anchor="end", accent=True))
    # output at source, with R_L to ground
    src = t["source"]
    b.append(p.dot(*src))
    b.append(p.wire(src, (600, 188)))
    b.append(p.label(610, 188, "v_out", anchor="start", accent=True))
    b.append(p.resistor(440, 200, 70, "R_L"))
    b.append(p.ground(440, 284))
    return p.canvas(W, 310, "".join(b), title="Source-follower (common-drain) schematic")


def _follower_model() -> str:
    b = []
    gy, ry = 110, 240
    b.append(p.wire((150, ry), (560, ry)))
    b.append(p.ground(170, ry))
    # gate node = input; draws no current (MOS gate). Its voltage relative to the
    # source (= output node) is the controlling v_gs.
    b.append(p.wire((90, gy), (210, gy)))
    b.append(p.label(82, gy, "v_in", anchor="end", accent=True))
    b.append(p.dot(210, gy))
    b.append(p.label(216, gy - 14, "g (gate, no current)", anchor="start", size=11))
    outy = 160
    # v_gs measured between the gate node and the output (source) node — dashed
    # (a voltage, not a wire); leaves a visible gap above the output node.
    b.append(f'<line x1="210" y1="{gy}" x2="430" y2="{gy}" stroke="currentColor" stroke-dasharray="4 4"/>')
    b.append(f'<line x1="430" y1="{gy}" x2="430" y2="{outy-14}" stroke="currentColor" stroke-dasharray="4 4"/>')
    b.append(p.label(216, gy + 12, "+", anchor="start", size=12))
    b.append(p.label(420, outy - 18, "−", anchor="end", size=12))
    b.append(p.label(320, gy - 10, "v_gs = v_g − v_out", anchor="middle", italic=True, size=12))
    # output node = source; g_m*v_gs delivers current into the output node
    b.append(p.wire((300, outy), (520, outy)))
    b.append(p.dot(430, outy))
    b.append(p.label(430, outy + 16, "source = output", anchor="middle", size=11))
    b.append(p.vccs(300, outy, ry - outy, "g_m·v_gs", current_down=False))
    b.append(p.resistor(410, outy, ry - outy, "r_o"))
    b.append(p.resistor(520, outy, ry - outy, "R_L"))
    b.append(p.wire((520, outy), (600, outy)))
    b.append(p.label(610, outy, "v_out", anchor="start", accent=True))
    b.append(p.dot(600, outy))
    b.append(p.label(340, ry + 32, "A_v → 1 ;  R_out ≈ (1/g_m)||r_o||R_L", anchor="middle", size=12))
    return p.canvas(W, 300, "".join(b), title="Source-follower small-signal model")


# --------------------------------------------------------------------------- #
# Differential pair (matched NMOS)
# --------------------------------------------------------------------------- #
def _diffpair_schematic() -> str:
    b = []
    b.append(p.rail(120, 560, 40, "V_DD"))
    b.append(p.resistor(250, 40, 70, "R_D"))
    b.append(p.resistor(430, 40, 70, "R_D"))
    b.append(p.dot(250, 110)); b.append(p.dot(430, 110))
    b.append(p.nmos(250, 144, "M1"))
    b.append(p.nmos(430, 144, "M2"))
    t1 = p.nmos_terminals(250, 144); t2 = p.nmos_terminals(430, 144)
    b.append(p.wire((250, 110), t1["drain"])); b.append(p.wire((430, 110), t2["drain"]))
    # inputs
    b.append(p.wire(t1["gate"], (150, 144))); b.append(p.label(140, 144, "v_in+", anchor="end", accent=True))
    b.append(p.wire(t2["gate"], (530, 144))); b.append(p.label(540, 144, "v_in−", anchor="start", accent=True))
    # outputs tapped outward at the drain nodes (clear of the R_D bodies)
    b.append(p.wire((250, 110), (190, 110))); b.append(p.dot(190, 110))
    b.append(p.label(182, 110, "v_o1", anchor="end", accent=True, size=12))
    b.append(p.wire((430, 110), (560, 110))); b.append(p.dot(560, 110))
    b.append(p.label(568, 110, "v_o2", anchor="start", accent=True, size=12))
    # common source node to tail current source
    b.append(p.wire(t1["source"], (340, 178))); b.append(p.wire(t2["source"], (340, 178)))
    b.append(p.dot(340, 178))
    b.append(p.current_source(340, 178, 70, "I_SS", up=True, accent=True))
    b.append(p.ground(340, 262))
    return p.canvas(W, 290, "".join(b), title="Differential pair schematic")


def _diffpair_model() -> str:
    b = []
    gy, ry = 120, 240
    b.append(p.wire((150, ry), (560, ry)))
    b.append(p.ground(170, ry))
    b.append(p.label(360, ry + 16, "differential mode: common-source node is a virtual ground", anchor="middle", size=12))
    b.append(p.wire((90, gy), (190, gy)))
    b.append(p.label(82, gy, "v_id/2", anchor="end", accent=True))
    b.append(p.dot(190, gy))
    b.append(f'<line x1="190" y1="{gy+6}" x2="190" y2="{ry-6}" stroke="currentColor" stroke-dasharray="4 4"/>')
    b.append(p.label(214, (gy + ry) / 2, "v_gs", anchor="start", italic=True, size=13))
    b.append(p.wire((300, gy), (520, gy)))
    b.append(p.dot(430, gy))
    b.append(p.vccs(300, gy, ry - gy, "g_m·v_gs", current_down=True))
    b.append(p.resistor(410, gy, ry - gy, "r_o"))
    b.append(p.resistor(520, gy, ry - gy, "R_D"))
    b.append(p.wire((520, gy), (600, gy)))
    b.append(p.label(610, gy, "v_od/2", anchor="start", accent=True))
    b.append(p.dot(600, gy))
    b.append(p.label(300, 96, "half-circuit (one side); A_dm = −g_m(R_D||r_o)", anchor="start", size=12))
    return p.canvas(W, 285, "".join(b), title="Differential-pair half-circuit small-signal model")


# --------------------------------------------------------------------------- #
# Two-stage amplifier (block-level, faithful composition)
# --------------------------------------------------------------------------- #
def _two_stage_schematic() -> str:
    b = []

    def box(x, label_txt, sub):
        bb = [f'<rect x="{x}" y="100" width="150" height="80" rx="12" stroke="currentColor"/>']
        bb.append(p.label(x + 75, 132, label_txt, anchor="middle", size=14))
        bb.append(p.label(x + 75, 156, sub, anchor="middle", size=12, accent=True))
        return "".join(bb)

    b.append(p.wire((60, 140), (140, 140)))
    b.append(p.label(52, 140, "v_in", anchor="end", accent=True))
    b.append(box(140, "Stage 1", "A_v1"))
    b.append(p.wire((290, 140), (360, 140)))
    b.append(p.label(325, 126, "R_interstage", anchor="middle", size=11))
    b.append(box(360, "Stage 2", "A_v2"))
    b.append(p.wire((510, 140), (610, 140)))
    b.append(p.label(620, 140, "v_out", anchor="start", accent=True))
    b.append(p.label(340, 210, "A_v,total = A_v1(loaded) · A_v2", anchor="middle", size=13))
    return p.canvas(W, 240, "".join(b), title="Two-stage amplifier (cascaded stages)")


def _two_stage_model() -> str:
    b = []
    gy, ry = 120, 240
    b.append(p.wire((150, ry), (610, ry)))
    b.append(p.ground(170, ry))
    # stage-1 output node loaded by interstage + stage-2 input
    b.append(p.wire((90, gy), (180, gy))); b.append(p.label(82, gy, "v_in", anchor="end", accent=True))
    b.append(p.dot(180, gy))
    b.append(f'<line x1="180" y1="{gy+6}" x2="180" y2="{ry-6}" stroke="currentColor" stroke-dasharray="4 4"/>')
    b.append(p.label(196, (gy+ry)/2, "v_gs1", anchor="start", italic=True, size=12))
    b.append(p.wire((250, gy), (380, gy))); b.append(p.dot(330, gy))
    b.append(p.label(330, gy - 14, "node 1", anchor="middle", size=11))
    b.append(p.vccs(250, gy, ry - gy, "g_m1·v_gs1", current_down=True))
    b.append(p.resistor(330, gy, ry - gy, "r_o1||R_L1", label_side="left"))
    # stage 2
    b.append(f'<line x1="380" y1="{gy+6}" x2="380" y2="{ry-6}" stroke="currentColor" stroke-dasharray="4 4"/>')
    b.append(p.label(396, (gy+ry)/2, "v_gs2", anchor="start", italic=True, size=12))
    b.append(p.wire((450, gy), (560, gy))); b.append(p.dot(505, gy))
    b.append(p.vccs(450, gy, ry - gy, "g_m2·v_gs2", current_down=True))
    b.append(p.resistor(560, gy, ry - gy, "r_o2||R_L2"))
    b.append(p.wire((560, gy), (630, gy))); b.append(p.label(640, gy, "v_out", anchor="start", accent=True))
    return p.canvas(W, 285, "".join(b), title="Two-stage small-signal model (per-stage transconductors)")


# --------------------------------------------------------------------------- #
# Current mirror (NMOS)
# --------------------------------------------------------------------------- #
def _mirror_schematic() -> str:
    b = []
    b.append(p.rail(120, 560, 40, "V_DD"))
    b.append(p.resistor(220, 40, 70, "R_ref"))
    refn = (220, 120); b.append(p.dot(*refn))
    b.append(p.label(150, 120, "I_REF", anchor="end", accent=True))
    b.append(p.nmos(220, 154, "M1"))
    t1 = p.nmos_terminals(220, 154)
    b.append(p.wire((220, 110), t1["drain"]))
    # diode connection: gate tied to drain
    b.append(p.wire(t1["gate"], (150, 154), (150, 120), (220, 120)))
    b.append(p.wire(t1["source"], (220, 200))); b.append(p.ground(220, 214))
    # output branch
    b.append(p.wire((460, 40), (460, 90))); b.append(p.label(470, 70, "I_OUT", anchor="start", accent=True))
    b.append(p.nmos(460, 154, "M2"))
    t2 = p.nmos_terminals(460, 154)
    b.append(p.wire((460, 90), t2["drain"]))
    b.append(p.wire(t2["source"], (460, 200))); b.append(p.ground(460, 214))
    # shared gate
    b.append(p.wire(t2["gate"], (340, 154), (340, 120), (220, 120)))
    b.append(p.dot(340, 154) if False else "")
    b.append(p.label(560, 110, "I_OUT = (W/L ratio)·I_REF", anchor="end", size=11))
    return p.canvas(W, 245, "".join(b), title="Current mirror schematic")


def _mirror_model() -> str:
    b = []
    ry = 230
    b.append(p.wire((120, ry), (600, ry))); b.append(p.ground(160, ry))
    b.append(p.label(360, ry + 16, "output branch small-signal model (input branch sets I_REF)", anchor="middle", size=12))
    dy = 110
    b.append(p.wire((260, dy), (520, dy))); b.append(p.dot(390, dy))
    b.append(p.label(390, dy - 14, "output node", anchor="middle", size=11))
    b.append(p.current_source(260, dy, ry - dy, "I_OUT", up=False, accent=True))
    b.append(p.resistor(390, dy, ry - dy, "r_o2"))
    b.append(p.resistor(520, dy, ry - dy, "R_load"))
    b.append(p.wire((520, dy), (610, dy))); b.append(p.label(620, dy, "v_out", anchor="start", accent=True))
    b.append(p.label(260, 80, "R_out = r_o2 || R_load  (high output impedance)", anchor="start", size=12))
    return p.canvas(W, 270, "".join(b), title="Current-mirror output small-signal model")


# --------------------------------------------------------------------------- #
# Cascode (NMOS)
# --------------------------------------------------------------------------- #
def _cascode_schematic() -> str:
    b = []
    b.append(p.rail(140, 540, 36, "V_DD"))
    b.append(p.resistor(420, 36, 60, "R_D"))
    b.append(p.dot(420, 96))
    b.append(p.wire((420, 96), (600, 96))); b.append(p.label(610, 96, "v_out", anchor="start", accent=True))
    # cascode device M2 (common gate)
    b.append(p.nmos(420, 130, "M2"))
    t2 = p.nmos_terminals(420, 130)
    b.append(p.wire((420, 96), t2["drain"]))
    b.append(p.wire(t2["gate"], (330, 130), (330, 96))); b.append(p.label(322, 92, "V_B2 (AC gnd)", anchor="end", size=11))
    b.append(p.ground(330, 86) if False else "")
    # internal node
    b.append(p.wire(t2["source"], (420, 196))); b.append(p.dot(420, 196)); b.append(p.label(432, 196, "v_x", anchor="start", size=11))
    # input device M1 (common source)
    b.append(p.nmos(420, 230, "M1"))
    t1 = p.nmos_terminals(420, 230)
    b.append(p.wire((420, 196), t1["drain"]))
    b.append(p.wire(t1["gate"], (210, 230))); b.append(p.label(200, 230, "v_in", anchor="end", accent=True))
    b.append(p.wire(t1["source"], (420, 286))); b.append(p.ground(420, 300))
    return p.canvas(W, 330, "".join(b), title="Cascode amplifier schematic")


def _cascode_model() -> str:
    b = []
    gy, ry = 110, 250
    b.append(p.wire((150, ry), (600, ry))); b.append(p.ground(170, ry))
    b.append(p.wire((90, gy), (190, gy))); b.append(p.label(82, gy, "v_in", anchor="end", accent=True))
    b.append(p.dot(190, gy))
    b.append(f'<line x1="190" y1="{gy+6}" x2="190" y2="{ry-6}" stroke="currentColor" stroke-dasharray="4 4"/>')
    b.append(p.label(206, (gy+ry)/2, "v_gs1", anchor="start", italic=True, size=12))
    b.append(p.wire((300, gy), (520, gy))); b.append(p.dot(430, gy))
    b.append(p.vccs(300, gy, ry - gy, "g_m1·v_gs1", current_down=True))
    # cascode-boosted resistance shown as a single high-value element
    b.append(p.resistor(430, gy, ry - gy, "R_out"))
    b.append(p.resistor(520, gy, ry - gy, "R_D"))
    b.append(p.wire((520, gy), (600, gy))); b.append(p.label(610, gy, "v_out", anchor="start", accent=True))
    b.append(p.dot(600, gy))
    b.append(p.label(300, 80, "R_out ≈ g_m2·r_o2·r_o1  (cascode boosts the output resistance)", anchor="start", size=12))
    return p.canvas(W, 295, "".join(b), title="Cascode small-signal model (boosted output resistance)")


# --------------------------------------------------------------------------- #
# CMOS inverter (large signal)
# --------------------------------------------------------------------------- #
def _inverter_schematic() -> str:
    b = []
    b.append(p.rail(160, 520, 40, "V_DD"))
    # PMOS pull-up: source at VDD (top), drain at output (bottom)
    b.append(p.pmos(400, 110, "M_p"))
    tp = p.pmos_terminals(400, 110)
    b.append(p.wire((400, 40), tp["source"]))
    # NMOS pull-down: drain at output (top), source at ground (bottom)
    b.append(p.nmos(400, 230, "M_n"))
    tn = p.nmos_terminals(400, 230)
    b.append(p.wire(tp["drain"], tn["drain"]))               # shared output node
    out = (400, 172); b.append(p.dot(*out))
    b.append(p.wire(out, (600, 172))); b.append(p.label(610, 172, "v_out", anchor="start", accent=True))
    b.append(p.wire(tn["source"], (400, 300))); b.append(p.ground(400, 314))
    # shared gate input
    b.append(p.wire(tp["gate"], (300, 110), (300, 230)))
    b.append(p.wire(tn["gate"], (300, 230)))
    b.append(p.dot(300, 172))
    b.append(p.wire((300, 172), (150, 172))); b.append(p.label(140, 172, "v_in", anchor="end", accent=True))
    return p.canvas(W, 345, "".join(b), title="CMOS inverter schematic")


def _inverter_model() -> str:
    # Large-signal VTC plus the at-V_M small-signal note.
    b = []
    x0, y0, x1, y1 = 130, 60, 470, 230
    b.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="currentColor"/>')   # x axis
    b.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="currentColor"/>')   # y axis
    b.append(p.label(x1, y1 + 22, "v_in", anchor="end", size=12))
    b.append(p.label(x0 - 24, (y0 + y1) / 2, "v_out", anchor="middle", size=12))
    b.append(p.label(x0 - 6, y0, "V_DD", anchor="end", size=11))
    vm = x0 + 170
    ymid = (y0 + y1) / 2
    # Monotonically decreasing VTC: high-flat, steep drop through V_M, low-flat.
    b.append(
        f'<path d="M {x0} {y0+10} C {x0+90} {y0+12} {vm-45} {y0+22} {vm} {ymid} '
        f'C {vm+45} {y1-22} {x0+250} {y1-12} {x0+310} {y1-10}" stroke="{p.ACCENT}" />'
    )
    b.append(f'<line x1="{vm}" y1="{y0}" x2="{vm}" y2="{y1}" stroke="currentColor" stroke-dasharray="4 4"/>')
    b.append(p.label(vm, y0 - 6, "V_M", anchor="middle", accent=True, size=12))
    b.append(p.label(vm + 10, ymid - 14, "both saturated", anchor="start", size=11))
    # at-V_M small-signal annotation block
    bx = 500
    b.append(f'<rect x="{bx}" y="70" width="150" height="150" rx="12" stroke="currentColor"/>')
    b.append(p.label(bx + 75, 92, "At V_M", anchor="middle", size=13, accent=True))
    b.append(p.label(bx + 12, 120, "A_v = −(g_mn+g_mp)", anchor="start", size=11))
    b.append(p.label(bx + 24, 140, "· (r_on || r_op)", anchor="start", size=11))
    b.append(p.label(bx + 12, 170, "V_OH = V_DD", anchor="start", size=11))
    b.append(p.label(bx + 12, 190, "V_OL = 0", anchor="start", size=11))
    return p.canvas(W, 270, "".join(b), title="CMOS inverter voltage-transfer characteristic and gain at V_M")


# --------------------------------------------------------------------------- #
# MOS capacitor (device electrostatics)
# --------------------------------------------------------------------------- #
def _moscap_schematic() -> str:
    b = []
    # cross-section: gate metal / oxide / semiconductor stack
    b.append(f'<rect x="200" y="60" width="280" height="26" rx="3" stroke="currentColor"/>')
    b.append(p.label(490, 73, "gate (metal/poly)", anchor="start", size=12))
    b.append(f'<rect x="200" y="92" width="280" height="20" rx="2" stroke="currentColor" stroke-dasharray="5 4"/>')
    b.append(p.label(490, 102, "oxide (t_ox, ε_ox)", anchor="start", size=12))
    b.append(f'<rect x="200" y="118" width="280" height="70" rx="3" stroke="currentColor"/>')
    b.append(p.label(490, 153, "semiconductor (N, n_i)", anchor="start", size=12))
    # depletion region hatch
    b.append(f'<rect x="200" y="118" width="280" height="30" rx="0" stroke="currentColor" stroke-dasharray="3 4"/>')
    b.append(p.label(340, 133, "depletion W_dep", anchor="middle", size=11))
    # gate terminal V_G, body terminal
    b.append(p.wire((340, 60), (340, 36))); b.append(p.label(340, 26, "V_G", anchor="middle", accent=True, size=12))
    b.append(p.wire((340, 188), (340, 214))); b.append(p.ground(340, 214))
    return p.canvas(W, 250, "".join(b), title="MOS capacitor structure")


def _moscap_model() -> str:
    b = []
    # series capacitor model: C_ox in series with C_dep, plus the key relations
    b.append(p.wire((120, 90), (120, 60), (200, 60)))
    b.append(p.label(110, 75, "V_G", anchor="end", accent=True, size=12))
    b.append(p.capacitor(200, 60, 120, "C_ox", vertical=False))
    b.append(p.capacitor(320, 60, 120, "C_dep", vertical=False))
    b.append(p.wire((440, 60), (520, 60), (520, 90)))
    b.append(p.ground(520, 104))
    b.append(p.label(120, 150, "C_ox = ε_ox / t_ox", anchor="start", size=12))
    b.append(p.label(120, 172, "φ_F = V_therm · ln(N/n_i)", anchor="start", size=12))
    b.append(p.label(120, 194, "V_T = V_FB + 2φ_F + Q_dep/C_ox", anchor="start", size=12, accent=True))
    return p.canvas(W, 220, "".join(b), title="MOS capacitor series-capacitance model and threshold relations")


# --------------------------------------------------------------------------- #
# MOS device parameter extraction (square-law)
# --------------------------------------------------------------------------- #
def _device_schematic() -> str:
    b = []
    b.append(p.nmos(360, 150, "M"))
    t = p.nmos_terminals(360, 150)
    b.append(p.wire(t["drain"], (360, 80))); b.append(p.label(360, 70, "I_D", anchor="middle", accent=True, size=12))
    b.append(p.wire(t["gate"], (230, 150))); b.append(p.label(220, 150, "V_GS", anchor="end", accent=True, size=12))
    b.append(p.wire(t["source"], (360, 200))); b.append(p.ground(360, 214))
    b.append(p.label(400, 150, "(W/L), V_OV", anchor="start", size=12))
    return p.canvas(W, 250, "".join(b), title="MOS device for parameter extraction")


def _device_model() -> str:
    b = []
    x0, y0, x1, y1 = 130, 60, 470, 220
    b.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="currentColor"/>')
    b.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="currentColor"/>')
    b.append(p.label((x0+x1)/2, y1 + 22, "V_GS", anchor="middle", size=12))
    b.append(p.label(x0 - 22, (y0+y1)/2, "I_D", anchor="middle", size=12))
    b.append(p.label(x0 + 70, y1 - 4, "V_T", anchor="middle", size=11))
    b.append(f'<line x1="{x0+70}" y1="{y1}" x2="{x0+70}" y2="{y1-6}" stroke="currentColor"/>')
    # square-law parabola for V_GS > V_T
    b.append(
        f'<path d="M {x0+70} {y1} Q {x0+170} {y1} {x0+300} {y0+10}" stroke="{p.ACCENT}" />'
    )
    bx = 500
    b.append(f'<rect x="{bx}" y="70" width="150" height="140" rx="12" stroke="currentColor"/>')
    b.append(p.label(bx + 75, 92, "Square law", anchor="middle", size=13, accent=True))
    b.append(p.label(bx + 12, 120, "C_ox = ε_ox/t_ox", anchor="start", size=11))
    b.append(p.label(bx + 12, 142, "K = μ·C_ox·(W/L)", anchor="start", size=11))
    b.append(p.label(bx + 12, 164, "I_D = (K/2)·V_OV²", anchor="start", size=11))
    b.append(p.label(bx + 12, 186, "g_m = K·V_OV", anchor="start", size=11))
    return p.canvas(W, 250, "".join(b), title="MOS square-law transfer characteristic and parameter relations")


_SEDRA = "Standard model — Sedra & Smith, Microelectronic Circuits; Razavi, Fundamentals of Microelectronics."

FAMILY_DIAGRAMS: dict[str, dict] = {
    "single_transistor_common_source": {
        "title": "Common-source amplifier",
        "model_kind": "small-signal",
        "schematic_svg": _cs_schematic(),
        "model_svg": _cs_model(),
        "caption": "NMOS common-source stage and its small-signal model: input v_gs at the gate (no gate current), a g_m·v_gs transconductance source, output resistance r_o, and drain load R_D. Gain A_v = −g_m(R_D||r_o).",
        "grounding": _SEDRA,
    },
    "single_transistor_common_emitter": {
        "title": "Common-emitter amplifier",
        "model_kind": "small-signal",
        "schematic_svg": _ce_schematic(),
        "model_svg": _ce_model(),
        "caption": "NPN common-emitter stage and its hybrid-π model: r_π sets the base input resistance, g_m·v_be is the transconductance source, r_o the output resistance, R_C the collector load. A_v = −g_m(R_C||r_o).",
        "grounding": _SEDRA,
    },
    "single_transistor_common_gate": {
        "title": "Common-gate amplifier",
        "model_kind": "small-signal",
        "schematic_svg": _cg_schematic(),
        "model_svg": _cg_model(),
        "caption": "Common-gate stage (input at the source, gate AC-grounded): low input resistance ≈ 1/g_m, non-inverting gain A_v = +g_m(R_D||r_o).",
        "grounding": _SEDRA,
    },
    "single_transistor_follower": {
        "title": "Source / emitter follower",
        "model_kind": "small-signal",
        "schematic_svg": _follower_schematic(),
        "model_svg": _follower_model(),
        "caption": "Common-drain (source-follower) buffer: output at the source, gain → 1, low output resistance R_out ≈ (1/g_m)||r_o||R_L.",
        "grounding": _SEDRA,
    },
    "matched_differential_pair": {
        "title": "Differential pair",
        "model_kind": "small-signal",
        "schematic_svg": _diffpair_schematic(),
        "model_svg": _diffpair_model(),
        "caption": "Matched pair with a tail current source. In differential mode the common-source node is a virtual ground, so each side reduces to a common-source half-circuit: A_dm = −g_m(R_D||r_o).",
        "grounding": _SEDRA,
    },
    "two_stage_amplifier": {
        "title": "Two-stage amplifier",
        "model_kind": "small-signal",
        "schematic_svg": _two_stage_schematic(),
        "model_svg": _two_stage_model(),
        "caption": "Cascaded stages: the first stage drives the interstage network and the second-stage input, so the overall gain is A_v1(loaded)·A_v2.",
        "grounding": _SEDRA,
    },
    "current_mirror_bias_or_load": {
        "title": "Current mirror",
        "model_kind": "small-signal",
        "schematic_svg": _mirror_schematic(),
        "model_svg": _mirror_model(),
        "caption": "Diode-connected reference device sets I_REF; the output device mirrors it (scaled by the W/L ratio). The output branch presents r_o2 (high output resistance).",
        "grounding": _SEDRA,
    },
    "cascode_amplifier": {
        "title": "Cascode amplifier",
        "model_kind": "small-signal",
        "schematic_svg": _cascode_schematic(),
        "model_svg": _cascode_model(),
        "caption": "Common-source input device stacked under a common-gate cascode device. The cascode multiplies the output resistance to ≈ g_m2·r_o2·r_o1, giving high intrinsic gain.",
        "grounding": _SEDRA,
    },
    "cmos_inverter": {
        "title": "CMOS inverter",
        "model_kind": "large-signal",
        "schematic_svg": _inverter_schematic(),
        "model_svg": _inverter_model(),
        "caption": "PMOS pull-up over NMOS pull-down. The DC transfer characteristic switches at V_M where both devices saturate; the small-signal gain there is −(g_mn+g_mp)(r_on||r_op), with rail-to-rail logic levels.",
        "grounding": "Standard CMOS model — Sedra & Smith; Rabaey, Digital Integrated Circuits.",
    },
    "mos_capacitor": {
        "title": "MOS capacitor",
        "model_kind": "device electrostatics",
        "schematic_svg": _moscap_schematic(),
        "model_svg": _moscap_model(),
        "caption": "Gate / oxide / semiconductor stack. Series oxide and depletion capacitances; threshold V_T = V_FB + 2φ_F + Q_dep/C_ox.",
        "grounding": "Device physics — Pierret, Semiconductor Device Fundamentals; Sze, Physics of Semiconductor Devices.",
    },
    "mos_device_parameter_extraction": {
        "title": "MOS device (parameter extraction)",
        "model_kind": "large-signal",
        "schematic_svg": _device_schematic(),
        "model_svg": _device_model(),
        "caption": "Single MOS device characterized by the square-law model: K = μ·C_ox·(W/L), I_D = (K/2)V_OV² in saturation, g_m = K·V_OV.",
        "grounding": _SEDRA,
    },
}


def available_families() -> list[str]:
    return sorted(FAMILY_DIAGRAMS.keys())


def get_diagrams(prototype_family: str) -> dict | None:
    return FAMILY_DIAGRAMS.get(prototype_family)

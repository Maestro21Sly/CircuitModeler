"""Free-text circuit question → Netlist extractor.

Strategy:
  1. Identify circuit topology from keywords
  2. Extract component values with regex
  3. Build a canonical netlist for that topology
  4. Optionally refine with LLM (if endpoint configured)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from .netlist import Netlist, NetlistElement, CircuitModel, parse_value


# --------------------------------------------------------------------------- #
# Value extraction helpers
# --------------------------------------------------------------------------- #

_VAL_PAT = re.compile(
    r'(?<![a-zA-Z_])([+-]?[\d.]+(?:[eE][+-]?\d+)?)\s*'
    r'(T|G|MEG|M|K|k|m|u|μ|n|p|f)?\s*'
    r'(Ω|ohm[s]?|OHM[S]?|V|A|F|H|Hz|Hz|S|W|mA/V|A/V)?'
    r'(?![a-zA-Z_])',
    re.IGNORECASE,
)

_PARAM_PATTERNS: dict[str, list[str]] = {
    "gm":     [r'g_?m\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-Z/]*)', r'transconductance[^\d]*([\d.eE+-]+\s*[a-zA-Z/]*)'],
    "RD":     [r'R_?D\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-Z/Ω]*)', r'drain\s+res[a-z]*\s*[=:≈]?\s*([\d.eE+-]+\s*[a-zA-Z/Ω]*)'],
    "RS":     [r'R_?S\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-Z/Ω]*)', r'source\s+res[a-z]*\s*[=:≈]?\s*([\d.eE+-]+\s*[a-zA-Z/Ω]*)'],
    "RL":     [r'R_?L\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-Z/Ω]*)', r'load\s+res[a-z]*\s*[=:≈]?\s*([\d.eE+-]+\s*[a-zA-Z/Ω]*)'],
    "ro":     [r'r_?o\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-Z/Ω]*)', r'output\s+res[a-z]*.*?r_o\s*[=:≈]?\s*([\d.eE+-]+\s*[a-zA-Z/Ω]*)'],
    "RC":     [r'R_?C\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-Z/Ω]*)', r'collector\s+res[a-z]*\s*[=:≈]?\s*([\d.eE+-]+\s*[a-zA-Z/Ω]*)'],
    "RE":     [r'R_?E\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-Z/Ω]*)'],
    "R1":     [r'\bR_?1\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-Z/Ω]*)', r'(?<!\w)R\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-Z/Ω]*)'],
    "R2":     [r'\bR_?2\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-Z/Ω]*)'],
    "Rf":     [r'R_?[fF]\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-Z/Ω]*)', r'feedback\s+res[a-z]*\s*[=:≈]?\s*([\d.eE+-]+\s*[a-zA-Z/Ω]*)'],
    "C":      [r'\bC\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-ZμF/]*)', r'C_?1\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-ZμF/]*)'],
    "L":      [r'\bL\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-Z/H]*)'],
    "VDD":    [r'V_?(?:DD|CC|EE|SS)\s*[=:≈]\s*([\d.eE+-]+\s*[Vv]?)', r'supply\s*[=:≈]?\s*([\d.eE+-]+\s*[Vv]?)'],
    "beta":   [r'(?:β|beta|h_?[Ff][Ee])\s*[=:≈]\s*([\d.eE+-]+)'],
    "VA":     [r'V_?A\s*[=:≈]\s*([\d.eE+-]+\s*[Vv]?)', r'Early\s+voltage\s*[=:≈]?\s*([\d.eE+-]+\s*[Vv]?)'],
    "ID":     [r'I_?D\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-Z/]*)', r'drain\s+current\s*[=:≈]?\s*([\d.eE+-]+\s*[a-zA-Z/]*)'],
    "IC":     [r'I_?C\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-Z/]*)', r'collector\s+current\s*[=:≈]?\s*([\d.eE+-]+\s*[a-zA-Z/]*)'],
    "IBIAS":  [r'I_?(?:BIAS|REF|ref|bias)\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-Z/]*)'],
    "VT":     [r'V_?[Tt][Hh]?[0]?\s*[=:≈]\s*([\d.eE+-]+\s*[Vv]?)', r'threshold\s*[=:≈]?\s*([\d.eE+-]+\s*[Vv]?)'],
    "VGS":    [r'V_?GS\s*[=:≈]\s*([\d.eE+-]+\s*[Vv]?)'],
    "VDS":    [r'V_?DS\s*[=:≈]\s*([\d.eE+-]+\s*[Vv]?)'],
    "WL":     [r'W\s*/\s*L\s*[=:≈]\s*([\d.eE+-]+)', r'(?:W/L|aspect\s+ratio)\s*[=:≈]\s*([\d.eE+-]+)'],
    "KP":     [r'k\'?\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-Z/]*)', r'μ_?n\s*C_?ox\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-Z/]*)'],
    "lambda": [r'λ\s*[=:≈]\s*([\d.eE+-]+\s*[^a-zA-Z\s]*)', r'lambda\s*[=:≈]\s*([\d.eE+-]+)'],
    "rpi":    [r'r_?π\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-ZΩ]*)', r'r_?pi\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-ZΩ]*)'],
    "Vsrc":   [r'V_?(?:in|s|source)\s*[=:≈]\s*([\d.eE+-]+\s*[Vv]?)'],
    "Isrc":   [r'I_?(?:in|s|source)\s*[=:≈]\s*([\d.eE+-]+\s*[a-zA-Z]*)'],
}


def _safe_parse(s: str) -> float | None:
    try:
        return parse_value(s.strip())
    except Exception:
        return None


def extract_params(text: str) -> dict[str, float]:
    """Extract named circuit parameters from free text."""
    result: dict[str, float] = {}
    for param, patterns in _PARAM_PATTERNS.items():
        for pat in patterns:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                v = _safe_parse(m.group(1))
                if v is not None and v > 0:
                    result[param] = v
                    break
    return result


# --------------------------------------------------------------------------- #
# Topology identification
# --------------------------------------------------------------------------- #

_TOPOLOGY_KEYWORDS: list[tuple[str, list[str]]] = [
    ("cascode",       ["cascode amplifier", "cascode nmos", "cascode bjt", "cascode amp", "cascode stage"]),
    ("diff_pair",     ["differential pair", "diff pair", "differential amplifier", "diff amp"]),
    ("current_mirror",["current mirror", "wilson mirror"]),
    ("cs_amp",        ["common-source", "common source", "cs amp", "cs amplifier", "nmos amplifier", "mosfet amplifier"]),
    ("ce_amp",        ["common-emitter", "common emitter", "ce amp", "ce amplifier", "bjt amplifier", "npn amplifier"]),
    ("cg_amp",        ["common-gate", "common gate", "cg amp", "cg amplifier"]),
    ("cb_amp",        ["common-base", "common base", "cb amp", "cb amplifier"]),
    ("follower_mos",  ["source follower", "mosfet follower", "nmos follower"]),
    ("follower_bjt",  ["emitter follower", "common collector", "cc amp", "bjt follower"]),
    ("cmos_inv",      ["cmos inverter", "cmos inv", "cmos logic"]),
    ("rc_lp",         ["rc low-pass", "rc low pass", "rc lp", "low-pass rc", "rc filter", "low pass filter"]),
    ("rc_hp",         ["rc high-pass", "rc high pass", "rc hp", "high-pass rc", "high pass filter"]),
    ("rl_lp",         ["rl low-pass", "rl low pass", "rl lp", "rl filter"]),
    ("rl_hp",         ["rl high-pass", "rl high pass", "rl hp"]),
    ("rlc_bp",        ["rlc", "rlc filter", "band-pass", "band pass", "resonant", "bandpass"]),
    ("op_noninv",     ["non-inverting", "noninverting", "non inverting", "non-inverting op-amp",
                       "non inverting op-amp", "noninverting op-amp"]),
    ("op_inv",        ["inverting amplifier", "inverting amp", "inverting opamp", "op-amp inverting",
                       "inverting op-amp", "inverting op amp"]),
    ("op_int",        ["integrator", "op-amp integrator", "ideal integrator"]),
    ("op_diff",       ["differentiator", "op-amp differentiator"]),
    ("divider",       ["voltage divider", "resistor divider", "potential divider"]),
    ("thevenin",      ["thevenin", "thevenin equivalent", "norton equivalent"]),
    ("two_stage",     ["two-stage", "two stage", "multistage", "cascaded amp"]),
]


def identify_topology(text: str) -> str:
    text_l = text.lower()
    for topo, keywords in _TOPOLOGY_KEYWORDS:
        for kw in keywords:
            if kw in text_l:
                return topo
    # Fallback heuristics
    has_gm = bool(re.search(r'g_?m', text, re.IGNORECASE))
    has_rc = bool(re.search(r'\bR\b.*\bC\b|\bC\b.*\bR\b', text))
    has_bjt = bool(re.search(r'\b(bjt|npn|pnp|β|beta|transistor)\b', text, re.IGNORECASE))
    has_mos = bool(re.search(r'\b(mosfet|nmos|pmos|mos)\b', text, re.IGNORECASE))
    if has_mos and has_gm:
        return "cs_amp"
    if has_bjt and has_gm:
        return "ce_amp"
    if has_rc:
        return "rc_lp"
    if has_mos:
        return "cs_amp"
    if has_bjt:
        return "ce_amp"
    return "unknown"


# --------------------------------------------------------------------------- #
# Netlist builders per topology
# --------------------------------------------------------------------------- #

def _cs_amp(p: dict) -> Netlist:
    """Common-source NMOS amplifier netlist."""
    gm = p.get("gm", 2e-3)
    RD = p.get("RD", 10e3)
    ro = p.get("ro", 100e3)
    RS = p.get("RS", 0.0)
    RL = p.get("RL", 0.0)
    VDD = p.get("VDD", 3.3)
    n = Netlist(title="Common-Source NMOS Amplifier", topology="cs_amp", analysis_hint="ac")
    n.elements = [
        NetlistElement("VIN", "V", ["vin", "0"], dc_value=0.0, ac_value=1.0),
        NetlistElement("VVDD", "V", ["vdd", "0"], dc_value=VDD),
        NetlistElement("RD", "R", ["vdd", "vout"], value=RD, description=f"Drain resistor {RD:.4g} Ω"),
        NetlistElement("GMOS", "G", ["vout", "0"], ctrl_nodes=["vin", "0"],
                       value=gm, description=f"gm·vgs source, gm={gm*1e3:.4g} mA/V"),
    ]
    if ro < 1e11:
        n.elements.append(NetlistElement("RO", "R", ["vout", "0"], value=ro, description=f"r_o={ro:.4g} Ω"))
    if RS > 0:
        n.elements.append(NetlistElement("RSS", "R", ["vin", "vsrc"], value=RS))
        n.elements[0].nodes = ["vsrc", "0"]
    if RL > 0:
        n.elements.append(NetlistElement("RL", "R", ["vout", "0"], value=RL, description=f"Load {RL:.4g} Ω"))
    return n


def _ce_amp(p: dict) -> Netlist:
    """Common-emitter NPN amplifier netlist."""
    gm = p.get("gm", 0.0)
    RC = p.get("RC", 5e3)
    RE = p.get("RE", 0.0)
    RL = p.get("RL", 0.0)
    VCC = p.get("VDD", 5.0)
    beta = p.get("beta", 100.0)
    IC = p.get("IC", 1e-3)
    if gm == 0.0:
        gm = IC / 0.02585
    rpi = beta / gm if gm > 0 else 5e3
    ro = p.get("ro", p.get("VA", 100.0) / IC) if IC > 0 else 50e3

    n = Netlist(title="Common-Emitter NPN Amplifier", topology="ce_amp", analysis_hint="ac")
    n.elements = [
        NetlistElement("VIN", "V", ["vin", "0"], dc_value=0.0, ac_value=1.0),
        NetlistElement("VVCC", "V", ["vcc", "0"], dc_value=VCC),
        NetlistElement("RPI", "R", ["vin", "ve"], value=rpi, description=f"r_π={rpi:.4g} Ω"),
        NetlistElement("GBJ", "G", ["vout", "ve"], ctrl_nodes=["vin", "ve"],
                       value=gm, description=f"gm·vbe, gm={gm*1e3:.4g} mA/V"),
        NetlistElement("RC_", "R", ["vcc", "vout"], value=RC),
    ]
    n.elements.append(NetlistElement("VE_GND", "V", ["ve", "0"], dc_value=0.0))
    if ro < 1e11:
        n.elements.append(NetlistElement("RO", "R", ["vout", "ve"], value=ro))
    if RE > 0:
        n.elements.append(NetlistElement("RE_", "R", ["ve", "0"], value=RE))
    if RL > 0:
        n.elements.append(NetlistElement("RL_", "R", ["vout", "0"], value=RL))
    return n


def _cg_amp(p: dict) -> Netlist:
    gm = p.get("gm", 2e-3)
    RD = p.get("RD", 10e3)
    ro = p.get("ro", 100e3)
    RS = p.get("RS", 500.0)
    n = Netlist(title="Common-Gate NMOS Amplifier", topology="cg_amp", analysis_hint="ac")
    n.elements = [
        NetlistElement("VIN", "V", ["vin", "0"], dc_value=0.0, ac_value=1.0),
        NetlistElement("RS_", "R", ["vin", "vs"], value=RS if RS > 0 else 1e-3),
        NetlistElement("GMOS", "G", ["vout", "vs"], ctrl_nodes=["0", "vs"], value=gm),
        NetlistElement("RD_", "R", ["vdd", "vout"], value=RD),
        NetlistElement("VVDD", "V", ["vdd", "0"], dc_value=p.get("VDD", 3.3)),
    ]
    if ro < 1e11:
        n.elements.append(NetlistElement("RO", "R", ["vout", "vs"], value=ro))
    return n


def _source_follower(p: dict) -> Netlist:
    gm = p.get("gm", 2e-3)
    RS = p.get("RS", p.get("RL", 1e3))
    ro = p.get("ro", 50e3)
    n = Netlist(title="Source Follower (NMOS)", topology="follower_mos", analysis_hint="ac")
    # Node "vout" is the source terminal.
    # I_D = gm*(vgs) flows FROM drain (AC-ground) INTO source (vout):
    # → GMOS n_out = ["0","vout"] so current leaves "0" and enters "vout".
    n.elements = [
        NetlistElement("VIN", "V", ["vin", "0"], dc_value=0.0, ac_value=1.0),
        NetlistElement("VVDD", "V", ["vdd", "0"], dc_value=p.get("VDD", 3.3)),
        NetlistElement("GMOS", "G", ["0", "vout"], ctrl_nodes=["vin", "vout"], value=gm),
        NetlistElement("RSS", "R", ["vout", "0"], value=RS),
    ]
    if ro < 1e11:
        n.elements.append(NetlistElement("RO", "R", ["vout", "0"], value=ro))
    return n


def _rc_lowpass(p: dict) -> Netlist:
    R = p.get("R1", p.get("R", 1e3))
    C = p.get("C", 100e-9)
    Vs = p.get("Vsrc", 1.0)
    n = Netlist(title="RC Low-Pass Filter", topology="rc_lp", analysis_hint="ac")
    n.elements = [
        NetlistElement("VS", "V", ["vin", "0"], dc_value=Vs, ac_value=1.0),
        NetlistElement("R1", "R", ["vin", "vout"], value=R),
        NetlistElement("C1", "C", ["vout", "0"], value=C),
    ]
    return n


def _rc_highpass(p: dict) -> Netlist:
    R = p.get("R1", p.get("R", 1e3))
    C = p.get("C", 100e-9)
    n = Netlist(title="RC High-Pass Filter", topology="rc_hp", analysis_hint="ac")
    n.elements = [
        NetlistElement("VS", "V", ["vin", "0"], dc_value=0.0, ac_value=1.0),
        NetlistElement("C1", "C", ["vin", "vout"], value=C),
        NetlistElement("R1", "R", ["vout", "0"], value=R),
    ]
    return n


def _rl_lowpass(p: dict) -> Netlist:
    R = p.get("R1", p.get("R", 50.0))
    L = p.get("L", 1e-3)
    n = Netlist(title="RL Low-Pass Filter", topology="rl_lp", analysis_hint="ac")
    n.elements = [
        NetlistElement("VS", "V", ["vin", "0"], dc_value=0.0, ac_value=1.0),
        NetlistElement("L1", "L", ["vin", "vout"], value=L),
        NetlistElement("R1", "R", ["vout", "0"], value=R),
    ]
    return n


def _rlc_bandpass(p: dict) -> Netlist:
    R = p.get("R1", p.get("R", 100.0))
    L = p.get("L", 1e-3)
    C = p.get("C", 1e-6)
    n = Netlist(title="RLC Band-Pass / Series Resonant", topology="rlc_bp", analysis_hint="ac")
    n.elements = [
        NetlistElement("VS", "V", ["vin", "0"], dc_value=0.0, ac_value=1.0),
        NetlistElement("R1", "R", ["vin", "n1"], value=R),
        NetlistElement("L1", "L", ["n1", "n2"], value=L),
        NetlistElement("C1", "C", ["n2", "vout"], value=C),
        NetlistElement("RL", "R", ["vout", "0"], value=p.get("RL", R)),
    ]
    return n


def _voltage_divider(p: dict) -> Netlist:
    R1 = p.get("R1", 10e3)
    R2 = p.get("R2", 5e3)
    VS = p.get("VDD", p.get("Vsrc", 5.0))
    n = Netlist(title="Voltage Divider", topology="divider", analysis_hint="dc")
    n.elements = [
        NetlistElement("VS", "V", ["vin", "0"], dc_value=VS),
        NetlistElement("R1", "R", ["vin", "vmid"], value=R1),
        NetlistElement("R2", "R", ["vmid", "0"], value=R2),
    ]
    return n


def _op_inv(p: dict) -> Netlist:
    R1 = p.get("R1", 1e3)
    Rf = p.get("Rf", p.get("R2", 10e3))
    n = Netlist(title="Inverting Op-Amp Amplifier", topology="op_inv", analysis_hint="ac")
    n.elements = [
        NetlistElement("VIN", "V", ["vin", "0"], dc_value=0.0, ac_value=1.0),
        NetlistElement("R1", "R", ["vin", "vminus"], value=R1),
        NetlistElement("RF", "R", ["vminus", "vout"], value=Rf),
        NetlistElement("VOUT_SRC", "E", ["vout", "0"], ctrl_nodes=["vminus", "0"], value=-1e5),
    ]
    return n


def _op_noninv(p: dict) -> Netlist:
    R1 = p.get("R1", 1e3)
    Rf = p.get("Rf", p.get("R2", 9e3))
    n = Netlist(title="Non-Inverting Op-Amp Amplifier", topology="op_noninv", analysis_hint="ac")
    n.elements = [
        NetlistElement("VIN", "V", ["vin", "0"], dc_value=0.0, ac_value=1.0),
        NetlistElement("R1", "R", ["0", "vminus"], value=R1),
        NetlistElement("RF", "R", ["vminus", "vout"], value=Rf),
        NetlistElement("VOUT_SRC", "E", ["vout", "0"], ctrl_nodes=["vin", "vminus"], value=1e5),
    ]
    return n


def _diff_pair(p: dict) -> Netlist:
    gm = p.get("gm", 2e-3)
    RD = p.get("RD", 10e3)
    ro = p.get("ro", 100e3)
    ITAIL = p.get("IBIAS", 2e-3)
    n = Netlist(title="NMOS Differential Pair", topology="diff_pair", analysis_hint="ac")
    n.elements = [
        NetlistElement("VINN", "V", ["vinn", "0"], dc_value=0.0, ac_value=0.0),
        NetlistElement("VINP", "V", ["vinp", "0"], dc_value=0.0, ac_value=1.0),
        NetlistElement("VVDD", "V", ["vdd", "0"], dc_value=p.get("VDD", 3.3)),
        NetlistElement("RD1", "R", ["vdd", "voutp"], value=RD),
        NetlistElement("RD2", "R", ["vdd", "voutn"], value=RD),
        NetlistElement("GM1", "G", ["voutp", "vtail"], ctrl_nodes=["vinp", "vtail"], value=gm / 2),
        NetlistElement("GM2", "G", ["voutn", "vtail"], ctrl_nodes=["vinn", "vtail"], value=gm / 2),
        NetlistElement("ITAIL", "I", ["0", "vtail"], dc_value=ITAIL),
    ]
    if ro < 1e11:
        n.elements.append(NetlistElement("RO1", "R", ["voutp", "vtail"], value=ro))
        n.elements.append(NetlistElement("RO2", "R", ["voutn", "vtail"], value=ro))
    return n


def _current_mirror(p: dict) -> Netlist:
    IREF = p.get("IBIAS", p.get("ID", 1e-3))
    ro = p.get("ro", 100e3)
    RL = p.get("RL", 10e3)
    VDD = p.get("VDD", 3.3)
    n = Netlist(title="NMOS Current Mirror", topology="current_mirror", analysis_hint="dc")
    n.elements = [
        NetlistElement("VVDD", "V", ["vdd", "0"], dc_value=VDD),
        NetlistElement("IREF", "I", ["0", "vref"], dc_value=IREF),
        NetlistElement("RREF", "R", ["vdd", "vref"], value=VDD / IREF if IREF > 0 else 10e3),
        NetlistElement("GMOUT", "G", ["vout", "0"], ctrl_nodes=["vref", "0"], value=1e-3),
        NetlistElement("RL_", "R", ["vdd", "vout"], value=RL),
    ]
    if ro < 1e11:
        n.elements.append(NetlistElement("RO_OUT", "R", ["vout", "0"], value=ro))
    return n


def _cascode(p: dict) -> Netlist:
    gm1 = p.get("gm", 2e-3)
    gm2 = gm1
    ro1 = p.get("ro", 100e3)
    ro2 = ro1
    RD = p.get("RD", 10e3)
    n = Netlist(title="Cascode NMOS Amplifier", topology="cascode", analysis_hint="ac")
    n.elements = [
        NetlistElement("VIN", "V", ["vin", "0"], dc_value=0.0, ac_value=1.0),
        NetlistElement("VVDD", "V", ["vdd", "0"], dc_value=p.get("VDD", 3.3)),
        NetlistElement("VBIAS", "V", ["vbias", "0"], dc_value=1.2),
        NetlistElement("GM1", "G", ["vmid", "0"], ctrl_nodes=["vin", "0"], value=gm1),
        NetlistElement("RO1", "R", ["vmid", "0"], value=ro1),
        NetlistElement("GM2", "G", ["vout", "vmid"], ctrl_nodes=["vbias", "vmid"], value=gm2),
        NetlistElement("RO2", "R", ["vout", "vmid"], value=ro2),
        NetlistElement("RD_", "R", ["vdd", "vout"], value=RD),
    ]
    return n


def _cmos_inv(p: dict) -> Netlist:
    gmp = p.get("gm", 1e-3)
    gmn = gmp
    rop = p.get("ro", 50e3)
    ron = rop
    VDD = p.get("VDD", 1.8)
    n = Netlist(title="CMOS Inverter Small-Signal Model", topology="cmos_inv", analysis_hint="ac")
    n.elements = [
        NetlistElement("VIN", "V", ["vin", "0"], dc_value=VDD / 2, ac_value=1.0),
        NetlistElement("VVDD", "V", ["vdd", "0"], dc_value=VDD),
        NetlistElement("GMP", "G", ["vout", "0"], ctrl_nodes=["0", "vin"], value=gmp),
        NetlistElement("GMN", "G", ["vout", "0"], ctrl_nodes=["vin", "0"], value=gmn),
        NetlistElement("ROP", "R", ["vout", "0"], value=rop),
        NetlistElement("RON", "R", ["vout", "0"], value=ron),
    ]
    return n


def _thevenin(p: dict) -> Netlist:
    Vth = p.get("Vsrc", p.get("VDD", 5.0))
    Rth = p.get("R1", 1e3)
    RL = p.get("RL", p.get("R2", 1e3))
    n = Netlist(title="Thevenin Equivalent with Load", topology="thevenin", analysis_hint="dc")
    n.elements = [
        NetlistElement("VTH", "V", ["vth", "0"], dc_value=Vth),
        NetlistElement("RTH", "R", ["vth", "vout"], value=Rth),
        NetlistElement("RL_", "R", ["vout", "0"], value=RL),
    ]
    return n


_BUILDERS: dict[str, Any] = {
    "cs_amp":        _cs_amp,
    "ce_amp":        _ce_amp,
    "cg_amp":        _cg_amp,
    "follower_mos":  _source_follower,
    "follower_bjt":  _ce_amp,
    "diff_pair":     _diff_pair,
    "current_mirror": _current_mirror,
    "cascode":       _cascode,
    "cmos_inv":      _cmos_inv,
    "rc_lp":         _rc_lowpass,
    "rc_hp":         _rc_highpass,
    "rl_lp":         _rl_lowpass,
    "rlc_bp":        _rlc_bandpass,
    "op_inv":        _op_inv,
    "op_noninv":     _op_noninv,
    "divider":       _voltage_divider,
    "thevenin":      _thevenin,
}


# --------------------------------------------------------------------------- #
# Circuit frequency range heuristics
# --------------------------------------------------------------------------- #

def suggested_freq_range(netlist: Netlist) -> tuple[float, float]:
    """Suggest AC sweep frequency range based on RC/RL time constants."""
    rc_products: list[float] = []
    resistors = {e.name: e.value for e in netlist.elements if e.element_type == 'R' and e.value}
    for elem in netlist.elements:
        if elem.element_type == 'C' and elem.value:
            for r_val in resistors.values():
                if r_val:
                    rc_products.append(r_val * elem.value)
        if elem.element_type == 'L' and elem.value:
            for r_val in resistors.values():
                if r_val:
                    rc_products.append(elem.value / r_val)
    if rc_products:
        fc_est = 1.0 / (2 * math.pi * min(rc_products))
        return max(1.0, fc_est / 100), fc_est * 100
    return 1.0, 1e9


# --------------------------------------------------------------------------- #
# Main extractor class
# --------------------------------------------------------------------------- #

class CircuitExtractor:
    """Extract a Netlist from a free-text circuit question."""

    def extract(self, text: str) -> Netlist:
        topology = identify_topology(text)
        params = extract_params(text)
        builder = _BUILDERS.get(topology)
        if builder is not None:
            nl = builder(params)
        else:
            nl = _fallback_netlist(text, params)
        nl.analysis_hint = _infer_analysis_hint(text, nl)
        _add_transient_source(nl)
        return nl

    def build_netlist(self, topology: str, params: dict) -> Netlist:
        """Build a netlist for a known topology with given params — used by sweep."""
        builder = _BUILDERS.get(topology, _fallback_netlist)
        if topology in _BUILDERS:
            nl = _BUILDERS[topology](params)
        else:
            nl = _fallback_netlist("", params)
        nl.analysis_hint = "ac"
        _add_transient_source(nl)
        return nl

    def topology_and_params(self, text: str) -> tuple[str, dict]:
        return identify_topology(text), extract_params(text)


def _infer_analysis_hint(text: str, netlist: Netlist) -> str:
    text_l = text.lower()
    if any(kw in text_l for kw in ["frequency", "bode", "hz", "bandwidth", "ac", "gain vs", "phase", "pole", "zero", "f3db", "-3db", "cutoff", "passband"]):
        return "ac"
    if any(kw in text_l for kw in ["transient", "step response", "pulse", "rise time", "fall time", "settling", "time domain"]):
        return "transient"
    if any(kw in text_l for kw in ["dc", "bias", "operating point", "quiescent", "q-point", "current", "voltage"]):
        return "dc"
    if netlist.has_reactive():
        return "ac"
    return "dc"


_AMPLIFIER_TOPOS = {"cs_amp", "ce_amp", "cg_amp", "follower_mos", "cascode",
                    "diff_pair", "cmos_inv", "current_mirror", "cascode"}

def _add_transient_source(nl: Netlist) -> None:
    """Inject a SIN transient spec on the primary voltage input source."""
    if nl.topology not in _AMPLIFIER_TOPOS and nl.has_reactive():
        # For filters, use a suitable test frequency based on RC time constants
        lo, hi = suggested_freq_range(nl)
        test_freq = max(lo, min(hi, 1.0 / (2 * math.pi * 1e-3)))
    else:
        test_freq = 1e3  # 1 kHz default for amplifiers

    amp = 0.05  # 50 mV small signal — stays well within linear range

    for elem in nl.elements:
        if elem.element_type == 'V' and elem.ac_value == 1.0:
            if elem.transient_spec is None:
                elem.transient_spec = f"SIN(0 {amp} {test_freq:.6g})"
            break


def _fallback_netlist(text: str, params: dict) -> Netlist:
    """Generic fallback when topology is unknown."""
    n = Netlist(title="Circuit (Extracted)", topology="unknown")
    R1 = params.get("R1", params.get("RD", params.get("RC", 1e3)))
    n.elements = [
        NetlistElement("VS", "V", ["vin", "0"], dc_value=params.get("Vsrc", params.get("VDD", 1.0)),
                       ac_value=1.0),
        NetlistElement("R1", "R", ["vin", "vout"], value=R1),
    ]
    if "C" in params:
        n.elements.append(NetlistElement("C1", "C", ["vout", "0"], value=params["C"]))
    elif "RL" in params:
        n.elements.append(NetlistElement("RL_", "R", ["vout", "0"], value=params["RL"]))
    else:
        n.elements.append(NetlistElement("R2", "R", ["vout", "0"], value=R1))
    return n

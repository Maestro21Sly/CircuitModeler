"""Extract named physical quantities (with units) from a free-text question.

Returns SI-normalized floats so the numeric solver can compute real answers.
Handles the unit systems these problems actually use, including CGS device
parameters (F/cm, cm^2/(V*s)) and engineering prefixes (n, u/µ, m, k, M).
"""

from __future__ import annotations

import re

# --- number parsing -------------------------------------------------------- #
_NUM = r"[-+]?\d*\.?\d+"


def _parse_number(text: str) -> float | None:
    """Parse '50', '1.2', '3e-13', '3 x 10^-13', '3 × 10^-13', '10^-13'."""
    s = text.strip().replace("×", "x").replace("·", "x")
    s = s.replace("^", "")  # 10^-13 -> 10-13 handled below via explicit forms
    # a x 10 <exp>
    m = re.match(rf"({_NUM})\s*x\s*10\s*({_NUM})", s)
    if m:
        try:
            return float(m.group(1)) * (10.0 ** float(m.group(2)))
        except ValueError:
            return None
    # bare 10 <exp>  (e.g. "10-13" from "10^-13")
    m = re.fullmatch(rf"10\s*([-+]\d+)", s)
    if m:
        return 10.0 ** float(m.group(1))
    # scientific or plain
    try:
        return float(s)
    except ValueError:
        pass
    m = re.match(rf"({_NUM})[eE]({_NUM})", text.strip())
    if m:
        try:
            return float(m.group(1)) * (10.0 ** float(m.group(2)))
        except ValueError:
            return None
    return None


# --- unit scaling ----------------------------------------------------------- #
def _length_to_m(value: float, unit: str) -> float | None:
    u = unit.lower()
    table = {"nm": 1e-9, "um": 1e-6, "µm": 1e-6, "μm": 1e-6, "mm": 1e-3, "cm": 1e-2, "m": 1.0}
    for k, scale in table.items():
        if u.startswith(k):
            return value * scale
    return None


def _voltage_to_v(value: float, unit: str) -> float:
    u = unit.lower()
    if u.startswith("mv"):
        return value * 1e-3
    if u.startswith("kv"):
        return value * 1e3
    return value  # V or unitless


def _current_to_a(value: float, unit: str) -> float:
    u = unit.lower()
    if u.startswith("ma"):
        return value * 1e-3
    if u.startswith("ua") or u.startswith("µa") or u.startswith("μa"):
        return value * 1e-6
    if u.startswith("na"):
        return value * 1e-9
    return value  # A


def _cond_to_s(value: float, unit: str) -> float:
    u = unit.lower()
    if u.startswith("ms"):
        return value * 1e-3
    if u.startswith("us") or u.startswith("µs") or u.startswith("μs"):
        return value * 1e-6
    if u.startswith("ns"):
        return value * 1e-9
    return value  # S


def _res_to_ohm(value: float, unit: str) -> float:
    u = unit.lower().replace("ω", "ohm").replace("Ω", "ohm")
    if u.startswith("k"):
        return value * 1e3
    if u.startswith("m") and not u.startswith("mohm") is False:  # MOhm
        return value * 1e6
    if u.startswith("mohm") or u.startswith("megohm"):
        return value * 1e6
    return value  # Ohm


def _perm_to_f_per_m(value: float, unit: str) -> float:
    # F/cm -> F/m is x100; F/m stays; default assume F/cm (textbook convention)
    u = unit.lower().replace(" ", "")
    if "/m" in u and "/cm" not in u:
        return value
    return value * 100.0  # F/cm (or unspecified) -> F/m


def _mobility_to_si(value: float, unit: str) -> float:
    # cm^2/(V*s) -> m^2/(V*s) is x1e-4; m^2/... stays; default cm^2
    u = unit.lower().replace(" ", "")
    if u.startswith("m^2") or u.startswith("m2"):
        return value
    return value * 1e-4  # cm^2/(V*s)


# --- quantity specs --------------------------------------------------------- #
# Each: canonical key, list of name regexes, dimension handler, unit-token regex.
_UNIT = r"[A-Za-zµμΩ²\^\*/\(\)0-9·]*"

_SPECS: list[tuple[str, list[str], str]] = [
    ("t_ox", [r"t_?\{?ox\}?", r"t_?o\b", r"oxide thickness"], "length"),
    ("eps_ox", [r"epsilon_?\{?ox\}?", r"epsilon_?o\b", r"eps_?ox", r"ε_?ox", r"ε_?o\b", r"oxide permittivity"], "perm"),
    ("L", [r"channel length\s*,?\s*L", r"\bL\b"], "length"),
    ("W", [r"\bW\b", r"channel width"], "length"),
    ("mu", [r"mu_?[en]\b", r"μ_?[en]\b", r"electron mobility", r"\bmobility\b"], "mobility"),
    ("V_OV", [r"\(?\s*V_?GS\s*[-−]\s*V_?T\s*\)?", r"V_?OV\b", r"overdrive(?: voltage)?"], "voltage"),
    ("I_D", [r"I_?D\b", r"drain current"], "current"),
    ("I_C", [r"I_?C\b", r"collector current"], "current"),
    ("g_m", [r"g_?m\b", r"transconductance"], "cond"),
    ("V_A", [r"V_?A\b", r"early voltage"], "voltage"),
    ("lambda", [r"lambda\b", r"λ"], "perv"),
    ("beta", [r"\bbeta\b", r"β", r"current gain"], "plain"),
    ("R_D", [r"R_?D\b"], "res"),
    ("R_C", [r"R_?C\b"], "res"),
    ("R_L", [r"R_?L\b", r"load resistor", r"load resistance"], "res"),
    ("R_sig", [r"R_?sig\b", r"R_?S\b", r"source resistance"], "res"),
    ("V_DD", [r"V_?DD\b"], "voltage"),
    ("V_CC", [r"V_?CC\b"], "voltage"),
    ("V_T", [r"V_?Tn?\b", r"threshold voltage"], "voltage"),
]

_DIM = {
    "length": _length_to_m,
    "voltage": lambda v, u: _voltage_to_v(v, u),
    "current": _current_to_a,
    "cond": _cond_to_s,
    "res": _res_to_ohm,
    "perm": _perm_to_f_per_m,
    "mobility": _mobility_to_si,
    "perv": lambda v, u: v,   # 1/V
    "plain": lambda v, u: v,
}


def extract_quantities(text: str) -> dict[str, float]:
    """Return {canonical_name: SI_value} for quantities found via 'name = value unit'."""
    found: dict[str, float] = {}
    design_target_gm: float | None = None
    for key, patterns, dim in _SPECS:
        for pat in patterns:
            rx = re.compile(pat + r"\s*(?:=|of|is|:)\s*(" + _NUM + r"(?:\s*[x×]\s*10\s*\^?\s*[-+]?\d+)?(?:[eE][-+]?\d+)?)\s*(" + _UNIT + r")", re.IGNORECASE)
            for m in rx.finditer(text):
                val = _parse_number(m.group(1))
                if val is None:
                    continue
                unit = (m.group(2) or "").strip()
                conv = _DIM[dim](val, unit)
                if conv is None:
                    continue
                if key == "g_m":
                    # design target if "design"/"such that"/"so that" precedes within 60 chars
                    pre = text[max(0, m.start() - 60):m.start()].lower()
                    if any(w in pre for w in ["design", "such that", "so that", "want"]):
                        design_target_gm = conv
                        continue
                if key not in found:
                    found[key] = conv
                break  # first match for this pattern
    if design_target_gm is not None:
        found["target_g_m"] = design_target_gm
    return found

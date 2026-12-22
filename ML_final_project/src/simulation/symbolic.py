"""Symbolic transfer function string from pole-zero data.

Given a PZResult, writes H(s) in standard engineering notation:
  - Real poles/zeros → (1 + s/ωn) factors
  - Complex conjugate pairs → (1 + 2ζ·s/ω0 + s²/ω0²) factors
  - Gain constant K at front

Output is a plain-text formula suitable for display and LaTeX rendering.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .pz import PZResult


def build_H_symbolic(pz: "PZResult", dc_gain: float = 1.0,
                     latex: bool = False) -> str:
    """Return H(s) as a readable factored-form string.

    Parameters
    ----------
    pz : PZResult
    dc_gain : float
        DC (or mid-band) linear voltage gain magnitude, used as the K factor.
    latex : bool
        If True, use LaTeX math formatting; otherwise plain text.
    """
    num_factors = _group_factors(pz.zeros)
    den_factors = _group_factors(pz.poles)
    return _format_H(dc_gain, num_factors, den_factors, latex=latex)


def _group_factors(roots: list[complex]) -> list[dict]:
    """Group roots into real poles and complex-conjugate pairs."""
    remaining = list(roots)
    factors = []
    used = [False] * len(remaining)

    for i, r in enumerate(remaining):
        if used[i]:
            continue
        if abs(r.imag) < 0.01 * (abs(r.real) + 1e-30):
            # Real root
            factors.append({"type": "real", "omega": abs(r.real)})
            used[i] = True
        else:
            # Look for conjugate
            conj_found = False
            for j in range(i + 1, len(remaining)):
                if not used[j] and abs(remaining[j].real - r.real) < 1e-4 * abs(r.real) + 1e-20:
                    if abs(remaining[j].imag + r.imag) < 1e-4 * abs(r.imag) + 1e-20:
                        omega_n = abs(r)
                        zeta = -r.real / omega_n if omega_n > 0 else 0.0
                        factors.append({"type": "cc", "omega_n": omega_n, "zeta": zeta})
                        used[i] = True
                        used[j] = True
                        conj_found = True
                        break
            if not conj_found:
                # Single complex root — treat as real with imaginary part
                omega_n = abs(r)
                zeta = -r.real / omega_n if omega_n > 0 else 0.0
                factors.append({"type": "cc", "omega_n": omega_n, "zeta": zeta})
                used[i] = True

    return factors


def _fmt_freq(omega_rad: float, latex: bool) -> str:
    """Format an angular frequency for display."""
    f_hz = omega_rad / (2 * math.pi)
    if f_hz >= 1e9:
        return f"{f_hz/1e9:.3g} GHz"
    if f_hz >= 1e6:
        return f"{f_hz/1e6:.3g} MHz"
    if f_hz >= 1e3:
        return f"{f_hz/1e3:.3g} kHz"
    return f"{f_hz:.3g} Hz"


def _factor_str(f: dict, latex: bool) -> str:
    """Render a single pole/zero factor."""
    if f["type"] == "real":
        omega = f["omega"]
        tau = 1.0 / omega if omega > 0 else 0.0
        tau_str = _fmt_tau(tau)
        if latex:
            return rf"\left(1 + {tau_str}\,s\right)"
        return f"(1 + {tau_str}·s)"
    else:
        omega_n = f["omega_n"]
        zeta = f["zeta"]
        omega_n_str = _fmt_omega(omega_n)
        if latex:
            return (
                rf"\left(1 + \frac{{2·{zeta:.3f}}}{{ {omega_n_str} }}s"
                rf"+ \frac{{s^2}}{{ {omega_n_str}^2 }}\right)"
            )
        return f"(1 + 2·{zeta:.3f}·s/{omega_n_str} + s²/{omega_n_str}²)"


def _fmt_tau(tau: float) -> str:
    if tau >= 1.0:
        return f"{tau:.3g} s"
    if tau >= 1e-3:
        return f"{tau*1e3:.3g} ms"
    if tau >= 1e-6:
        return f"{tau*1e6:.3g} μs"
    if tau >= 1e-9:
        return f"{tau*1e9:.3g} ns"
    return f"{tau:.3g} s"


def _fmt_omega(omega: float) -> str:
    if omega >= 1e9:
        return f"{omega/1e9:.3g}G rad/s"
    if omega >= 1e6:
        return f"{omega/1e6:.3g}M rad/s"
    if omega >= 1e3:
        return f"{omega/1e3:.3g}k rad/s"
    return f"{omega:.3g} rad/s"


def _format_H(K: float, num: list[dict], den: list[dict], latex: bool) -> str:
    K_str = f"{K:.4g}"

    num_strs = [_factor_str(f, latex) for f in num]
    den_strs = [_factor_str(f, latex) for f in den]

    if latex:
        num_part = (K_str + r"\cdot" + r"\cdot".join(num_strs)) if num_strs else K_str
        den_part = r"\cdot".join(den_strs) if den_strs else "1"
        return rf"H(s) = \dfrac{{{num_part}}}{{{den_part}}}"
    else:
        num_part = (K_str + " · " + " · ".join(num_strs)) if num_strs else K_str
        den_part = " · ".join(den_strs) if den_strs else "1"
        if den_strs:
            return f"H(s) = {num_part} / [{den_part}]"
        return f"H(s) = {num_part}"

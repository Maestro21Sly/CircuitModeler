"""Pole-zero analysis — numerical extraction from AC sweep data.

Uses the Levy least-squares rational function identification method:
    H(jω) ≈ B(jω) / A(jω)
where A (monic, a₀=1) and B are polynomials in s.

Poles = roots of A,  Zeros = roots of B.

Adaptive order selection: tries orders 1, 2, 3 and keeps the smallest that
achieves an RMS fit error ≤ 2.5 dB.  Skips flat-response (purely resistive)
circuits where gain and phase variation are both negligible.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False


@dataclass
class PZResult:
    poles: list[complex] = field(default_factory=list)
    zeros: list[complex] = field(default_factory=list)
    n_poles: int = 0
    n_zeros: int = 0
    rms_error_db: float = 0.0

    def natural_frequencies_hz(self) -> list[float]:
        return sorted(abs(p) / (2 * math.pi) for p in self.poles)

    def dominant_pole_hz(self) -> float | None:
        nf = self.natural_frequencies_hz()
        return min(nf) if nf else None

    def is_stable(self) -> bool:
        return all(p.real < 0 for p in self.poles)

    def summary_lines(self) -> list[str]:
        lines = []
        for i, p in enumerate(sorted(self.poles, key=abs)):
            fn = abs(p) / (2 * math.pi)
            if abs(p.imag) < 0.01 * abs(p.real) + 1e-30:
                lines.append(f"Pole {i+1}: σ = {p.real:.3g} rad/s  →  f = {_fmtf(fn)}  [real]")
            else:
                zeta = -p.real / abs(p) if abs(p) > 0 else 0.0
                lines.append(
                    f"Pole {i+1}: {p.real:.3g}{p.imag:+.3g}j rad/s"
                    f"  →  fn = {_fmtf(fn)}, ζ = {zeta:.3f}  [{'underdamped' if zeta < 1 else 'overdamped'}]"
                )
        for i, z in enumerate(sorted(self.zeros, key=abs)):
            fn = abs(z) / (2 * math.pi)
            lines.append(f"Zero {i+1}: {z.real:.3g}{z.imag:+.3g}j rad/s  →  f = {_fmtf(fn)}")
        if not lines:
            lines.append("No poles/zeros extracted.")
        return lines


def extract_poles_zeros(ac, n_poles: int | None = None,
                        n_zeros: int | None = None) -> PZResult | None:
    """Fit a rational H(s) to AC data and extract poles/zeros.

    If *n_poles* is None, tries orders 1→2→3 and returns the smallest order
    with RMS fit error ≤ 2.5 dB.  Returns None for flat-response circuits
    (no reactive elements → no poles to find).
    """
    if not _HAS_NUMPY:
        return None

    freqs, mags_db, phases_deg = ac.bode_data()
    if len(freqs) < 8:
        return None

    # Skip purely resistive circuits — no frequency-dependent behaviour
    gain_range = max(mags_db) - min(mags_db)
    phase_range = abs(max(phases_deg) - min(phases_deg))
    if gain_range < 1.0 and phase_range < 5.0:
        return None

    if n_poles is not None:
        nz = max(0, n_poles - 1) if n_zeros is None else n_zeros
        return _levy_fit(freqs, mags_db, phases_deg, n_poles, nz)

    # Adaptive order selection
    for np_try in (1, 2, 3):
        nz_try = max(0, np_try - 1)
        result = _levy_fit(freqs, mags_db, phases_deg, np_try, nz_try)
        if result is not None and result.rms_error_db <= 2.5:
            return result

    return None


def _levy_fit(freqs, mags_db, phases_deg, n_poles: int, n_zeros: int) -> PZResult | None:
    """Single Levy-method fit attempt at the given order.

    Normalises angular frequency by the geometric-mean ω₀ so the Levy
    matrix is well-conditioned even when the sweep spans 10+ decades.
    Poles/zeros are un-normalised before return.
    """
    n_pts = len(freqs)
    if n_pts < 2 * (n_poles + n_zeros + 2):
        return None

    omegas_raw = np.array([2.0 * math.pi * f for f in freqs])

    # Focus on the frequency region with the most gain variation
    mags_arr = np.array(mags_db)
    gain_range = mags_arr.max() - mags_arr.min()
    # Use only the 2-decade window around the -3 dB / peak frequency
    ref_gain = mags_arr.max() - gain_range * 0.5
    active_mask = mags_arr >= (mags_arr.max() - max(gain_range, 1.0) - 3.0)
    if active_mask.sum() < 6:
        active_mask = np.ones(n_pts, dtype=bool)

    omegas_sel = omegas_raw[active_mask]
    mags_sel = mags_arr[active_mask]
    phases_sel = np.array(phases_deg)[active_mask]

    # Normalize ω by geometric mean for numerical stability
    omega0 = math.exp(np.log(omegas_sel).mean())
    wn = omegas_sel / omega0

    mags_lin = 10 ** (mags_sel / 20.0)
    phase_unwrapped = np.unwrap(np.radians(phases_sel))
    H = mags_lin * np.exp(1j * phase_unwrapped)

    # Levy method in normalised frequency: H*(A) = B
    jw = 1j * wn
    col_list = []
    for k in range(1, n_poles + 1):
        col_list.append(-H * (jw ** k))
    for k in range(0, n_zeros + 1):
        col_list.append(jw ** k)

    A_c = np.column_stack(col_list)
    A_r = np.vstack([A_c.real, A_c.imag])
    b_r = np.concatenate([H.real, H.imag])

    x, _, _, _ = np.linalg.lstsq(A_r, b_r, rcond=None)

    # Normalised-domain coefficients → un-normalise to rad/s
    a_n = np.concatenate([[1.0], x[:n_poles]])
    b_n = x[n_poles:]

    # Convert from H(s/ω0) polynomial to H(s) by scaling coefficients
    # If A_n(w) = sum aₖ wⁿ and w = s/ω0 → A(s) = sum aₖ (s/ω0)ⁿ
    a_coeffs = np.array([a_n[k] / (omega0 ** k) for k in range(len(a_n))])
    b_coeffs = np.array([b_n[k] / (omega0 ** k) for k in range(len(b_n))])

    poles = np.roots(a_coeffs[::-1])
    zeros = np.roots(b_coeffs[::-1]) if len(b_coeffs) > 1 else np.array([])

    # Evaluate RMS fit error across the FULL measured range (not just active window)
    jw_full = 1j * omegas_raw
    denom = np.polyval(a_coeffs[::-1], jw_full)
    numer = np.polyval(b_coeffs[::-1], jw_full)
    denom_safe = np.where(np.abs(denom) < 1e-30, 1e-30 + 0j, denom)
    H_fit = numer / denom_safe
    mdb_fit = 20.0 * np.log10(np.maximum(np.abs(H_fit), 1e-20))
    rms_err = float(np.sqrt(np.mean((mdb_fit - mags_arr) ** 2)))

    if rms_err > 6.0:
        return None    # hopeless fit

    # Keep only poles/zeros within 3 decades of the measured frequency range
    min_omega = omegas_raw[0] / 200
    max_omega = omegas_raw[-1] * 200
    poles_clean = sorted([p for p in poles if min_omega < abs(p) < max_omega], key=abs)
    zeros_clean = sorted([z for z in zeros if min_omega < abs(z) < max_omega], key=abs)

    return PZResult(
        poles=poles_clean,
        zeros=zeros_clean,
        n_poles=n_poles,
        n_zeros=n_zeros,
        rms_error_db=rms_err,
    )


def _fmtf(f: float) -> str:
    if f >= 1e9: return f"{f/1e9:.3g} GHz"
    if f >= 1e6: return f"{f/1e6:.3g} MHz"
    if f >= 1e3: return f"{f/1e3:.3g} kHz"
    return f"{f:.3g} Hz"

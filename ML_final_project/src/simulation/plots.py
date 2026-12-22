"""Simulation result visualization → base64 PNG embedded in HTML.

Uses matplotlib with the Agg (non-interactive) backend so plots work
server-side with no display.  Falls back to a text-only table when
matplotlib is not installed.
"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .mna import ACResult, DCResult, TransientResult
    from .noise import NoiseResult
    from .sweep import SweepResult
    from .pz import PZResult
    from .impedance import ImpedanceResult
    from .montecarlo import MCResult
    from .distortion import DistortionResult
    from .twoport import TwoPortResult

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


_DARK = "#1d1d1f"
_PANEL = "#2c2c2e"
_ACCENT = "#2997ff"
_GREEN = "#30d158"
_ORANGE = "#ff9f0a"
_TEXT = "#f5f5f7"
_MUTED = "#8e8e93"
_LINE = "#3a3a3c"


def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _setup_axes(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(_PANEL)
    ax.tick_params(colors=_MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(_LINE)
    ax.xaxis.label.set_color(_MUTED)
    ax.yaxis.label.set_color(_MUTED)
    ax.title.set_color(_TEXT)
    if title:
        ax.set_title(title, fontsize=11, fontweight="600", pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, color=_LINE, linewidth=0.6, alpha=0.7)


class SimulationPlotter:
    """Convert simulation results into HTML with embedded PNG plots."""

    def bode_plot(self, ac: "ACResult") -> str:
        if not _HAS_MPL:
            return _text_bode_table(ac)

        freqs, mags, phases = ac.bode_data()
        if not freqs:
            return "<p class='cm-note'>No AC data to plot.</p>"

        gd = ac.group_delay()
        n_panels = 3 if gd else 2

        fig = plt.figure(figsize=(9, 7.5 if gd else 5.5), facecolor=_DARK)
        gs = gridspec.GridSpec(n_panels, 1, hspace=0.10, figure=fig)
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1], sharex=ax1)

        ax1.semilogx(freqs, mags, color=_ACCENT, linewidth=2)
        _setup_axes(ax1, "Bode Plot — Magnitude", "", "Gain (dB)")
        ax1.axhline(max(mags) - 3, color=_ORANGE, linewidth=1, linestyle="--", alpha=0.8)
        f3 = ac.f3db()
        if f3:
            ax1.axvline(f3, color=_ORANGE, linewidth=1, linestyle="--", alpha=0.8)
            ax1.annotate(f"f₋₃dB ≈ {_fmt_freq(f3)}",
                         xy=(f3, max(mags) - 3), xytext=(f3 * 1.5, max(mags) - 3 + 3),
                         fontsize=8, color=_ORANGE,
                         arrowprops=dict(arrowstyle="-", color=_ORANGE, lw=0.8))
        # Unity-gain (0 dB) crossover
        fu = ac.unity_gain_frequency()
        if fu:
            ax1.axhline(0, color="#8e8e93", linewidth=0.7, linestyle=":", alpha=0.7)
            ax1.axvline(fu, color="#8e8e93", linewidth=0.8, linestyle=":", alpha=0.7)
            ax1.annotate(f"fᵤ ≈ {_fmt_freq(fu)}",
                         xy=(fu, 0), xytext=(fu * 1.4, max(mags) * 0.15),
                         fontsize=7.5, color=_MUTED,
                         arrowprops=dict(arrowstyle="-", color=_MUTED, lw=0.7))
        plt.setp(ax1.get_xticklabels(), visible=False)

        ax2.semilogx(freqs, phases, color=_GREEN, linewidth=2)
        _setup_axes(ax2, "", "Frequency (Hz)" if not gd else "", "Phase (°)")
        ax2.axhline(-45, color=_ORANGE, linewidth=1, linestyle="--", alpha=0.5)
        ax2.axhline(-90, color=_MUTED, linewidth=0.8, linestyle=":", alpha=0.5)
        ax2.axhline(-180, color="#ff453a", linewidth=0.7, linestyle=":", alpha=0.6)
        # Phase margin annotation
        sm = ac.stability_margins()
        if sm.get("gain_crossover_hz") and sm.get("phase_margin_deg") is not None:
            pm = sm["phase_margin_deg"]
            gcf = sm["gain_crossover_hz"]
            pm_color = "#30d158" if pm > 45 else "#ff9f0a" if pm > 0 else "#ff453a"
            ax2.axvline(gcf, color=pm_color, linewidth=0.8, linestyle="--", alpha=0.7)
            ax2.annotate(f"PM = {pm:.1f}°", xy=(gcf, -180 + pm),
                         xytext=(gcf * 1.5, -180 + pm + 10),
                         fontsize=7.5, color=pm_color,
                         arrowprops=dict(arrowstyle="-", color=pm_color, lw=0.7))

        if gd:
            plt.setp(ax2.get_xticklabels(), visible=False)
            ax3 = fig.add_subplot(gs[2], sharex=ax1)
            # Convert group delay to appropriate unit
            gd_arr = [g * 1e9 for g in gd]   # ns by default
            unit = "ns"
            if max(abs(g) for g in gd) > 1e-3:
                gd_arr = [g * 1e6 for g in gd]
                unit = "μs"
            ax3.semilogx(freqs, gd_arr, color="#bf5af2", linewidth=1.8)
            _setup_axes(ax3, "", "Frequency (Hz)", f"Group Delay ({unit})")
            ax3.axhline(0, color=_MUTED, linewidth=0.6, linestyle=":")

        fig.patch.set_facecolor(_DARK)
        b64 = _fig_to_b64(fig)
        return _img_html(b64, "Bode Plot")

    def transient_plot(self, tr: "TransientResult", input_node: str = "vin") -> str:
        if not _HAS_MPL:
            return "<p class='cm-note'>matplotlib not installed — install it for waveform plots.</p>"
        times = tr.times
        out_vs = [pt.node_voltages.get(tr.output_node, 0.0) for pt in tr.points]
        in_vs = [pt.node_voltages.get(input_node, 0.0) for pt in tr.points]

        fig, axes = plt.subplots(2, 1, figsize=(9, 5), facecolor=_DARK, sharex=True)
        t_us = [t * 1e6 for t in times]  # convert to microseconds (generic)
        unit = "s"
        t_plot = times
        if max(times) < 1e-3:
            t_plot = [t * 1e9 for t in times]
            unit = "ns"
        elif max(times) < 1:
            t_plot = [t * 1e6 for t in times]
            unit = "μs"
        elif max(times) < 1000:
            t_plot = [t * 1e3 for t in times]
            unit = "ms"
        else:
            t_plot = times

        axes[0].plot(t_plot, in_vs, color=_ORANGE, linewidth=1.8, label="Input")
        _setup_axes(axes[0], "Transient Analysis", "", "Voltage (V)")
        axes[0].legend(fontsize=8, facecolor=_PANEL, edgecolor=_LINE, labelcolor=_TEXT)
        axes[1].plot(t_plot, out_vs, color=_ACCENT, linewidth=1.8, label="Output")
        _setup_axes(axes[1], "", f"Time ({unit})", "Voltage (V)")
        axes[1].legend(fontsize=8, facecolor=_PANEL, edgecolor=_LINE, labelcolor=_TEXT)
        plt.tight_layout()
        b64 = _fig_to_b64(fig)
        return _img_html(b64, "Transient Waveform")

    def iv_curve(self, dc: "DCResult", topology: str = "") -> str:
        """I-V characteristic and operating point annotation."""
        if not _HAS_MPL:
            return ""
        if not dc.operating_points:
            return ""

        fig, axes = plt.subplots(1, len(dc.operating_points), figsize=(5 * len(dc.operating_points), 4),
                                  facecolor=_DARK, squeeze=False)
        for idx, (dev, op) in enumerate(dc.operating_points.items()):
            ax = axes[0][idx]
            model_type = op.get("model_type", "NMOS").upper()
            if "MOS" in model_type or model_type in ("NMOS", "PMOS"):
                _plot_mosfet_iv(ax, op, dev)
            else:
                _plot_bjt_iv(ax, op, dev)
            _setup_axes(ax)

        plt.tight_layout()
        b64 = _fig_to_b64(fig)
        return _img_html(b64, "I-V Curve & Operating Point")

    def dc_summary_chart(self, dc: "DCResult") -> str:
        if not _HAS_MPL or not dc.node_voltages:
            return ""
        nodes = [n for n in dc.node_voltages if n != "0"]
        vals = [dc.node_voltages[n] for n in nodes]
        if not nodes:
            return ""
        fig, ax = plt.subplots(figsize=(max(4, len(nodes) * 0.8), 3.5), facecolor=_DARK)
        colors = [_ACCENT if v > 0 else _GREEN if v == 0 else "#ff453a" for v in vals]
        bars = ax.bar(nodes, vals, color=colors, width=0.5, edgecolor=_LINE)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(vals) * 0.02,
                    f"{val:.3g}V", ha="center", va="bottom", fontsize=8, color=_TEXT)
        _setup_axes(ax, "DC Node Voltages", "Node", "Voltage (V)")
        plt.tight_layout()
        b64 = _fig_to_b64(fig)
        return _img_html(b64, "DC Node Voltages")

    def noise_plot(self, noise: "NoiseResult") -> str:
        """Input-referred noise spectral density + contribution breakdown."""
        if not _HAS_MPL:
            return ""
        freqs = noise.frequencies
        in_nv = [math.sqrt(max(p, 0)) * 1e9 for p in noise.input_psd_total]

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), facecolor=_DARK)

        # Left: input-referred noise spectral density (nV/√Hz)
        ax = axes[0]
        ax.semilogx(freqs, in_nv, color=_ACCENT, linewidth=2, label="Total")
        colors = [_GREEN, _ORANGE, "#ff453a", "#bf5af2", "#64d2ff"]
        for i, c in enumerate(noise.contributions[:5]):
            c_nv = [math.sqrt(max(c.output_psd[j], 0)) * 1e9 for j in range(len(freqs))]
            label = f"{c.source_name} ({c.kind})"
            ax.semilogx(freqs, c_nv, linewidth=1.2, linestyle="--",
                        color=colors[i % len(colors)], alpha=0.7, label=label[:22])
        _setup_axes(ax, "Input-Referred Noise Density", "Frequency (Hz)", "nV/√Hz")
        ax.legend(fontsize=7, facecolor=_PANEL, edgecolor=_LINE, labelcolor=_TEXT, loc="upper right")
        ax.text(0.03, 0.96,
                f"Integrated: {noise.integrated_input_rms*1e6:.2g} μV_rms\n"
                f"NF = {noise.noise_figure_db:.1f} dB",
                transform=ax.transAxes, fontsize=8, color=_TEXT,
                va="top", bbox=dict(boxstyle="round,pad=0.3", facecolor=_PANEL, alpha=0.8))

        # Right: pie chart of contribution at mid-band
        ax2 = axes[1]
        ax2.set_facecolor(_DARK)
        fig.patch.set_facecolor(_DARK)
        dominant = noise.dominant_at_midband()[:6]
        if dominant:
            labels = [f"{name[:14]}\n{pct:.1f}%" for name, pct in dominant]
            sizes = [pct for _, pct in dominant]
            wedge_colors = colors[:len(sizes)]
            wedges, texts = ax2.pie(sizes, labels=labels, colors=wedge_colors,
                                    startangle=90, textprops={"color": _TEXT, "fontsize": 7.5},
                                    wedgeprops={"linewidth": 0.5, "edgecolor": _DARK})
            ax2.set_title("Noise Sources (mid-band)", color=_TEXT, fontsize=10, fontweight="600")
        else:
            ax2.text(0.5, 0.5, "No noise data", color=_MUTED, ha="center", va="center",
                     transform=ax2.transAxes)

        plt.tight_layout()
        b64 = _fig_to_b64(fig)
        return _img_html(b64, "Noise Analysis")

    def sweep_plot(self, sweep: "SweepResult") -> str:
        """Gain and bandwidth vs swept parameter."""
        if not _HAS_MPL:
            return ""
        vals = sweep.values
        gains = sweep.gain_values()
        f3dbs = sweep.f3db_values()

        has_gain = any(g is not None for g in gains)
        has_f3 = any(f is not None for f in f3dbs)
        n_plots = int(has_gain) + int(has_f3)
        if n_plots == 0:
            return ""

        fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4), facecolor=_DARK, squeeze=False)
        ax_idx = 0

        unit = sweep.param_unit or ""
        xlabel = f"{sweep.param_name}" + (f" ({unit})" if unit else "")

        def _fmt_val(v: float) -> str:
            if unit == "Ω":
                return f"{v/1e3:.3g}k" if v >= 1e3 else f"{v:.3g}"
            if unit == "F":
                return f"{v*1e9:.3g}n" if v >= 1e-9 else f"{v*1e12:.3g}p"
            if unit == "A/V":
                return f"{v*1e3:.3g}m"
            return f"{v:.3g}"

        xticks = [_fmt_val(v) for v in vals]

        if has_gain:
            ax = axes[0][ax_idx]
            ax_idx += 1
            g_clean = [g for g in gains if g is not None]
            g_vals = vals[: len(g_clean)]
            ax.plot(list(range(len(g_vals))), g_clean, color=_ACCENT, linewidth=2, marker="o", markersize=4)
            _setup_axes(ax, f"Midband Gain vs {sweep.param_name}", xlabel, "Gain (dB)")
            ax.set_xticks(list(range(0, len(vals), max(1, len(vals) // 8))))
            ax.set_xticklabels(xticks[::max(1, len(vals) // 8)], rotation=30, ha="right", fontsize=7.5)
            # Annotate sensitivity
            sens = sweep.sensitivity_db_per_decade()
            if sens is not None:
                ax.text(0.97, 0.05, f"∂G/∂decade ≈ {sens:+.1f} dB",
                        transform=ax.transAxes, fontsize=8, color=_ORANGE,
                        ha="right", va="bottom")

        if has_f3:
            ax = axes[0][ax_idx]
            f_clean = [f for f in f3dbs if f is not None]
            f_vals = vals[: len(f_clean)]
            ax.plot(list(range(len(f_vals))), [f / 1e3 for f in f_clean],
                    color=_GREEN, linewidth=2, marker="o", markersize=4)
            _setup_axes(ax, f"−3 dB Bandwidth vs {sweep.param_name}", xlabel, "f₋₃dB (kHz)")
            ax.set_xticks(list(range(0, len(vals), max(1, len(vals) // 8))))
            ax.set_xticklabels(xticks[::max(1, len(vals) // 8)], rotation=30, ha="right", fontsize=7.5)

        plt.tight_layout()
        b64 = _fig_to_b64(fig)
        return _img_html(b64, f"Parameter Sweep: {sweep.param_name}")

    def stability_annotation(self, ac: "ACResult") -> str:
        """HTML card showing phase margin, gain margin, GBW."""
        pm = ac.phase_margin()
        gm = ac.gain_margin_db()
        fu = ac.unity_gain_frequency()
        gbw = ac.gain_bandwidth_product()

        if pm is None and gm is None:
            return ""

        def _color(val: float | None, good: float, warn: float) -> str:
            if val is None:
                return _MUTED
            if val >= good:
                return _GREEN
            if val >= warn:
                return _ORANGE
            return "#ff453a"

        items = []
        if pm is not None:
            c = _color(pm, 45, 20)
            items.append(f"<span style='color:{c}'>Phase Margin: <b>{pm:.1f}°</b></span> "
                         f"<span style='color:{_MUTED};font-size:0.8em'>({'stable ✓' if pm > 45 else 'marginal ⚠' if pm > 0 else 'unstable ✗'})</span>")
        if gm is not None:
            c = _color(gm, 10, 6)
            items.append(f"<span style='color:{c}'>Gain Margin: <b>{gm:.1f} dB</b></span>")
        if fu is not None:
            items.append(f"<span style='color:{_TEXT}'>Unity-Gain Freq: <b>{_fmt_freq(fu)}</b></span>")
        if gbw is not None:
            items.append(f"<span style='color:{_TEXT}'>GBW Product: <b>{_fmt_freq(gbw)}</b></span>")

        rows = "  ".join(f"<div style='margin:4px 0'>{it}</div>" for it in items)
        return (f"<div style='background:{_PANEL};border-radius:10px;padding:14px 18px;"
                f"border-left:3px solid {_ACCENT};margin-bottom:16px'>"
                f"<h4 style='color:{_TEXT};margin:0 0 8px;font-size:0.95rem'>Stability Analysis</h4>"
                f"{rows}</div>")

    def pz_plot(self, pz: "PZResult") -> str:
        """Pole-zero map on the complex s-plane."""
        if not _HAS_MPL or (not pz.poles and not pz.zeros):
            return ""
        import numpy as np

        fig, ax = plt.subplots(figsize=(6.5, 5), facecolor=_DARK)
        _setup_axes(ax, "Pole-Zero Map", "Real (σ, rad/s)", "Imaginary (jω, rad/s)")

        # jω axis
        ax.axvline(0, color=_MUTED, linewidth=0.8, linestyle="-", alpha=0.5)
        ax.axhline(0, color=_MUTED, linewidth=0.8, linestyle="-", alpha=0.5)

        # Natural frequency circles (dashed)
        for p in pz.poles:
            r = abs(p)
            if r > 0:
                theta = np.linspace(0, 2 * math.pi, 200)
                ax.plot(r * np.cos(theta), r * np.sin(theta),
                        color=_LINE, linewidth=0.5, linestyle="--", alpha=0.4)
                break  # only first pole's circle to avoid clutter

        # Poles: ×
        for p in pz.poles:
            ax.plot(p.real, p.imag, "x", color="#ff453a", markersize=11,
                    markeredgewidth=2.2, zorder=5)
            fn = abs(p) / (2 * math.pi)
            ax.annotate(f"{_fmt_freq(fn)}", xy=(p.real, p.imag),
                        xytext=(p.real + abs(p) * 0.05, p.imag + abs(p) * 0.06),
                        fontsize=7, color="#ff453a", alpha=0.85)

        # Zeros: ○
        for z in pz.zeros:
            ax.plot(z.real, z.imag, "o", color=_GREEN, markersize=9,
                    markeredgewidth=1.8, fillstyle="none", zorder=5)
            fn = abs(z) / (2 * math.pi)
            ax.annotate(f"{_fmt_freq(fn)}", xy=(z.real, z.imag),
                        xytext=(z.real + abs(z) * 0.05, z.imag + abs(z) * 0.06),
                        fontsize=7, color=_GREEN, alpha=0.85)

        ax.text(0.98, 0.98, f"× poles  ○ zeros\nFit error: {pz.rms_error_db:.2f} dB rms",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=8, color=_MUTED)
        stable_txt = "Stable (all poles in LHP)" if pz.is_stable() else "Unstable (pole in RHP!)"
        stable_col = _GREEN if pz.is_stable() else "#ff453a"
        ax.text(0.02, 0.02, stable_txt, transform=ax.transAxes,
                ha="left", va="bottom", fontsize=8, color=stable_col, fontweight="600")

        plt.tight_layout()
        b64 = _fig_to_b64(fig)
        return _img_html(b64, "Pole-Zero Map")

    def impedance_plot(self, imp: "ImpedanceResult") -> str:
        """Zin and Zout magnitude vs frequency."""
        if not _HAS_MPL or not imp.zin or not imp.zout:
            return ""

        freqs = imp.frequencies
        zin_mag = imp.zin_mag()
        zout_mag = imp.zout_mag()

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), facecolor=_DARK)

        for ax, mags, label, color in [
            (axes[0], zin_mag, "Input Impedance Zin", _ACCENT),
            (axes[1], zout_mag, "Output Impedance Zout", _GREEN),
        ]:
            ax.semilogx(freqs, [m for m in mags], color=color, linewidth=2)
            _setup_axes(ax, label, "Frequency (Hz)", "|Z| (Ω)")
            mid = len(mags) // 2
            ax.text(0.03, 0.96, f"Mid-band: {mags[mid]:.3g} Ω",
                    transform=ax.transAxes, fontsize=8.5, color=_TEXT,
                    va="top", bbox=dict(boxstyle="round,pad=0.3", facecolor=_PANEL, alpha=0.8))

        plt.tight_layout()
        b64 = _fig_to_b64(fig)
        return _img_html(b64, "Impedance vs Frequency")

    def montecarlo_plot(self, mc: "MCResult") -> str:
        """Gain and bandwidth distribution histograms from Monte Carlo."""
        if not _HAS_MPL or not mc.gains_db:
            return ""
        import numpy as np

        has_f3 = bool(mc.f3dbs_hz)
        n_panels = 2 if has_f3 else 1
        fig, axes = plt.subplots(1, n_panels, figsize=(5.5 * n_panels, 4.5), facecolor=_DARK,
                                  squeeze=False)

        # Gain histogram
        ax = axes[0][0]
        n_bins = min(30, max(10, len(mc.gains_db) // 8))
        ax.hist(mc.gains_db, bins=n_bins, color=_ACCENT, alpha=0.8, edgecolor=_DARK, linewidth=0.5)
        ax.axvline(mc.nominal_gain_db, color=_ORANGE, linewidth=1.8, linestyle="--", label="Nominal")
        ax.axvline(mc.gain_mean(), color=_GREEN, linewidth=1.5, linestyle="-", label="Mean")
        _setup_axes(ax, f"Gain Distribution  (N={mc.n_runs})", "Midband Gain (dB)", "Count")
        ax.legend(fontsize=8, facecolor=_PANEL, edgecolor=_LINE, labelcolor=_TEXT)
        ax.text(0.03, 0.97,
                f"μ = {mc.gain_mean():.2f} dB\n"
                f"σ = {mc.gain_std():.2f} dB\n"
                f"Yield ±1 dB = {mc.yield_within_db(1.0)*100:.1f}%",
                transform=ax.transAxes, fontsize=8, color=_TEXT, va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=_PANEL, alpha=0.8))

        # f3dB histogram
        if has_f3:
            ax2 = axes[0][1]
            f3_khz = [f / 1e3 for f in mc.f3dbs_hz]
            ax2.hist(f3_khz, bins=n_bins, color=_GREEN, alpha=0.8, edgecolor=_DARK, linewidth=0.5)
            nom_khz = (mc.nominal_f3db_hz / 1e3) if mc.nominal_f3db_hz else None
            if nom_khz:
                ax2.axvline(nom_khz, color=_ORANGE, linewidth=1.8, linestyle="--", label="Nominal")
            _setup_axes(ax2, "−3 dB Bandwidth Distribution", "f₋₃dB (kHz)", "Count")
            ax2.text(0.03, 0.97,
                     f"μ = {sum(f3_khz)/len(f3_khz):.2g} kHz\n"
                     f"σ = {(sum((f-sum(f3_khz)/len(f3_khz))**2 for f in f3_khz)/len(f3_khz))**0.5:.2g} kHz",
                     transform=ax2.transAxes, fontsize=8, color=_TEXT, va="top",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor=_PANEL, alpha=0.8))
            if nom_khz:
                ax2.legend(fontsize=8, facecolor=_PANEL, edgecolor=_LINE, labelcolor=_TEXT)

        plt.tight_layout()
        b64 = _fig_to_b64(fig)
        return _img_html(b64, "Monte Carlo Distribution")

    def distortion_plot(self, dist: "DistortionResult") -> str:
        """HD2 / HD3 / THD bar chart with IIP3/OIP3 annotation."""
        if not _HAS_MPL or dist.device_type == "none":
            return ""

        labels = ["HD2", "HD3", "THD"]
        pcts = [dist.hd2_pct, dist.hd3_pct, dist.thd_pct]
        dbcs = [dist.hd2_dbc(), dist.hd3_dbc(),
                20 * math.log10(dist.thd_pct / 100.0) if dist.thd_pct > 0 else -200.0]

        fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor=_DARK)

        # % chart
        ax = axes[0]
        colors = ["#ff453a", _ORANGE, _ACCENT]
        bars = ax.bar(labels, pcts, color=colors, edgecolor=_DARK, linewidth=0.5, width=0.5)
        for bar, p in zip(bars, pcts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.04,
                    f"{p:.3f}%", ha="center", va="bottom", fontsize=9, color=_TEXT)
        _setup_axes(ax, f"Distortion  (Vin = {dist.vin_peak*1e3:.0f} mV peak)", "", "(%)")

        # dBc chart
        ax2 = axes[1]
        valid = [(l, d) for l, d in zip(labels, dbcs) if d > -180]
        if valid:
            lbls, dbs = zip(*valid)
            bars2 = ax2.bar(lbls, dbs, color=colors[:len(valid)], edgecolor=_DARK, linewidth=0.5, width=0.5)
            for bar, d in zip(bars2, dbs):
                ax2.text(bar.get_x() + bar.get_width() / 2, d - 2,
                         f"{d:.1f}", ha="center", va="top", fontsize=9, color=_TEXT)
        _setup_axes(ax2, "Distortion (dBc)", "", "dBc")
        ax2.invert_yaxis()

        # Annotate IIP3/OIP3
        ann_parts = []
        if dist.iip3_dbm is not None:
            ann_parts.append(f"IIP3 = {dist.iip3_dbm:.1f} dBm")
        if dist.oip3_dbm is not None:
            ann_parts.append(f"OIP3 = {dist.oip3_dbm:.1f} dBm")
        if dist.p1db_dbm is not None:
            ann_parts.append(f"P1dB = {dist.p1db_dbm:.1f} dBm")
        if ann_parts:
            ax2.text(0.97, 0.03, "\n".join(ann_parts), transform=ax2.transAxes,
                     ha="right", va="bottom", fontsize=8, color=_TEXT,
                     bbox=dict(boxstyle="round,pad=0.3", facecolor=_PANEL, alpha=0.8))

        plt.tight_layout()
        b64 = _fig_to_b64(fig)
        return _img_html(b64, "Harmonic Distortion")

    def nyquist_plot(self, ac: "ACResult") -> str:
        """Nyquist diagram: Im(H) vs Re(H) as ω sweeps 0 → ∞."""
        if not _HAS_MPL:
            return ""
        re_vals, im_vals = ac.nyquist_data()
        if not re_vals:
            return ""

        fig, ax = plt.subplots(figsize=(6, 5.5), facecolor=_DARK)
        _setup_axes(ax, "Nyquist Diagram", "Re(H)", "Im(H)")

        # Main curve with frequency-colored gradient
        import numpy as np
        n = len(re_vals)
        colors_arr = plt.cm.plasma(np.linspace(0, 1, n))
        for i in range(n - 1):
            ax.plot(re_vals[i:i+2], im_vals[i:i+2], color=colors_arr[i], linewidth=1.8)

        # Arrow to show direction
        mid = n // 2
        ax.annotate("", xy=(re_vals[mid + 1], im_vals[mid + 1]),
                    xytext=(re_vals[mid], im_vals[mid]),
                    arrowprops=dict(arrowstyle="->", color=_ACCENT, lw=1.5))

        # Critical point −1+0j
        ax.plot([-1], [0], "x", color="#ff453a", markersize=12, markeredgewidth=2.5,
                zorder=6, label="−1+0j (Nyquist point)")
        ax.axhline(0, color=_MUTED, linewidth=0.6, linestyle="--", alpha=0.5)
        ax.axvline(0, color=_MUTED, linewidth=0.6, linestyle="--", alpha=0.5)
        ax.legend(fontsize=8, facecolor=_PANEL, edgecolor=_LINE, labelcolor=_TEXT, loc="upper right")

        plt.tight_layout()
        b64 = _fig_to_b64(fig)
        return _img_html(b64, "Nyquist Diagram")

    def twoport_plot(self, tp: "TwoPortResult") -> str:
        """S21 (forward gain) and S11 (return loss) vs frequency."""
        if not _HAS_MPL or not tp.frequencies:
            return ""
        freqs = tp.frequencies
        s21 = tp.s21_db()
        s11 = tp.s11_db()

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), facecolor=_DARK)

        ax1 = axes[0]
        ax1.semilogx(freqs, s21, color=_ACCENT, linewidth=2)
        _setup_axes(ax1, f"S₂₁ — Forward Gain  (Z₀={tp.z0:.0f} Ω)", "Frequency (Hz)", "|S₂₁| (dB)")
        ax1.text(0.03, 0.04, f"Peak: {tp.midband_s21_db():.2f} dB",
                 transform=ax1.transAxes, fontsize=8.5, color=_TEXT,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=_PANEL, alpha=0.8))

        ax2 = axes[1]
        ax2.semilogx(freqs, s11, color="#ff453a", linewidth=2)
        _setup_axes(ax2, "S₁₁ — Input Return Loss", "Frequency (Hz)", "|S₁₁| (dB)")
        ax2.axhline(-10, color=_ORANGE, linewidth=1, linestyle="--", alpha=0.7,
                    label="−10 dB target")
        ax2.legend(fontsize=8, facecolor=_PANEL, edgecolor=_LINE, labelcolor=_TEXT)
        ax2.text(0.03, 0.04, f"Min: {tp.midband_s11_db():.2f} dB",
                 transform=ax2.transAxes, fontsize=8.5, color=_TEXT,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=_PANEL, alpha=0.8))

        plt.tight_layout()
        b64 = _fig_to_b64(fig)
        return _img_html(b64, "S-Parameters")

    def smith_chart(self, tp) -> str:
        """Plot S11 on the Smith chart (reflection coefficient plane).

        The Smith chart maps the normalised impedance z = r + jx to the
        complex reflection coefficient Γ = (z−1)/(z+1).  Constant-r and
        constant-x circles are drawn as a reference grid.
        """
        if not _HAS_MPL or tp is None:
            return ""
        try:
            import numpy as np
            fig, ax = plt.subplots(figsize=(6, 6), facecolor=_DARK)
            ax.set_facecolor(_DARK)
            ax.set_aspect("equal")

            # --- Smith chart reference grid (light gray) ---
            theta = np.linspace(0, 2 * np.pi, 400)

            # Outer circle |Γ|=1
            ax.plot(np.cos(theta), np.sin(theta), color=_LINE, linewidth=1.2)
            ax.axhline(0, color=_LINE, linewidth=0.6)

            # Constant-resistance circles: r = 0, 0.5, 1, 2, 5
            for r in (0.0, 0.5, 1.0, 2.0, 5.0):
                cx = r / (r + 1)
                rad = 1 / (r + 1)
                circle = plt.Circle((cx, 0), rad, fill=False,
                                     color=_LINE, linewidth=0.5, alpha=0.45)
                ax.add_patch(circle)
                ax.text(cx + rad * 0.6, 0.02, f"r={r:.1g}", fontsize=6,
                        color=_MUTED, ha="center", alpha=0.7)

            # Constant-reactance arcs: x = ±0.5, ±1, ±2
            for x in (0.5, 1.0, 2.0):
                for sign in (1, -1):
                    cy = sign / x
                    rad = 1 / abs(x)
                    arc = plt.Circle((1, cy), rad, fill=False,
                                      color=_LINE, linewidth=0.5, alpha=0.35)
                    ax.add_patch(arc)

            # --- S11 trajectory ---
            s11_complex = []
            for i in range(len(tp.frequencies)):
                s11, _, _, _ = tp._S(i)[0], None, None, None
                s11 = tp._S(i)[0]
                s11_complex.append(s11)

            re = [s.real for s in s11_complex]
            im = [s.imag for s in s11_complex]
            freqs = tp.frequencies

            # Colour by frequency
            from matplotlib.collections import LineCollection
            points = np.array([re, im]).T.reshape(-1, 1, 2)
            segs = np.concatenate([points[:-1], points[1:]], axis=1)
            lc = LineCollection(segs, cmap="plasma", linewidth=2.5, alpha=0.9)
            lc.set_array(np.log10(np.array(freqs[:-1]) + 1e-9))
            ax.add_collection(lc)

            # Start/end markers
            ax.plot(re[0], im[0], "o", color=_GREEN, markersize=7, zorder=5,
                    label=f"Low f: {_fmt_freq(freqs[0])}")
            ax.plot(re[-1], im[-1], "s", color="#ff453a", markersize=6, zorder=5,
                    label=f"High f: {_fmt_freq(freqs[-1])}")
            ax.plot(0, 0, "+", color=_ORANGE, markersize=12, linewidth=1.5, zorder=4,
                    label="Γ=0 (matched)")

            ax.legend(fontsize=7.5, facecolor=_PANEL, edgecolor=_LINE,
                      labelcolor=_TEXT, loc="upper right")
            ax.set_xlim(-1.15, 1.15)
            ax.set_ylim(-1.15, 1.15)
            _setup_axes(ax, f"Smith Chart  —  S₁₁  (Z₀={tp.z0:.0f} Ω)",
                        "Re(Γ)", "Im(Γ)")
            cbar = fig.colorbar(lc, ax=ax, fraction=0.04, pad=0.02)
            cbar.set_label("log₁₀(f)", color=_TEXT, fontsize=7)
            cbar.ax.tick_params(colors=_TEXT, labelsize=7)

            plt.tight_layout()
            html = _img_html(_fig_to_b64(fig), "Smith Chart")
            plt.close(fig)
            return html
        except Exception:
            return ""

    def power_pie(self, power_mw: dict) -> str:
        """Power dissipation breakdown donut chart."""
        if not _HAS_MPL or not power_mw:
            return ""
        items = sorted(power_mw.items(), key=lambda kv: kv[1], reverse=True)
        labels = [k for k, _ in items]
        sizes = [v for _, v in items]
        total = sum(sizes)
        if total <= 0:
            return ""

        fig, ax = plt.subplots(figsize=(6, 5), facecolor=_DARK)
        ax.set_facecolor(_DARK)
        colors = [_ACCENT, _GREEN, _ORANGE, "#ff453a", "#bf5af2", "#64d2ff",
                  "#ff6961", "#ffb340", "#30d158", "#0a84ff"]
        short_labels = [f"{l}\n{v:.2g} mW\n({v/total*100:.1f}%)" for l, v in items]
        wedges, _ = ax.pie(sizes, labels=short_labels, colors=colors[:len(sizes)],
                            startangle=90, wedgeprops={"linewidth": 0.8, "edgecolor": _DARK},
                            textprops={"color": _TEXT, "fontsize": 7.5},
                            pctdistance=0.8)
        # Donut hole
        hole = plt.Circle((0, 0), 0.40, fc=_DARK)
        ax.add_patch(hole)
        ax.text(0, 0, f"{total:.2g}\nmW", ha="center", va="center",
                color=_TEXT, fontsize=10, fontweight="600")
        ax.set_title(f"DC Power Dissipation  ({total:.3g} mW total)",
                     color=_TEXT, fontsize=10, fontweight="600", pad=12)
        b64 = _fig_to_b64(fig)
        return _img_html(b64, "Power Breakdown")

    def transient_plot_annotated(self, tr: "TransientResult", input_node: str = "vin") -> str:
        """Transient waveform with step-response annotations."""
        if not _HAS_MPL:
            return self.transient_plot(tr, input_node)

        base = self.transient_plot(tr, input_node)
        metrics = tr.step_metrics()
        if not metrics:
            return base

        # Build metrics table as HTML annotation below the image
        rows = []
        if metrics.get("rise_time_s") is not None:
            rt = metrics["rise_time_s"]
            rows.append(("Rise time (10→90%)", _fmtt(rt)))
        if metrics.get("overshoot_pct", 0) > 0.1:
            rows.append(("Overshoot", f"{metrics['overshoot_pct']:.2f}%"))
        if metrics.get("settling_time_s") is not None:
            rows.append(("Settling time (±1%)", _fmtt(metrics["settling_time_s"])))
        if metrics.get("final_value_v") is not None:
            rows.append(("Final value", f"{metrics['final_value_v']:.4g} V"))

        if not rows:
            return base

        tbl_rows = "".join(
            f"<tr><td style='padding:3px 12px;color:#8e8e93'>{k}</td>"
            f"<td style='padding:3px 12px;font-family:monospace;color:#f5f5f7'>{v}</td></tr>"
            for k, v in rows
        )
        tbl = (f"<table style='border-collapse:collapse;font-size:0.88rem;"
               f"background:#2c2c2e;border-radius:10px;margin:8px auto'>"
               f"<tr><th colspan='2' style='padding:6px 12px;color:#f5f5f7;text-align:left;font-size:0.9rem'>"
               f"Step Response Metrics</th></tr>"
               f"{tbl_rows}</table>")
        return base + tbl

    def corners_chart(self, corners) -> str:
        """Horizontal bar chart comparing Fast / Typical / Slow corners."""
        if not corners:
            return ""
        try:
            labels = ["Slow (−3σ)", "Typical", "Fast (+3σ)"]
            gains = [corners.slow_gain_db, corners.typical_gain_db, corners.fast_gain_db]
            colors = ["#ff453a", _ORANGE, _GREEN]

            fig, ax = plt.subplots(figsize=(7, 3.5), facecolor=_BG)
            ax.set_facecolor(_BG)

            bars = ax.barh(labels, gains, color=colors, height=0.5)
            ax.axvline(corners.typical_gain_db, color=_ORANGE,
                       linewidth=1.2, linestyle="--", alpha=0.7)
            for bar, val, color in zip(bars, gains, colors):
                ax.text(val + 0.2, bar.get_y() + bar.get_height() / 2,
                        f"{val:.2f} dB", va="center", ha="left",
                        fontsize=9, color=color, fontweight="bold")

            spread = corners.worst_case_spread_db
            ax.set_title(f"Worst-Case Corner Analysis  (3σ bounds)  —  spread = {spread:.2f} dB",
                         color=_FG, fontsize=10, pad=10)
            ax.set_xlabel("Mid-Band Gain (dB)", color=_MUTED, fontsize=9)
            ax.tick_params(colors=_FG, labelsize=9)
            for spine in ax.spines.values():
                spine.set_edgecolor(_LINE)
            ax.set_facecolor(_BG)

            # f3dB sub-table if available
            if corners.typical_f3db_hz is not None:
                f3_text = (f"f₋₃dB:  Slow = {_fmt_freq(corners.slow_f3db_hz or 0)}"
                           f"  |  Typ = {_fmt_freq(corners.typical_f3db_hz)}"
                           f"  |  Fast = {_fmt_freq(corners.fast_f3db_hz or 0)}")
                ax.text(0.5, -0.22, f3_text, transform=ax.transAxes,
                        ha="center", fontsize=8, color=_MUTED)

            plt.tight_layout()
            html = _img_html(_fig_to_b64(fig), "Corner Analysis")
            plt.close(fig)
            return html
        except Exception:
            return ""

    def temperature_plot(self, temp) -> str:
        """Gain vs temperature with gm(T) overlay."""
        if not temp or not temp.gains_db:
            return ""
        try:
            tc = temp.temperatures_c
            gains = temp.gains_db
            gm_ma = [g * 1e3 for g in temp.gm_values]   # mA/V

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5.5),
                                            facecolor=_BG, sharex=True)
            fig.patch.set_facecolor(_BG)

            ax1.plot(tc, gains, color=_ACCENT, linewidth=2, marker="o",
                     markersize=5, zorder=3)
            ax1.axhline(temp.nominal_gain_db, color=_ORANGE,
                        linewidth=1.2, linestyle="--", label="Nominal (27°C)")
            # Mark cold/hot corners
            ax1.axvline(-40, color=_LINE, linewidth=0.8, linestyle=":", alpha=0.6)
            ax1.axvline(125, color="#ff453a", linewidth=0.8, linestyle=":", alpha=0.6)
            ax1.text(-38, min(gains) + 0.5, "Cold\n-40°C", fontsize=7,
                     color=_MUTED, va="bottom")
            ax1.text(115, min(gains) + 0.5, "Hot\n+125°C", fontsize=7,
                     color="#ff453a", va="bottom")
            _setup_axes(ax1,
                        f"Gain vs Temperature  [{temp.device_type}]",
                        "", "Gain (dB)")
            ax1.legend(fontsize=8, facecolor=_PANEL, edgecolor=_LINE,
                       labelcolor=_TEXT)

            ax2.plot(tc, gm_ma, color=_GREEN, linewidth=2, marker="s",
                     markersize=4, zorder=3)
            ax2.axhline(temp.nominal_gm * 1e3, color=_ORANGE,
                        linewidth=1.2, linestyle="--", alpha=0.7)
            _setup_axes(ax2, "", "Temperature (°C)", "gm (mA/V)")

            # Gain TC annotation
            tc_val = temp.gain_tc_db_per_c() * 1000
            ax1.annotate(f"TC ≈ {tc_val:.2f} mdB/°C",
                         xy=(0.02, 0.08), xycoords="axes fraction",
                         fontsize=8, color=_MUTED,
                         bbox=dict(facecolor=_PANEL, edgecolor=_LINE, boxstyle="round"))

            plt.setp(ax1.get_xticklabels(), visible=False)
            plt.tight_layout()
            html = _img_html(_fig_to_b64(fig), "Temperature Sweep")
            plt.close(fig)
            return html
        except Exception:
            return ""

    def sensitivity_plot(self, sens) -> str:
        """Horizontal bar chart of component sensitivities."""
        if not sens or not sens.sensitivities:
            return ""
        try:
            items = sens.sorted_by_impact()[:10]
            if not items:
                return ""
            names = [k for k, _ in items]
            vals = [v for _, v in items]

            fig, ax = plt.subplots(figsize=(7, max(3, 0.5 * len(names) + 1)))
            fig.patch.set_facecolor(_BG)
            ax.set_facecolor(_BG)

            colors = [_ACCENT if v >= 0 else "#ff453a" for v in vals]
            bars = ax.barh(names, vals, color=colors, height=0.6)
            ax.axvline(0, color=_MUTED, linewidth=0.8)
            for bar, val in zip(bars, vals):
                ax.text(val + 0.01 * (1 if val >= 0 else -1),
                        bar.get_y() + bar.get_height() / 2,
                        f"{val:+.3f}", va="center",
                        ha="left" if val >= 0 else "right",
                        fontsize=8, color=_FG)
            _setup_axes(ax,
                        title="Component Gain Sensitivity",
                        xlabel="S = (ΔGain / Gain) / (ΔComponent / Component)",
                        ylabel="")
            ax.invert_yaxis()
            ax.tick_params(colors=_FG)
            plt.tight_layout()
            html = _img_html(_fig_to_b64(fig), "Sensitivity")
            plt.close(fig)
            return html
        except Exception:
            return ""

    def full_simulation_html(self, bundle) -> str:
        """Render all available simulation results as HTML."""
        parts: list[str] = []
        if bundle.dc is not None:
            chart = self.dc_summary_chart(bundle.dc)
            if chart:
                parts.append(_section("DC Operating Point", chart))
            iv = self.iv_curve(bundle.dc, bundle.topology)
            if iv:
                parts.append(_section("Device I-V Characteristics", iv))
        if getattr(bundle, "power_mw", None):
            pp = self.power_pie(bundle.power_mw)
            if pp:
                parts.append(_section("DC Power Budget", pp))
        if bundle.ac is not None:
            stab = self.stability_annotation(bundle.ac)
            if stab:
                parts.append(stab)
            parts.append(_section("AC Frequency Response (+ Group Delay)", self.bode_plot(bundle.ac)))
        if bundle.transient is not None:
            parts.append(_section("Transient Response", self.transient_plot_annotated(bundle.transient)))
        # Symbolic H(s) — display as a highlighted formula card
        h_sym = getattr(bundle, "H_symbolic", "")
        if h_sym:
            formula_html = (
                f"<div style='background:#1c1c1e;border-radius:12px;padding:20px 28px;"
                f"font-family:monospace;font-size:1.05rem;color:#30d158;margin:8px 0;"
                f"border:1px solid #2c2c2e'>{h_sym}</div>"
            )
            sm = getattr(bundle, "stability_margins", {}) or {}
            pm = sm.get("phase_margin_deg")
            gm_db = sm.get("gain_margin_db")
            gc_hz = sm.get("gain_crossover_hz")
            sm_items = []
            if pm is not None:
                color = "#30d158" if pm > 45 else "#ff9f0a" if pm > 0 else "#ff453a"
                tag = "stable ✓" if pm > 45 else "marginal ⚠" if pm > 0 else "UNSTABLE ✗"
                sm_items.append(f"<span style='color:{color}'><b>Phase Margin:</b> {pm:.1f}° ({tag})</span>")
            if gm_db is not None:
                color = "#30d158" if gm_db > 6 else "#ff9f0a" if gm_db > 0 else "#ff453a"
                sm_items.append(f"<span style='color:{color}'><b>Gain Margin:</b> {gm_db:.1f} dB</span>")
            if gc_hz is not None:
                sm_items.append(f"<span style='color:#8e8e93'><b>Unity-Gain BW:</b> {_fmt_freq(gc_hz)}</span>")
            sm_html = "&nbsp;&nbsp;·&nbsp;&nbsp;".join(sm_items) if sm_items else ""
            sm_div = (f"<div style='margin:8px 0;font-size:0.9rem'>{sm_html}</div>"
                      if sm_html else "")
            parts.append(_section("Transfer Function H(s)", formula_html + sm_div))
        elif getattr(bundle, "stability_margins", None):
            # no symbolic H but we have margins — still show them
            sm = bundle.stability_margins
            pm = sm.get("phase_margin_deg")
            gm_db = sm.get("gain_margin_db")
            if pm is not None or gm_db is not None:
                stab2 = self.stability_annotation(bundle.ac) if bundle.ac else ""
                if stab2 and stab2 not in parts:
                    parts.append(stab2)
        if getattr(bundle, "pz", None) is not None:
            pz_html = self.pz_plot(bundle.pz)
            if pz_html:
                parts.append(_section("Pole-Zero Map", pz_html))
        if bundle.ac is not None:
            ny = self.nyquist_plot(bundle.ac)
            if ny:
                parts.append(_section("Nyquist Diagram", ny))
        if getattr(bundle, "impedance", None) is not None:
            imp_html = self.impedance_plot(bundle.impedance)
            if imp_html:
                parts.append(_section("Input / Output Impedance", imp_html))
        if getattr(bundle, "twoport", None) is not None:
            tp_html = self.twoport_plot(bundle.twoport)
            if tp_html:
                parts.append(_section("S-Parameters (S₂₁, S₁₁)", tp_html))
            smith_html = self.smith_chart(bundle.twoport)
            if smith_html:
                parts.append(_section("Smith Chart (S₁₁ Reflection Coefficient)", smith_html))
        if getattr(bundle, "noise", None) is not None:
            parts.append(_section("Noise Analysis", self.noise_plot(bundle.noise)))
        if getattr(bundle, "distortion", None) is not None:
            dist_html = self.distortion_plot(bundle.distortion)
            if dist_html:
                parts.append(_section("Harmonic Distortion & Linearity", dist_html))
        if getattr(bundle, "temperature", None) is not None:
            temp_html = self.temperature_plot(bundle.temperature)
            if temp_html:
                parts.append(_section("Temperature Analysis (−40°C … +125°C)", temp_html))
        if getattr(bundle, "sensitivity", None) is not None:
            sens_html = self.sensitivity_plot(bundle.sensitivity)
            if sens_html:
                parts.append(_section("Component Gain Sensitivity", sens_html))
        if getattr(bundle, "sweeps", None):
            for sw in bundle.sweeps:
                sp = self.sweep_plot(sw)
                if sp:
                    parts.append(_section(f"Parameter Sweep — {sw.param_name}", sp))
        if getattr(bundle, "corners", None) is not None:
            corner_html = self.corners_chart(bundle.corners)
            if corner_html:
                parts.append(_section("Worst-Case Corner Analysis (Fast / Typical / Slow)", corner_html))
        if getattr(bundle, "monte_carlo", None) is not None:
            mc_html = self.montecarlo_plot(bundle.monte_carlo)
            if mc_html:
                parts.append(_section("Monte Carlo Yield Analysis", mc_html))
        if not parts:
            return "<div class='cm-card'><p class='cm-note'>Run a simulation to see results here.</p></div>"
        return "\n".join(parts)


# --------------------------------------------------------------------------- #
# I-V helpers
# --------------------------------------------------------------------------- #

def _plot_mosfet_iv(ax, op: dict, dev: str) -> None:
    import numpy as np
    vov = op.get("VOV", 0.3)
    vds_op = op.get("VDS", vov + 0.2)
    id_op = op.get("ID", 0.0)
    keff = id_op / (vov ** 2) if vov > 0 and id_op > 0 else 1e-3

    vds_range = max(vds_op * 2, 2.0)
    vds = np.linspace(0, vds_range, 300)
    triode = keff * (2 * vov * vds - vds ** 2)
    sat_mask = vds >= vov
    id_curve = np.where(sat_mask, keff * vov ** 2, triode)

    ax.plot(vds * 1e0, id_curve * 1e3, color=_ACCENT, linewidth=1.8, label=f"V_GS = {op.get('VGS', vov + op.get('VT', 0.5)):.2g}V")
    ax.axvline(vov, color=_LINE, linewidth=1, linestyle="--", alpha=0.6)
    ax.plot([vds_op], [id_op * 1e3], "o", color=_ORANGE, markersize=8, zorder=5, label=f"Q: ({vds_op:.2g}V, {id_op*1e3:.3g}mA)")
    ax.annotate(f"Q\n({vds_op:.2g}V, {id_op*1e3:.3g}mA)", xy=(vds_op, id_op * 1e3),
                xytext=(vds_op + vds_range * 0.08, id_op * 1e3 * 0.7),
                fontsize=7.5, color=_ORANGE)
    ax.set_xlabel("V_DS (V)", fontsize=9)
    ax.set_ylabel("I_D (mA)", fontsize=9)
    ax.set_title(f"{dev} — MOSFET I-V", fontsize=10, color=_TEXT)
    ax.legend(fontsize=7.5, facecolor=_PANEL, edgecolor=_LINE, labelcolor=_TEXT)


def _plot_bjt_iv(ax, op: dict, dev: str) -> None:
    import numpy as np
    ic_op = abs(op.get("IC", 1e-3))
    vce_op = op.get("VCE", 1.0)
    beta = op.get("beta", 100)
    ib = ic_op / beta

    vce = np.linspace(0.2, max(vce_op * 2, 3.0), 200)
    ax.plot(vce, np.full_like(vce, ic_op * 1e3), color=_ACCENT, linewidth=1.8,
            label=f"I_B = {ib*1e6:.2g}μA")
    ax.plot([vce_op], [ic_op * 1e3], "o", color=_ORANGE, markersize=8, zorder=5,
            label=f"Q: ({vce_op:.2g}V, {ic_op*1e3:.3g}mA)")
    ax.set_xlabel("V_CE (V)", fontsize=9)
    ax.set_ylabel("I_C (mA)", fontsize=9)
    ax.set_title(f"{dev} — BJT I-V", fontsize=10, color=_TEXT)
    ax.legend(fontsize=7.5, facecolor=_PANEL, edgecolor=_LINE, labelcolor=_TEXT)


# --------------------------------------------------------------------------- #
# HTML helpers
# --------------------------------------------------------------------------- #

def _img_html(b64: str, alt: str) -> str:
    return (f'<img src="data:image/png;base64,{b64}" alt="{alt}" '
            f'style="width:100%;max-width:820px;border-radius:12px;display:block;margin:0 auto"/>')


def _section(title: str, content: str) -> str:
    return (f'<div style="margin-bottom:20px">'
            f'<h4 style="color:var(--cm-ink);font-size:1rem;font-weight:600;margin:0 0 10px">{title}</h4>'
            f'{content}</div>')


def _fmtt(t: float) -> str:
    if t < 1e-9: return f"{t*1e12:.3g} ps"
    if t < 1e-6: return f"{t*1e9:.3g} ns"
    if t < 1e-3: return f"{t*1e6:.3g} μs"
    if t < 1: return f"{t*1e3:.3g} ms"
    return f"{t:.3g} s"


def _fmt_freq(f: float) -> str:
    if f >= 1e9:
        return f"{f/1e9:.3g} GHz"
    if f >= 1e6:
        return f"{f/1e6:.3g} MHz"
    if f >= 1e3:
        return f"{f/1e3:.3g} kHz"
    return f"{f:.3g} Hz"


def _text_bode_table(ac: "ACResult") -> str:
    freqs, mags, phases = ac.bode_data()
    rows = "".join(
        f"<tr><td>{_fmt_freq(f)}</td><td>{m:.2f}</td><td>{p:.1f}</td></tr>"
        for f, m, p in zip(freqs[::max(1, len(freqs)//20)],
                           mags[::max(1, len(mags)//20)],
                           phases[::max(1, len(phases)//20)])
    )
    return (
        f"<table style='font-size:0.85rem;border-collapse:collapse'>"
        f"<tr><th>Freq</th><th>Gain (dB)</th><th>Phase (°)</th></tr>"
        f"{rows}</table>"
    )

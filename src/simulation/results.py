"""Simulation result bundle for a single circuit analysis run."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .mna import DCResult, ACResult, TransientResult
    from .noise import NoiseResult
    from .sweep import SweepResult
    from .pz import PZResult
    from .impedance import ImpedanceResult
    from .montecarlo import MCResult
    from .distortion import DistortionResult
    from .twoport import TwoPortResult
    from .sensitivity import SensitivityResult
    from .symbolic import build_H_symbolic
    from .temperature import TemperatureSweepResult
    from .corners import CornerResult


@dataclass
class SimulationBundle:
    netlist_spice: str = ""
    topology: str = "unknown"
    dc: "DCResult | None" = None
    ac: "ACResult | None" = None
    transient: "TransientResult | None" = None
    noise: "NoiseResult | None" = None
    sweeps: "list[SweepResult]" = field(default_factory=list)
    pz: "PZResult | None" = None
    impedance: "ImpedanceResult | None" = None
    monte_carlo: "MCResult | None" = None
    distortion: "DistortionResult | None" = None
    twoport: "TwoPortResult | None" = None
    power_mw: dict = field(default_factory=dict)   # element_name → power in mW
    sensitivity: "SensitivityResult | None" = None
    H_symbolic: str = ""            # factored H(s) string, e.g. "H(s) = 1.0 / [(1 + 100μs·s)]"
    stability_margins: dict = field(default_factory=dict)  # PM, GM, crossover freqs
    temperature: "TemperatureSweepResult | None" = None
    corners: "CornerResult | None" = None
    errors: list[str] = field(default_factory=list)
    plots_html: str = ""          # base64 PNGs embedded in HTML
    schematic_svg: str = ""       # SVG for arbitrary netlist
    netlist_annotated: str = ""   # SPICE text with OP annotations

    @property
    def has_results(self) -> bool:
        return self.dc is not None or self.ac is not None or self.transient is not None

    def operating_point_summary(self) -> list[str]:
        if self.dc is None:
            return []
        lines = []
        for node, v in sorted(self.dc.node_voltages.items()):
            if node != "0":
                lines.append(f"V({node}) = {_fmt(v, 'V')}")
        for device, op in self.dc.operating_points.items():
            region = op.get("region", "")
            id_val = op.get("ID", op.get("IC", 0))
            gm_val = op.get("gm", 0)
            ro_val = op.get("ro", 0)
            lines.append(
                f"{device}: {region}, ID={_fmt(id_val,'A')}, "
                f"gm={_fmt(gm_val,'A/V')}, ro={_fmt(ro_val,'Ω')}"
            )
        return lines


def _fmt(v: float, unit: str) -> str:
    if v == 0:
        return f"0 {unit}"
    import math
    if not math.isfinite(v):
        return f"∞ {unit}"
    prefixes = [(1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k"),
                (1, ""), (1e-3, "m"), (1e-6, "μ"), (1e-9, "n"), (1e-12, "p")]
    for scale, pre in prefixes:
        if abs(v) >= scale:
            return f"{v/scale:.4g} {pre}{unit}"
    return f"{v:.4g} {unit}"

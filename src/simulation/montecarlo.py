"""Monte Carlo tolerance analysis.

Runs N simulations with Gaussian-perturbed component values:
  R → R × (1 + N(0, σ_R))    σ_R = 5 %  (1σ = 1-std resistor tolerance)
  C → C × |1 + N(0, σ_C)|    σ_C = 10 %
  L → L × |1 + N(0, σ_L)|    σ_L = 5 %
  G → G × |1 + N(0, σ_G)|    σ_G = 15 %  (gm process variation)

Each run: rebuild MNA, solve DC + AC, record midband gain and f-3dB.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False


@dataclass
class MCResult:
    gains_db: list[float] = field(default_factory=list)
    f3dbs_hz: list[float] = field(default_factory=list)
    n_runs: int = 0
    n_failed: int = 0
    nominal_gain_db: float = 0.0
    nominal_f3db_hz: float | None = None
    tolerances_used: dict[str, float] = field(default_factory=dict)

    def gain_mean(self) -> float:
        return float(np.mean(self.gains_db)) if self.gains_db else 0.0

    def gain_std(self) -> float:
        return float(np.std(self.gains_db)) if self.gains_db else 0.0

    def gain_min(self) -> float:
        return min(self.gains_db) if self.gains_db else 0.0

    def gain_max(self) -> float:
        return max(self.gains_db) if self.gains_db else 0.0

    def f3db_mean(self) -> float:
        return float(np.mean(self.f3dbs_hz)) if self.f3dbs_hz else 0.0

    def f3db_std(self) -> float:
        return float(np.std(self.f3dbs_hz)) if self.f3dbs_hz else 0.0

    def yield_3sigma_gain(self) -> float:
        """Fraction of runs within ±3σ of nominal gain (should be ≈99.7%)."""
        if not self.gains_db or self.gain_std() == 0:
            return 1.0
        mu, sigma = self.gain_mean(), self.gain_std()
        ok = sum(1 for g in self.gains_db if abs(g - mu) <= 3 * sigma)
        return ok / len(self.gains_db)

    def yield_within_db(self, tol_db: float) -> float:
        """Fraction of runs within ±tol_db of the nominal gain."""
        if not self.gains_db:
            return 0.0
        ok = sum(1 for g in self.gains_db if abs(g - self.nominal_gain_db) <= tol_db)
        return ok / len(self.gains_db)


def run_monte_carlo(netlist, frequencies: list[float],
                    input_node: str = "vin", output_node: str = "vout",
                    nominal_ac=None, n_runs: int = 200,
                    tolerances: dict[str, float] | None = None) -> MCResult | None:
    """Run Monte Carlo and return MCResult, or None if numpy unavailable."""
    if not _HAS_NUMPY:
        return None

    from .mna import MNASolver

    nom_gain = nominal_ac.midband_gain_db() if nominal_ac else 0.0
    nom_f3 = nominal_ac.f3db() if nominal_ac else None

    # Default element-type tolerances (fraction, 1σ)
    _defaults = {'R': 0.05, 'C': 0.10, 'L': 0.05, 'G': 0.15}
    tols = tolerances or {}

    gains: list[float] = []
    f3dbs: list[float] = []
    n_failed = 0

    rng = np.random.default_rng(42)   # reproducible seed

    for _ in range(n_runs):
        try:
            nl = _perturb(netlist, tols, _defaults, rng)
            solver = MNASolver(nl)
            dc = solver.solve_dc()
            ac = solver.solve_ac(frequencies, input_node=input_node,
                                 output_node=output_node, dc_result=dc)
            gains.append(ac.midband_gain_db())
            f3 = ac.f3db()
            if f3 is not None:
                f3dbs.append(f3)
        except Exception:
            n_failed += 1

    return MCResult(
        gains_db=gains,
        f3dbs_hz=f3dbs,
        n_runs=n_runs,
        n_failed=n_failed,
        nominal_gain_db=nom_gain,
        nominal_f3db_hz=nom_f3,
        tolerances_used={**_defaults, **tols},
    )


def _perturb(netlist, elem_tols: dict, type_tols: dict, rng):
    """Deep-copy netlist with Gaussian-perturbed element values."""
    nl = copy.deepcopy(netlist)
    for e in nl.elements:
        et = e.element_type
        if et not in ('R', 'C', 'L', 'G') or e.value is None:
            continue
        sigma = elem_tols.get(e.name, type_tols.get(et, 0.0))
        if sigma <= 0:
            continue
        factor = 1.0 + sigma * float(rng.standard_normal())
        if et in ('C', 'L', 'G'):
            factor = abs(factor)      # capacitance/inductance/gm must stay positive
        e.value = e.value * factor
    return nl

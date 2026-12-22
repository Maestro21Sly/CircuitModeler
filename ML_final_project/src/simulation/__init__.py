"""Numerical circuit simulation engine (MNA-based)."""
from .netlist import (
    CircuitModel,
    Netlist,
    NetlistElement,
    NetlistParseError,
    UnsupportedNetlistError,
    parse_spice,
    parse_value,
)
from .mna import MNASolver, UnsupportedAnalysisError
from .extractor import CircuitExtractor
from .plots import SimulationPlotter
from .results import SimulationBundle
from .noise import NoiseAnalyzer, NoiseResult
from .sweep import SweepResult, sweep_parameter, auto_sweep
from .pz import PZResult, extract_poles_zeros
from .impedance import ImpedanceResult, ImpedanceAnalyzer
from .montecarlo import MCResult, run_monte_carlo
from .distortion import DistortionResult, analyze_distortion
from .twoport import TwoPortResult, extract_twoport
from .sensitivity import SensitivityResult, analyze_sensitivity
from .symbolic import build_H_symbolic
from .temperature import TemperatureSweepResult, run_temperature_sweep
from .corners import CornerResult, run_corner_analysis

__all__ = [
    "Netlist", "NetlistElement", "CircuitModel", "parse_value", "parse_spice",
    "NetlistParseError", "UnsupportedNetlistError",
    "MNASolver", "UnsupportedAnalysisError", "CircuitExtractor", "SimulationPlotter", "SimulationBundle",
    "NoiseAnalyzer", "NoiseResult",
    "SweepResult", "sweep_parameter", "auto_sweep",
    "PZResult", "extract_poles_zeros",
    "ImpedanceResult", "ImpedanceAnalyzer",
    "MCResult", "run_monte_carlo",
    "DistortionResult", "analyze_distortion",
    "TwoPortResult", "extract_twoport",
    "SensitivityResult", "analyze_sensitivity",
    "build_H_symbolic",
    "TemperatureSweepResult", "run_temperature_sweep",
    "CornerResult", "run_corner_analysis",
]

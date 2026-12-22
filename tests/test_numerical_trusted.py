"""Small closed-form numerical checks for the supported linear MNA core.

These are trusted analytical vectors, not a replacement for differential validation
against ngspice. The latter is run only when an existing local binary is available.
"""
from __future__ import annotations

import math

import pytest

from src.simulation.mna import MNASolver, UnsupportedAnalysisError
from src.simulation.netlist import parse_spice


def test_dc_resistor_divider_matches_closed_form_solution():
    netlist = parse_spice(
        """.TITLE divider
V1 vin 0 DC 10
R1 vin vout 1k
R2 vout 0 1k
.END
"""
    )
    result = MNASolver(netlist).solve_dc()

    assert result.v("vin") == pytest.approx(10.0, abs=1e-12)
    assert result.v("vout") == pytest.approx(5.0, rel=1e-12)


def test_rc_lowpass_matches_closed_form_at_cutoff():
    resistance = 1_000.0
    capacitance = 1e-6
    cutoff_hz = 1.0 / (2.0 * math.pi * resistance * capacitance)
    netlist = parse_spice(
        """.TITLE RC low pass
V1 vin 0 AC 1
R1 vin vout 1k
C1 vout 0 1u
.END
"""
    )
    result = MNASolver(netlist).solve_ac(
        [cutoff_hz], input_node="vin", output_node="vout"
    )
    point = result.points[0]
    transfer = point.node_voltages["vout"] / point.node_voltages["vin"]

    assert abs(transfer) == pytest.approx(1.0 / math.sqrt(2.0), rel=1e-10)
    assert math.degrees(math.atan2(transfer.imag, transfer.real)) == pytest.approx(
        -45.0, abs=1e-10
    )


def test_dc_inductor_is_explicitly_unsupported_instead_of_treated_as_open():
    netlist = parse_spice(
        """V1 vin 0 DC 1
L1 vin vout 1m
R1 vout 0 1k
.END
"""
    )
    with pytest.raises(UnsupportedAnalysisError, match="DC.*L"):
        MNASolver(netlist).solve_dc()


def test_transient_vcvs_is_explicitly_unsupported_instead_of_ignored():
    netlist = parse_spice(
        """V1 vin 0 PULSE(0 1 0 1n 1n 1u 2u)
E1 vout 0 vin 0 2
R1 vout 0 1k
.END
"""
    )
    with pytest.raises(UnsupportedAnalysisError, match="transient.*E"):
        MNASolver(netlist).solve_transient(5e-6, output_node="vout")


def test_nonlinear_ac_requires_a_dc_operating_point():
    netlist = parse_spice(
        """V1 gate 0 DC 1 AC 1
V2 drain 0 DC 2
.MODEL NM NMOS (VTO=0.4 KP=200u)
M1 drain gate 0 0 NM W=10u L=1u
.END
"""
    )
    with pytest.raises(UnsupportedAnalysisError, match="operating point"):
        MNASolver(netlist).solve_ac([1e3], input_node="gate", output_node="drain")

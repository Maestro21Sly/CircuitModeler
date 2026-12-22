"""Fail-closed tests for the user-supplied flat SPICE subset."""
from __future__ import annotations

import pytest

from src.simulation.netlist import (
    NetlistParseError,
    UnsupportedNetlistError,
    parse_spice,
    parse_value,
)


def test_supported_flat_netlist_preserves_elements_models_and_source_specs():
    netlist = parse_spice(
        """.TITLE supported subset
V1 vin 0 DC 1.2 AC 1 90
R1 vin vout 10k
C1 vout 0 2.2n
G1 vout 0 vin 0 2mS
.MODEL NM NMOS (VTO=0.45 KP=200u LAMBDA=0.02)
M1 vout vin 0 0 NM W=10u L=180n
.MODEL QN NPN (BF=100 IS=1e-14 VAF=80)
Q1 vout vin 0 QN
.END
"""
    )

    assert netlist.title == "supported subset"
    assert [element.element_type for element in netlist.elements] == [
        "V", "R", "C", "G", "M", "Q"
    ]
    assert netlist.elements[0].dc_value == pytest.approx(1.2)
    assert netlist.elements[0].ac_value == pytest.approx(1.0)
    assert netlist.elements[0].phase == pytest.approx(90.0)
    assert netlist.models["NM"].params["VT0"] == pytest.approx(0.45)
    assert netlist.elements[4].params["L"] == pytest.approx(180e-9)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("10k", 10_000.0),
        ("2.2nF", 2.2e-9),
        ("1.5MEGohm", 1.5e6),
        ("2 mA/V", 2e-3),
        ("1e-3", 1e-3),
    ],
)
def test_parse_value_accepts_documented_engineering_units(raw, expected):
    assert parse_value(raw) == pytest.approx(expected)


@pytest.mark.parametrize("raw", ["", "nan", "inf", "10kgarbage", "1.2.3V"])
def test_parse_value_rejects_empty_nonfinite_or_trailing_garbage(raw):
    with pytest.raises(ValueError):
        parse_value(raw)


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("R1 in 0\n.END", "malformed_element"),
        ("R1 in 0 10kgarbage\n.END", "invalid_value"),
        ("R1 in out 1k\n.END", "missing_ground"),
        ("R1 in 0 1k\nR1 in 0 2k\n.END", "duplicate_element"),
        (".TITLE only\n.END", "empty_circuit"),
        ("R1 in 0 1k\n.END\nR2 in 0 2k", "content_after_end"),
    ],
)
def test_malformed_netlists_fail_with_specific_diagnostics(text, code):
    with pytest.raises(NetlistParseError) as caught:
        parse_spice(text)
    assert caught.value.code == code
    assert caught.value.to_dict()["status"] == "invalid"


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("X1 in out child\n.END", "unsupported_element"),
        ("D1 in 0 DDEFAULT\n.END", "unsupported_element"),
        (".SUBCKT child in out\nR1 in out 1k\n.ENDS\n.END", "unsupported_directive"),
        ("V1 in 0 AC 1\nR1 in 0 1k\n.AC DEC 10 1 1MEG\n.END", "unsupported_directive"),
        ("V1 in 0 PWL(0 0 1u 1)\nR1 in 0 1k\n.END", "unsupported_source_function"),
        ("I1 in 0 SIN(0 1m 1k)\nR1 in 0 1k\n.END", "unsupported_transient_current_source"),
        (".MODEL NM NMOS (LEVEL=1)\nM1 d g 0 0 NM\nV1 g 0 1\nR1 d 0 1k\n.END",
         "unsupported_model_parameter"),
    ],
)
def test_unsupported_constructs_fail_instead_of_disappearing(text, code):
    with pytest.raises(UnsupportedNetlistError) as caught:
        parse_spice(text)
    diagnostic = caught.value.to_dict()
    assert diagnostic["status"] == "unsupported"
    assert diagnostic["code"] == code
    assert diagnostic["message"]


def test_diagnostic_includes_the_source_line():
    with pytest.raises(UnsupportedNetlistError) as caught:
        parse_spice("R1 in 0 1k\nXBAD in 0 child\n.END")
    assert caught.value.line_number == 2
    assert caught.value.line == "XBAD in 0 child"
    assert "line 2" in str(caught.value)

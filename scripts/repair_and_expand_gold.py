#!/usr/bin/env python3
"""Repair gold-standard benchmark rows and expand the set with new variants."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
GOLD_PATH = PROJECT_ROOT / "data" / "benchmark" / "gold" / "gold_v1.jsonl"
TXT_PATH = GOLD_PATH.with_suffix(".txt")


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def write_pretty_dump(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            if index:
                handle.write("\n\n")
            handle.write(json.dumps(row, indent=2, ensure_ascii=True))
            handle.write("\n")


def is_variant(row: dict[str, Any]) -> bool:
    return "_var_" in row["id"] or "variant" in row["source_problem_label"].lower()


def normalize_variant_metadata(row: dict[str, Any], parent_label: str) -> None:
    row["global_device_data_used"] = (
        f"Use the same device/model assumptions as Problem {parent_label}, together with "
        "the parameter changes stated explicitly in this variant."
    )


def repair_specific_rows(rows_by_id: dict[str, dict[str, Any]]) -> None:
    q001 = rows_by_id["q001"]
    q001["clean_question_text"] = (
        "For an intrinsic NMOS common-source amplifier biased so that the device remains "
        "in the constant-current region, calculate the transition frequency for the "
        "following cases: (a) W/L = 50/2 and I_D = 1 uA, (b) W/L = 50/2 and I_D = 100 uA, "
        "(c) W/L = 50/2 and I_D = 10 mA, and (d) W/L = 25/2 and I_D = 100 uA."
    )
    q001["requested_outputs"] = [
        "transition_frequency_for_each_case",
        "cross_case_transition_frequency_comparison",
    ]
    q001["known_parameters"] = {
        "cases": [
            {"W_over_L": "50/2", "I_D": "1 uA"},
            {"W_over_L": "50/2", "I_D": "100 uA"},
            {"W_over_L": "50/2", "I_D": "10 mA"},
            {"W_over_L": "25/2", "I_D": "100 uA"},
        ]
    }
    q001["required_symbolic_elements"] = [
        "transition_frequency_relation",
        "gm_from_bias_current_and_device_geometry",
        "gate_capacitance_scaling_with_width_and_length",
    ]
    q001["notes"] = (
        "Manual gold benchmark for transition-frequency scaling in an intrinsic NMOS "
        "common-source stage across geometry and bias-current sweeps."
    )

    bjt_bias = rows_by_id["bjt_bias_circuits_11_1"]
    bjt_bias["requested_outputs"] = [
        "designed_bias_resistors",
        "collector_current_with_shifted_V_BE",
        "collector_current_with_shifted_beta",
        "bias_stability_comparison",
    ]
    bjt_bias["known_parameters"] = {
        "VCC": "5 V",
        "RC": "1 kOhm",
        "RE_in_circuit_c": "2 kOhm",
        "RB1_in_circuits_a_and_c": "20 kOhm",
        "nominal_V_BE_on": "0.6 V",
        "nominal_beta_F": "100",
        "comparison_case_1": {"V_BE_on": "0.7 V", "beta_F": "100"},
        "comparison_case_2": {"V_BE_on": "0.6 V", "beta_F": "75"},
    }
    bjt_bias["required_symbolic_elements"] = [
        "BJT_DC_bias_equations",
        "divider_bias_Thevenin_equivalent",
        "emitter_degeneration_stabilization",
    ]

    mos_current_source = rows_by_id["mos_current_source_sizing_syn_32"]
    mos_current_source["requested_outputs"] = [
        "reference_current",
        "transistor_widths",
        "reference_resistor",
        "compliance_voltages",
        "output_resistances",
    ]
    mos_current_source["known_parameters"] = {
        "target_output_currents": ["50 uA", "100 uA", "200 uA"]
    }
    mos_current_source["required_symbolic_elements"] = [
        "diode_connected_MOS_reference",
        "current_mirror_ratio_relation",
        "compliance_voltage_condition",
        "small_signal_output_resistance",
    ]

    inverter = rows_by_id["cmos_inverter_e5_9"]
    inverter["requested_outputs"][0] = "input_output_bias_points_for_max_device_current"
    for variant_id in ["cmos_inverter_e5_9_var_a", "cmos_inverter_e5_9_var_b"]:
        if variant_id in rows_by_id:
            rows_by_id[variant_id]["requested_outputs"][0] = (
                "input_output_bias_points_for_max_device_current"
            )


def build_variant(
    parent: dict[str, Any],
    *,
    variant_id: str,
    source_problem_label: str,
    clean_question_text: str,
    parameter_summary: str,
    known_parameter_updates: dict[str, Any],
) -> dict[str, Any]:
    row = copy.deepcopy(parent)
    row["id"] = variant_id
    row["source_problem_label"] = source_problem_label
    row["clean_question_text"] = clean_question_text
    row["circuit_description"] = (
        f"{parent['circuit_description']} Variant parameters: {parameter_summary}."
    )
    normalize_variant_metadata(row, parent["source_problem_label"])
    updated_known = copy.deepcopy(parent["known_parameters"])
    updated_known.update(known_parameter_updates)
    row["known_parameters"] = updated_known
    row["notes"] = (
        f"{parent['notes']} Parameter-varied gold benchmark version. Derived from "
        f"{parent['id']} with parameter changes: {parameter_summary}."
    ).strip()
    return row


def make_new_variants(rows_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    specs = [
        {
            "parent_id": "mos_param_10_1",
            "variant_id": "mos_param_10_1_var_d",
            "source_problem_label": "10.1_variant_D",
            "clean_question_text": (
                "Redo Problem 10.1 for the same long-channel nMOS device model, but use "
                "oxide thickness t_o = 40 nm, oxide permittivity epsilon_o = 3 x 10^-13 F/cm, "
                "channel length L = 0.8 um, electron mobility mu_e = 900 cm^2/(V*s), "
                "overdrive voltage (V_GS - V_T) = 1.5 V, and drain current I_D = 0.8 mA. "
                "(a) Determine K. (b) Determine the required width W. (c) Determine g_m at "
                "this bias point and compare it to a BJT carrying 0.8 mA. "
                "(d) Redesign the MOSFET so that g_m = 25 mS at I_D = 0.8 mA, then find the "
                "required K, W, and overdrive voltage."
            ),
            "parameter_summary": (
                "t_o = 40 nm, L = 0.8 um, mu_e = 900 cm^2/(V*s), V_OV = 1.5 V, "
                "I_D = 0.8 mA, target g_m = 25 mS"
            ),
            "known_parameter_updates": {
                "t_o": "40 nm",
                "L": "0.8 um",
                "mu_e": "900 cm^2/(V*s)",
                "V_OV": "1.5 V",
                "I_D": "0.8 mA",
                "target_g_m": "25 mS",
            },
        },
        {
            "parent_id": "mos_param_10_1",
            "variant_id": "mos_param_10_1_var_e",
            "source_problem_label": "10.1_variant_E",
            "clean_question_text": (
                "Redo Problem 10.1 for the same long-channel nMOS device model, but now use "
                "oxide thickness t_o = 60 nm, oxide permittivity epsilon_o = 3 x 10^-13 F/cm, "
                "channel length L = 1.2 um, electron mobility mu_e = 1400 cm^2/(V*s), "
                "overdrive voltage (V_GS - V_T) = 2.5 V, and drain current I_D = 1.5 mA. "
                "(a) Determine K. (b) Determine the required width W. (c) Determine g_m at "
                "this bias point and compare it to a BJT carrying 1.5 mA. "
                "(d) Redesign the MOSFET so that g_m = 55 mS at I_D = 1.5 mA, then find the "
                "required K, W, and overdrive voltage."
            ),
            "parameter_summary": (
                "t_o = 60 nm, L = 1.2 um, mu_e = 1400 cm^2/(V*s), V_OV = 2.5 V, "
                "I_D = 1.5 mA, target g_m = 55 mS"
            ),
            "known_parameter_updates": {
                "t_o": "60 nm",
                "L": "1.2 um",
                "mu_e": "1400 cm^2/(V*s)",
                "V_OV": "2.5 V",
                "I_D": "1.5 mA",
                "target_g_m": "55 mS",
            },
        },
        {
            "parent_id": "nmos_cs_e8_8",
            "variant_id": "nmos_cs_e8_8_var_c",
            "source_problem_label": "E8.8_variant_C",
            "clean_question_text": (
                "Redo Problem E8.8 for the same NMOS common-source amplifier, but use top and "
                "bottom supplies of +3 V and -3 V, W/L = 24/3, V_Tn = 0.9 V, "
                "mu_n*C_ox = 60 uA/V^2, lambda_n = 0 V^-1, a 12 kOhm load resistor to ground, "
                "and a 2 kOhm source resistance at the input. Choose R_D and V_BIAS so that "
                "I_D = 400 uA when v_OUT = +0.2 V, then find R_in and R_out."
            ),
            "parameter_summary": (
                "supplies = +/-3 V, W/L = 24/3, V_Tn = 0.9 V, mu_n*C_ox = 60 uA/V^2, "
                "load = 12 kOhm, gate series resistor = 2 kOhm, target I_D = 400 uA, "
                "target v_OUT = +0.2 V"
            ),
            "known_parameter_updates": {
                "W_over_L": "24/3",
                "V_Tn": "0.9 V",
                "mu_n_Cox": "60 uA/V^2",
                "supply_top": "+3 V",
                "supply_bottom": "-3 V",
                "load_resistor": "12 kOhm",
                "gate_series_resistor": "2 kOhm",
                "target_I_D": "400 uA",
                "target_v_OUT": "+0.2 V",
            },
        },
        {
            "parent_id": "nmos_cs_e8_8",
            "variant_id": "nmos_cs_e8_8_var_d",
            "source_problem_label": "E8.8_variant_D",
            "clean_question_text": (
                "Redo Problem E8.8 for the same NMOS common-source amplifier, but use top and "
                "bottom supplies of +2 V and -2 V, W/L = 36/3, V_Tn = 1.1 V, "
                "mu_n*C_ox = 45 uA/V^2, lambda_n = 0 V^-1, an 8 kOhm load resistor to ground, "
                "and a 500 Ohm source resistance at the input. Choose R_D and V_BIAS so that "
                "I_D = 300 uA when v_OUT = -0.1 V, then find R_in and R_out."
            ),
            "parameter_summary": (
                "supplies = +/-2 V, W/L = 36/3, V_Tn = 1.1 V, mu_n*C_ox = 45 uA/V^2, "
                "load = 8 kOhm, gate series resistor = 500 Ohm, target I_D = 300 uA, "
                "target v_OUT = -0.1 V"
            ),
            "known_parameter_updates": {
                "W_over_L": "36/3",
                "V_Tn": "1.1 V",
                "mu_n_Cox": "45 uA/V^2",
                "supply_top": "+2 V",
                "supply_bottom": "-2 V",
                "load_resistor": "8 kOhm",
                "gate_series_resistor": "500 Ohm",
                "target_I_D": "300 uA",
                "target_v_OUT": "-0.1 V",
            },
        },
        {
            "parent_id": "nmos_cs_current_source_e8_12",
            "variant_id": "nmos_cs_current_source_e8_12_var_c",
            "source_problem_label": "E8.12_variant_C",
            "clean_question_text": (
                "Redo Problem E8.12 for the same NMOS common-source stage with current-source "
                "supply load, but use W/L = 60/5, V_Tn = 0.9 V, mu_n*C_ox = 55 uA/V^2, "
                "lambda_n = 0.025 V^-1, a 6 kOhm load to ground, an 8 kOhm source resistance, "
                "and I_SUP = 120 uA. Choose V_BIAS so that v_OUT = +0.1 V, then determine "
                "R_in, R_out, overall voltage gain, and overall transconductance i_OUT / v_s."
            ),
            "parameter_summary": (
                "W/L = 60/5, V_Tn = 0.9 V, mu_n*C_ox = 55 uA/V^2, lambda_n = 0.025 V^-1, "
                "load = 6 kOhm, gate series resistor = 8 kOhm, I_SUP = 120 uA, "
                "target v_OUT = +0.1 V"
            ),
            "known_parameter_updates": {
                "W_over_L": "60/5",
                "V_Tn": "0.9 V",
                "mu_n_Cox": "55 uA/V^2",
                "lambda_n": "0.025 V^-1",
                "load_resistor": "6 kOhm",
                "gate_series_resistor": "8 kOhm",
                "I_SUP": "120 uA",
                "target_v_OUT": "+0.1 V",
            },
        },
        {
            "parent_id": "nmos_cs_current_source_e8_12",
            "variant_id": "nmos_cs_current_source_e8_12_var_d",
            "source_problem_label": "E8.12_variant_D",
            "clean_question_text": (
                "Redo Problem E8.12 for the same NMOS common-source stage with current-source "
                "supply load, but use W/L = 40/4, V_Tn = 1.1 V, mu_n*C_ox = 45 uA/V^2, "
                "lambda_n = 0.04 V^-1, a 4 kOhm load to ground, a 15 kOhm source resistance, "
                "and I_SUP = 80 uA. Choose V_BIAS so that v_OUT = -0.2 V, then determine "
                "R_in, R_out, overall voltage gain, and overall transconductance i_OUT / v_s."
            ),
            "parameter_summary": (
                "W/L = 40/4, V_Tn = 1.1 V, mu_n*C_ox = 45 uA/V^2, lambda_n = 0.04 V^-1, "
                "load = 4 kOhm, gate series resistor = 15 kOhm, I_SUP = 80 uA, "
                "target v_OUT = -0.2 V"
            ),
            "known_parameter_updates": {
                "W_over_L": "40/4",
                "V_Tn": "1.1 V",
                "mu_n_Cox": "45 uA/V^2",
                "lambda_n": "0.04 V^-1",
                "load_resistor": "4 kOhm",
                "gate_series_resistor": "15 kOhm",
                "I_SUP": "80 uA",
                "target_v_OUT": "-0.2 V",
            },
        },
        {
            "parent_id": "cmos_inverter_e5_9",
            "variant_id": "cmos_inverter_e5_9_var_c",
            "source_problem_label": "E5.9_variant_C",
            "clean_question_text": (
                "Redo Problem E5.9 for the same CMOS inverter, but use "
                "(W/L)_n = (W/L)_p = 8/2. Determine the input and output voltages that "
                "maximize the NMOS and PMOS drain currents, resize the PMOS if needed to equalize "
                "the peak pull-up and pull-down currents, find V_M with channel-length modulation "
                "neglected for that part, draw the small-signal model at V_IN = V_M, and determine "
                "the overall g_m, voltage gain, logic thresholds, and noise margins."
            ),
            "parameter_summary": "(W/L)_n = 8/2 and (W/L)_p = 8/2",
            "known_parameter_updates": {
                "W_over_L_n": "8/2",
                "W_over_L_p": "8/2",
            },
        },
        {
            "parent_id": "cmos_inverter_e5_9",
            "variant_id": "cmos_inverter_e5_9_var_d",
            "source_problem_label": "E5.9_variant_D",
            "clean_question_text": (
                "Redo Problem E5.9 for the same CMOS inverter, but use "
                "(W/L)_n = (W/L)_p = 10/2. Determine the input and output voltages that "
                "maximize the NMOS and PMOS drain currents, resize the PMOS if needed to equalize "
                "the peak pull-up and pull-down currents, find V_M with channel-length modulation "
                "neglected for that part, draw the small-signal model at V_IN = V_M, and determine "
                "the overall g_m, voltage gain, logic thresholds, and noise margins."
            ),
            "parameter_summary": "(W/L)_n = 10/2 and (W/L)_p = 10/2",
            "known_parameter_updates": {
                "W_over_L_n": "10/2",
                "W_over_L_p": "10/2",
            },
        },
        {
            "parent_id": "logic_chain_bjt_mos_15_10",
            "variant_id": "logic_chain_bjt_mos_15_10_var_c",
            "source_problem_label": "15.10_variant_C",
            "clean_question_text": (
                "Redo Problem 15.10 for the same BJT and nMOS two-stage logic chain, but use "
                "V_DD = 5 V, collector/drain load resistors of 4 kOhm, base resistors "
                "R_B = 12 kOhm in the BJT version, beta_F = 75, V_BE,on = 0.65 V, "
                "V_CE,sat = 0.2 V, and for the MOS version use V_T = 1.2 V and "
                "K = 0.5 mA/V^2. Determine the node voltages when v_IN = 0 V, estimate the "
                "largest v_IN that preserves those logic states, find the largest allowable R_B "
                "for BJT saturation, compute power dissipation in the stated BJT case, and then "
                "analyze the MOS off-range, Q2 operating region, and v_OUT when Q1 is off."
            ),
            "parameter_summary": (
                "V_DD = 5 V, load resistors = 4 kOhm, R_B = 12 kOhm, beta_F = 75, "
                "V_BE,on = 0.65 V, MOS V_T = 1.2 V, MOS K = 0.5 mA/V^2"
            ),
            "known_parameter_updates": {
                "V_DD": "5 V",
                "collector_or_drain_loads": "4 kOhm",
                "R_B": "12 kOhm in stated cases",
                "BJT_beta": "75",
                "V_BE_on": "0.65 V",
                "MOS_V_T": "1.2 V",
                "MOS_K": "0.5 mA/V^2",
            },
        },
        {
            "parent_id": "logic_chain_bjt_mos_15_10",
            "variant_id": "logic_chain_bjt_mos_15_10_var_d",
            "source_problem_label": "15.10_variant_D",
            "clean_question_text": (
                "Redo Problem 15.10 for the same BJT and nMOS two-stage logic chain, but use "
                "V_DD = 7 V, collector/drain load resistors of 6 kOhm, base resistors "
                "R_B = 18 kOhm in the BJT version, beta_F = 40, V_BE,on = 0.6 V, "
                "V_CE,sat = 0.15 V, and for the MOS version use V_T = 1.8 V and "
                "K = 0.35 mA/V^2. Determine the node voltages when v_IN = 0 V, estimate the "
                "largest v_IN that preserves those logic states, find the largest allowable R_B "
                "for BJT saturation, compute power dissipation in the stated BJT case, and then "
                "analyze the MOS off-range, Q2 operating region, and v_OUT when Q1 is off."
            ),
            "parameter_summary": (
                "V_DD = 7 V, load resistors = 6 kOhm, R_B = 18 kOhm, beta_F = 40, "
                "V_CE,sat = 0.15 V, MOS V_T = 1.8 V, MOS K = 0.35 mA/V^2"
            ),
            "known_parameter_updates": {
                "V_DD": "7 V",
                "collector_or_drain_loads": "6 kOhm",
                "R_B": "18 kOhm in stated cases",
                "BJT_beta": "40",
                "V_CE_sat": "0.15 V",
                "MOS_V_T": "1.8 V",
                "MOS_K": "0.35 mA/V^2",
            },
        },
        {
            "parent_id": "bjt_diffpair_e11_4",
            "variant_id": "bjt_diffpair_e11_4_var_d",
            "source_problem_label": "E11.4_variant_D",
            "clean_question_text": (
                "Redo Problem E11.4 for the same matched BJT differential pair, but with "
                "collector supply +3 V, tail supply -3 V, and tail-source output resistance "
                "r_ob = 20 V / I_BIAS. Choose R_C so the quiescent collector voltages are 0 V, "
                "then determine a_dm, a_cm, and CMRR for I_BIAS = 150 uA and I_BIAS = 600 uA."
            ),
            "parameter_summary": (
                "collector supply = +3 V, tail supply = -3 V, r_ob = 20 V / I_BIAS, "
                "I_BIAS cases = 150 uA and 600 uA"
            ),
            "known_parameter_updates": {
                "collector_supply": "+3 V",
                "tail_supply": "-3 V",
                "r_ob": "20 V / I_BIAS",
                "I_BIAS_cases": ["150 uA", "600 uA"],
            },
        },
        {
            "parent_id": "bjt_diffpair_e11_4",
            "variant_id": "bjt_diffpair_e11_4_var_e",
            "source_problem_label": "E11.4_variant_E",
            "clean_question_text": (
                "Redo Problem E11.4 for the same matched BJT differential pair, but with "
                "collector supply +2 V, tail supply -2 V, and tail-source output resistance "
                "r_ob = 30 V / I_BIAS. Choose R_C so the quiescent collector voltages are 0 V, "
                "then determine a_dm, a_cm, and CMRR for I_BIAS = 80 uA and I_BIAS = 400 uA."
            ),
            "parameter_summary": (
                "collector supply = +2 V, tail supply = -2 V, r_ob = 30 V / I_BIAS, "
                "I_BIAS cases = 80 uA and 400 uA"
            ),
            "known_parameter_updates": {
                "collector_supply": "+2 V",
                "tail_supply": "-2 V",
                "r_ob": "30 V / I_BIAS",
                "I_BIAS_cases": ["80 uA", "400 uA"],
            },
        },
        {
            "parent_id": "bjt_common_collector_e10_10",
            "variant_id": "bjt_common_collector_e10_10_var_c",
            "source_problem_label": "E10.10_variant_C",
            "clean_question_text": (
                "Redo Problem E10.10 for the same common-collector amplifier, but use a "
                "150 uA current source from the emitter node to V-, still with r_oc -> infinity. "
                "Determine the low-frequency voltage gain and the 3-dB angular frequency for "
                "(a) R_S = 2 kOhm and R_L = 750 Ohm, (b) R_S = 8 kOhm and R_L = 1.5 kOhm, and "
                "(c) R_S = 20 kOhm and R_L = 3 kOhm."
            ),
            "parameter_summary": (
                "tail current source = 150 uA, cases: (R_S = 2 kOhm, R_L = 750 Ohm), "
                "(R_S = 8 kOhm, R_L = 1.5 kOhm), (R_S = 20 kOhm, R_L = 3 kOhm)"
            ),
            "known_parameter_updates": {
                "tail_current_source": "150 uA",
                "cases": [
                    {"R_S": "2 kOhm", "R_L": "750 Ohm"},
                    {"R_S": "8 kOhm", "R_L": "1.5 kOhm"},
                    {"R_S": "20 kOhm", "R_L": "3 kOhm"},
                ],
            },
        },
        {
            "parent_id": "bjt_common_collector_e10_10",
            "variant_id": "bjt_common_collector_e10_10_var_d",
            "source_problem_label": "E10.10_variant_D",
            "clean_question_text": (
                "Redo Problem E10.10 for the same common-collector amplifier, but use an "
                "80 uA current source from the emitter node to V-, still with r_oc -> infinity. "
                "Determine the low-frequency voltage gain and the 3-dB angular frequency for "
                "(a) R_S = 500 Ohm and R_L = 200 Ohm, (b) R_S = 5 kOhm and R_L = 500 Ohm, and "
                "(c) R_S = 15 kOhm and R_L = 2 kOhm."
            ),
            "parameter_summary": (
                "tail current source = 80 uA, cases: (R_S = 500 Ohm, R_L = 200 Ohm), "
                "(R_S = 5 kOhm, R_L = 500 Ohm), (R_S = 15 kOhm, R_L = 2 kOhm)"
            ),
            "known_parameter_updates": {
                "tail_current_source": "80 uA",
                "cases": [
                    {"R_S": "500 Ohm", "R_L": "200 Ohm"},
                    {"R_S": "5 kOhm", "R_L": "500 Ohm"},
                    {"R_S": "15 kOhm", "R_L": "2 kOhm"},
                ],
            },
        },
        {
            "parent_id": "bjt_two_stage_ce_ce_p9_9",
            "variant_id": "bjt_two_stage_ce_ce_p9_9_var_c",
            "source_problem_label": "P9.9_variant_C",
            "clean_question_text": (
                "Redo Problem P9.9 for the same two-stage CE-CE BJT amplifier, but with "
                "supplies of +3 V and -3 V, I_SUP1 = 80 uA with r_oc1 = 1.2 MOhm, "
                "I_SUP2 = 200 uA with r_oc2 = 300 kOhm, and evaluate the loaded overall gain "
                "for R_S = 20 kOhm and R_L = 8 kOhm. Draw the small-signal model, find R_in, "
                "R_out, intrinsic gain, and the loaded overall gain."
            ),
            "parameter_summary": (
                "supplies = +/-3 V, I_SUP1 = 80 uA, r_oc1 = 1.2 MOhm, I_SUP2 = 200 uA, "
                "r_oc2 = 300 kOhm, loaded-gain case R_S = 20 kOhm and R_L = 8 kOhm"
            ),
            "known_parameter_updates": {
                "supply_top": "+3 V",
                "supply_bottom": "-3 V",
                "I_SUP1": "80 uA",
                "r_oc1": "1.2 MOhm",
                "I_SUP2": "200 uA",
                "r_oc2": "300 kOhm",
                "gain_case": {"R_S": "20 kOhm", "R_L": "8 kOhm"},
            },
        },
        {
            "parent_id": "bjt_two_stage_ce_ce_p9_9",
            "variant_id": "bjt_two_stage_ce_ce_p9_9_var_d",
            "source_problem_label": "P9.9_variant_D",
            "clean_question_text": (
                "Redo Problem P9.9 for the same two-stage CE-CE BJT amplifier, but with "
                "supplies of +2 V and -2 V, I_SUP1 = 120 uA with r_oc1 = 800 kOhm, "
                "I_SUP2 = 300 uA with r_oc2 = 200 kOhm, and evaluate the loaded overall gain "
                "for R_S = 15 kOhm and R_L = 6 kOhm. Draw the small-signal model, find R_in, "
                "R_out, intrinsic gain, and the loaded overall gain."
            ),
            "parameter_summary": (
                "supplies = +/-2 V, I_SUP1 = 120 uA, r_oc1 = 800 kOhm, I_SUP2 = 300 uA, "
                "r_oc2 = 200 kOhm, loaded-gain case R_S = 15 kOhm and R_L = 6 kOhm"
            ),
            "known_parameter_updates": {
                "supply_top": "+2 V",
                "supply_bottom": "-2 V",
                "I_SUP1": "120 uA",
                "r_oc1": "800 kOhm",
                "I_SUP2": "300 uA",
                "r_oc2": "200 kOhm",
                "gain_case": {"R_S": "15 kOhm", "R_L": "6 kOhm"},
            },
        },
        {
            "parent_id": "cmos_inverter_kn_kp_sweep",
            "variant_id": "cmos_inverter_kn_kp_sweep_var_c",
            "source_problem_label": "homework_cmos_inverter_ratio_variant_C",
            "clean_question_text": (
                "Redo the CMOS inverter K_P/K_N sweep problem, but with V_DD = 4.5 V, "
                "K_N = 60 uA/V^2, V_TN = 0.9 V, and V_TP = -0.9 V. Sketch V_OUT versus V_IN "
                "for K_P = 60, 120, 240, and 360 uA/V^2, drawing accurate curves in the same "
                "transfer-curve regions as the original problem, and then recommend the best "
                "K_P/K_N ratio for noise margin."
            ),
            "parameter_summary": (
                "V_DD = 4.5 V, K_N = 60 uA/V^2, K_P values = 60/120/240/360 uA/V^2, "
                "V_TN = 0.9 V, V_TP = -0.9 V"
            ),
            "known_parameter_updates": {
                "V_DD": "4.5 V",
                "K_N": "60 uA/V^2",
                "K_P_values": ["60", "120", "240", "360 uA/V^2"],
                "V_TN": "0.9 V",
                "V_TP": "-0.9 V",
            },
        },
        {
            "parent_id": "cmos_inverter_kn_kp_sweep",
            "variant_id": "cmos_inverter_kn_kp_sweep_var_d",
            "source_problem_label": "homework_cmos_inverter_ratio_variant_D",
            "clean_question_text": (
                "Redo the CMOS inverter K_P/K_N sweep problem, but with V_DD = 6 V, "
                "K_N = 40 uA/V^2, V_TN = 1.2 V, and V_TP = -1.2 V. Sketch V_OUT versus V_IN "
                "for K_P = 40, 80, 160, and 320 uA/V^2, drawing accurate curves in the same "
                "transfer-curve regions as the original problem, and then recommend the best "
                "K_P/K_N ratio for noise margin."
            ),
            "parameter_summary": (
                "V_DD = 6 V, K_N = 40 uA/V^2, K_P values = 40/80/160/320 uA/V^2, "
                "V_TN = 1.2 V, V_TP = -1.2 V"
            ),
            "known_parameter_updates": {
                "V_DD": "6 V",
                "K_N": "40 uA/V^2",
                "K_P_values": ["40", "80", "160", "320 uA/V^2"],
                "V_TN": "1.2 V",
                "V_TP": "-1.2 V",
            },
        },
        {
            "parent_id": "nmos_inverter_current_pullup_e5_7",
            "variant_id": "nmos_inverter_current_pullup_e5_7_var_c",
            "source_problem_label": "E5.7_variant_C",
            "clean_question_text": (
                "Redo Problem E5.7 for the same NMOS inverter with current-source pull-up, but "
                "use V_DD = 4.5 V and (W/L)_n = (W/L)_p = 8/2. Use the same simplified "
                "hand-calculation method, neglect channel-length modulation in parts (a) and (b), "
                "choose V_B so that V_MIN = 0.4 V, then find V_M, the small-signal gain at V_M, "
                "the logic thresholds, and the noise margins."
            ),
            "parameter_summary": (
                "V_DD = 4.5 V, (W/L)_n = (W/L)_p = 8/2, constraint V_MIN = 0.4 V"
            ),
            "known_parameter_updates": {
                "V_DD": "4.5 V",
                "W_over_L_n": "8/2",
                "W_over_L_p": "8/2",
                "constraint_V_MIN": "0.4 V",
            },
        },
        {
            "parent_id": "nmos_inverter_current_pullup_e5_7",
            "variant_id": "nmos_inverter_current_pullup_e5_7_var_d",
            "source_problem_label": "E5.7_variant_D",
            "clean_question_text": (
                "Redo Problem E5.7 for the same NMOS inverter with current-source pull-up, but "
                "use V_DD = 6 V and (W/L)_n = (W/L)_p = 10/2. Use the same simplified "
                "hand-calculation method, neglect channel-length modulation in parts (a) and (b), "
                "choose V_B so that V_MIN = 0.7 V, then find V_M, the small-signal gain at V_M, "
                "the logic thresholds, and the noise margins."
            ),
            "parameter_summary": (
                "V_DD = 6 V, (W/L)_n = (W/L)_p = 10/2, constraint V_MIN = 0.7 V"
            ),
            "known_parameter_updates": {
                "V_DD": "6 V",
                "W_over_L_n": "10/2",
                "W_over_L_p": "10/2",
                "constraint_V_MIN": "0.7 V",
            },
        },
        {
            "parent_id": "q001",
            "variant_id": "q001_var_c",
            "source_problem_label": "manual_q001_variant_C",
            "clean_question_text": (
                "For an intrinsic NMOS common-source amplifier biased so that the device "
                "operates in the constant-current region, determine the transition frequency "
                "for these cases: (a) W/L = 80/2 and I_D = 5 uA, (b) W/L = 80/2 and "
                "I_D = 250 uA, (c) W/L = 80/2 and I_D = 8 mA, and (d) W/L = 40/2 and "
                "I_D = 250 uA."
            ),
            "parameter_summary": (
                "cases changed to (80/2, 5 uA), (80/2, 250 uA), (80/2, 8 mA), and "
                "(40/2, 250 uA)"
            ),
            "known_parameter_updates": {
                "cases": [
                    {"W_over_L": "80/2", "I_D": "5 uA"},
                    {"W_over_L": "80/2", "I_D": "250 uA"},
                    {"W_over_L": "80/2", "I_D": "8 mA"},
                    {"W_over_L": "40/2", "I_D": "250 uA"},
                ]
            },
        },
        {
            "parent_id": "q001",
            "variant_id": "q001_var_d",
            "source_problem_label": "manual_q001_variant_D",
            "clean_question_text": (
                "For an intrinsic NMOS common-source amplifier biased so that the device "
                "operates in the constant-current region, determine the transition frequency "
                "for these cases: (a) W/L = 30/1.5 and I_D = 2 uA, (b) W/L = 30/1.5 and "
                "I_D = 150 uA, (c) W/L = 30/1.5 and I_D = 3 mA, and (d) W/L = 15/1.5 and "
                "I_D = 150 uA."
            ),
            "parameter_summary": (
                "cases changed to (30/1.5, 2 uA), (30/1.5, 150 uA), (30/1.5, 3 mA), and "
                "(15/1.5, 150 uA)"
            ),
            "known_parameter_updates": {
                "cases": [
                    {"W_over_L": "30/1.5", "I_D": "2 uA"},
                    {"W_over_L": "30/1.5", "I_D": "150 uA"},
                    {"W_over_L": "30/1.5", "I_D": "3 mA"},
                    {"W_over_L": "15/1.5", "I_D": "150 uA"},
                ]
            },
        },
        {
            "parent_id": "q001",
            "variant_id": "q001_var_e",
            "source_problem_label": "manual_q001_variant_E",
            "clean_question_text": (
                "For an intrinsic NMOS common-source amplifier biased so that the device "
                "operates in the constant-current region, determine the transition frequency "
                "for these cases: (a) W/L = 100/2 and I_D = 10 uA, (b) W/L = 100/2 and "
                "I_D = 500 uA, (c) W/L = 100/2 and I_D = 6 mA, and (d) W/L = 50/2 and "
                "I_D = 500 uA."
            ),
            "parameter_summary": (
                "cases changed to (100/2, 10 uA), (100/2, 500 uA), (100/2, 6 mA), and "
                "(50/2, 500 uA)"
            ),
            "known_parameter_updates": {
                "cases": [
                    {"W_over_L": "100/2", "I_D": "10 uA"},
                    {"W_over_L": "100/2", "I_D": "500 uA"},
                    {"W_over_L": "100/2", "I_D": "6 mA"},
                    {"W_over_L": "50/2", "I_D": "500 uA"},
                ]
            },
        },
    ]

    new_rows: list[dict[str, Any]] = []
    for spec in specs:
        if spec["variant_id"] in rows_by_id:
            raise ValueError(f"Variant already exists: {spec['variant_id']}")
        parent = rows_by_id[spec["parent_id"]]
        new_rows.append(
            build_variant(
                parent,
                variant_id=spec["variant_id"],
                source_problem_label=spec["source_problem_label"],
                clean_question_text=spec["clean_question_text"],
                parameter_summary=spec["parameter_summary"],
                known_parameter_updates=spec["known_parameter_updates"],
            )
        )
    return new_rows


def main() -> None:
    rows = load_rows(GOLD_PATH)
    rows_by_id = {row["id"]: row for row in rows}

    repair_specific_rows(rows_by_id)

    for row in rows:
        if is_variant(row):
            parent_id = row["id"].split("_var_")[0]
            parent = rows_by_id.get(parent_id)
            parent_label = parent["source_problem_label"] if parent else "the parent problem"
            normalize_variant_metadata(row, parent_label)

    new_rows = make_new_variants(rows_by_id)
    rows.extend(new_rows)

    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate IDs detected after repair/expansion.")

    write_jsonl(GOLD_PATH, rows)
    write_pretty_dump(TXT_PATH, rows)
    print(f"Wrote {len(rows)} gold rows to {GOLD_PATH}")


if __name__ == "__main__":
    main()

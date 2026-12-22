#!/usr/bin/env python3
"""Normalize the gold benchmark set into a single consistent JSONL schema.

This script performs three tasks:
1. Converts every non-reference row in the mixed gold file into the expected
   benchmark schema.
2. Moves embedded reference rows into a dedicated reference artifact.
3. Generates 23 additional parameter-varied benchmark problems derived from
   existing gold examples.
"""

from __future__ import annotations

import json
import re
import shutil
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
GOLD_PATH = ROOT / "data" / "benchmark" / "gold" / "gold_v1.jsonl"
GOLD_TXT_PATH = ROOT / "data" / "benchmark" / "gold" / "gold_v1.txt"
ARCHIVE_DIR = ROOT / "data" / "benchmark" / "archive"
REFERENCE_EXPORT_PATH = ROOT / "data" / "benchmark" / "reference" / "gold_extracted_reference_rows.jsonl"

EXPECTED_KEYS = [
    "id",
    "source_problem_label",
    "clean_question_text",
    "circuit_description",
    "global_device_data_used",
    "device_family",
    "topology",
    "analysis_type",
    "requested_outputs",
    "known_parameters",
    "assumptions",
    "required_symbolic_elements",
    "solve_subparts_needed",
    "notes",
]


@dataclass(frozen=True)
class VariantSpec:
    base_id: str
    new_id: str
    source_problem_label: str
    parameter_summary: str
    question_text: str
    known_parameter_updates: dict[str, Any]
    note_suffix: str


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def archive_file(path: Path, suffix: str) -> None:
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    archived = ARCHIVE_DIR / f"{path.stem}_{suffix}{path.suffix}"
    if not archived.exists():
        shutil.copy2(path, archived)


def is_reference_row(row: dict[str, Any]) -> bool:
    return "reference_id" in row or row.get("type") == "global_device_data_sheet"


def is_full_problem_row(row: dict[str, Any]) -> bool:
    return "clean_question_text" in row and "circuit_description" in row


def ensure_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def slugify_output(task: str) -> str:
    cleaned = task.strip()
    cleaned = re.sub(r"^[A-Z][a-z]+(?:\s+the|\s+an|\s+a)?\s+", "", cleaned)
    cleaned = cleaned.replace("(", " ").replace(")", " ")
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", cleaned.lower()).strip("_")
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned[:80] if cleaned else "derived_output"


def infer_device_family(row: dict[str, Any]) -> list[str]:
    text = " ".join(
        str(value)
        for value in [
            row.get("id", ""),
            row.get("topology", ""),
            row.get("problem_type", ""),
            row.get("description", ""),
            row.get("clean_question_text", ""),
            row.get("question_text", ""),
        ]
    ).lower()

    families: list[str] = []
    if "moscap" in text or "mos capacitor" in text:
        families.append("MOSCAP")
    if "cmos" in text:
        families.extend(["MOSFET", "CMOS"])
    if "bimos" in text or "hybrid" in text:
        families.extend(["BJT", "MOSFET"])
    if any(token in text for token in ["bjt", "npn", "pnp", "emitter", "collector", "base", "darlington"]):
        families.append("BJT")
    if any(token in text for token in ["mos", "nmos", "pmos", "gate", "source follower", "current mirror"]):
        families.append("MOSFET")

    deduped: list[str] = []
    for family in families:
        if family not in deduped:
            deduped.append(family)
    return deduped or ["unspecified"]


def infer_analysis_type(row: dict[str, Any], families: list[str]) -> list[str]:
    text = " ".join(
        str(value)
        for value in [
            row.get("problem_type", ""),
            row.get("description", ""),
            " ".join(row.get("tasks", [])),
            " ".join(row.get("solve_subparts_needed", [])),
            " ".join(row.get("analysis_type", [])) if isinstance(row.get("analysis_type"), list) else row.get("analysis_type", ""),
        ]
    ).lower()

    analysis: list[str] = []
    if any(token in text for token in ["electrostatics", "flat-band", "threshold voltage", "sheet charge", "capacitance-voltage"]):
        analysis.append("device_electrostatics")
    if any(token in text for token in ["quiescent", "bias", "dc", "operating point", "tail current", "sizing", "select"]):
        analysis.append("large_signal_bias")
    if any(token in text for token in ["small-signal", "mid-band", "midband", "incremental", "rout", "rin", "gain", "hybrid-pi"]):
        analysis.append("small_signal")
    if any(token in text for token in ["differential", "a_dm", "single-ended differential"]):
        analysis.append("small_signal_differential_mode")
    if any(token in text for token in ["common-mode", "cmrr", "a_cm"]):
        analysis.append("small_signal_common_mode")
    if any(token in text for token in ["transfer characteristic", "switching point", "noise margin", "v_oh", "v_ol", "v_il", "v_ih"]):
        analysis.append("large_signal_transfer_characteristic")
    if any(token in text for token in ["frequency", "3-db", "pole", "miller", "capacitances", "transition frequency"]):
        analysis.append("frequency_response")
    if any(token in text for token in ["saturation", "cutoff", "operating region", "forward active"]):
        analysis.append("operating_region_analysis")
    if any(token in text for token in ["current mirror", "mirror", "compliance"]):
        analysis.append("current_mirror_analysis")
    if any(token in text for token in ["design", "select", "choose", "optimum", "sizing"]):
        analysis.append("design_sizing")

    if "MOSCAP" in families and "device_electrostatics" not in analysis:
        analysis.append("device_electrostatics")

    deduped: list[str] = []
    for item in analysis:
        if item not in deduped:
            deduped.append(item)
    return deduped or ["unspecified"]


def infer_assumptions(families: list[str], analysis_type: list[str], row: dict[str, Any]) -> list[str]:
    assumptions: list[str] = []
    text = str(row.get("description", "")).lower()

    if "MOSCAP" in families:
        assumptions.append("quasi-static MOS capacitor electrostatics")
    if "MOSFET" in families and any(item in analysis_type for item in ["large_signal_bias", "small_signal", "current_mirror_analysis"]):
        assumptions.append("long-channel square-law MOS model unless otherwise specified")
    if "BJT" in families and any(item in analysis_type for item in ["large_signal_bias", "small_signal", "small_signal_differential_mode", "small_signal_common_mode"]):
        assumptions.append("BJT large-signal or hybrid-pi model is used as appropriate")
    if "small_signal" in analysis_type or "small_signal_differential_mode" in analysis_type or "small_signal_common_mode" in analysis_type:
        assumptions.append("small-signal linearization about the stated bias point")
    if "frequency_response" in analysis_type:
        assumptions.append("single-pole or chapter-standard capacitance approximations where applicable")
    if "operating_region_analysis" in analysis_type and "mos" in text:
        assumptions.append("region checks are performed with the stated MOS threshold and saturation conditions")

    deduped: list[str] = []
    for item in assumptions:
        if item not in deduped:
            deduped.append(item)
    return deduped


def infer_symbolic_elements(families: list[str], analysis_type: list[str], row: dict[str, Any]) -> list[str]:
    elements: list[str] = []
    text = " ".join([row.get("topology", ""), row.get("problem_type", ""), row.get("description", "")]).lower()

    if "MOSCAP" in families:
        elements.extend([
            "oxide_capacitance_relation",
            "surface_potential_relation",
            "depletion_charge_relation",
        ])
    if "MOSFET" in families and any(item.startswith("small_signal") or item == "small_signal" for item in analysis_type):
        elements.extend(["MOS_small_signal_model", "gm_vgs_controlled_source", "r_o_if_finite"])
    if "BJT" in families and any(item.startswith("small_signal") or item == "small_signal" for item in analysis_type):
        elements.extend(["BJT_hybrid_pi_model", "gm_vpi_controlled_source", "r_pi", "r_o_if_finite"])
    if "large_signal_transfer_characteristic" in analysis_type or "operating_region_analysis" in analysis_type:
        elements.append("piecewise_region_equations")
    if "small_signal_differential_mode" in analysis_type:
        elements.append("differential_half_circuit_or_equivalent")
    if "small_signal_common_mode" in analysis_type:
        elements.append("common_mode_equivalent_model")
    if "current_mirror" in text:
        elements.append("current_mirror_ratio_relation")
    if "cascode" in text:
        elements.append("stacked_device_headroom_constraints")

    deduped: list[str] = []
    for item in elements:
        if item not in deduped:
            deduped.append(item)
    return deduped


def make_global_device_data_text(row: dict[str, Any]) -> str:
    ref_ids = ensure_list(row.get("reference_device_data_ids"))
    if ref_ids:
        return "Use the following reference device data entries when needed: " + ", ".join(ref_ids) + "."
    if row.get("global_device_data_used"):
        return str(row["global_device_data_used"])
    return "Use only the parameters explicitly stated in the problem text or in the referenced class example."


def normalize_q001(row: dict[str, Any]) -> dict[str, Any]:
    device_family = ensure_list(row.get("device_family"))
    return {
        "id": row["id"],
        "source_problem_label": row.get("source_problem_label", "manual_q001"),
        "clean_question_text": row["question_text"].strip(),
        "circuit_description": "Intrinsic NMOS common-source amplifier operating in saturation, analyzed across multiple W/L and drain-current cases to compare transition frequency behavior.",
        "global_device_data_used": "Use only the intrinsic common-source MOS relations implied by the prompt and any chapter-default capacitance assumptions already adopted for the course.",
        "device_family": device_family or ["MOSFET"],
        "topology": row.get("topology", "common_source"),
        "analysis_type": ensure_list(row.get("analysis_type")) or ["frequency_response", "small_signal"],
        "requested_outputs": ensure_list(row.get("requested_outputs")),
        "known_parameters": row.get("known_parameters", {}),
        "assumptions": ensure_list(row.get("assumptions")),
        "required_symbolic_elements": ensure_list(row.get("required_symbolic_elements")),
        "solve_subparts_needed": [
            "identify the transition-frequency expression for a common-source MOS stage",
            "compute the bias-dependent transconductance for each stated operating point",
            "relate device dimensions and drain current to the relevant capacitances",
            "compare the resulting transition frequencies across the four cases",
        ],
        "notes": row.get("notes", ""),
    }


def normalize_partial_problem(row: dict[str, Any]) -> dict[str, Any]:
    families = infer_device_family(row)
    analysis_type = infer_analysis_type(row, families)
    tasks = ensure_list(row.get("tasks"))
    question_text = (
        f"{row['description']} Determine the following: "
        + "; ".join(task.rstrip(".") for task in tasks)
        + "."
    )
    notes = (
        f"Normalized from a partial gold scaffold. "
        f"Original problem_type={row.get('problem_type', 'unknown')}."
    )
    ref_ids = ensure_list(row.get("reference_device_data_ids"))
    if ref_ids:
        notes += f" Reference rows: {', '.join(ref_ids)}."

    normalized = {
        "id": row["id"],
        "source_problem_label": row.get("source_problem_label", ""),
        "clean_question_text": question_text,
        "circuit_description": row["description"],
        "global_device_data_used": make_global_device_data_text(row),
        "device_family": families,
        "topology": row.get("topology", "unspecified"),
        "analysis_type": analysis_type,
        "requested_outputs": [slugify_output(task) for task in tasks],
        "known_parameters": {},
        "assumptions": infer_assumptions(families, analysis_type, row),
        "required_symbolic_elements": infer_symbolic_elements(families, analysis_type, row),
        "solve_subparts_needed": ensure_list(row.get("solve_subparts_needed")),
        "notes": notes,
    }
    return normalized


def normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    if is_full_problem_row(row):
        normalized = {key: deepcopy(row.get(key)) for key in EXPECTED_KEYS}
        normalized["device_family"] = ensure_list(normalized.get("device_family"))
        normalized["analysis_type"] = ensure_list(normalized.get("analysis_type"))
        normalized["requested_outputs"] = ensure_list(normalized.get("requested_outputs"))
        normalized["assumptions"] = ensure_list(normalized.get("assumptions"))
        normalized["required_symbolic_elements"] = ensure_list(normalized.get("required_symbolic_elements"))
        normalized["solve_subparts_needed"] = ensure_list(normalized.get("solve_subparts_needed"))
        normalized["known_parameters"] = normalized.get("known_parameters") or {}
        normalized["notes"] = normalized.get("notes") or ""
        return normalized
    if "question_text" in row:
        return normalize_q001(row)
    return normalize_partial_problem(row)


def make_variant(base: dict[str, Any], spec: VariantSpec) -> dict[str, Any]:
    variant = deepcopy(base)
    variant["id"] = spec.new_id
    variant["source_problem_label"] = spec.source_problem_label
    variant["clean_question_text"] = spec.question_text
    variant["known_parameters"] = deepcopy(base.get("known_parameters", {}))
    variant["known_parameters"].update(spec.known_parameter_updates)
    variant["notes"] = (base.get("notes", "") + " " + spec.note_suffix).strip()
    variant["notes"] += f" Derived from {spec.base_id} with parameter changes: {spec.parameter_summary}."
    variant["circuit_description"] = (
        base["circuit_description"].rstrip(".")
        + f". Variant parameters: {spec.parameter_summary}."
    )
    return variant


def build_variant_specs() -> list[VariantSpec]:
    return [
        VariantSpec(
            "mos_param_10_1",
            "mos_param_10_1_var_a",
            "10.1_variant_A",
            "t_o = 40 nm, mu_e = 900 cm^2/(V*s), L = 0.8 um, V_OV = 1.5 V, I_D = 0.8 mA, target g_m = 35 mS",
            "Consider the same single long-channel nMOS device study as Problem 10.1, but now use t_o = 40 nm, epsilon_o = 3 x 10^-13 F/cm, L = 0.8 um, mu_e = 900 cm^2/(V*s), and bias the device so that (V_GS - V_T) = 1.5 V with v_DS > 1.5 V. (a) If the desired drain current is I_D = 0.8 mA, determine K. (b) Determine the required width W. (c) Determine g_m at this bias point and compare it to a bipolar transistor carrying I_C = 0.8 mA. (d) Redesign the device so that g_m = 35 mS at I_D = 0.8 mA, and determine the required K, W, and overdrive voltage.",
            {"t_o": "40 nm", "L": "0.8 um", "mu_e": "900 cm^2/(V*s)", "V_OV": "1.5 V", "I_D": "0.8 mA", "target_g_m": "35 mS"},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "mos_param_10_1",
            "mos_param_10_1_var_b",
            "10.1_variant_B",
            "t_o = 60 nm, mu_e = 1400 cm^2/(V*s), L = 1.2 um, V_OV = 2.5 V, I_D = 1.2 mA, target g_m = 45 mS",
            "Repeat the Problem 10.1 MOS parameter-extraction exercise for an n-channel MOSFET with t_o = 60 nm, epsilon_o = 3 x 10^-13 F/cm, L = 1.2 um, mu_e = 1400 cm^2/(V*s), and operating bias (V_GS - V_T) = 2.5 V with v_DS > 2.5 V. Use I_D = 1.2 mA in parts (a) through (c), then redesign the transistor so that g_m = 45 mS at I_D = 1.2 mA in part (d). Find K, W, g_m, and the redesigned overdrive voltage.",
            {"t_o": "60 nm", "L": "1.2 um", "mu_e": "1400 cm^2/(V*s)", "V_OV": "2.5 V", "I_D": "1.2 mA", "target_g_m": "45 mS"},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "mos_param_10_1",
            "mos_param_10_1_var_c",
            "10.1_variant_C",
            "t_o = 45 nm, mu_e = 1100 cm^2/(V*s), L = 1.0 um, V_OV = 1.8 V, I_D = 0.6 mA, target g_m = 28 mS",
            "Work the same nMOS device-analysis problem as Problem 10.1, but with t_o = 45 nm, epsilon_o = 3 x 10^-13 F/cm, L = 1.0 um, mu_e = 1100 cm^2/(V*s), and a saturation-region bias defined by (V_GS - V_T) = 1.8 V and v_DS > 1.8 V. Let I_D = 0.6 mA for the original operating point. Determine K, W, and g_m, then redesign the transistor for g_m = 28 mS at I_D = 0.6 mA and find the new K, W, and overdrive voltage.",
            {"t_o": "45 nm", "L": "1.0 um", "mu_e": "1100 cm^2/(V*s)", "V_OV": "1.8 V", "I_D": "0.6 mA", "target_g_m": "28 mS"},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "nmos_cs_e8_8",
            "nmos_cs_e8_8_var_a",
            "E8.8_variant_A",
            "W/L = 24/3, V_Tn = 0.9 V, mu_n*C_ox = 60 uA/V^2, lambda_n = 0.02 V^-1, load resistor = 12 kOhm, gate series resistor = 2 kOhm, target I_D = 400 uA, target v_OUT = 0.5 V",
            "Consider the same NMOS common-source amplifier topology as Problem E8.8, but now use W/L = 24/3, V_Tn = 0.9 V, mu_n*C_ox = 60 uA/V^2, lambda_n = 0.02 V^-1, a 12 kOhm load resistor from v_OUT to ground, and a 2 kOhm source resistance driving the gate. Find R_D and V_BIAS such that I_D = 400 uA when v_OUT = 0.5 V. Then calculate the small-signal parameters R_in and R_out.",
            {"W_over_L": "24/3", "V_Tn": "0.9 V", "mu_n_Cox": "60 uA/V^2", "lambda_n": "0.02 V^-1", "load_resistor": "12 kOhm", "gate_series_resistor": "2 kOhm", "target_I_D": "400 uA", "target_v_OUT": "0.5 V"},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "nmos_cs_e8_8",
            "nmos_cs_e8_8_var_b",
            "E8.8_variant_B",
            "W/L = 36/3, V_Tn = 1.1 V, mu_n*C_ox = 45 uA/V^2, lambda_n = 0.01 V^-1, load resistor = 8 kOhm, gate series resistor = 500 Ohm, target I_D = 650 uA, target v_OUT = -0.25 V",
            "Use the Problem E8.8 NMOS common-source amplifier again, but change the device and network values to W/L = 36/3, V_Tn = 1.1 V, mu_n*C_ox = 45 uA/V^2, lambda_n = 0.01 V^-1, an 8 kOhm load resistor to ground, and a 500 Ohm gate source resistance. Determine R_D and V_BIAS so that I_D = 650 uA when v_OUT = -0.25 V, and then find R_in and R_out.",
            {"W_over_L": "36/3", "V_Tn": "1.1 V", "mu_n_Cox": "45 uA/V^2", "lambda_n": "0.01 V^-1", "load_resistor": "8 kOhm", "gate_series_resistor": "500 Ohm", "target_I_D": "650 uA", "target_v_OUT": "-0.25 V"},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "nmos_cs_current_source_e8_12",
            "nmos_cs_current_source_e8_12_var_a",
            "E8.12_variant_A",
            "W/L = 40/5, lambda_n = 0.04 V^-1, load resistor = 4 kOhm, gate series resistor = 8 kOhm, I_SUP = 120 uA, target v_OUT = 0.3 V",
            "Use the same NMOS common-source amplifier with current-source load as Problem E8.12, but now set W/L = 40/5, V_Tn = 1 V, mu_n*C_ox = 50 uA/V^2, lambda_n = 0.04 V^-1, the resistor from v_OUT to ground to 4 kOhm, and the gate series resistance to 8 kOhm. Find V_BIAS such that v_OUT = 0.3 V when I_SUP = 120 uA, then calculate R_in, R_out, overall voltage gain, and overall transconductance i_OUT / v_s.",
            {"W_over_L": "40/5", "lambda_n": "0.04 V^-1", "load_resistor": "4 kOhm", "gate_series_resistor": "8 kOhm", "I_SUP": "120 uA", "target_v_OUT": "0.3 V"},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "nmos_cs_current_source_e8_12",
            "nmos_cs_current_source_e8_12_var_b",
            "E8.12_variant_B",
            "W/L = 60/5, V_Tn = 0.9 V, mu_n*C_ox = 55 uA/V^2, lambda_n = 0.025 V^-1, load resistor = 6 kOhm, gate series resistor = 12 kOhm, I_SUP = 80 uA, target v_OUT = -0.2 V",
            "Repeat Problem E8.12 for the same current-source-loaded NMOS common-source stage, but with W/L = 60/5, V_Tn = 0.9 V, mu_n*C_ox = 55 uA/V^2, lambda_n = 0.025 V^-1, a 6 kOhm resistor from output to ground, and a 12 kOhm gate source resistance. Determine V_BIAS such that v_OUT = -0.2 V when I_SUP = 80 uA. Then compute R_in, R_out, the overall voltage gain, and i_OUT / v_s.",
            {"W_over_L": "60/5", "V_Tn": "0.9 V", "mu_n_Cox": "55 uA/V^2", "lambda_n": "0.025 V^-1", "load_resistor": "6 kOhm", "gate_series_resistor": "12 kOhm", "I_SUP": "80 uA", "target_v_OUT": "-0.2 V"},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "cmos_inverter_e5_9",
            "cmos_inverter_e5_9_var_a",
            "E5.9_variant_A",
            "(W/L)_n = 8/2, (W/L)_p = 10/2",
            "Consider the same CMOS inverter study as Problem E5.9, but now use transistor dimensions (W/L)_n = 8/2 and (W/L)_p = 10/2 while keeping the same device-model assumptions. Determine the input-output conditions that maximize the NMOS and PMOS currents, resize the PMOS for equal peak current if needed, identify the region of operation when V_OUT = V_IN, draw the small-signal model at the switching point, and determine the overall g_m, voltage gain, thresholds, and noise margins.",
            {"W_over_L_n": "8/2", "W_over_L_p": "10/2"},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "cmos_inverter_e5_9",
            "cmos_inverter_e5_9_var_b",
            "E5.9_variant_B",
            "(W/L)_n = 4/2, (W/L)_p = 12/2",
            "Redo Problem E5.9 for a CMOS inverter with (W/L)_n = 4/2 and (W/L)_p = 12/2. As before, determine the input and output voltages that maximize NMOS and PMOS current, find the PMOS sizing for equal peak current if needed, determine the region of operation and switching voltage V_M when V_OUT = V_IN, draw the small-signal model at V_M, and compute the overall g_m, gain, and logic thresholds.",
            {"W_over_L_n": "4/2", "W_over_L_p": "12/2"},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "logic_chain_bjt_mos_15_10",
            "logic_chain_bjt_mos_15_10_var_a",
            "15.10_variant_A",
            "V_DD = 5 V, load resistors = 4.7 kOhm, base resistors = 12 kOhm, beta_F = 75, MOS V_T = 1.2 V, MOS K = 0.5 mA/V^2",
            "Consider the same two-stage logic chain of Problem 15.10, but now use +5 V supplies, 4.7 kOhm collector/drain load resistors, 12 kOhm base resistors in the BJT version, beta_F = 75, V_BE,on = 0.65 V, and V_CE,sat = 0.2 V. For the MOS version, use V_T = 1.2 V and K = 0.5 mA/V^2. Determine the requested BJT node voltages, input threshold estimate, maximum base resistor, and power dissipation, then determine the MOS off-range, operating region, and v_OUT when Q1 is off.",
            {"V_DD": "5 V", "collector_or_drain_loads": "4.7 kOhm", "R_B": "12 kOhm", "BJT_beta": "75", "V_BE_on": "0.65 V", "MOS_V_T": "1.2 V", "MOS_K": "0.5 mA/V^2"},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "logic_chain_bjt_mos_15_10",
            "logic_chain_bjt_mos_15_10_var_b",
            "15.10_variant_B",
            "V_DD = 7 V, load resistors = 6.8 kOhm, base resistors = 18 kOhm, beta_F = 60, MOS V_T = 1.7 V, MOS K = 0.3 mA/V^2",
            "Repeat Problem 15.10 for the same BJT and enhancement-mode MOS logic chains, but with +7 V supplies, 6.8 kOhm collector/drain load resistors, 18 kOhm base resistors, beta_F = 60, V_BE,on = 0.6 V, V_CE,sat = 0.2 V, MOS V_T = 1.7 V, and MOS K = 0.3 mA/V^2. Recompute the BJT logic-level voltages and resistor constraint, then determine the input range for MOS cutoff and the output condition when the first MOS device is off.",
            {"V_DD": "7 V", "collector_or_drain_loads": "6.8 kOhm", "R_B": "18 kOhm", "BJT_beta": "60", "MOS_V_T": "1.7 V", "MOS_K": "0.3 mA/V^2"},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "bjt_diffpair_e11_4",
            "bjt_diffpair_e11_4_var_a",
            "E11.4_variant_A",
            "collector supply = +3 V, tail supply = -3 V, r_ob = 20 V / I_BIAS, I_BIAS cases = 150 uA and 600 uA",
            "Use the same matched BJT differential pair of Problem E11.4, but with collector supply +3 V, tail supply -3 V, and tail-source small-signal resistance r_ob = 20 V / I_BIAS. Choose R_C so that v_o1 = v_o2 = 0 V at zero differential input, then determine a_dm, a_cm, and CMRR for I_BIAS = 150 uA and I_BIAS = 600 uA.",
            {"collector_supply": "+3 V", "tail_supply": "-3 V", "r_ob": "20 V / I_BIAS", "I_BIAS_cases": ["150 uA", "600 uA"]},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "bjt_diffpair_e11_4",
            "bjt_diffpair_e11_4_var_b",
            "E11.4_variant_B",
            "collector supply = +2 V, tail supply = -2 V, r_ob = 30 V / I_BIAS, I_BIAS cases = 80 uA and 300 uA",
            "Redo Problem E11.4 for the same differential pair topology, but with collector supply +2 V, tail supply -2 V, and r_ob = 30 V / I_BIAS. Choose R_C to center the outputs at 0 V when v_i1 = v_i2 = 0, and then compute the differential gain, common-mode gain, and CMRR for I_BIAS = 80 uA and I_BIAS = 300 uA.",
            {"collector_supply": "+2 V", "tail_supply": "-2 V", "r_ob": "30 V / I_BIAS", "I_BIAS_cases": ["80 uA", "300 uA"]},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "bjt_common_collector_e10_10",
            "bjt_common_collector_e10_10_var_a",
            "E10.10_variant_A",
            "tail current source = 150 uA; cases: (R_S, R_L) = (2 kOhm, 750 Ohm), (8 kOhm, 1.5 kOhm), (4 kOhm, 300 Ohm)",
            "Consider the same common-collector amplifier of Problem E10.10, but with a 150 uA current source loading the emitter/output node. Assume V_BIAS is adjusted so that v_OUT = 0 V at the operating point. Determine the low-frequency voltage gain and 3-dB angular frequency for (a) R_S = 2 kOhm and R_L = 750 Ohm, (b) R_S = 8 kOhm and R_L = 1.5 kOhm, and (c) R_S = 4 kOhm and R_L = 300 Ohm.",
            {"tail_current_source": "150 uA", "cases": [{"R_S": "2 kOhm", "R_L": "750 Ohm"}, {"R_S": "8 kOhm", "R_L": "1.5 kOhm"}, {"R_S": "4 kOhm", "R_L": "300 Ohm"}]},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "bjt_common_collector_e10_10",
            "bjt_common_collector_e10_10_var_b",
            "E10.10_variant_B",
            "tail current source = 80 uA; cases: (R_S, R_L) = (500 Ohm, 400 Ohm), (6 kOhm, 900 Ohm), (12 kOhm, 2 kOhm)",
            "Repeat Problem E10.10 for the same emitter follower topology, but now use an 80 uA current-source load at the emitter. Find the low-frequency gain and 3-dB angular frequency for (a) R_S = 500 Ohm and R_L = 400 Ohm, (b) R_S = 6 kOhm and R_L = 900 Ohm, and (c) R_S = 12 kOhm and R_L = 2 kOhm.",
            {"tail_current_source": "80 uA", "cases": [{"R_S": "500 Ohm", "R_L": "400 Ohm"}, {"R_S": "6 kOhm", "R_L": "900 Ohm"}, {"R_S": "12 kOhm", "R_L": "2 kOhm"}]},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "bjt_two_stage_ce_ce_p9_9",
            "bjt_two_stage_ce_ce_p9_9_var_a",
            "P9.9_variant_A",
            "I_SUP1 = 120 uA, r_oc1 = 800 kOhm, I_SUP2 = 300 uA, r_oc2 = 300 kOhm, R_S = 20 kOhm, R_L = 8 kOhm",
            "Use the same two-stage CE-CE BJT amplifier topology as Problem P9.9, but change the current-source load parameters to I_SUP1 = 120 uA with r_oc1 = 800 kOhm and I_SUP2 = 300 uA with r_oc2 = 300 kOhm. Keep the other transistor data unchanged. Draw the small-signal model, find R_in and R_out, determine the intrinsic gain for R_S = 0 and R_L -> infinity, and then compute the overall gain for R_S = 20 kOhm and R_L = 8 kOhm.",
            {"I_SUP1": "120 uA", "r_oc1": "800 kOhm", "I_SUP2": "300 uA", "r_oc2": "300 kOhm", "gain_case": {"R_S": "20 kOhm", "R_L": "8 kOhm"}},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "bjt_two_stage_ce_ce_p9_9",
            "bjt_two_stage_ce_ce_p9_9_var_b",
            "P9.9_variant_B",
            "I_SUP1 = 80 uA, r_oc1 = 1.5 MOhm, I_SUP2 = 200 uA, r_oc2 = 200 kOhm, R_S = 30 kOhm, R_L = 15 kOhm",
            "Redo Problem P9.9 for the same directly coupled CE-CE amplifier, but with I_SUP1 = 80 uA, r_oc1 = 1.5 MOhm, I_SUP2 = 200 uA, and r_oc2 = 200 kOhm. Use the same BJT parameters otherwise. Draw the incremental model, determine R_in and R_out, find the intrinsic gain with no source/load attenuation, and then compute the overall gain for R_S = 30 kOhm and R_L = 15 kOhm.",
            {"I_SUP1": "80 uA", "r_oc1": "1.5 MOhm", "I_SUP2": "200 uA", "r_oc2": "200 kOhm", "gain_case": {"R_S": "30 kOhm", "R_L": "15 kOhm"}},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "cmos_inverter_kn_kp_sweep",
            "cmos_inverter_kn_kp_sweep_var_a",
            "homework_cmos_inverter_ratio_variant_A",
            "V_DD = 3.3 V, K_N = 40 uA/V^2, V_TN = 0.8 V, V_TP = -0.8 V, K_P values = 40, 80, 160, and 320 uA/V^2",
            "Investigate the same CMOS inverter transfer-characteristic question as the original ratio-sweep problem, but now use V_DD = 3.3 V, K_N = 40 uA/V^2, V_TN = 0.8 V, V_TP = -0.8 V, and sweep K_P across 40, 80, 160, and 320 uA/V^2. Sketch V_OUT versus V_IN in the relevant regions and recommend the K_P / K_N ratio that best balances the noise margins.",
            {"V_DD": "3.3 V", "K_N": "40 uA/V^2", "K_P_values": ["40", "80", "160", "320 uA/V^2"], "V_TN": "0.8 V", "V_TP": "-0.8 V"},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "cmos_inverter_kn_kp_sweep",
            "cmos_inverter_kn_kp_sweep_var_b",
            "homework_cmos_inverter_ratio_variant_B",
            "V_DD = 2.5 V, K_N = 35 uA/V^2, V_TN = 0.7 V, V_TP = -0.9 V, K_P values = 35, 70, 140, and 280 uA/V^2",
            "Repeat the CMOS inverter ratio sweep using V_DD = 2.5 V, K_N = 35 uA/V^2, V_TN = 0.7 V, V_TP = -0.9 V, and K_P values of 35, 70, 140, and 280 uA/V^2. Determine the piecewise transfer curves and recommend the K_P / K_N ratio that provides the best noise-margin balance.",
            {"V_DD": "2.5 V", "K_N": "35 uA/V^2", "K_P_values": ["35", "70", "140", "280 uA/V^2"], "V_TN": "0.7 V", "V_TP": "-0.9 V"},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "nmos_inverter_current_pullup_e5_7",
            "nmos_inverter_current_pullup_e5_7_var_a",
            "E5.7_variant_A",
            "V_DD = 3.3 V, (W/L)_n = (W/L)_p = 8/2, constraint V_MIN = 0.4 V",
            "Consider the same NMOS inverter with current-source pull-up as Problem E5.7, but now use V_DD = 3.3 V and transistor dimensions (W/L)_n = (W/L)_p = 8/2. Using the same simplified hand-calculation method and neglect of channel-length modulation for the first two parts, (a) calculate V_B such that V_MIN = 0.4 V, (b) determine V_M, (c) find the small-signal gain at V_IN = V_M, and (d) determine the logic thresholds and noise margins.",
            {"V_DD": "3.3 V", "W_over_L_n": "8/2", "W_over_L_p": "8/2", "constraint_V_MIN": "0.4 V"},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "nmos_inverter_current_pullup_e5_7",
            "nmos_inverter_current_pullup_e5_7_var_b",
            "E5.7_variant_B",
            "V_DD = 6 V, (W/L)_n = (W/L)_p = 10/2, constraint V_MIN = 0.6 V",
            "Redo Problem E5.7 for the same active-pull-up NMOS inverter, but with V_DD = 6 V and (W/L)_n = (W/L)_p = 10/2. Use the same simplified method, neglect channel-length modulation in parts (a) and (b), choose V_B so that V_MIN = 0.6 V, then find V_M, the small-signal gain at V_M, and the logic thresholds and noise margins.",
            {"V_DD": "6 V", "W_over_L_n": "10/2", "W_over_L_p": "10/2", "constraint_V_MIN": "0.6 V"},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "q001",
            "q001_var_a",
            "manual_q001_variant_A",
            "cases changed to (W/L = 60/2, I_D = 2 uA), (W/L = 60/2, I_D = 200 uA), (W/L = 60/2, I_D = 5 mA), and (W/L = 30/2, I_D = 200 uA)",
            "For an intrinsic NMOS common-source amplifier biased so that the device operates in its constant-current region, calculate the transition frequency for the following cases: (a) W/L = 60/2 and I_D = 2 uA, (b) W/L = 60/2 and I_D = 200 uA, (c) W/L = 60/2 and I_D = 5 mA, and (d) W/L = 30/2 and I_D = 200 uA.",
            {"cases": ["W/L = 60/2, I_D = 2 uA", "W/L = 60/2, I_D = 200 uA", "W/L = 60/2, I_D = 5 mA", "W/L = 30/2, I_D = 200 uA"]},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "q001",
            "q001_var_b",
            "manual_q001_variant_B",
            "cases changed to (W/L = 40/2, I_D = 5 uA), (W/L = 40/2, I_D = 250 uA), (W/L = 40/2, I_D = 2 mA), and (W/L = 20/2, I_D = 250 uA)",
            "For an intrinsic NMOS common-source amplifier operating in the constant-current region, determine the transition frequency for these cases: (a) W/L = 40/2 and I_D = 5 uA, (b) W/L = 40/2 and I_D = 250 uA, (c) W/L = 40/2 and I_D = 2 mA, and (d) W/L = 20/2 and I_D = 250 uA.",
            {"cases": ["W/L = 40/2, I_D = 5 uA", "W/L = 40/2, I_D = 250 uA", "W/L = 40/2, I_D = 2 mA", "W/L = 20/2, I_D = 250 uA"]},
            "Parameter-varied gold benchmark version.",
        ),
        VariantSpec(
            "bjt_diffpair_e11_4",
            "bjt_diffpair_e11_4_var_c",
            "E11.4_variant_C",
            "collector supply = +4 V, tail supply = -4 V, r_ob = 18 V / I_BIAS, I_BIAS cases = 200 uA and 800 uA",
            "Analyze the same matched BJT differential pair as Problem E11.4 with collector supply +4 V, tail supply -4 V, and tail-source resistance r_ob = 18 V / I_BIAS. Choose R_C so the quiescent collector voltages are 0 V, then determine the differential gain, common-mode gain, and CMRR for I_BIAS = 200 uA and I_BIAS = 800 uA.",
            {"collector_supply": "+4 V", "tail_supply": "-4 V", "r_ob": "18 V / I_BIAS", "I_BIAS_cases": ["200 uA", "800 uA"]},
            "Parameter-varied gold benchmark version.",
        ),
    ]


def validate_rows(rows: list[dict[str, Any]]) -> None:
    ids: set[str] = set()
    for row in rows:
        missing = [key for key in EXPECTED_KEYS if key not in row]
        if missing:
            raise ValueError(f"Row {row.get('id')} missing keys: {missing}")
        if row["id"] in ids:
            raise ValueError(f"Duplicate row id detected: {row['id']}")
        ids.add(row["id"])


def main() -> None:
    raw_rows = load_jsonl(GOLD_PATH)
    archive_file(GOLD_PATH, "pre_normalize_20260417")
    if GOLD_TXT_PATH.exists():
        archive_file(GOLD_TXT_PATH, "pre_normalize_20260417")

    references = [row for row in raw_rows if is_reference_row(row)]
    problem_rows = [row for row in raw_rows if not is_reference_row(row)]

    normalized_rows = [normalize_row(row) for row in problem_rows]
    normalized_by_id = {row["id"]: row for row in normalized_rows}

    variants = [
        make_variant(normalized_by_id[spec.base_id], spec)
        for spec in build_variant_specs()
    ]

    final_rows = normalized_rows + variants
    validate_rows(final_rows)

    write_jsonl(GOLD_PATH, final_rows)
    write_jsonl(REFERENCE_EXPORT_PATH, references)

    with GOLD_TXT_PATH.open("w") as handle:
        for row in final_rows:
            handle.write(json.dumps(row, indent=2, ensure_ascii=True))
            handle.write("\n\n")

    print(f"Normalized problem rows: {len(normalized_rows)}")
    print(f"Generated variant rows: {len(variants)}")
    print(f"Final gold rows written: {len(final_rows)}")
    print(f"Reference rows exported: {len(references)}")


if __name__ == "__main__":
    main()

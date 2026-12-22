"""Approved canonical vocabularies plus frozen-to-canonical mapping helpers."""

from __future__ import annotations

from src.schema.normalization import normalize_label, normalize_label_list


CANONICAL_PROBLEM_TYPES = [
    "bias_analysis",
    "small_signal_analysis",
    "transfer_curve_analysis",
    "current_mirror_analysis",
    "device_physics",
    "frequency_response_analysis",
]

CANONICAL_TOPOLOGY_FAMILIES = [
    "common_source",
    "common_emitter",
    "follower",
    "differential_pair",
    "current_mirror",
    "inverter_or_logic_gate",
    "multistage_amplifier",
    "common_gate_or_base",
    "mos_capacitor",
    "cascode",
    "generic_device_case",
]

CANONICAL_TASKS = [
    "find_quiescent_current",
    "find_bias_voltage",
    "find_bias_resistor",
    "determine_operating_region",
    "construct_small_signal_model",
    "derive_voltage_gain",
    "find_input_resistance",
    "find_output_resistance",
    "compute_transconductance",
    "analyze_transfer_curve",
    "compute_noise_margins",
    "perform_half_circuit_analysis",
    "analyze_current_mirror",
    "size_device_parameters",
    "compare_device_behavior",
    "analyze_frequency_response",
    "identify_node_voltages",
    "compute_power_dissipation",
    "find_differential_gain",
    "find_common_mode_gain",
    "compute_cmrr",
]

CANONICAL_SUBSKILLS = [
    "apply_dc_bias_equations",
    "solve_device_equations",
    "identify_operating_region_constraints",
    "derive_small_signal_parameters",
    "build_small_signal_equivalent",
    "identify_input_output_nodes",
    "apply_half_circuit_symmetry",
    "relate_gain_to_transconductance_and_load",
    "reduce_resistive_network",
    "apply_current_mirror_constraints",
    "analyze_logic_threshold_conditions",
    "differentiate_charge_capacitance_relation",
    "derive_time_constant_or_bandwidth",
    "trace_tail_source_behavior",
    "map_device_terminals_to_nodes",
    "identify_load_path",
]


def _contains_any(text: str, needles: tuple[str, ...]) -> bool:
    return any(needle in text for needle in needles)


def canonical_problem_type(
    original_problem_type: str | None,
    analysis_types: list[str],
    requested_outputs: list[str],
    topology: str,
) -> str:
    """Map frozen benchmark analysis labels into the approved compact family."""
    analysis = {normalize_label(value) for value in analysis_types}
    outputs = {normalize_label(value) for value in requested_outputs}
    topology_label = normalize_label(topology)
    original = normalize_label(original_problem_type or "")

    if "current_mirror_analysis" in analysis or "current_mirror" in topology_label:
        return "current_mirror_analysis"
    if "device_electrostatics" in analysis or "mos_capacitor" in topology_label:
        return "device_physics"
    if "frequency_response" in analysis or _contains_any(
        " ".join(sorted(outputs)),
        ("w_3db", "bandwidth", "dominant_pole", "transition_frequency"),
    ):
        return "frequency_response_analysis"
    if (
        "large_signal_transfer_characteristic" in analysis
        or "operating_region_analysis" in analysis
        or _contains_any(
            " ".join(sorted(outputs)),
            (
                "switching_point",
                "threshold",
                "noise_margin",
                "transfer_curve",
                "logic",
                "v_out",
                "v_m",
                "v_il",
                "v_ih",
            ),
        )
        or "inverter" in topology_label
        or "logic" in topology_label
    ):
        return "transfer_curve_analysis"
    if _contains_any(
        " ".join(sorted(analysis | {original})),
        ("small_signal", "differential_mode", "common_mode", "parameter_extraction", "midband"),
    ):
        return "small_signal_analysis"
    return "bias_analysis"


def canonical_topology_family(topology: str) -> str:
    """Collapse frozen topology names into the approved reusable families."""
    label = normalize_label(topology)

    if _contains_any(label, ("mos_capacitor",)):
        return "mos_capacitor"
    if _contains_any(label, ("cascode",)):
        return "cascode"
    if _contains_any(label, ("differential_pair",)):
        return "differential_pair"
    if _contains_any(label, ("current_mirror", "widlar", "mirror")):
        return "current_mirror"
    if _contains_any(label, ("two_stage", "multistage", "cascade", "chain")):
        return "multistage_amplifier"
    if _contains_any(label, ("common_collector", "emitter_follower", "source_follower", "follower")):
        return "follower"
    if _contains_any(label, ("common_gate", "common_base")):
        return "common_gate_or_base"
    if _contains_any(label, ("inverter", "logic_gate", "logic", "ttl", "ecl", "sram")):
        return "inverter_or_logic_gate"
    if _contains_any(label, ("common_emitter",)):
        return "common_emitter"
    if _contains_any(label, ("common_source",)):
        return "common_source"
    return "generic_device_case"


def canonical_tasks(
    requested_outputs: list[str],
    solve_subparts_needed: list[str],
    canonical_problem_type_label: str,
) -> list[str]:
    """Map original requested outputs and subparts onto compact canonical tasks."""
    labels = {normalize_label(value) for value in requested_outputs}
    subparts_text = " ".join(normalize_label(value) for value in solve_subparts_needed)
    tasks: set[str] = set()

    if canonical_problem_type_label == "current_mirror_analysis":
        tasks.add("analyze_current_mirror")
    if canonical_problem_type_label == "frequency_response_analysis":
        tasks.add("analyze_frequency_response")
    if canonical_problem_type_label == "transfer_curve_analysis":
        tasks.add("analyze_transfer_curve")

    if labels & {"id", "i_d", "i_c", "quiescent_current", "bias_current"}:
        tasks.add("find_quiescent_current")
    if labels & {"v_bias", "v_b", "v_m", "v_out", "node_voltages"}:
        tasks.add("find_bias_voltage")
    if labels & {"r_d", "r_c", "maximum_base_resistor"}:
        tasks.add("find_bias_resistor")
    if labels & {"r_in", "input_resistance", "symbolic_expression_for_r_in", "qualitative_input_resistance_relation"}:
        tasks.add("find_input_resistance")
    if labels & {"r_out", "output_resistance"}:
        tasks.add("find_output_resistance")
    if labels & {"voltage_gain", "mid_band_voltage_gain", "low_frequency_voltage_gain", "overall_gain", "small_signal_gain"}:
        tasks.add("derive_voltage_gain")
    if labels & {"a_dm"}:
        tasks.add("find_differential_gain")
    if labels & {"a_cm"}:
        tasks.add("find_common_mode_gain")
    if labels & {"cmrr"}:
        tasks.add("compute_cmrr")
    if labels & {"g_m", "overall_gm", "overall_transconductance", "intrinsic_gain", "k"}:
        tasks.add("compute_transconductance")
    if labels & {"small_signal_model"}:
        tasks.add("construct_small_signal_model")
    if labels & {"design_sizing", "w", "pmos_sizing_condition"}:
        tasks.add("size_device_parameters")
    if labels & {"comparison_to_bjt"}:
        tasks.add("compare_device_behavior")
    if labels & {"power_dissipation"}:
        tasks.add("compute_power_dissipation")
    if labels & {"noise_margins", "logic_thresholds_and_noise_margins"}:
        tasks.add("compute_noise_margins")
    if labels & {"switching_point_v_m", "input_threshold_estimate", "transfer_curves_for_multiple_kp_values", "recommended_kp_over_kn_ratio"}:
        tasks.add("analyze_transfer_curve")

    if _contains_any(subparts_text, ("saturation", "operating_region", "cutoff", "triode", "forward_active")):
        tasks.add("determine_operating_region")
    if _contains_any(subparts_text, ("small_signal_equivalent", "small_signal_model")):
        tasks.add("construct_small_signal_model")
    if _contains_any(subparts_text, ("half_circuit", "half circuit")):
        tasks.add("perform_half_circuit_analysis")
    if _contains_any(subparts_text, ("node_voltage", "node_voltages")):
        tasks.add("identify_node_voltages")
    if _contains_any(subparts_text, ("noise_margin", "logic_threshold", "switching_point", "transfer_curve")):
        tasks.add("analyze_transfer_curve")

    return normalize_label_list(sorted(tasks))


def canonical_subskills(solve_subparts_needed: list[str], canonical_tasks_list: list[str]) -> list[str]:
    """Map frozen solve subparts into reusable canonical reasoning skills."""
    subparts = [normalize_label(value) for value in solve_subparts_needed]
    joined = " ".join(subparts)
    skills: set[str] = set()

    if _contains_any(joined, ("dc", "bias", "quiescent", "node_voltage", "drain_current", "collector_current")):
        skills.add("apply_dc_bias_equations")
    if _contains_any(joined, ("solve_for", "device_equation", "current_equation", "v_gs", "v_be", "k_from", "width_w")):
        skills.add("solve_device_equations")
    if _contains_any(joined, ("saturation", "operating_region", "cutoff", "triode", "forward_active", "region_of_operation")):
        skills.add("identify_operating_region_constraints")
    if _contains_any(joined, ("g_m", "r_o", "small_signal_parameter", "transconductance")):
        skills.add("derive_small_signal_parameters")
    if _contains_any(joined, ("small_signal_equivalent", "small_signal_model", "convert_capacitors")):
        skills.add("build_small_signal_equivalent")
    if _contains_any(joined, ("input", "output", "drain", "collector", "source", "emitter", "gate", "base")):
        skills.add("identify_input_output_nodes")
    if _contains_any(joined, ("half_circuit", "symmetry", "differential_mode", "common_mode")):
        skills.add("apply_half_circuit_symmetry")
    if _contains_any(joined, ("voltage_gain", "overall_gain", "load", "gain", "transconductance")):
        skills.add("relate_gain_to_transconductance_and_load")
    if _contains_any(joined, ("resistor", "resistive", "r_d", "r_c", "base_resistor", "reduce")):
        skills.add("reduce_resistive_network")
    if _contains_any(joined, ("current_mirror", "mirror", "reference_current", "compliance")):
        skills.add("apply_current_mirror_constraints")
    if _contains_any(joined, ("noise_margin", "logic_threshold", "switching_point", "v_il", "v_ih")):
        skills.add("analyze_logic_threshold_conditions")
    if _contains_any(joined, ("capacitance", "charge", "c_ox", "depletion", "flat_band")):
        skills.add("differentiate_charge_capacitance_relation")
    if _contains_any(joined, ("w_3db", "bandwidth", "pole", "miller", "frequency")):
        skills.add("derive_time_constant_or_bandwidth")
    if _contains_any(joined, ("tail_source", "tail current", "nonideal_tail_source")):
        skills.add("trace_tail_source_behavior")
    if _contains_any(joined, ("terminal", "node", "collector", "drain", "emitter", "source", "base", "gate")):
        skills.add("map_device_terminals_to_nodes")
    if _contains_any(joined, ("load", "active_load", "pullup", "output_node")):
        skills.add("identify_load_path")

    if "perform_half_circuit_analysis" in canonical_tasks_list:
        skills.add("apply_half_circuit_symmetry")
    if "construct_small_signal_model" in canonical_tasks_list:
        skills.add("build_small_signal_equivalent")
    if "derive_voltage_gain" in canonical_tasks_list:
        skills.add("relate_gain_to_transconductance_and_load")

    return normalize_label_list(sorted(skills))

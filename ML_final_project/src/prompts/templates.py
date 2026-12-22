"""Prompt templates for structured circuit-problem parsing."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PromptExample:
    """Single prompt example for few-shot prompting."""

    problem_text: str
    json_output: str


FEW_SHOT_EXAMPLES: list[PromptExample] = [
    PromptExample(
        problem_text=(
            "A matched BJT differential pair has collector resistors to +5 V and a tail "
            "current source to -5 V. Choose RC so the collector outputs are centered at 0 V, "
            "then find differential gain, common-mode gain, and CMRR."
        ),
        json_output=(
            '{'
            '"problem_type": "large_signal_bias", '
            '"topology": "differential_pair_with_nonideal_tail_source", '
            '"tasks": ["R_C", "a_dm", "a_cm", "CMRR"], '
            '"solve_subparts_needed": ['
            '"choose_R_C_so_collector_outputs_are_centered_at_0_V", '
            '"derive_differential_mode_half_circuit_and_gain", '
            '"derive_common_mode_response_including_finite_tail_source_resistance", '
            '"compute_CMRR_=_|a_dm_/_a_cm|"'
            "]}"
        ),
    ),
    PromptExample(
        problem_text=(
            "An NMOS common-source amplifier with drain resistor RD and source resistor RS is "
            "biased from plus/minus supplies. Choose RD and RS to hit a target drain current and "
            "zero output bias, then draw the small-signal model and compute Rin, Rout, and gain."
        ),
        json_output=(
            '{'
            '"problem_type": "large_signal_bias", '
            '"topology": "common_source_resistive_load", '
            '"tasks": ["R_D", "V_BIAS", "R_in", "R_out"], '
            '"solve_subparts_needed": ['
            '"write_DC_node_voltage_relation_at_drain_to_solve_for_R_D", '
            '"use_target_I_D_and_device_equation_to_solve_for_required_V_GS", '
            '"convert_required_V_GS_into_required_gate_bias_V_BIAS", '
            '"check_region_of_operation_at_the_bias_point", '
            '"determine_input_resistance_seen_by_source", '
            '"determine_output_resistance_looking_into_drain_with_input_set_to_zero"'
            "]}"
        ),
    ),
]


def _render_schema_constraints(
    problem_types: list[str],
    topologies: list[str],
    tasks: list[str],
    solve_subparts_needed: list[str],
) -> str:
    problem_type_hint = ", ".join(problem_types[:40]) if problem_types else "use the normalized gold label vocabulary"
    topology_hint = ", ".join(topologies[:40]) if topologies else "use the normalized gold label vocabulary"
    task_hint = ", ".join(tasks[:40]) if tasks else "use the normalized gold task vocabulary"
    subskill_hint = ", ".join(solve_subparts_needed[:40]) if solve_subparts_needed else "use the normalized gold subskill vocabulary"
    return (
        "Return a single JSON object with exactly these keys:\n"
        '- "problem_type": string\n'
        '- "topology": string\n'
        '- "tasks": list[string]\n'
        '- "solve_subparts_needed": list[string]\n\n'
        "Normalization requirements:\n"
        "- Choose labels only from the benchmark vocabularies shown below whenever possible.\n"
        "- Reuse normalized label names exactly.\n"
        "- Prefer benchmark ontology labels over generic paraphrases.\n"
        "- Do not include markdown, code fences, or explanation text.\n\n"
        f"Observed problem_type vocabulary examples: {problem_type_hint}\n"
        f"Observed topology vocabulary examples: {topology_hint}\n"
        f"Observed task vocabulary examples: {task_hint}\n"
        f"Observed solve_subparts_needed vocabulary examples: {subskill_hint}\n"
    )


def build_zero_shot_prompt(
    problem_text: str,
    problem_types: list[str],
    topologies: list[str],
    tasks: list[str],
    solve_subparts_needed: list[str],
) -> str:
    """Build the zero-shot parsing prompt."""
    return (
        "You are a structured parser for microelectronics benchmark questions.\n"
        "Your job is to read a circuit problem statement and map it into a normalized schema.\n\n"
        "Focus only on the information stated or strongly implied by the question.\n"
        "Infer the most likely normalized labels for the target fields.\n\n"
        f"{_render_schema_constraints(problem_types, topologies, tasks, solve_subparts_needed)}\n"
        "Problem statement:\n"
        f"{problem_text}\n"
    )


def build_few_shot_prompt(
    problem_text: str,
    problem_types: list[str],
    topologies: list[str],
    tasks: list[str],
    solve_subparts_needed: list[str],
) -> str:
    """Build the few-shot parsing prompt with compact examples."""
    rendered_examples = []
    for example in FEW_SHOT_EXAMPLES:
        rendered_examples.append(
            "Example problem:\n"
            f"{example.problem_text}\n"
            "Example JSON:\n"
            f"{example.json_output}"
        )

    return (
        "You are a structured parser for microelectronics benchmark questions.\n"
        "Read the problem and emit only one valid JSON object.\n\n"
        f"{_render_schema_constraints(problem_types, topologies, tasks, solve_subparts_needed)}\n"
        "Few-shot examples:\n"
        + "\n\n".join(rendered_examples)
        + "\n\nNow parse this problem:\n"
        f"{problem_text}\n"
    )

"""Prompt templates for canonical circuit-problem parsing."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CanonicalPromptExample:
    """Single few-shot example for canonical parsing."""

    problem_text: str
    json_output: str


CANONICAL_FEW_SHOT_EXAMPLES: list[CanonicalPromptExample] = [
    CanonicalPromptExample(
        problem_text=(
            "A matched BJT differential pair has collector resistors to +5 V and a tail current "
            "source to -5 V. Choose RC so the collector outputs are centered at 0 V, then find "
            "differential gain, common-mode gain, and CMRR using half-circuit analysis."
        ),
        json_output=(
            "{"
            '"canonical_problem_type": "small_signal_analysis", '
            '"canonical_topology_family": "differential_pair", '
            '"canonical_tasks": ["find_bias_resistor", "find_differential_gain", "find_common_mode_gain", "compute_cmrr", "perform_half_circuit_analysis"], '
            '"canonical_subskills": ["apply_dc_bias_equations", "apply_half_circuit_symmetry", "derive_small_signal_parameters", "relate_gain_to_transconductance_and_load", "trace_tail_source_behavior"]'
            "}"
        ),
    ),
    CanonicalPromptExample(
        problem_text=(
            "A CMOS inverter asks for the switching point VM, the small-signal model at VM, the "
            "overall gm and gain, and the logic thresholds and noise margins."
        ),
        json_output=(
            "{"
            '"canonical_problem_type": "transfer_curve_analysis", '
            '"canonical_topology_family": "inverter_or_logic_gate", '
            '"canonical_tasks": ["analyze_transfer_curve", "construct_small_signal_model", "compute_transconductance", "derive_voltage_gain", "compute_noise_margins"], '
            '"canonical_subskills": ["analyze_logic_threshold_conditions", "build_small_signal_equivalent", "derive_small_signal_parameters", "identify_input_output_nodes", "relate_gain_to_transconductance_and_load"]'
            "}"
        ),
    ),
]


def _render_constraints(
    problem_types: list[str],
    topologies: list[str],
    tasks: list[str],
    subskills: list[str],
) -> str:
    return (
        "Return exactly one JSON object with exactly these keys:\n"
        '- "canonical_problem_type": string\n'
        '- "canonical_topology_family": string\n'
        '- "canonical_tasks": list[string]\n'
        '- "canonical_subskills": list[string]\n\n'
        "Requirements:\n"
        "- Use only labels from the canonical vocabularies below.\n"
        "- Return normalized snake_case strings exactly as shown.\n"
        "- Never invent synonyms, paraphrases, or more specific variants that are not in the allowed lists.\n"
        "- If a likely label is not listed, choose the closest allowed label instead of creating a new one.\n"
        '- For example, prefer "find_input_resistance" over "compute_input_resistance".\n'
        '- Prefer "derive_voltage_gain" over "compute_voltage_gain" or "find_small_signal_voltage_gain".\n'
        '- Prefer "follower" over "common_collector" or "emitter_follower" when the allowed topology uses "follower".\n'
        "- Infer only what is stated or strongly implied.\n"
        "- Do not include markdown, explanations, or code fences.\n\n"
        "Analysis-type decision rules:\n"
        '- Use "transfer_curve_analysis" for switching point, VM, logic thresholds, transfer curves, and noise margins.\n'
        '- Use "frequency_response_analysis" for poles, capacitors, bandwidth, cutoff frequency, and 3 dB frequency.\n'
        '- Use "current_mirror_analysis" for mirrored current, compliance voltage, mirror accuracy, or mirror output resistance.\n'
        '- Use "small_signal_analysis" for incremental gain, gm, r_pi, r_o, input/output resistance, and small-signal models.\n'
        '- Use "bias_analysis" for quiescent currents/voltages and DC operating point calculations without an incremental model.\n\n'
        f"Allowed canonical_problem_type labels: {', '.join(problem_types)}\n"
        f"Allowed canonical_topology_family labels: {', '.join(topologies)}\n"
        f"Allowed canonical_tasks labels: {', '.join(tasks)}\n"
        f"Allowed canonical_subskills labels: {', '.join(subskills)}\n"
    )


def build_canonical_zero_shot_prompt(
    problem_text: str,
    problem_types: list[str],
    topologies: list[str],
    tasks: list[str],
    subskills: list[str],
) -> str:
    """Build a strict zero-shot prompt for canonical parsing."""
    return (
        "You are a structured parser for microelectronics benchmark questions.\n"
        "Map the problem into the approved canonical ontology for CircuitModeler.\n\n"
        f"{_render_constraints(problem_types, topologies, tasks, subskills)}\n"
        "Problem statement:\n"
        f"{problem_text}\n"
    )


def build_canonical_retrieval_augmented_prompt(
    problem_text: str,
    retrieved_context: str,
    problem_types: list[str],
    topologies: list[str],
    tasks: list[str],
    subskills: list[str],
) -> str:
    """Build a retrieval-augmented prompt with strong separation between question and references."""
    return (
        "You are a structured parser for microelectronics benchmark questions.\n"
        "Use the reference context only as background knowledge.\n"
        "Do not quote it, continue it, summarize it, or copy text from it.\n"
        "Your job is to classify the problem statement and return only one JSON object.\n\n"
        f"{_render_constraints(problem_types, topologies, tasks, subskills)}\n"
        "Reference context (background only; not the answer target):\n"
        "<REFERENCE_CONTEXT>\n"
        f"{retrieved_context}\n"
        "</REFERENCE_CONTEXT>\n\n"
        "Problem statement to classify:\n"
        "<PROBLEM_STATEMENT>\n"
        f"{problem_text}\n"
        "</PROBLEM_STATEMENT>\n\n"
        "Return only the JSON object.\n"
    )


def build_canonical_schema_strict_prompt(
    problem_text: str,
    problem_types: list[str],
    topologies: list[str],
    tasks: list[str],
    subskills: list[str],
) -> str:
    """Build an ultra-constrained prompt that prioritizes valid compact JSON."""
    return (
        "You are a JSON-only parser for microelectronics benchmark questions.\n"
        "Your entire reply must be exactly one compact JSON object on one line.\n"
        "Do not output markdown, code fences, explanations, bullets, or extra text.\n"
        "Do not repeat the problem statement.\n\n"
        f"{_render_constraints(problem_types, topologies, tasks, subskills)}\n"
        "Additional output rules:\n"
        "- Return the shortest valid answer that satisfies the schema.\n"
        "- If uncertain between multiple allowed tasks or subskills, include only the strongest ones.\n"
        "- Never emit labels outside the approved vocabularies.\n"
        "- If you need a topology alias, normalize it to the allowed label before output.\n"
        "- The response must start with '{' and end with '}'.\n"
        "- The response must be valid JSON parseable by json.loads.\n\n"
        "Output format example:\n"
        '{"canonical_problem_type":"small_signal_analysis","canonical_topology_family":"common_source","canonical_tasks":["derive_voltage_gain"],"canonical_subskills":["derive_small_signal_parameters"]}\n\n'
        "Problem statement:\n"
        f"{problem_text}\n"
    )


def build_canonical_few_shot_prompt(
    problem_text: str,
    problem_types: list[str],
    topologies: list[str],
    tasks: list[str],
    subskills: list[str],
) -> str:
    """Build a few-shot prompt for canonical parsing."""
    rendered_examples = []
    for example in CANONICAL_FEW_SHOT_EXAMPLES:
        rendered_examples.append(
            "Example problem:\n"
            f"{example.problem_text}\n"
            "Example JSON:\n"
            f"{example.json_output}"
        )

    return (
        "You are a structured parser for microelectronics benchmark questions.\n"
        "Read the problem and emit only one valid JSON object in the canonical ontology.\n\n"
        f"{_render_constraints(problem_types, topologies, tasks, subskills)}\n"
        "Few-shot examples:\n"
        + "\n\n".join(rendered_examples)
        + "\n\nNow parse this problem:\n"
        f"{problem_text}\n"
    )

"""Rule-based baseline for canonical benchmark parsing."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from src.schema.canonical_targets import CanonicalBenchmarkEntry, CanonicalPredictionTarget
from src.schema.normalization import normalize_label, normalize_label_list, normalize_text


TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "the",
    "and",
    "with",
    "for",
    "from",
    "that",
    "this",
    "when",
    "then",
    "into",
    "each",
    "both",
    "same",
    "using",
    "find",
    "determine",
    "derive",
    "compute",
    "calculate",
    "select",
    "show",
    "problem",
    "circuit",
}


def _tokenize(value: str) -> set[str]:
    return set(TOKEN_RE.findall(normalize_label(value)))


@dataclass(frozen=True)
class CanonicalKeywordRule:
    """Single keyword rule for canonical parsing."""

    label: str
    keywords: tuple[str, ...]
    weight: float = 1.0


@dataclass
class CanonicalLabelOntology:
    """Observed canonical vocabularies used to constrain predictions."""

    problem_types: list[str] = field(default_factory=list)
    topologies: list[str] = field(default_factory=list)
    tasks: list[str] = field(default_factory=list)
    subskills: list[str] = field(default_factory=list)
    tasks_by_problem_type: dict[str, list[str]] = field(default_factory=dict)
    tasks_by_topology: dict[str, list[str]] = field(default_factory=dict)
    subskills_by_problem_type: dict[str, list[str]] = field(default_factory=dict)
    subskills_by_topology: dict[str, list[str]] = field(default_factory=dict)


class CanonicalRuleBasedParser:
    """Heuristic parser that predicts compact canonical labels."""

    def __init__(self, ontology: CanonicalLabelOntology | None = None) -> None:
        self.ontology = ontology or CanonicalLabelOntology()
        self.problem_type_rules = [
            CanonicalKeywordRule("device_physics", ("mos capacitor", "flat-band", "flat band", "depletion charge", "sheet charge", "oxide capacitance"), 5.0),
            CanonicalKeywordRule("current_mirror_analysis", ("current mirror", "mirror ratio", "compliance voltage", "widlar"), 5.0),
            CanonicalKeywordRule("frequency_response_analysis", ("3-db", "3db", "bandwidth", "dominant pole", "transition frequency", "miller"), 5.0),
            CanonicalKeywordRule("transfer_curve_analysis", ("switching point", "transfer curve", "noise margin", "vih", "vil", "logic threshold", "voh", "vol"), 5.0),
            CanonicalKeywordRule("small_signal_analysis", ("small-signal", "small signal", "gain", "r_in", "r_out", "hybrid-pi", "cmrr", "differential gain", "common-mode gain"), 3.0),
            CanonicalKeywordRule("bias_analysis", ("bias", "quiescent", "operating point", "centered", "v_bias"), 2.5),
        ]
        self.topology_rules = [
            CanonicalKeywordRule("differential_pair", ("differential pair", "tail current source", "matched pair"), 5.0),
            CanonicalKeywordRule("common_source", ("common-source", "common source", "drain resistor", "output taken at the drain"), 4.5),
            CanonicalKeywordRule("common_emitter", ("common-emitter", "common emitter", "collector resistor", "output taken at the collector"), 4.5),
            CanonicalKeywordRule("follower", ("emitter follower", "source follower", "common-collector", "common collector"), 5.0),
            CanonicalKeywordRule("current_mirror", ("current mirror", "mirror transistor", "reference transistor", "diode-connected"), 5.0),
            CanonicalKeywordRule("inverter_or_logic_gate", ("cmos inverter", "logic gate", "pull-up", "pull-down", "noise margins", "switching point"), 5.0),
            CanonicalKeywordRule("multistage_amplifier", ("two-stage", "two stage", "multistage", "logic chain", "first stage", "second stage"), 4.5),
            CanonicalKeywordRule("common_gate_or_base", ("common-gate", "common gate", "common-base", "common base"), 5.0),
            CanonicalKeywordRule("mos_capacitor", ("mos capacitor", "moscap", "flat-band"), 5.0),
            CanonicalKeywordRule("cascode", ("cascode",), 5.0),
            CanonicalKeywordRule("generic_device_case", ("single transistor device", "single nmos device", "single bjt device"), 2.5),
        ]
        self.task_aliases = {
            "find_quiescent_current": ("quiescent current", "bias current", "operating current", "i_d", "i_c"),
            "find_bias_voltage": ("v_bias", "bias voltage", "gate bias", "base bias", "v_m", "output bias"),
            "find_bias_resistor": ("r_d", "r_c", "collector resistor", "drain resistor", "base resistor"),
            "determine_operating_region": ("region of operation", "saturation", "triode", "cutoff", "forward active"),
            "construct_small_signal_model": ("small-signal model", "small signal model", "hybrid-pi", "equivalent circuit"),
            "derive_voltage_gain": ("voltage gain", "a_v", "midband gain", "mid-band gain", "overall gain", "small-signal gain", "open-circuit gain"),
            "find_input_resistance": ("input resistance", "r_in", "rin"),
            "find_output_resistance": ("output resistance", "r_out", "rout"),
            "compute_transconductance": ("g_m", "gm", "transconductance", "overall gm"),
            "analyze_transfer_curve": ("transfer curve", "switching point", "v_m", "threshold", "v_out(v_in)", "voltage transfer characteristic", "vtc"),
            "compute_noise_margins": ("noise margin", "noise margins", "vih", "vil", "voh", "vol"),
            "perform_half_circuit_analysis": ("half-circuit", "half circuit", "differential-mode", "common-mode"),
            "analyze_current_mirror": ("current mirror", "mirror ratio", "reference current", "compliance", "widlar", "wilson"),
            "size_device_parameters": ("required width", "size", "sizing", "choose w/l"),
            "compare_device_behavior": ("compare to bjt", "comparison to bjt", "mos versus bjt", "bjt versus mos"),
            "analyze_frequency_response": ("3-db", "3db", "bandwidth", "pole", "miller", "transition frequency", "bode", "cutoff frequency"),
            "identify_node_voltages": ("node voltage", "node voltages", "collector voltage", "drain voltage", "v_out"),
            "compute_power_dissipation": ("power dissipation",),
            "find_differential_gain": ("differential gain", "a_dm"),
            "find_common_mode_gain": ("common-mode gain", "common mode gain", "a_cm"),
            "compute_cmrr": ("cmrr",),
        }
        self.subskill_aliases = {
            "apply_dc_bias_equations": ("bias", "quiescent", "dc", "operating point", "current balance"),
            "solve_device_equations": ("solve for", "device equation", "v_gs", "v_be", "width w", "k from"),
            "identify_operating_region_constraints": ("region of operation", "saturation", "cutoff", "triode", "forward active"),
            "derive_small_signal_parameters": ("g_m", "gm", "r_o", "ro", "small-signal parameters"),
            "build_small_signal_equivalent": ("small-signal model", "small signal model", "equivalent circuit", "hybrid-pi"),
            "identify_input_output_nodes": ("input", "output", "gate", "base", "drain", "collector", "source", "emitter"),
            "apply_half_circuit_symmetry": ("half-circuit", "half circuit", "symmetry", "differential-mode", "common-mode"),
            "relate_gain_to_transconductance_and_load": ("gain", "load", "transconductance"),
            "reduce_resistive_network": ("resistor", "resistive", "r_d", "r_c", "base resistor"),
            "apply_current_mirror_constraints": ("current mirror", "mirror ratio", "compliance", "reference current"),
            "analyze_logic_threshold_conditions": ("threshold", "switching point", "noise margin", "vih", "vil"),
            "differentiate_charge_capacitance_relation": ("charge", "capacitance", "flat-band", "oxide capacitance", "depletion"),
            "derive_time_constant_or_bandwidth": ("3-db", "3db", "bandwidth", "pole", "miller", "frequency"),
            "trace_tail_source_behavior": ("tail source", "tail current", "common-mode", "tail resistance"),
            "map_device_terminals_to_nodes": ("drain", "collector", "source", "emitter", "gate", "base", "node"),
            "identify_load_path": ("load", "active load", "pull-up", "collector resistor", "drain resistor"),
        }

    def predict(self, entry: CanonicalBenchmarkEntry) -> CanonicalPredictionTarget:
        text = normalize_text(entry.description).lower()
        topology = self._predict_topology(text)
        problem_type = self._predict_problem_type(text, topology)
        tasks = self._predict_multi(
            text,
            self.ontology.tasks,
            alias_map=self.task_aliases,
            problem_type=problem_type,
            topology=topology,
            problem_type_priors=self.ontology.tasks_by_problem_type,
            topology_priors=self.ontology.tasks_by_topology,
            min_score=1.25,
            max_labels=6,
        )
        tasks = self._postprocess_tasks(text, problem_type, topology, tasks)
        subskills = self._predict_multi(
            text,
            self.ontology.subskills,
            alias_map=self.subskill_aliases,
            problem_type=problem_type,
            topology=topology,
            problem_type_priors=self.ontology.subskills_by_problem_type,
            topology_priors=self.ontology.subskills_by_topology,
            min_score=1.1,
            max_labels=8,
        )
        subskills = self._postprocess_subskills(text, problem_type, topology, tasks, subskills)
        return CanonicalPredictionTarget(
            id=entry.id,
            canonical_problem_type=problem_type,
            canonical_topology_family=topology,
            canonical_tasks=tasks,
            canonical_subskills=subskills,
        )

    def _predict_problem_type(self, text: str, topology: str) -> str:
        """Predict canonical problem type with stronger separation between nearby regimes."""
        if not self.ontology.problem_types:
            return "bias_analysis"

        scores = {
            label: self._label_score(text, label, self.problem_type_rules)
            for label in self.ontology.problem_types
        }
        topology_label = normalize_label(topology)

        device_physics_cues = (
            "mos capacitor",
            "moscap",
            "flat-band",
            "flat band",
            "depletion charge",
            "sheet charge",
            "oxide capacitance",
            "c_ox",
        )
        current_mirror_cues = (
            "current mirror",
            "mirror ratio",
            "reference current",
            "compliance voltage",
            "widlar",
            "wilson",
            "mirror transistor",
            "copy current",
            "reference branch",
            "output branch",
            "active load mirror",
            "mirror load",
            "bias mirror",
            "diode-connected load",
        )
        frequency_cues = (
            "3-db",
            "3db",
            "bandwidth",
            "dominant pole",
            "transition frequency",
            "miller",
            "bode",
            "upper cutoff",
            "lower cutoff",
            "cutoff frequency",
        )
        transfer_cues = (
            "switching point",
            "transfer curve",
            "noise margin",
            "noise margins",
            "logic threshold",
            "v_il",
            "v_ih",
            "v_oh",
            "v_ol",
            "v_out(v_in)",
            "voltage transfer characteristic",
            "vtc",
            "logic thresholds",
            "large-signal",
            "large signal",
            "load line",
            "sweep",
            "plot vout",
            "plot vo",
            "voltage transfer",
        )
        strong_small_signal_cues = (
            "small-signal",
            "small signal",
            "hybrid-pi",
            "equivalent circuit",
            "midband",
            "mid-band",
            "r_in",
            "rin",
            "r_out",
            "rout",
            "differential gain",
            "common-mode gain",
            "common mode gain",
            "cmrr",
            "half-circuit",
            "half circuit",
            "incremental",
            "voltage gain",
            "overall transconductance",
            "overall gm",
            "g_m",
            "gm",
        )
        explicit_small_signal_cues = (
            "small-signal model",
            "small signal model",
            "equivalent circuit",
            "hybrid-pi",
            "incremental",
            "midband",
            "mid-band",
            "r_in",
            "rin",
            "r_out",
            "rout",
        )
        bias_cues = (
            "quiescent",
            "operating point",
            "bias voltage",
            "bias current",
            "v_bias",
            "centered at",
            "centered on",
        )

        has_device_physics = any(cue in text for cue in device_physics_cues)
        has_current_mirror = any(cue in text for cue in current_mirror_cues)
        has_frequency = any(cue in text for cue in frequency_cues)
        has_transfer = any(cue in text for cue in transfer_cues)
        has_small_signal = any(cue in text for cue in strong_small_signal_cues)
        has_explicit_small_signal = any(cue in text for cue in explicit_small_signal_cues)
        has_bias = any(cue in text for cue in bias_cues)

        if has_device_physics or topology_label == "mos_capacitor":
            scores["device_physics"] += 6.0
        if has_current_mirror or topology_label == "current_mirror":
            scores["current_mirror_analysis"] += 5.0
        if has_frequency:
            scores["frequency_response_analysis"] += 6.0
        if has_transfer:
            scores["transfer_curve_analysis"] += 5.5
        if has_small_signal:
            scores["small_signal_analysis"] += 5.5
        if has_bias:
            scores["bias_analysis"] += 3.5

        # For amplifier-style topologies, gain/model/resistance language is usually small-signal,
        # not transfer-curve analysis.
        if topology_label in {
            "common_source",
            "common_emitter",
            "follower",
            "differential_pair",
            "multistage_amplifier",
            "common_gate_or_base",
            "cascode",
        } and has_small_signal and not (has_transfer or has_current_mirror or has_frequency):
            scores["small_signal_analysis"] += 2.5
            scores["transfer_curve_analysis"] -= 1.5

        # For logic families, transfer-curve cues should dominate. Small-signal cues only win if
        # the problem explicitly asks for a small-signal model or incremental quantities.
        if topology_label == "inverter_or_logic_gate":
            if has_transfer:
                scores["transfer_curve_analysis"] += 4.0
                scores["small_signal_analysis"] -= 1.5
            if has_small_signal and not has_transfer:
                scores["small_signal_analysis"] += 1.5

        if topology_label in {"differential_pair", "follower", "common_emitter", "common_source"} and has_transfer:
            scores["transfer_curve_analysis"] += 2.5
            scores["small_signal_analysis"] -= 1.0

        if has_current_mirror:
            scores["current_mirror_analysis"] += 3.0
            scores["small_signal_analysis"] -= 1.0
            if topology_label in {"differential_pair", "multistage_amplifier", "current_mirror"}:
                scores["current_mirror_analysis"] += 1.5
        if has_frequency:
            scores["frequency_response_analysis"] += 2.5
            scores["small_signal_analysis"] -= 1.0
        if has_transfer:
            scores["transfer_curve_analysis"] += 2.0
            scores["small_signal_analysis"] -= 1.0

        # Explicit small-signal modeling requests should outrank generic transfer wording.
        if has_explicit_small_signal:
            scores["small_signal_analysis"] += 3.5
            scores["transfer_curve_analysis"] -= 1.0

        best_label = max(scores.items(), key=lambda item: item[1])[0]
        return best_label if scores[best_label] > 0 else "bias_analysis"

    def _predict_topology(self, text: str) -> str:
        """Predict topology with extra handling for multistage prompts."""
        topology = self._predict_single(
            text,
            self.ontology.topologies,
            self.topology_rules,
            default="generic_device_case",
        )
        multistage_cues = (
            "two-stage",
            "two stage",
            "multistage",
            "first stage",
            "second stage",
            "stage 1",
            "stage 2",
            "two amplifiers",
            "cascade of two",
            "overall gain of the two-stage",
        )
        if any(cue in text for cue in multistage_cues):
            return "multistage_amplifier"
        return topology

    def _predict_single(
        self,
        text: str,
        vocabulary: list[str],
        rules: list[CanonicalKeywordRule],
        *,
        default: str,
    ) -> str:
        if not vocabulary:
            return default

        best_label = default
        best_score = 0.0
        for label in vocabulary:
            score = self._label_score(text, label, rules)
            if score > best_score:
                best_label = label
                best_score = score
        return best_label if best_score > 0 else default

    def _predict_multi(
        self,
        text: str,
        vocabulary: list[str],
        *,
        alias_map: dict[str, tuple[str, ...]],
        problem_type: str,
        topology: str,
        problem_type_priors: dict[str, list[str]],
        topology_priors: dict[str, list[str]],
        min_score: float,
        max_labels: int,
    ) -> list[str]:
        problem_prior_set = {normalize_label(label) for label in problem_type_priors.get(problem_type, [])}
        topology_prior_set = {normalize_label(label) for label in topology_priors.get(topology, [])}
        scored: list[tuple[float, str]] = []
        for label in vocabulary:
            normalized = normalize_label(label)
            score = self._label_score(text, normalized, [], alias_map=alias_map)
            if normalized in problem_prior_set:
                score += 0.8
            if normalized in topology_prior_set:
                score += 1.0
            if score >= min_score:
                scored.append((score, normalized))
        scored.sort(key=lambda item: (-item[0], item[1]))
        selected: list[str] = []
        seen = set()
        for _, label in scored:
            if label in seen:
                continue
            selected.append(label)
            seen.add(label)
            if len(selected) >= max_labels:
                break
        return normalize_label_list(selected)

    def _label_score(
        self,
        text: str,
        label: str,
        rules: list[CanonicalKeywordRule],
        *,
        alias_map: dict[str, tuple[str, ...]] | None = None,
    ) -> float:
        score = 0.0
        normalized_label = normalize_label(label)
        label_text = normalized_label.replace("_", " ")
        label_tokens = {token for token in _tokenize(normalized_label) if token not in STOPWORDS}
        text_tokens = _tokenize(text)

        if label_text and label_text in text:
            score += 3.5

        overlap = len(label_tokens & text_tokens)
        if overlap:
            score += overlap * 0.8

        for rule in rules:
            if normalize_label(rule.label) != normalized_label:
                continue
            if any(keyword in text for keyword in rule.keywords):
                score += rule.weight

        if alias_map:
            for variant in alias_map.get(normalized_label, ()):
                if variant in text:
                    score += 1.5

        return score

    def _postprocess_tasks(
        self,
        text: str,
        problem_type: str,
        topology: str,
        tasks: list[str],
    ) -> list[str]:
        """Trim overpredicted tasks and add only the strongest regime-specific tasks."""
        selected = list(tasks)
        explicit_task_cues = {
            "construct_small_signal_model": ("small-signal model", "small signal model", "equivalent circuit", "hybrid-pi"),
            "derive_voltage_gain": ("voltage gain", "a_v", "overall gain", "midband gain", "mid-band gain", "open-circuit gain"),
            "find_input_resistance": ("input resistance", "r_in", "rin"),
            "find_output_resistance": ("output resistance", "r_out", "rout"),
            "compute_transconductance": ("transconductance", "overall gm", "g_m", "gm"),
            "determine_operating_region": ("region of operation", "operating region", "saturation", "triode", "cutoff", "forward active"),
            "find_bias_voltage": ("bias voltage", "gate bias", "base bias", "v_bias", "output bias"),
            "find_bias_resistor": ("collector resistor", "drain resistor", "base resistor", "r_c", "r_d"),
            "analyze_transfer_curve": ("transfer curve", "switching point", "vtc", "voltage transfer characteristic", "v_out(v_in)"),
            "compute_noise_margins": ("noise margin", "noise margins", "vih", "vil", "voh", "vol"),
            "analyze_current_mirror": ("current mirror", "mirror ratio", "reference current", "compliance", "widlar", "wilson"),
            "analyze_frequency_response": ("3-db", "3db", "bandwidth", "pole", "miller", "bode", "cutoff frequency"),
        }
        explicit = {
            label
            for label, cues in explicit_task_cues.items()
            if any(cue in text for cue in cues)
        }

        if problem_type in {"transfer_curve_analysis", "current_mirror_analysis", "frequency_response_analysis"}:
            explicit = {
                label for label in explicit
                if label not in {
                    "derive_voltage_gain",
                    "find_input_resistance",
                    "find_output_resistance",
                    "compute_transconductance",
                    "construct_small_signal_model",
                }
                or any(cue in text for cue in explicit_task_cues[label])
            }

        removable_small_signal_bundle = {
            "construct_small_signal_model",
            "derive_voltage_gain",
            "find_input_resistance",
            "find_output_resistance",
            "compute_transconductance",
        }
        if problem_type != "small_signal_analysis":
            selected = [
                label for label in selected
                if label not in removable_small_signal_bundle or label in explicit
            ]

        if problem_type == "transfer_curve_analysis":
            selected = [label for label in selected if label != "perform_half_circuit_analysis"]
            if "analyze_transfer_curve" not in selected:
                selected.append("analyze_transfer_curve")
            if any(cue in text for cue in ("noise margin", "noise margins", "vih", "vil", "voh", "vol")):
                selected.append("compute_noise_margins")

        if problem_type == "current_mirror_analysis":
            if "analyze_current_mirror" not in selected:
                selected.append("analyze_current_mirror")
            selected = [label for label in selected if label != "perform_half_circuit_analysis"]
            selected = [
                label for label in selected
                if label not in {"find_common_mode_gain", "find_differential_gain", "compute_cmrr"}
            ]

        if problem_type == "frequency_response_analysis":
            if "analyze_frequency_response" not in selected:
                selected.append("analyze_frequency_response")

        if problem_type == "transfer_curve_analysis":
            selected = [
                label for label in selected
                if label not in {"find_common_mode_gain", "compute_cmrr", "perform_half_circuit_analysis"}
            ]

        if topology != "differential_pair":
            selected = [label for label in selected if label not in {"find_common_mode_gain", "compute_cmrr"}]

        if topology != "multistage_amplifier":
            selected = [label for label in selected if not (label == "find_bias_resistor" and "first stage" in text and "second stage" in text and label not in explicit)]

        return normalize_label_list(selected)

    def _postprocess_subskills(
        self,
        text: str,
        problem_type: str,
        topology: str,
        tasks: list[str],
        subskills: list[str],
    ) -> list[str]:
        """Trim common subskill spillover after task selection."""
        selected = list(subskills)
        task_set = set(tasks)

        if "construct_small_signal_model" not in task_set:
            selected = [label for label in selected if label != "build_small_signal_equivalent"]
        if "derive_voltage_gain" not in task_set and problem_type != "small_signal_analysis":
            selected = [label for label in selected if label != "relate_gain_to_transconductance_and_load"]
        if "analyze_transfer_curve" not in task_set:
            selected = [label for label in selected if label != "analyze_logic_threshold_conditions"]
        if "analyze_current_mirror" not in task_set and problem_type != "current_mirror_analysis":
            selected = [label for label in selected if label != "apply_current_mirror_constraints"]
        if "analyze_frequency_response" not in task_set and problem_type != "frequency_response_analysis":
            selected = [label for label in selected if label != "derive_time_constant_or_bandwidth"]
        if topology != "differential_pair":
            selected = [label for label in selected if label != "trace_tail_source_behavior"]
        if "determine_operating_region" not in task_set and not any(
            cue in text for cue in ("operating region", "region of operation", "saturation", "triode", "cutoff")
        ):
            selected = [label for label in selected if label != "identify_operating_region_constraints"]

        return normalize_label_list(selected)


def build_canonical_prior_maps(
    entries: list[CanonicalBenchmarkEntry],
    *,
    max_task_labels: int = 10,
    max_subskill_labels: int = 12,
) -> dict[str, dict[str, list[str]]]:
    """Build compact prior maps from the canonical benchmark."""
    task_by_problem_type: dict[str, Counter[str]] = defaultdict(Counter)
    task_by_topology: dict[str, Counter[str]] = defaultdict(Counter)
    subskill_by_problem_type: dict[str, Counter[str]] = defaultdict(Counter)
    subskill_by_topology: dict[str, Counter[str]] = defaultdict(Counter)

    for entry in entries:
        for task in entry.canonical_tasks:
            task_by_problem_type[entry.canonical_problem_type][task] += 1
            task_by_topology[entry.canonical_topology_family][task] += 1
        for subskill in entry.canonical_subskills:
            subskill_by_problem_type[entry.canonical_problem_type][subskill] += 1
            subskill_by_topology[entry.canonical_topology_family][subskill] += 1

    return {
        "tasks_by_problem_type": _compress_prior_counter_map(task_by_problem_type, max_task_labels),
        "tasks_by_topology": _compress_prior_counter_map(task_by_topology, max_task_labels),
        "subskills_by_problem_type": _compress_prior_counter_map(subskill_by_problem_type, max_subskill_labels),
        "subskills_by_topology": _compress_prior_counter_map(subskill_by_topology, max_subskill_labels),
    }


def _compress_prior_counter_map(
    counter_map: dict[str, Counter[str]],
    limit: int,
) -> dict[str, list[str]]:
    compact_map: dict[str, list[str]] = {}
    for parent_label, counts in counter_map.items():
        compact_map[parent_label] = [label for label, _ in counts.most_common(limit)]
    return compact_map

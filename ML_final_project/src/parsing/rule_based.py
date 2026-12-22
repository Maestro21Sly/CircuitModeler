"""Ontology-aware rule baseline for circuit benchmark parsing."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from src.schema.normalization import normalize_label, normalize_text
from src.schema.targets import GoldBenchmarkEntry, PredictionTarget


TOKEN_RE = re.compile(r"[a-z0-9]+")
COMPACT_LABEL_TOKEN_LIMIT = 5
LONG_LABEL_TOKEN_PENALTY_START = 7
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
    "part",
    "figure",
    "circuit",
}


def _tokenize(value: str) -> set[str]:
    return set(TOKEN_RE.findall(normalize_label(value)))


def _count_tokens(value: str) -> int:
    return len(TOKEN_RE.findall(normalize_label(value)))


def _is_compact_label(value: str) -> bool:
    normalized = normalize_label(value)
    token_count = _count_tokens(normalized)
    return token_count <= COMPACT_LABEL_TOKEN_LIMIT or len(normalized) <= 32


def _is_overly_verbose_label(value: str) -> bool:
    normalized = normalize_label(value)
    token_count = _count_tokens(normalized)
    return token_count >= LONG_LABEL_TOKEN_PENALTY_START or len(normalized) >= 55


@dataclass(frozen=True)
class KeywordRule:
    """Single keyword rule for benchmark parsing."""

    label: str
    keywords: tuple[str, ...]
    weight: float = 1.0


@dataclass
class LabelOntology:
    """Observed benchmark vocabularies used to constrain predictions."""

    problem_types: list[str] = field(default_factory=list)
    topologies: list[str] = field(default_factory=list)
    tasks: list[str] = field(default_factory=list)
    solve_subparts_needed: list[str] = field(default_factory=list)
    tasks_by_problem_type: dict[str, list[str]] = field(default_factory=dict)
    tasks_by_topology: dict[str, list[str]] = field(default_factory=dict)
    subskills_by_problem_type: dict[str, list[str]] = field(default_factory=dict)
    subskills_by_topology: dict[str, list[str]] = field(default_factory=dict)


class RuleBasedParser:
    """Heuristic parser that selects labels from the observed gold ontology."""

    def __init__(self, ontology: LabelOntology | None = None) -> None:
        self.ontology = ontology or LabelOntology()
        self.problem_type_rules = [
            KeywordRule("device_electrostatics", ("mos capacitor", "moscap", "flat-band", "sheet charge", "depletion width", "threshold voltage"), 4.0),
            KeywordRule("large_signal_transfer_characteristic", ("transfer characteristic", "switching point", "noise margin", "voh", "vol", "vih", "vil"), 4.0),
            KeywordRule("small_signal_differential_mode", ("differential gain", "half-circuit", "difference-mode"), 4.0),
            KeywordRule("small_signal_common_mode", ("common-mode gain", "common mode", "cmrr"), 4.0),
            KeywordRule("small_signal_parameter_extraction", ("transconductance parameter", "process/device transconductance", "g_m", "overdrive"), 4.0),
            KeywordRule("frequency_response", ("transition frequency", "3-db", "miller", "pole", "bandwidth"), 4.0),
            KeywordRule("current_mirror_analysis", ("current mirror", "mirror ratio", "compliance voltage"), 4.0),
            KeywordRule("small_signal_midband", ("midband", "mid-band"), 3.0),
            KeywordRule("small_signal", ("small-signal", "hybrid-pi", "incremental"), 2.0),
            KeywordRule("large_signal_bias", ("bias", "quiescent", "operating point", "v_bias", "i_bias"), 2.0),
            KeywordRule("large_signal", ("saturation equation", "forward active", "device equation"), 1.5),
        ]
        self.topology_rules = [
            KeywordRule("common_source_current_source_load", ("current-source supply load", "current source load", "common-source amplifier with a current-source"), 5.0),
            KeywordRule("common_source_resistive_load", ("common-source amplifier", "drain is connected to a resistor", "drain resistor"), 4.0),
            KeywordRule("common_source_with_drain_to_gate_feedback", ("drain-to-gate feedback", "drain back to the gate", "feedback resistor r_g from drain to gate"), 5.0),
            KeywordRule("common_collector_emitter_follower", ("common-collector", "emitter follower"), 5.0),
            KeywordRule("nmos_inverter_with_active_pullup", ("nmos inverter with current-source pull-up", "active pull-up", "pull-up device m2"), 5.0),
            KeywordRule("CMOS_inverter", ("cmos inverter", "pmos transistor", "nmos transistor", "both transistors are tied together"), 5.0),
            KeywordRule("differential_pair_with_nonideal_tail_source", ("differential pair", "tail current source", "r_ob"), 5.0),
            KeywordRule("single_nmos_device", ("single long-channel nmos", "single n-channel mosfet", "required transistor width w"), 5.0),
            KeywordRule("two_stage_common_emitter_cascade", ("two-stage ce-ce", "ce-ce amplifier", "collector of q1 directly drives the base of q2"), 5.0),
            KeywordRule("two_stage_logic_chain", ("two-stage logic chain", "collector of q1 is the node v_mid", "drives the base of q2"), 5.0),
            KeywordRule("MOS_capacitor_on_n_type_substrate", ("mos capacitor", "n-type silicon substrate"), 5.0),
            KeywordRule("MOS_capacitor_with_nonzero_body_bias", ("mos capacitor", "v_sb", "body bias"), 5.0),
            KeywordRule("MOS_capacitor_charge_and_capacitance", ("gate charge", "gate-to-source capacitance", "q_g"), 5.0),
            KeywordRule("common_gate_MOS_amplifier", ("common-gate amplifier", "common gate amplifier"), 4.0),
            KeywordRule("common_base_BJT_amplifier", ("common-base amplifier", "common base amplifier"), 4.0),
            KeywordRule("source_follower_with_body_effect", ("source follower", "body effect"), 4.0),
            KeywordRule("source_follower_with_current_source_load", ("source follower", "current source load"), 4.0),
            KeywordRule("simple_MOS_current_source_with_reference_resistor", ("diode-connected reference nmos", "reference resistor", "reference current"), 4.0),
        ]
        self.task_aliases = {
            "r_in": ("rin", "r_in", "input resistance"),
            "r_out": ("rout", "r_out", "output resistance"),
            "r_d": ("rd", "r_d", "drain resistor"),
            "r_c": ("rc", "r_c", "collector resistor"),
            "v_bias": ("v_bias", "vbias", "gate bias", "required gate bias"),
            "v_b": ("v_b", "base bias"),
            "v_m": ("v_m", "switching point"),
            "v_out": ("vout", "v_out", "output voltage"),
            "voltage_gain": ("voltage gain", "gain"),
            "small_signal_gain": ("small-signal gain", "small signal gain"),
            "mid_band_voltage_gain": ("midband gain", "mid-band gain", "midband voltage gain", "mid-band voltage gain"),
            "small_signal_model": ("small-signal model", "small signal model", "hybrid-pi"),
            "mid_band_small_signal_model": ("midband small-signal model", "mid-band small-signal model"),
            "a_dm": ("a_dm", "differential gain"),
            "a_cm": ("a_cm", "common-mode gain"),
            "cmrr": ("cmrr", "common-mode rejection"),
            "g_m": ("g_m", "gm", "transconductance"),
            "k": ("process transconductance", "transconductance parameter", "k_n", "k_p", "solve for k"),
            "w": ("device width", "solve for width", "required transistor width"),
            "design_sizing": ("size", "sizing", "design"),
            "comparison_to_bjt": ("compare to bjt", "comparison to bjt"),
            "mos_operating_region": ("region of operation", "saturation", "triode", "cutoff"),
            "mos_off_range": ("off", "remains off"),
            "node_voltages": ("node voltage", "node voltages"),
            "power_dissipation": ("power dissipation",),
            "logic_thresholds": ("logic threshold", "vih", "vil"),
            "noise_margins": ("noise margin", "noise margins"),
            "logic_thresholds_and_noise_margins": ("logic threshold", "noise margin", "vih", "vil", "voh", "vol"),
            "switching_point_v_m": ("switching point", "v_m"),
            "input_resistance": ("input resistance", "rin"),
            "output_resistance": ("output resistance", "rout"),
            "overall_gm": ("overall g_m", "overall gm"),
            "transition_frequency_for_each_case": ("transition frequency",),
            "cross_case_transition_frequency_comparison": ("compare", "transition frequency"),
        }
        self.task_precision_guards = {
            "r_c": ("collector resistor", "r_c", "rc"),
            "r_d": ("drain resistor", "r_d", "rd"),
            "r_in": ("input resistance", "r_in", "rin"),
            "r_out": ("output resistance", "r_out", "rout"),
            "voltage_gain": ("voltage gain", "gain"),
            "small_signal_gain": ("small-signal gain", "small signal gain"),
            "mid_band_voltage_gain": ("midband gain", "mid-band gain", "midband voltage gain", "mid-band voltage gain"),
            "output_resistance": ("output resistance", "rout"),
            "input_resistance": ("input resistance", "rin"),
            "k": ("solve for k", "transconductance parameter", "k_n", "k_p"),
            "w": ("required transistor width", "solve for width", "device width"),
            "v_bias": ("gate bias", "required gate bias", "v_bias", "vbias"),
            "v_out": ("output voltage", "v_out", "vout"),
        }
        self.subskill_aliases = {
            "solve_dc_operating_point": ("bias", "quiescent", "operating point"),
            "verify_region_of_operation": ("region of operation", "saturation", "cutoff", "forward active"),
            "construct_small_signal_model": ("small-signal model", "small signal model", "hybrid-pi"),
            "construct_small_signal_equivalent_circuit": ("small-signal equivalent circuit", "small signal equivalent circuit"),
            "compute_input_resistance": ("input resistance", "rin"),
            "compute_output_resistance": ("output resistance", "rout"),
            "compute_voltage_gain": ("voltage gain", "gain"),
            "derive_common_mode_gain": ("common-mode gain",),
            "derive_differential_gain": ("differential gain",),
            "compute_cmrr": ("cmrr",),
            "analyze_frequency_response": ("transition frequency", "miller", "bandwidth", "3-db", "3db"),
            "analyze_logic_thresholds": ("logic threshold", "noise margin", "vih", "vil", "voh", "vol"),
            "check_region_of_operation_at_the_bias_point": ("region of operation", "saturation", "forward active"),
            "construct_small_signal_model_with_gm_and_r_o": ("g_m", "gm", "r_o", "ro", "small-signal model"),
            "determine_input_resistance_seen_by_source": ("input resistance", "seen by source"),
            "determine_output_resistance_looking_into_drain_with_input_set_to_zero": ("output resistance", "looking into drain"),
        }

    def predict(self, entry: GoldBenchmarkEntry) -> PredictionTarget:
        text = normalize_text(entry.parser_text()).lower()
        problem_type = self._predict_problem_type(text)
        topology = self._predict_single(
            text,
            self.ontology.topologies,
            self.topology_rules,
            default="unknown_topology",
        )
        return PredictionTarget(
            id=entry.id,
            problem_type=problem_type,
            topology=topology,
            tasks=self._predict_multi(
                text,
                self.ontology.tasks,
                min_score=1.4,
                max_labels=6,
                alias_map=self.task_aliases,
                problem_type=problem_type,
                topology=topology,
                problem_type_priors=self.ontology.tasks_by_problem_type,
                topology_priors=self.ontology.tasks_by_topology,
            ),
            solve_subparts_needed=self._predict_multi(
                text,
                self.ontology.solve_subparts_needed,
                min_score=1.25,
                max_labels=8,
                alias_map=self.subskill_aliases,
                problem_type=problem_type,
                topology=topology,
                problem_type_priors=self.ontology.subskills_by_problem_type,
                topology_priors=self.ontology.subskills_by_topology,
            ),
        )

    def _predict_problem_type(self, text: str) -> str:
        vocabulary = self.ontology.problem_types
        if not vocabulary:
            return "unclassified_problem"

        direct_preferences: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
            (
                "device_electrostatics",
                ("mos capacitor", "moscap", "flat-band", "flat band", "sheet charge", "depletion width"),
                (),
            ),
            (
                "frequency_response",
                ("transition frequency", "bandwidth", "3-db", "3db", "miller", "pole"),
                (),
            ),
            (
                "current_mirror_analysis",
                ("current mirror", "mirror ratio", "compliance voltage"),
                (),
            ),
            (
                "large_signal_transfer_characteristic",
                ("transfer characteristic", "switching point", "noise margin", "logic threshold", "vih", "vil", "voh", "vol"),
                ("quiescent", "bias", "v_bias"),
            ),
            (
                "small_signal_common_mode",
                ("common-mode gain", "common mode", "cmrr"),
                (),
            ),
            (
                "small_signal_differential_mode",
                ("differential gain", "half-circuit", "difference-mode"),
                (),
            ),
            (
                "small_signal_midband",
                ("midband", "mid-band"),
                (),
            ),
            (
                "small_signal_parameter_extraction",
                ("transconductance parameter", "process/device transconductance", "solve for k", "required transistor width"),
                (),
            ),
            (
                "small_signal",
                ("small-signal", "small signal", "hybrid-pi", "incremental"),
                ("switching point", "noise margin"),
            ),
            (
                "large_signal_bias",
                ("bias", "quiescent", "operating point", "v_bias", "i_bias"),
                ("switching point", "noise margin", "vih", "vil"),
            ),
            (
                "large_signal_dc",
                ("dc operating point", "dc analysis"),
                (),
            ),
            (
                "large_signal",
                ("forward active", "saturation equation", "device equation"),
                (),
            ),
        ]

        best_label = "unclassified_problem"
        best_score = 0.0
        normalized_vocab = {normalize_label(label): label for label in vocabulary}
        for label_key, positives, negatives in direct_preferences:
            label = normalized_vocab.get(normalize_label(label_key))
            if not label:
                continue
            if any(phrase in text for phrase in negatives):
                continue
            hits = sum(1 for phrase in positives if phrase in text)
            if hits:
                score = hits * 5.0
                if score > best_score:
                    best_label = label
                    best_score = score

        if best_score > 0:
            return best_label

        return self._predict_single(
            text,
            vocabulary,
            self.problem_type_rules,
            default="unclassified_problem",
        )

    def _predict_single(
        self,
        text: str,
        vocabulary: list[str],
        rules: list[KeywordRule],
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
        min_score: float,
        max_labels: int,
        alias_map: dict[str, tuple[str, ...]],
        problem_type: str,
        topology: str,
        problem_type_priors: dict[str, list[str]],
        topology_priors: dict[str, list[str]],
    ) -> list[str]:
        problem_type_prior_set = {
            normalize_label(label) for label in problem_type_priors.get(problem_type, [])
        }
        topology_prior_set = {
            normalize_label(label) for label in topology_priors.get(topology, [])
        }
        scored = []
        for label in vocabulary:
            score = self._label_score(text, label, [], alias_map=alias_map)
            normalized_label = normalize_label(label)
            alias_hits = self._alias_hits(text, normalized_label, alias_map)
            if alias_map is self.task_aliases and not self._passes_precision_guard(
                text,
                normalized_label,
                alias_hits,
            ):
                continue
            if normalized_label in topology_prior_set:
                score += 1.1
            if normalized_label in problem_type_prior_set:
                score += 0.7

            if topology_prior_set or problem_type_prior_set:
                in_prior = (
                    normalized_label in topology_prior_set
                    or normalized_label in problem_type_prior_set
                )
                if not in_prior and alias_hits == 0 and score < (min_score + 0.8):
                    continue
            if score >= min_score:
                scored.append((score, label))
        scored.sort(key=lambda item: (-item[0], item[1]))
        selected = [label for _, label in scored[: max_labels * 2]]
        return self._prune_multi_labels(selected)[:max_labels]

    def _label_score(
        self,
        text: str,
        label: str,
        rules: list[KeywordRule],
        *,
        alias_map: dict[str, tuple[str, ...]] | None = None,
    ) -> float:
        score = 0.0
        normalized_label = normalize_label(label)
        label_text = normalized_label.replace("_", " ")
        label_tokens = _tokenize(normalized_label)
        text_tokens = _tokenize(text)

        if label_text and label_text in text:
            score += 4.0

        overlap = len(label_tokens & text_tokens)
        if overlap:
            score += overlap * 0.75

        for token in label_tokens:
            if len(token) > 2 and token not in STOPWORDS and token in text:
                score += 0.25

        for rule in rules:
            if normalize_label(rule.label) != normalized_label:
                continue
            if any(keyword in text for keyword in rule.keywords):
                score += rule.weight

        alias_hits = self._alias_hits(text, normalized_label, alias_map or {})
        score += alias_hits

        # Prefer compact canonical labels over long problem-specific strings.
        if _is_overly_verbose_label(normalized_label):
            score -= 1.75
        elif _is_compact_label(normalized_label):
            score += 0.4

        if alias_hits == 0 and _is_overly_verbose_label(normalized_label):
            score -= 0.75
        return score

    @staticmethod
    def _alias_hits(text: str, label: str, aliases: dict[str, tuple[str, ...]]) -> float:
        total = 0.0
        variants = aliases.get(label, ())
        for variant in variants:
            if variant in text:
                total += 1.5
        return total

    def _prune_multi_labels(self, labels: list[str]) -> list[str]:
        kept: list[str] = []
        seen = set()
        compact_labels_by_tokens: dict[frozenset[str], str] = {}
        for label in labels:
            normalized = normalize_label(label)
            if normalized in seen:
                continue
            token_key = frozenset(_tokenize(normalized))
            existing_compact = compact_labels_by_tokens.get(token_key)
            if existing_compact and _is_overly_verbose_label(normalized):
                continue
            if any(self._is_redundant_multi_label(normalized, normalize_label(existing)) for existing in kept):
                continue
            kept.append(label)
            seen.add(normalized)
            if _is_compact_label(normalized):
                compact_labels_by_tokens[token_key] = normalized
        return kept

    @staticmethod
    def _is_redundant_multi_label(candidate: str, existing: str) -> bool:
        candidate_tokens = _tokenize(candidate)
        existing_tokens = _tokenize(existing)
        if not candidate_tokens or not existing_tokens:
            return False
        if existing_tokens <= candidate_tokens and len(candidate_tokens) - len(existing_tokens) >= 2:
            return True
        if existing in candidate and _is_overly_verbose_label(candidate):
            return True
        if candidate_tokens == existing_tokens and _is_overly_verbose_label(candidate):
            return True
        return False

    def _passes_precision_guard(self, text: str, label: str, alias_hits: float) -> bool:
        required_markers = self.task_precision_guards.get(label)
        if not required_markers:
            return True
        if any(marker in text for marker in required_markers):
            return True
        if alias_hits >= 1.5:
            return True
        return False


def build_label_prior_maps(
    entries: list[GoldBenchmarkEntry],
    *,
    max_task_labels: int = 12,
    max_subskill_labels: int = 16,
) -> dict[str, dict[str, list[str]]]:
    """Build compact prior maps from the observed gold benchmark."""
    task_by_problem_type: dict[str, Counter[str]] = defaultdict(Counter)
    task_by_topology: dict[str, Counter[str]] = defaultdict(Counter)
    subskill_by_problem_type: dict[str, Counter[str]] = defaultdict(Counter)
    subskill_by_topology: dict[str, Counter[str]] = defaultdict(Counter)

    for entry in entries:
        problem_type = entry.primary_problem_type()
        topology = entry.topology
        for task in entry.primary_tasks():
            if not task:
                continue
            task_by_problem_type[problem_type][task] += 1
            task_by_topology[topology][task] += 1
        for subskill in entry.solve_subparts_needed:
            if not subskill:
                continue
            subskill_by_problem_type[problem_type][subskill] += 1
            subskill_by_topology[topology][subskill] += 1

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
        ranked = sorted(
            counts.items(),
            key=lambda item: (
                -item[1],
                _is_overly_verbose_label(item[0]),
                _count_tokens(item[0]),
                item[0],
            ),
        )
        selected: list[str] = []
        for label, _ in ranked:
            if any(
                RuleBasedParser._is_redundant_multi_label(
                    normalize_label(label),
                    normalize_label(existing),
                )
                for existing in selected
            ):
                continue
            selected.append(label)
            if len(selected) >= limit:
                break
        compact_map[parent_label] = selected
    return compact_map

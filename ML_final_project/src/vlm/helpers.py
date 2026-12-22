"""Helpers for postprocessing and evaluating VLM figure outputs."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import json
import re


TOPOLOGY_VOCAB = [
    "common_source",
    "inverter_or_logic_gate",
    "differential_pair",
    "multistage_amplifier",
    "follower",
    "generic_device_case",
    "common_emitter",
    "current_mirror",
    "cascode",
    "mos_capacitor",
    "common_gate_or_base",
]

TOPOLOGY_ALIASES = {
    "common_collector": "follower",
    "common_collector_oremitter_follower": "follower",
    "common_collector_or_emitter_follower": "follower",
    "emitter_follower": "follower",
    "source_follower": "follower",
    "common_base": "common_gate_or_base",
    "common_gate": "common_gate_or_base",
}

COMPONENT_PATTERNS: dict[str, re.Pattern[str]] = {
    "mosfet": re.compile(r"\b(nmos|pmos|mosfet|mos)\b", re.IGNORECASE),
    "bjt": re.compile(r"\b(bjt|npn|pnp)\b", re.IGNORECASE),
    "resistor": re.compile(r"\b(resistor|r_[a-z0-9]+|r[a-z]?\b)\b", re.IGNORECASE),
    "capacitor": re.compile(r"\b(capacitor|c_[a-z0-9]+|c[a-z]?\b)\b", re.IGNORECASE),
    "current_source": re.compile(r"\b(current source|i_sup|i_bias|tail current)\b", re.IGNORECASE),
    "signal_source": re.compile(r"\b(signal source|v_s\b|v_in\b|input signal)\b", re.IGNORECASE),
    "bias_source": re.compile(r"\b(v_bias|bias source|dc bias)\b", re.IGNORECASE),
    "load": re.compile(r"\b(load resistor|load|r_l\b)\b", re.IGNORECASE),
    "differential_pair": re.compile(r"\b(differential pair|differential amplifier|differential)\b", re.IGNORECASE),
    "current_mirror": re.compile(r"\b(current mirror|mirror load|mirror tail)\b", re.IGNORECASE),
}

_WHITESPACE_RE = re.compile(r"\s+")
_SEPARATOR_RE = re.compile(r"[\s\-]+")


def normalize_text(value: str) -> str:
    return _WHITESPACE_RE.sub(" ", value.strip())


def normalize_label(value: str) -> str:
    collapsed = normalize_text(value).lower()
    return _SEPARATOR_RE.sub("_", collapsed)


def normalize_label_list(values: list[str]) -> list[str]:
    normalized = {normalize_label(value) for value in values if value and value.strip()}
    return sorted(normalized)


def extract_first_json_object(text: str) -> str:
    """Extract the first top-level JSON object from a string."""
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in response.")

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    repaired = repair_unterminated_json_object(text[start:])
    if repaired is not None:
        return repaired
    raise ValueError("Unterminated JSON object in response.")


def repair_unterminated_json_object(candidate: str) -> str | None:
    """Best-effort recovery for truncated fenced JSON outputs."""
    trimmed = candidate.strip()
    trimmed = re.sub(r"^```(?:json)?\s*", "", trimmed, flags=re.IGNORECASE)
    trimmed = re.sub(r"\s*```$", "", trimmed)
    trimmed = trimmed.strip()
    if not trimmed.startswith("{"):
        return None

    depth = 0
    in_string = False
    escaped = False
    for char in trimmed:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)

    if in_string:
        trimmed += '"'

    if depth > 0:
        trimmed += "}" * depth

    repaired = re.sub(r",\s*([}\]])", r"\1", trimmed)
    try:
        json.loads(repaired)
    except json.JSONDecodeError:
        return None
    return repaired


def parse_json_object(text: str) -> dict:
    """Parse the first JSON object embedded in a raw response string."""
    value = json.loads(extract_first_json_object(text))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object.")
    return value


@dataclass
class ParsedVLMRecord:
    id: str
    parse_success: bool
    parse_error: str | None
    structured_output: dict | None
    canonical_topology_family: str | None
    predicted_component_tags: list[str]


def _best_vocab_match(value: str, normalized_vocab: dict[str, str]) -> str | None:
    value_tokens = set(value.split("_"))
    best_label: str | None = None
    best_score = 0.0
    for candidate in normalized_vocab:
        candidate_tokens = set(candidate.split("_"))
        if not candidate_tokens:
            continue
        overlap = len(value_tokens & candidate_tokens)
        union = len(value_tokens | candidate_tokens)
        token_jaccard = overlap / union if union else 0.0
        prefix_bonus = 0.15 if candidate.endswith(value) or value.endswith(candidate) else 0.0
        score = token_jaccard + prefix_bonus
        if overlap == 0:
            continue
        if score > best_score:
            best_score = score
            best_label = candidate
    if best_score >= 0.8:
        return best_label
    return None


def canonicalize_topology_hint(value: str | None) -> str | None:
    if not value:
        return None
    normalized_value = normalize_label(value)
    if normalized_value in {"none", "null", "n_a", "na", "not_applicable"}:
        return None
    normalized_vocab = {normalize_label(item): item for item in TOPOLOGY_VOCAB}
    if normalized_value in normalized_vocab:
        return normalized_vocab[normalized_value]
    alias_target = TOPOLOGY_ALIASES.get(normalized_value)
    if alias_target:
        normalized_alias = normalize_label(alias_target)
        if normalized_alias in normalized_vocab:
            return normalized_vocab[normalized_alias]
    for candidate_normalized, candidate_label in normalized_vocab.items():
        if candidate_normalized in normalized_value or normalized_value in candidate_normalized:
            return candidate_label
    best_match = _best_vocab_match(normalized_value, normalized_vocab)
    if best_match is not None:
        return normalized_vocab[best_match]
    return None


def _as_string_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    if isinstance(value, dict):
        values: list[str] = []
        for nested in value.values():
            values.extend(_as_string_list(nested))
        return values
    if isinstance(value, Iterable) and not isinstance(value, (bytes,)):
        values: list[str] = []
        for item in value:
            values.extend(_as_string_list(item))
        return values
    return [str(value)]


def _extract_component_tags_from_text(text: str) -> list[str]:
    tags = [tag for tag, pattern in COMPONENT_PATTERNS.items() if pattern.search(text)]
    return normalize_label_list(tags)


def extract_expected_component_tags(row: dict) -> list[str]:
    joined = " ".join(
        [
            str(row.get("clean_question_text", "")),
            str(row.get("circuit_description", "")),
            jsonish_reference_payload(row.get("reference_device_data", [])),
        ]
    )
    return _extract_component_tags_from_text(joined)


def extract_predicted_component_tags(parsed_output: dict | None) -> list[str]:
    if not parsed_output:
        return []
    text_parts: list[str] = []
    for field in (
        "visible_components",
        "visible_connections",
        "visible_labels_or_values",
        "grounded_summary",
        "device_data_hint",
        "topology_hint",
    ):
        text_parts.extend(_as_string_list(parsed_output.get(field)))
    return _extract_component_tags_from_text(" ".join(text_parts))


def parse_vlm_output_record(row: dict) -> ParsedVLMRecord:
    raw_output = str(row.get("raw_output", ""))
    try:
        structured = parse_json_object(raw_output)
    except Exception as exc:
        return ParsedVLMRecord(
            id=str(row.get("id", "")),
            parse_success=False,
            parse_error=str(exc),
            structured_output=None,
            canonical_topology_family=None,
            predicted_component_tags=[],
        )
    topology_hint = structured.get("topology_hint")
    canonical_topology = canonicalize_topology_hint(topology_hint if isinstance(topology_hint, str) else None)
    predicted_tags = extract_predicted_component_tags(structured)
    return ParsedVLMRecord(
        id=str(row.get("id", "")),
        parse_success=True,
        parse_error=None,
        structured_output=structured,
        canonical_topology_family=canonical_topology,
        predicted_component_tags=predicted_tags,
    )


def jsonish_reference_payload(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)

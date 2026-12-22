"""LLM-backed parser for canonical benchmark labels."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field

from src.prompts.canonical_templates import (
    build_canonical_few_shot_prompt,
    build_canonical_retrieval_augmented_prompt,
    build_canonical_schema_strict_prompt,
    build_canonical_zero_shot_prompt,
)
from src.schema.normalization import normalize_label, normalize_label_list
from src.schema.canonical_targets import CanonicalBenchmarkEntry, CanonicalPredictionTarget

from .canonical_validator import (
    CanonicalPredictionValidationError,
    validate_canonical_prediction,
)
from .json_utils import parse_json_object
from .llm_clients import BaseLLMClient


LOGGER = logging.getLogger(__name__)


COMMON_LABEL_ALIASES: dict[str, dict[str, str]] = {
    "canonical_problem_type": {
        "analyze_current_mirror": "current_mirror_analysis",
    },
    "canonical_topology_family": {
        "common_collector": "follower",
        "common_collector_oremitter_follower": "follower",
        "common_collector_or_emitter_follower": "follower",
        "emitter_follower": "follower",
        "source_follower": "follower",
        "common_base": "common_gate_or_base",
        "common_gate": "common_gate_or_base",
    },
    "canonical_tasks": {
        "compute_input_resistance": "find_input_resistance",
        "compute_output_resistance": "find_output_resistance",
        "compute_voltage_gain": "derive_voltage_gain",
        "find_voltage_gain": "derive_voltage_gain",
        "compute_small_signal_gain": "derive_voltage_gain",
        "find_small_signal_voltage_gain": "derive_voltage_gain",
        "find_mid_band_voltage_gain": "derive_voltage_gain",
        "find_mid_band_gain": "derive_voltage_gain",
        "compute_overall_gain": "derive_voltage_gain",
        "compute_overall_voltage_gain": "derive_voltage_gain",
        "compute_common_mode_gain": "find_common_mode_gain",
        "compute_differential_gain": "find_differential_gain",
        "compute_differential_mode_gain": "find_differential_gain",
        "find_differential_mode_gain": "find_differential_gain",
        "find_cmrr": "compute_cmrr",
        "compute_small_signal_output_resistance": "find_output_resistance",
        "find_small_signal_output_resistance": "find_output_resistance",
        "compute_3_db_angular_frequency": "analyze_frequency_response",
        "find_3_db_frequency": "analyze_frequency_response",
        "find_bandwidth": "analyze_frequency_response",
    },
    "canonical_subskills": {},
}

FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "canonical_problem_type": (
        "canonical_problem_type",
        "problem_type",
        "analysis_type",
        "type",
    ),
    "canonical_topology_family": (
        "canonical_topology_family",
        "topology_family",
        "topology",
        "family",
        "circuit_family",
    ),
    "canonical_tasks": (
        "canonical_tasks",
        "tasks",
        "task_list",
        "predicted_tasks",
    ),
    "canonical_subskills": (
        "canonical_subskills",
        "subskills",
        "skills",
        "skill_list",
        "predicted_subskills",
    ),
}


@dataclass
class CanonicalLLMParseEvent:
    """One parser event used for fallback diagnostics."""

    id: str
    used_fallback: bool
    status: str
    error: str | None = None
    raw_response: str | None = None


@dataclass
class CanonicalLLMParserStats:
    """Aggregated LLM parser diagnostics for one run."""

    total_examples: int = 0
    llm_success_count: int = 0
    llm_fallback_count: int = 0
    hard_failure_count: int = 0
    events: list[CanonicalLLMParseEvent] = field(default_factory=list)

    def as_dict(self) -> dict:
        fallback_rate = self.llm_fallback_count / self.total_examples if self.total_examples else 0.0
        success_rate = self.llm_success_count / self.total_examples if self.total_examples else 0.0
        return {
            "total_examples": self.total_examples,
            "llm_success_count": self.llm_success_count,
            "llm_fallback_count": self.llm_fallback_count,
            "hard_failure_count": self.hard_failure_count,
            "llm_success_rate": success_rate,
            "llm_fallback_rate": fallback_rate,
        }


class CanonicalLLMStructuredParser:
    """Structured parser that predicts canonical benchmark labels through an LLM client."""

    def __init__(
        self,
        client: BaseLLMClient,
        *,
        problem_type_vocab: list[str],
        topology_vocab: list[str],
        task_vocab: list[str],
        subskill_vocab: list[str],
        prompt_style: str = "zero_shot",
        fallback_parser: object | None = None,
        retriever: object | None = None,
        retrieval_top_k: int = 3,
        record_raw_failures: bool = True,
        max_raw_failures: int = 100,
    ) -> None:
        if prompt_style not in {"zero_shot", "few_shot", "retrieval_augmented", "schema_strict"}:
            raise ValueError(
                "prompt_style must be 'zero_shot', 'few_shot', 'retrieval_augmented', or 'schema_strict'."
            )
        self.client = client
        self.problem_type_vocab = problem_type_vocab
        self.topology_vocab = topology_vocab
        self.task_vocab = task_vocab
        self.subskill_vocab = subskill_vocab
        self.prompt_style = prompt_style
        self.fallback_parser = fallback_parser
        self.retriever = retriever
        self.retrieval_top_k = retrieval_top_k
        self.record_raw_failures = record_raw_failures
        self.max_raw_failures = max_raw_failures
        self.stats = CanonicalLLMParserStats()
        self._normalized_problem_type_vocab = self._build_vocab_map(problem_type_vocab)
        self._normalized_topology_vocab = self._build_vocab_map(topology_vocab)
        self._normalized_task_vocab = self._build_vocab_map(task_vocab)
        self._normalized_subskill_vocab = self._build_vocab_map(subskill_vocab)

    def predict(self, entry: CanonicalBenchmarkEntry) -> CanonicalPredictionTarget:
        prompt = self._build_prompt(entry.description)
        self.stats.total_examples += 1
        raw_response: str | None = None
        try:
            raw_response = self.client.generate(
                prompt,
                metadata={"id": entry.id, "input_text": entry.description},
            )
            prediction = self._build_prediction_from_raw_response(raw_response, entry)
            self.stats.llm_success_count += 1
            self.stats.events.append(
                CanonicalLLMParseEvent(
                    id=entry.id,
                    used_fallback=False,
                    status="llm_success",
                )
            )
            return prediction
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Canonical LLM parse failed for %s: %s", entry.id, exc)
            if self.fallback_parser is None:
                self.stats.hard_failure_count += 1
                self.stats.events.append(
                    CanonicalLLMParseEvent(
                        id=entry.id,
                        used_fallback=False,
                        status="llm_hard_failure",
                        error=str(exc),
                        raw_response=self._maybe_store_raw_response(raw_response),
                    )
                )
                raise
            fallback_prediction = self.fallback_parser.predict(entry) # type: ignore
            try:
                validated = validate_canonical_prediction(
                    fallback_prediction.model_dump(),
                    problem_type_vocab=self.problem_type_vocab,
                    topology_vocab=self.topology_vocab,
                    task_vocab=self.task_vocab,
                    subskill_vocab=self.subskill_vocab,
                )
                self.stats.llm_fallback_count += 1
                self.stats.events.append(
                    CanonicalLLMParseEvent(
                        id=entry.id,
                        used_fallback=True,
                        status="llm_fallback",
                        error=str(exc),
                        raw_response=self._maybe_store_raw_response(raw_response),
                    )
                )
                return validated
            except CanonicalPredictionValidationError as validation_error:
                self.stats.hard_failure_count += 1
                self.stats.events.append(
                    CanonicalLLMParseEvent(
                        id=entry.id,
                        used_fallback=True,
                        status="fallback_validation_failure",
                        error=str(validation_error),
                        raw_response=self._maybe_store_raw_response(raw_response),
                    )
                )
                raise RuntimeError(
                    f"Fallback canonical parser also failed for {entry.id}: {validation_error}"
                ) from validation_error

    def _build_prediction_from_raw_response(
        self,
        raw_response: str,
        entry: CanonicalBenchmarkEntry,
    ) -> CanonicalPredictionTarget:
        payload = self._parse_response_payload(raw_response, entry)
        try:
            return self._build_prediction_from_payload(payload, entry)
        except CanonicalPredictionValidationError as exc:
            repaired_raw_response = self._attempt_validation_repair(raw_response, entry, str(exc))
            repaired_payload = self._parse_response_payload(repaired_raw_response, entry)
            return self._build_prediction_from_payload(repaired_payload, entry)

    def _build_prediction_from_payload(
        self,
        payload: dict,
        entry: CanonicalBenchmarkEntry,
    ) -> CanonicalPredictionTarget:
        payload = dict(payload)
        payload.setdefault("id", entry.id)
        canonicalized_payload = self._canonicalize_payload(payload)
        return validate_canonical_prediction(
            canonicalized_payload,
            problem_type_vocab=self.problem_type_vocab,
            topology_vocab=self.topology_vocab,
            task_vocab=self.task_vocab,
            subskill_vocab=self.subskill_vocab,
        )

    def _build_prompt(self, problem_text: str) -> str:
        if self.prompt_style == "retrieval_augmented":
            if self.retriever is None:
                raise ValueError("retriever must be provided when prompt_style='retrieval_augmented'.")
            hits = self.retriever.retrieve(problem_text, top_k=self.retrieval_top_k) # type: ignore
            retrieved_context = self._format_retrieval_context(hits)
            return build_canonical_retrieval_augmented_prompt(
                problem_text,
                retrieved_context,
                self.problem_type_vocab,
                self.topology_vocab,
                self.task_vocab,
                self.subskill_vocab,
            )
        if self.prompt_style == "few_shot":
            return build_canonical_few_shot_prompt(
                problem_text,
                self.problem_type_vocab,
                self.topology_vocab,
                self.task_vocab,
                self.subskill_vocab,
            )
        if self.prompt_style == "schema_strict":
            return build_canonical_schema_strict_prompt(
                problem_text,
                self.problem_type_vocab,
                self.topology_vocab,
                self.task_vocab,
                self.subskill_vocab,
            )
        return build_canonical_zero_shot_prompt(
            problem_text,
            self.problem_type_vocab,
            self.topology_vocab,
            self.task_vocab,
            self.subskill_vocab,
        )

    def _parse_response_payload(self, raw_response: str, entry: CanonicalBenchmarkEntry) -> dict:
        try:
            return parse_json_object(raw_response)
        except Exception:
            repaired = self._attempt_json_repair(raw_response, entry)
            return parse_json_object(repaired)

    def _attempt_json_repair(self, raw_response: str, entry: CanonicalBenchmarkEntry) -> str:
        repair_prompt = (
            "You are repairing a failed structured parsing response.\n"
            "Convert the prior answer into exactly one JSON object with these keys only:\n"
            '- "canonical_problem_type"\n'
            '- "canonical_topology_family"\n'
            '- "canonical_tasks"\n'
            '- "canonical_subskills"\n\n'
            "Use only normalized snake_case labels from the approved ontology.\n"
            "Do not include explanations, markdown, or code fences.\n\n"
            f"Allowed canonical_problem_type labels: {', '.join(self.problem_type_vocab)}\n"
            f"Allowed canonical_topology_family labels: {', '.join(self.topology_vocab)}\n"
            f"Allowed canonical_tasks labels: {', '.join(self.task_vocab)}\n"
            f"Allowed canonical_subskills labels: {', '.join(self.subskill_vocab)}\n\n"
            "Original problem statement:\n"
            f"{entry.description}\n\n"
            "Prior model output to repair:\n"
            f"{raw_response}\n\n"
            "Return only the JSON object.\n"
        )
        return self.client.generate(
            repair_prompt,
            metadata={"id": entry.id, "input_text": entry.description, "repair_attempt": True},
        )

    def _attempt_validation_repair(
        self,
        raw_response: str,
        entry: CanonicalBenchmarkEntry,
        validation_error: str,
    ) -> str:
        repair_prompt = (
            "You are repairing a structured parsing response that produced invalid ontology labels.\n"
            "Return exactly one JSON object with these keys only:\n"
            '- "canonical_problem_type"\n'
            '- "canonical_topology_family"\n'
            '- "canonical_tasks"\n'
            '- "canonical_subskills"\n\n'
            "Requirements:\n"
            "- Use only normalized snake_case labels from the approved ontology.\n"
            "- If a field is missing, infer the closest valid value from the problem statement.\n"
            "- Return lists for canonical_tasks and canonical_subskills, even if they contain only one item.\n"
            "- Do not include explanations, markdown, or code fences.\n\n"
            f"Allowed canonical_problem_type labels: {', '.join(self.problem_type_vocab)}\n"
            f"Allowed canonical_topology_family labels: {', '.join(self.topology_vocab)}\n"
            f"Allowed canonical_tasks labels: {', '.join(self.task_vocab)}\n"
            f"Allowed canonical_subskills labels: {', '.join(self.subskill_vocab)}\n\n"
            "Original problem statement:\n"
            f"{entry.description}\n\n"
            "Why the prior response was invalid:\n"
            f"{validation_error}\n\n"
            "Prior model output to repair:\n"
            f"{raw_response}\n\n"
            "Return only the repaired JSON object.\n"
        )
        return self.client.generate(
            repair_prompt,
            metadata={
                "id": entry.id,
                "input_text": entry.description,
                "validation_repair_attempt": True,
            },
        )

    @staticmethod
    def _format_retrieval_context(hits: list[object]) -> str:
        if not hits:
            return "(none)"
        lines: list[str] = []
        for rank, hit in enumerate(hits, start=1):
            snippet = " ".join(str(hit.text).split()) # type: ignore
            lines.append(
                f"[Hit {rank}] topic={hit.topic_hint}; source={hit.source_file}; " # type: ignore
                f"pages={hit.page_start}-{hit.page_end}; text={snippet}" # type: ignore
            )
        return "\n".join(lines)

    def _maybe_store_raw_response(self, raw_response: str | None) -> str | None:
        if not self.record_raw_failures or raw_response is None:
            return None
        stored_count = sum(1 for event in self.stats.events if event.raw_response is not None)
        if stored_count >= self.max_raw_failures:
            return None
        return raw_response

    @staticmethod
    def _build_vocab_map(vocab: list[str]) -> dict[str, str]:
        return {normalize_label(label): label for label in vocab}

    def _canonicalize_payload(self, payload: dict) -> dict:
        payload = self._normalize_payload_shape(payload)
        canonicalized = dict(payload)
        canonicalized["canonical_problem_type"] = self._canonicalize_scalar(
            payload.get("canonical_problem_type"),
            self._normalized_problem_type_vocab,
            field_name="canonical_problem_type",
        )
        canonicalized["canonical_topology_family"] = self._canonicalize_scalar(
            payload.get("canonical_topology_family"),
            self._normalized_topology_vocab,
            field_name="canonical_topology_family",
        )
        canonicalized["canonical_tasks"] = self._canonicalize_list(
            payload.get("canonical_tasks"),
            self._normalized_task_vocab,
            field_name="canonical_tasks",
        )
        canonicalized["canonical_subskills"] = self._canonicalize_list(
            payload.get("canonical_subskills"),
            self._normalized_subskill_vocab,
            field_name="canonical_subskills",
        )
        return canonicalized

    def _normalize_payload_shape(self, payload: dict) -> dict:
        normalized_payload = dict(payload)
        for canonical_field, aliases in FIELD_ALIASES.items():
            if canonical_field in normalized_payload and normalized_payload.get(canonical_field) is not None:
                continue
            for alias in aliases:
                if alias in normalized_payload and normalized_payload.get(alias) is not None:
                    normalized_payload[canonical_field] = normalized_payload[alias]
                    break
        return normalized_payload

    def _canonicalize_scalar(
        self,
        value: object,
        normalized_vocab: dict[str, str],
        *,
        field_name: str,
    ) -> str:
        extracted = self._extract_scalar_string(value)
        if extracted is None:
            raise CanonicalPredictionValidationError(f"Missing required field '{field_name}'.")
        repaired = self._repair_label(extracted, normalized_vocab, field_name=field_name)
        if repaired is None:
            raise CanonicalPredictionValidationError(
                f"Field '{field_name}' is outside the approved vocabulary: {extracted}"
            )
        return repaired

    def _canonicalize_list(
        self,
        values: object,
        normalized_vocab: dict[str, str],
        *,
        field_name: str,
    ) -> list[str]:
        if values is None:
            return []
        coerced_values = self._extract_label_candidates(values)
        if coerced_values is None:
            raise CanonicalPredictionValidationError(f"Expected '{field_name}' to be a list of strings.")
        repaired: list[str] = []
        for value in coerced_values:
            candidate = self._repair_label(value, normalized_vocab, field_name=field_name)
            if candidate is not None:
                repaired.append(candidate)
        return normalize_label_list(repaired)

    @classmethod
    def _extract_scalar_string(cls, value: object) -> str | None:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        if isinstance(value, dict):
            for key in ("label", "value", "name", "prediction", "primary", "topology", "family", "type"):
                candidate = value.get(key)
                if isinstance(candidate, str) and candidate.strip():
                    return candidate.strip()
            return None
        if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
            for item in value:
                extracted = cls._extract_scalar_string(item)
                if extracted is not None:
                    return extracted
        return None

    @classmethod
    def _extract_label_candidates(cls, values: object) -> list[str] | None:
        if isinstance(values, str):
            split_values = cls._split_label_string(values)
            return split_values or None
        if isinstance(values, dict):
            for key in ("labels", "items", "values", "tasks", "subskills", "predictions"):
                if key in values:
                    nested = cls._extract_label_candidates(values[key])
                    if nested:
                        return nested
            extracted = cls._extract_scalar_string(values)
            return [extracted] if extracted is not None else None
        if not isinstance(values, Iterable) or isinstance(values, (bytes,)):
            return None

        extracted_values: list[str] = []
        for value in values:
            if isinstance(value, str):
                extracted_values.extend(cls._split_label_string(value))
                continue
            scalar = cls._extract_scalar_string(value)
            if scalar is not None:
                extracted_values.append(scalar)
        return extracted_values

    @staticmethod
    def _split_label_string(value: str) -> list[str]:
        cleaned = value.strip()
        if not cleaned:
            return []
        normalized = cleaned.replace("\n", ",").replace(";", ",").replace("|", ",")
        parts = [part.strip(" -*\t\r\"'") for part in normalized.split(",")]
        return [part for part in parts if part]

    def _repair_label(
        self,
        value: str,
        normalized_vocab: dict[str, str],
        *,
        field_name: str,
    ) -> str | None:
        normalized = normalize_label(value)
        if normalized in {"none", "null", "n_a", "na", "not_applicable"}:
            return None
        if normalized in normalized_vocab:
            return normalized_vocab[normalized]

        alias_target = COMMON_LABEL_ALIASES.get(field_name, {}).get(normalized)
        if alias_target is not None:
            aliased = normalize_label(alias_target)
            if aliased in normalized_vocab:
                return normalized_vocab[aliased]

        best_match = self._best_vocab_match(normalized, normalized_vocab)
        if best_match is not None:
            return normalized_vocab[best_match]
        return None

    @staticmethod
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

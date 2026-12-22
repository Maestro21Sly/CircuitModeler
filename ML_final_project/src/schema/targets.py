"""Pydantic models for gold entries and parser outputs."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .normalization import normalize_label_list, normalize_text


class PredictionTarget(BaseModel):
    """Structured prediction emitted by a parser baseline."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str | None = None
    problem_type: str
    topology: str
    tasks: list[str] = Field(default_factory=list)
    solve_subparts_needed: list[str] = Field(default_factory=list)

    @field_validator("problem_type", "topology", mode="before")
    @classmethod
    def _normalize_scalar(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Expected a non-empty string.")
        return normalize_text(value)

    @field_validator("tasks", "solve_subparts_needed", mode="before")
    @classmethod
    def _normalize_lists(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("Expected a list of strings.")
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("Expected list entries to be strings.")
            normalized = normalize_text(item)
            if normalized:
                cleaned.append(normalized)
        return cleaned

    def normalized(self) -> "PredictionTarget":
        """Return a normalized copy for comparison/evaluation."""
        return PredictionTarget(
            id=self.id,
            problem_type=self.problem_type,
            topology=self.topology,
            tasks=normalize_label_list(self.tasks),
            solve_subparts_needed=normalize_label_list(self.solve_subparts_needed),
        )


class GoldBenchmarkEntry(BaseModel):
    """Gold benchmark entry used for evaluation and prompt construction."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    id: str
    source_problem_label: str
    reference_device_data_ids: list[str] = Field(default_factory=list)
    problem_type: str | None = None
    topology: str
    description: str | None = None
    tasks: list[str] = Field(default_factory=list)
    solve_subparts_needed: list[str] = Field(default_factory=list)
    clean_question_text: str | None = None
    circuit_description: str | None = None
    analysis_type: list[str] = Field(default_factory=list)
    requested_outputs: list[str] = Field(default_factory=list)
    known_parameters: dict[str, str] = Field(default_factory=dict)
    required_symbolic_elements: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)

    @field_validator("id", "source_problem_label", "topology", mode="before")
    @classmethod
    def _normalize_required_text(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Expected a non-empty string.")
        return normalize_text(value)

    @field_validator("problem_type", "description", "clean_question_text", "circuit_description", mode="before")
    @classmethod
    def _normalize_optional_text(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            return None
        return normalize_text(value)

    @field_validator(
        "reference_device_data_ids",
        "tasks",
        "solve_subparts_needed",
        "analysis_type",
        "requested_outputs",
        "required_symbolic_elements",
        "assumptions",
        mode="before",
    )
    @classmethod
    def _normalize_string_lists(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("Expected a list of strings.")
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("Expected list entries to be strings.")
            normalized = normalize_text(item)
            if normalized:
                cleaned.append(normalized)
        return cleaned

    @field_validator("known_parameters", mode="before")
    @classmethod
    def _normalize_parameter_map(cls, value: Any) -> dict[str, str]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("Expected known_parameters to be a dictionary.")
        cleaned: dict[str, str] = {}
        for key, raw_value in value.items():
            if not isinstance(key, str):
                raise ValueError("Expected known_parameters keys to be strings.")
            normalized_key = normalize_text(key)
            if not normalized_key:
                continue
            if raw_value is None:
                continue
            if isinstance(raw_value, (int, float)):
                cleaned[normalized_key] = str(raw_value)
                continue
            if isinstance(raw_value, str):
                normalized_value = normalize_text(raw_value)
            elif isinstance(raw_value, (list, dict, bool)):
                normalized_value = normalize_text(json.dumps(raw_value, ensure_ascii=True, sort_keys=True))
            else:
                normalized_value = normalize_text(str(raw_value))
            if normalized_value:
                cleaned[normalized_key] = normalized_value
        return cleaned

    @model_validator(mode="after")
    def _check_benchmark_compatibility(self) -> "GoldBenchmarkEntry":
        if not self.description and not self.clean_question_text:
            raise ValueError(
                "Gold benchmark entry must include either 'description' or 'clean_question_text'."
            )
        if not self.problem_type and not self.analysis_type:
            raise ValueError(
                "Gold benchmark entry must include either 'problem_type' or 'analysis_type'."
            )
        return self

    def parser_text(self) -> str:
        """Text shown to the parser baseline."""
        if self.description:
            return self.description
        if self.circuit_description:
            return f"{self.clean_question_text} {self.circuit_description}".strip()
        return self.clean_question_text or ""

    def prediction_target(self) -> PredictionTarget:
        """Project the gold entry onto the prediction schema."""
        return PredictionTarget(
            id=self.id,
            problem_type=self.primary_problem_type(),
            topology=self.topology,
            tasks=self.primary_tasks(),
            solve_subparts_needed=self.solve_subparts_needed,
        )

    def primary_problem_type(self) -> str:
        """Return the benchmark problem type, deriving it if needed."""
        if self.problem_type:
            return self.problem_type
        return self.analysis_type[0]

    def primary_tasks(self) -> list[str]:
        """Return the benchmark task list, deriving it if needed."""
        if self.tasks:
            return self.tasks
        return self.requested_outputs

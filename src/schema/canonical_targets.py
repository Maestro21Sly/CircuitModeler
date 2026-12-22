"""Pydantic models for the frozen-to-canonical benchmark adapter."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .normalization import normalize_label, normalize_label_list, normalize_text


class CanonicalPredictionTarget(BaseModel):
    """Compact prediction target for the next parsing checkpoint."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str | None = None
    canonical_problem_type: str
    canonical_topology_family: str
    canonical_tasks: list[str] = Field(default_factory=list)
    canonical_subskills: list[str] = Field(default_factory=list)

    @field_validator("canonical_problem_type", "canonical_topology_family", mode="before")
    @classmethod
    def _normalize_scalar(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Expected a non-empty string.")
        return normalize_label(value)

    @field_validator("canonical_tasks", "canonical_subskills", mode="before")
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
            normalized = normalize_label(item)
            if normalized:
                cleaned.append(normalized)
        return normalize_label_list(cleaned)


class CanonicalBenchmarkEntry(BaseModel):
    """Derived canonical view built from the frozen benchmark."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str
    source_problem_label: str
    reference_device_data_ids: list[str] = Field(default_factory=list)
    description: str
    original_problem_type: str
    original_topology: str
    original_tasks: list[str] = Field(default_factory=list)
    original_subskills: list[str] = Field(default_factory=list)
    canonical_problem_type: str
    canonical_topology_family: str
    canonical_tasks: list[str] = Field(default_factory=list)
    canonical_subskills: list[str] = Field(default_factory=list)

    @field_validator(
        "id",
        "source_problem_label",
        "description",
        "original_problem_type",
        "original_topology",
        "canonical_problem_type",
        "canonical_topology_family",
        mode="before",
    )
    @classmethod
    def _normalize_required_text(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Expected a non-empty string.")
        return normalize_text(value)

    @field_validator(
        "reference_device_data_ids",
        "original_tasks",
        "original_subskills",
        "canonical_tasks",
        "canonical_subskills",
        mode="before",
    )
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

"""Normalization helpers for structured label comparison."""

from __future__ import annotations

import re


_WHITESPACE_RE = re.compile(r"\s+")
_SEPARATOR_RE = re.compile(r"[\s\-]+")


def normalize_text(value: str) -> str:
    """Normalize free text conservatively for parser inputs."""
    return _WHITESPACE_RE.sub(" ", value.strip())


def normalize_label(value: str) -> str:
    """Normalize structured labels before comparison."""
    collapsed = normalize_text(value).lower()
    return _SEPARATOR_RE.sub("_", collapsed)


def normalize_label_list(values: list[str]) -> list[str]:
    """Normalize, deduplicate, and sort a list of labels."""
    normalized = {normalize_label(value) for value in values if value and value.strip()}
    return sorted(normalized)

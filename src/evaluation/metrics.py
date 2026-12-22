"""Metrics used by the structured parsing benchmark."""

from __future__ import annotations


def exact_match(left: str, right: str) -> float:
    """Return 1.0 if labels match exactly, else 0.0."""
    return float(left == right)


def jaccard_similarity(left: list[str], right: list[str]) -> float:
    """Compute Jaccard similarity between two label lists."""
    left_set = set(left)
    right_set = set(right)
    if not left_set and not right_set:
        return 1.0
    union = left_set | right_set
    intersection = left_set & right_set
    return len(intersection) / len(union)

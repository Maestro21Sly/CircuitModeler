"""Explanation layer: turn the structured solve into a grounded worked solution."""

from .explainer import (
    Explanation,
    ExplanationSection,
    LLMExplainer,
    build_explanation,
    make_llm_explainer_from_env,
)

__all__ = [
    "Explanation",
    "ExplanationSection",
    "LLMExplainer",
    "build_explanation",
    "make_llm_explainer_from_env",
]

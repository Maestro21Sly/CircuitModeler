"""Validation helpers for parser predictions."""

from __future__ import annotations

from pydantic import ValidationError

from src.schema.targets import PredictionTarget


class PredictionValidationError(RuntimeError):
    """Raised when a parser response cannot be validated."""


def validate_prediction(payload: dict) -> PredictionTarget:
    """Validate and return a normalized prediction target."""
    try:
        prediction = PredictionTarget.model_validate(payload)
    except ValidationError as exc:
        raise PredictionValidationError(str(exc)) from exc
    return prediction

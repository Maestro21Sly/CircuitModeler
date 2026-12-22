"""Validation helpers for canonical parser predictions."""

from __future__ import annotations

from pydantic import ValidationError

from src.schema.canonical_targets import CanonicalPredictionTarget
from src.schema.normalization import normalize_label


class CanonicalPredictionValidationError(RuntimeError):
    """Raised when a canonical parser response cannot be validated."""


def _validate_vocab_membership(
    prediction: CanonicalPredictionTarget,
    *,
    problem_type_vocab: list[str] | None = None,
    topology_vocab: list[str] | None = None,
    task_vocab: list[str] | None = None,
    subskill_vocab: list[str] | None = None,
) -> None:
    if problem_type_vocab is not None:
        allowed = {normalize_label(label) for label in problem_type_vocab}
        if normalize_label(prediction.canonical_problem_type) not in allowed:
            raise CanonicalPredictionValidationError(
                "canonical_problem_type is outside the approved vocabulary: "
                f"{prediction.canonical_problem_type}"
            )
    if topology_vocab is not None:
        allowed = {normalize_label(label) for label in topology_vocab}
        if normalize_label(prediction.canonical_topology_family) not in allowed:
            raise CanonicalPredictionValidationError(
                "canonical_topology_family is outside the approved vocabulary: "
                f"{prediction.canonical_topology_family}"
            )
    if task_vocab is not None:
        allowed = {normalize_label(label) for label in task_vocab}
        invalid = [
            task
            for task in prediction.canonical_tasks
            if normalize_label(task) not in allowed
        ]
        if invalid:
            raise CanonicalPredictionValidationError(
                "canonical_tasks contains labels outside the approved vocabulary: "
                + ", ".join(invalid)
            )
    if subskill_vocab is not None:
        allowed = {normalize_label(label) for label in subskill_vocab}
        invalid = [
            subskill
            for subskill in prediction.canonical_subskills
            if normalize_label(subskill) not in allowed
        ]
        if invalid:
            raise CanonicalPredictionValidationError(
                "canonical_subskills contains labels outside the approved vocabulary: "
                + ", ".join(invalid)
            )


def validate_canonical_prediction(
    payload: dict,
    *,
    problem_type_vocab: list[str] | None = None,
    topology_vocab: list[str] | None = None,
    task_vocab: list[str] | None = None,
    subskill_vocab: list[str] | None = None,
) -> CanonicalPredictionTarget:
    """Validate and return a normalized canonical prediction target."""
    try:
        prediction = CanonicalPredictionTarget.model_validate(payload)
    except ValidationError as exc:
        raise CanonicalPredictionValidationError(str(exc)) from exc
    _validate_vocab_membership(
        prediction,
        problem_type_vocab=problem_type_vocab,
        topology_vocab=topology_vocab,
        task_vocab=task_vocab,
        subskill_vocab=subskill_vocab,
    )
    return prediction

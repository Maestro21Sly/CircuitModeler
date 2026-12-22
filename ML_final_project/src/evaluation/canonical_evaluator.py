"""Evaluation loop for canonical parser predictions."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from statistics import mean

from src.schema.canonical_targets import CanonicalBenchmarkEntry, CanonicalPredictionTarget
from src.schema.normalization import normalize_label, normalize_label_list

from .metrics import exact_match, jaccard_similarity


@dataclass
class CanonicalEvaluationArtifacts:
    """Top-level evaluation outputs for canonical parsing."""

    summary: dict
    error_report: list[dict]


def _normalize_prediction(prediction: CanonicalPredictionTarget) -> CanonicalPredictionTarget:
    return CanonicalPredictionTarget(
        id=prediction.id,
        canonical_problem_type=normalize_label(prediction.canonical_problem_type),
        canonical_topology_family=normalize_label(prediction.canonical_topology_family),
        canonical_tasks=normalize_label_list(prediction.canonical_tasks),
        canonical_subskills=normalize_label_list(prediction.canonical_subskills),
    )


def _gold_target(entry: CanonicalBenchmarkEntry) -> CanonicalPredictionTarget:
    return CanonicalPredictionTarget(
        id=entry.id,
        canonical_problem_type=entry.canonical_problem_type,
        canonical_topology_family=entry.canonical_topology_family,
        canonical_tasks=entry.canonical_tasks,
        canonical_subskills=entry.canonical_subskills,
    )


def evaluate_canonical_predictions(
    gold_entries: list[CanonicalBenchmarkEntry],
    predictions: list[CanonicalPredictionTarget],
) -> CanonicalEvaluationArtifacts:
    """Compare canonical predictions against the derived canonical benchmark."""
    gold_by_id = {entry.id: entry for entry in gold_entries}
    pred_by_id = {prediction.id: prediction for prediction in predictions if prediction.id}

    problem_type_scores: list[float] = []
    topology_scores: list[float] = []
    task_scores: list[float] = []
    subskill_scores: list[float] = []
    problem_type_confusion: Counter[tuple[str, str]] = Counter()
    topology_confusion: Counter[tuple[str, str]] = Counter()
    missing_tasks: Counter[str] = Counter()
    extra_tasks: Counter[str] = Counter()
    missing_subskills: Counter[str] = Counter()
    extra_subskills: Counter[str] = Counter()
    error_report: list[dict] = []

    for entry_id, entry in gold_by_id.items():
        gold_target = _normalize_prediction(_gold_target(entry))
        predicted = pred_by_id.get(entry_id)
        if predicted is None:
            predicted = CanonicalPredictionTarget(
                id=entry_id,
                canonical_problem_type="missing_prediction",
                canonical_topology_family="missing_prediction",
                canonical_tasks=[],
                canonical_subskills=[],
            )
        pred_target = _normalize_prediction(predicted)

        problem_type_score = exact_match(
            gold_target.canonical_problem_type,
            pred_target.canonical_problem_type,
        )
        topology_score = exact_match(
            gold_target.canonical_topology_family,
            pred_target.canonical_topology_family,
        )
        tasks_score = jaccard_similarity(gold_target.canonical_tasks, pred_target.canonical_tasks)
        subskills_score = jaccard_similarity(
            gold_target.canonical_subskills,
            pred_target.canonical_subskills,
        )

        problem_type_scores.append(problem_type_score)
        topology_scores.append(topology_score)
        task_scores.append(tasks_score)
        subskill_scores.append(subskills_score)
        problem_type_confusion[(gold_target.canonical_problem_type, pred_target.canonical_problem_type)] += 1
        topology_confusion[(gold_target.canonical_topology_family, pred_target.canonical_topology_family)] += 1

        gold_tasks = set(gold_target.canonical_tasks)
        pred_tasks = set(pred_target.canonical_tasks)
        gold_subskills = set(gold_target.canonical_subskills)
        pred_subskills = set(pred_target.canonical_subskills)

        missing_task_items = sorted(gold_tasks - pred_tasks)
        extra_task_items = sorted(pred_tasks - gold_tasks)
        missing_subskill_items = sorted(gold_subskills - pred_subskills)
        extra_subskill_items = sorted(pred_subskills - gold_subskills)

        for item in missing_task_items:
            missing_tasks[item] += 1
        for item in extra_task_items:
            extra_tasks[item] += 1
        for item in missing_subskill_items:
            missing_subskills[item] += 1
        for item in extra_subskill_items:
            extra_subskills[item] += 1

        if (
            problem_type_score < 1.0
            or topology_score < 1.0
            or missing_task_items
            or extra_task_items
            or missing_subskill_items
            or extra_subskill_items
        ):
            error_report.append(
                {
                    "id": entry_id,
                    "source_problem_label": entry.source_problem_label,
                    "gold_problem_type": gold_target.canonical_problem_type,
                    "pred_problem_type": pred_target.canonical_problem_type,
                    "gold_topology": gold_target.canonical_topology_family,
                    "pred_topology": pred_target.canonical_topology_family,
                    "task_jaccard": tasks_score,
                    "subskill_jaccard": subskills_score,
                    "missing_tasks": missing_task_items,
                    "extra_tasks": extra_task_items,
                    "missing_subskills": missing_subskill_items,
                    "extra_subskills": extra_subskill_items,
                }
            )

    summary = {
        "num_examples": len(gold_entries),
        "num_predictions": len(predictions),
        "canonical_problem_type_exact_match_accuracy": mean(problem_type_scores) if problem_type_scores else 0.0,
        "canonical_topology_exact_match_accuracy": mean(topology_scores) if topology_scores else 0.0,
        "canonical_tasks_jaccard_macro": mean(task_scores) if task_scores else 0.0,
        "canonical_subskills_jaccard_macro": mean(subskill_scores) if subskill_scores else 0.0,
        "canonical_problem_type_confusion": _counter_to_rows(problem_type_confusion),
        "canonical_topology_confusion": _counter_to_rows(topology_confusion),
        "most_frequent_missing_canonical_tasks": _counter_to_labels(missing_tasks),
        "most_frequent_extra_canonical_tasks": _counter_to_labels(extra_tasks),
        "most_frequent_missing_canonical_subskills": _counter_to_labels(missing_subskills),
        "most_frequent_extra_canonical_subskills": _counter_to_labels(extra_subskills),
    }
    return CanonicalEvaluationArtifacts(summary=summary, error_report=error_report)


def _counter_to_rows(counter: Counter[tuple[str, str]]) -> list[dict]:
    return [
        {"gold": gold, "pred": pred, "count": count}
        for (gold, pred), count in counter.most_common()
    ]


def _counter_to_labels(counter: Counter[str]) -> list[dict]:
    return [{"label": label, "count": count} for label, count in counter.most_common()]

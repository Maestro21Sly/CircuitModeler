"""Evaluation loop for structured parsing predictions."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import mean

from src.schema.normalization import normalize_label, normalize_label_list
from src.schema.targets import GoldBenchmarkEntry, PredictionTarget

from .metrics import exact_match, jaccard_similarity


@dataclass
class EvaluationArtifacts:
    """Top-level evaluation outputs."""

    summary: dict
    error_report: list[dict]


def _normalized_gold(entry: GoldBenchmarkEntry) -> PredictionTarget:
    return entry.prediction_target().normalized()


def _normalized_prediction(prediction: PredictionTarget) -> PredictionTarget:
    return prediction.normalized()


def evaluate_predictions(
    gold_entries: list[GoldBenchmarkEntry],
    predictions: list[PredictionTarget],
) -> EvaluationArtifacts:
    """Compare predictions against gold entries and return aggregate artifacts."""
    gold_by_id = {entry.id: entry for entry in gold_entries}
    pred_by_id = {prediction.id: prediction for prediction in predictions if prediction.id}

    problem_type_confusion: Counter[tuple[str, str]] = Counter()
    topology_confusion: Counter[tuple[str, str]] = Counter()
    missing_subskills: Counter[str] = Counter()
    extra_subskills: Counter[str] = Counter()
    missing_tasks: Counter[str] = Counter()
    extra_tasks: Counter[str] = Counter()

    error_report: list[dict] = []
    problem_type_scores: list[float] = []
    topology_scores: list[float] = []
    task_scores: list[float] = []
    subskill_scores: list[float] = []

    for entry_id, gold_entry in gold_by_id.items():
        gold_target = _normalized_gold(gold_entry)
        predicted = pred_by_id.get(entry_id)
        if predicted is None:
            predicted = PredictionTarget(
                id=entry_id,
                problem_type="missing_prediction",
                topology="missing_prediction",
                tasks=[],
                solve_subparts_needed=[],
            )
        pred_target = _normalized_prediction(predicted)

        problem_type_score = exact_match(
            normalize_label(gold_target.problem_type),
            normalize_label(pred_target.problem_type),
        )
        topology_score = exact_match(
            normalize_label(gold_target.topology),
            normalize_label(pred_target.topology),
        )
        tasks_score = jaccard_similarity(
            normalize_label_list(gold_target.tasks),
            normalize_label_list(pred_target.tasks),
        )
        subskills_score = jaccard_similarity(
            normalize_label_list(gold_target.solve_subparts_needed),
            normalize_label_list(pred_target.solve_subparts_needed),
        )

        problem_type_scores.append(problem_type_score)
        topology_scores.append(topology_score)
        task_scores.append(tasks_score)
        subskill_scores.append(subskills_score)

        problem_type_confusion[(gold_target.problem_type, pred_target.problem_type)] += 1
        topology_confusion[(gold_target.topology, pred_target.topology)] += 1

        gold_tasks = set(normalize_label_list(gold_target.tasks))
        pred_tasks = set(normalize_label_list(pred_target.tasks))
        gold_subskills = set(normalize_label_list(gold_target.solve_subparts_needed))
        pred_subskills = set(normalize_label_list(pred_target.solve_subparts_needed))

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
                    "source_problem_label": gold_entry.source_problem_label,
                    "gold_problem_type": gold_target.problem_type,
                    "pred_problem_type": pred_target.problem_type,
                    "gold_topology": gold_target.topology,
                    "pred_topology": pred_target.topology,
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
        "problem_type_exact_match_accuracy": mean(problem_type_scores) if problem_type_scores else 0.0,
        "topology_exact_match_accuracy": mean(topology_scores) if topology_scores else 0.0,
        "tasks_jaccard_macro": mean(task_scores) if task_scores else 0.0,
        "solve_subparts_jaccard_macro": mean(subskill_scores) if subskill_scores else 0.0,
        "problem_type_confusion": _counter_to_ranked_rows(problem_type_confusion),
        "topology_confusion": _counter_to_ranked_rows(topology_confusion),
        "most_frequent_missing_subskills": _counter_to_ranked_labels(missing_subskills),
        "most_frequent_extra_subskills": _counter_to_ranked_labels(extra_subskills),
        "most_frequent_missing_tasks": _counter_to_ranked_labels(missing_tasks),
        "most_frequent_extra_tasks": _counter_to_ranked_labels(extra_tasks),
    }
    return EvaluationArtifacts(summary=summary, error_report=error_report)


def _counter_to_ranked_rows(counter: Counter[tuple[str, str]]) -> list[dict]:
    return [
        {"gold": gold, "pred": pred, "count": count}
        for (gold, pred), count in counter.most_common()
    ]


def _counter_to_ranked_labels(counter: Counter[str]) -> list[dict]:
    return [{"label": label, "count": count} for label, count in counter.most_common()]

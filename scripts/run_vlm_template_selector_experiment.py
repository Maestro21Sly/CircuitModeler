#!/usr/bin/env python3
"""Evaluate fused VLM hints as inference-time features for symbolic-family routing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.template_selection import (
    evaluate_selector,
    label_for_canonical_topology,
    predict_with_confidence,
    train_selector,
)
from src.utils.io import read_jsonl, write_json, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--canonical-path",
        type=Path,
        default=Path("data/benchmark/gold_questions_canonical.jsonl"),
        help="Canonical benchmark JSONL path.",
    )
    parser.add_argument(
        "--vlm-hints-path",
        type=Path,
        default=Path("outputs/vlm/vlm_figure_predictions_fused.jsonl"),
        help="Parsed fused VLM hints JSONL path.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional timestamped run directory. If provided, outputs go to <run-dir>/artifacts/.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Where to save the summary JSON.",
    )
    parser.add_argument(
        "--predictions-out",
        type=Path,
        default=None,
        help="Where to save per-example predictions JSONL.",
    )
    parser.add_argument(
        "--model-type",
        choices=["tfidf_logreg", "embedding_logreg"],
        default="tfidf_logreg",
        help="Which selector family to train.",
    )
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence-transformers model used when --model-type embedding_logreg.",
    )
    return parser.parse_args()


def resolve_outputs(
    run_dir: Path | None,
    summary_out: Path | None,
    predictions_out: Path | None,
) -> tuple[Path, Path]:
    if run_dir is not None:
        artifacts_dir = run_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        return (
            summary_out or artifacts_dir / "vlm_template_selector_summary.json",
            predictions_out or artifacts_dir / "vlm_template_selector_predictions.jsonl",
        )
    base_dir = Path("outputs/vlm")
    base_dir.mkdir(parents=True, exist_ok=True)
    return (
        summary_out or base_dir / "vlm_template_selector_summary.json",
        predictions_out or base_dir / "vlm_template_selector_predictions.jsonl",
    )


def build_vlm_selector_hint_text(hint_row: dict) -> str:
    lines: list[str] = []
    topology = str(hint_row.get("canonical_topology_family", "")).strip()
    if topology:
        lines.append(f"figure_topology_family: {topology}")

    component_tags = hint_row.get("predicted_component_tags")
    if isinstance(component_tags, list):
        cleaned_tags = [str(tag).strip() for tag in component_tags if str(tag).strip()]
        if cleaned_tags:
            lines.append(f"visible_component_tags: {', '.join(cleaned_tags[:12])}")

    structured = hint_row.get("structured_output")
    if isinstance(structured, dict):
        device_data_hint = structured.get("device_data_hint")
        if isinstance(device_data_hint, list):
            cleaned = [str(item).strip() for item in device_data_hint if str(item).strip()]
            if cleaned:
                lines.append(f"device_data_hint: {', '.join(cleaned[:8])}")

    return "\n".join(lines)


def build_rows(canonical_path: Path) -> list[dict[str, str]]:
    rows = read_jsonl(canonical_path)
    return [
        {
            "id": row["id"],
            "text": row["description"],
            "label": label_for_canonical_topology(row["canonical_topology_family"]),
            "canonical_topology_family": row["canonical_topology_family"],
        }
        for row in rows
        if isinstance(row, dict)
        and row.get("id")
        and row.get("description")
        and row.get("canonical_topology_family")
    ]


def main() -> int:
    args = parse_args()
    summary_out, predictions_out = resolve_outputs(args.run_dir, args.summary_out, args.predictions_out)

    canonical_rows = build_rows(args.canonical_path)
    hint_rows = {
        row["id"]: row
        for row in read_jsonl(args.vlm_hints_path)
        if isinstance(row, dict) and row.get("id")
    }

    eval_rows = [row for row in canonical_rows if row["id"] in hint_rows]
    train_rows = [row for row in canonical_rows if row["id"] not in hint_rows]
    if not eval_rows:
        raise ValueError("No canonical rows matched ids in --vlm-hints-path.")

    selector = train_selector(
        [row["text"] for row in train_rows],
        [row["label"] for row in train_rows],
        model_type=args.model_type,
        embedding_model=args.embedding_model,
    )

    eval_texts = [row["text"] for row in eval_rows]
    eval_texts_with_vlm = []
    for row in eval_rows:
        hint_text = build_vlm_selector_hint_text(hint_rows[row["id"]])
        if hint_text:
            eval_texts_with_vlm.append(f"{row['text']}\n\nFigure-grounded VLM hints:\n{hint_text}")
        else:
            eval_texts_with_vlm.append(row["text"])

    gold_labels = [row["label"] for row in eval_rows]
    text_only_metrics = evaluate_selector(selector, eval_texts, gold_labels)
    vlm_augmented_metrics = evaluate_selector(selector, eval_texts_with_vlm, gold_labels)

    text_only_predictions = predict_with_confidence(selector, eval_texts)
    vlm_augmented_predictions = predict_with_confidence(selector, eval_texts_with_vlm)

    prediction_rows = []
    changed_prediction_count = 0
    improved_prediction_count = 0
    worsened_prediction_count = 0
    for row, text_pred, vlm_pred in zip(eval_rows, text_only_predictions, vlm_augmented_predictions):
        text_correct = float(text_pred.label == row["label"])
        vlm_correct = float(vlm_pred.label == row["label"])
        if text_pred.label != vlm_pred.label:
            changed_prediction_count += 1
        if vlm_correct > text_correct:
            improved_prediction_count += 1
        elif vlm_correct < text_correct:
            worsened_prediction_count += 1
        prediction_rows.append(
            {
                "id": row["id"],
                "gold_template_family": row["label"],
                "canonical_topology_family": row["canonical_topology_family"],
                "text_only_pred_template_family": text_pred.label,
                "text_only_confidence": text_pred.confidence,
                "text_only_margin": text_pred.margin,
                "text_only_correct": text_correct,
                "vlm_augmented_pred_template_family": vlm_pred.label,
                "vlm_augmented_confidence": vlm_pred.confidence,
                "vlm_augmented_margin": vlm_pred.margin,
                "vlm_augmented_correct": vlm_correct,
                "prediction_changed_with_vlm": text_pred.label != vlm_pred.label,
                "improved_with_vlm": vlm_correct > text_correct,
                "worsened_with_vlm": vlm_correct < text_correct,
            }
        )

    summary = {
        "task": "vlm_template_selector_experiment",
        "model": {
            "model_type": args.model_type,
            "embedding_model": args.embedding_model if args.model_type == "embedding_logreg" else None,
        },
        "vlm_hints_path": str(args.vlm_hints_path),
        "train_size": len(train_rows),
        "eval_size": len(eval_rows),
        "text_only_metrics": text_only_metrics,
        "vlm_augmented_metrics": vlm_augmented_metrics,
        "metric_delta": {
            "accuracy_delta": vlm_augmented_metrics["accuracy"] - text_only_metrics["accuracy"],
            "macro_f1_delta": vlm_augmented_metrics["macro_f1"] - text_only_metrics["macro_f1"],
        },
        "changed_prediction_count": changed_prediction_count,
        "improved_prediction_count": improved_prediction_count,
        "worsened_prediction_count": worsened_prediction_count,
        "outputs": {
            "summary_out": str(summary_out),
            "predictions_out": str(predictions_out),
        },
    }

    write_json(summary_out, summary)
    write_jsonl(predictions_out, prediction_rows)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

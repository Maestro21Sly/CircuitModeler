#!/usr/bin/env python3
"""Compare symbolic template selection with and without embedding-based retrieval augmentation."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval import SemanticChunkRetriever
from src.template_selection import evaluate_selector, label_for_canonical_topology, train_selector
from src.utils.benchmark_io import read_canonical_jsonl, write_json, write_jsonl
from src.utils.io import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--canonical-path",
        type=Path,
        default=Path("data/benchmark/gold_questions_canonical.jsonl"),
        help="Derived canonical benchmark JSONL path.",
    )
    parser.add_argument(
        "--retrieval-chunks",
        type=Path,
        default=Path("data/retrieval/retrieval_chunks.jsonl"),
        help="Retrieval chunk corpus built from explanatory textbook text.",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence-transformers embedding model name.",
    )
    parser.add_argument("--top-k", type=int, default=3, help="How many chunks to retrieve per question.")
    parser.add_argument("--seed", type=int, default=13, help="Random seed for the split.")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Training split ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional timestamped run directory. If provided, outputs are written to <run-dir>/artifacts/.",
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
        help="Where to save split predictions.",
    )
    parser.add_argument(
        "--retrieval-out",
        type=Path,
        default=None,
        help="Where to save retrieval examples JSONL.",
    )
    return parser.parse_args()


def resolve_outputs(
    run_dir: Path | None,
    summary_out: Path | None,
    predictions_out: Path | None,
    retrieval_out: Path | None,
) -> tuple[Path, Path, Path]:
    if run_dir is not None:
        artifacts_dir = run_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        return (
            summary_out or artifacts_dir / "retrieval_template_summary.json",
            predictions_out or artifacts_dir / "retrieval_template_predictions.jsonl",
            retrieval_out or artifacts_dir / "retrieval_template_examples.jsonl",
        )
    return (
        summary_out or Path("outputs/retrieval_template/retrieval_template_summary.json"),
        predictions_out or Path("outputs/retrieval_template/retrieval_template_predictions.jsonl"),
        retrieval_out or Path("outputs/retrieval_template/retrieval_template_examples.jsonl"),
    )


def stratified_split(
    rows: list[dict[str, str]],
    *,
    seed: int,
    train_ratio: float,
    val_ratio: float,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1.")

    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["label"], []).append(row)

    rng = random.Random(seed)
    train: list[dict[str, str]] = []
    val: list[dict[str, str]] = []
    test: list[dict[str, str]] = []

    for label_rows in grouped.values():
        shuffled = list(label_rows)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        if n_train + n_val >= n:
            n_train = max(1, n - 2) if n >= 3 else max(1, n - 1)
            n_val = 1 if n - n_train >= 2 else 0
        train.extend(shuffled[:n_train])
        val.extend(shuffled[n_train : n_train + n_val])
        test.extend(shuffled[n_train + n_val :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def build_rows(canonical_path: Path) -> list[dict[str, str]]:
    canonical_entries = read_canonical_jsonl(canonical_path)
    return [
        {
            "id": entry.id,
            "text": entry.description,
            "label": label_for_canonical_topology(entry.canonical_topology_family),
            "canonical_topology_family": entry.canonical_topology_family,
        }
        for entry in canonical_entries
    ]


def augment_rows(rows: list[dict[str, str]], retriever: SemanticChunkRetriever, *, top_k: int) -> list[dict[str, str]]:
    augmented: list[dict[str, str]] = []
    for row in rows:
        augmented.append({**row, "text": retriever.augment_text(row["text"], top_k=top_k)})
    return augmented


def metric_delta(base_metrics: dict, augmented_metrics: dict) -> dict[str, float]:
    return {
        "accuracy_delta": augmented_metrics["accuracy"] - base_metrics["accuracy"],
        "macro_f1_delta": augmented_metrics["macro_f1"] - base_metrics["macro_f1"],
    }


def main() -> None:
    args = parse_args()
    summary_out, predictions_out, retrieval_out = resolve_outputs(
        args.run_dir,
        args.summary_out,
        args.predictions_out,
        args.retrieval_out,
    )

    rows = build_rows(args.canonical_path)
    train_rows, val_rows, test_rows = stratified_split(
        rows,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )

    retrieval_chunks = read_jsonl(args.retrieval_chunks)
    retriever = SemanticChunkRetriever(
        retrieval_chunks,
        model_name=args.embedding_model,
    )

    augmented_train_rows = augment_rows(train_rows, retriever, top_k=args.top_k)
    augmented_val_rows = augment_rows(val_rows, retriever, top_k=args.top_k)
    augmented_test_rows = augment_rows(test_rows, retriever, top_k=args.top_k)

    baseline_artifacts = train_selector(
        [row["text"] for row in train_rows],
        [row["label"] for row in train_rows],
    )
    retrieval_artifacts = train_selector(
        [row["text"] for row in augmented_train_rows],
        [row["label"] for row in augmented_train_rows],
    )

    baseline_train_metrics = evaluate_selector(
        baseline_artifacts,
        [row["text"] for row in train_rows],
        [row["label"] for row in train_rows],
    )
    baseline_val_metrics = evaluate_selector(
        baseline_artifacts,
        [row["text"] for row in val_rows],
        [row["label"] for row in val_rows],
    )
    baseline_test_metrics = evaluate_selector(
        baseline_artifacts,
        [row["text"] for row in test_rows],
        [row["label"] for row in test_rows],
    )

    retrieval_train_metrics = evaluate_selector(
        retrieval_artifacts,
        [row["text"] for row in augmented_train_rows],
        [row["label"] for row in augmented_train_rows],
    )
    retrieval_val_metrics = evaluate_selector(
        retrieval_artifacts,
        [row["text"] for row in augmented_val_rows],
        [row["label"] for row in augmented_val_rows],
    )
    retrieval_test_metrics = evaluate_selector(
        retrieval_artifacts,
        [row["text"] for row in augmented_test_rows],
        [row["label"] for row in augmented_test_rows],
    )

    summary = {
        "task": "symbolic_template_selection_with_retrieval",
        "retrieval": {
            "embedding_model": args.embedding_model,
            "top_k": args.top_k,
            "num_retrieval_chunks": len(retrieval_chunks),
        },
        "label_space": sorted(set(row["label"] for row in rows)),
        "split_ratios": {
            "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio,
            "test_ratio": 1.0 - args.train_ratio - args.val_ratio,
        },
        "split_sizes": {
            "train": len(train_rows),
            "val": len(val_rows),
            "test": len(test_rows),
        },
        "baseline_metrics": {
            "train": baseline_train_metrics,
            "val": baseline_val_metrics,
            "test": baseline_test_metrics,
        },
        "retrieval_augmented_metrics": {
            "train": retrieval_train_metrics,
            "val": retrieval_val_metrics,
            "test": retrieval_test_metrics,
        },
        "metric_deltas": {
            "val": metric_delta(baseline_val_metrics, retrieval_val_metrics),
            "test": metric_delta(baseline_test_metrics, retrieval_test_metrics),
        },
    }

    prediction_rows = []
    split_groups = {
        "train": (train_rows, augmented_train_rows),
        "val": (val_rows, augmented_val_rows),
        "test": (test_rows, augmented_test_rows),
    }
    for split_name, (plain_rows, aug_rows) in split_groups.items():
        baseline_predictions = list(baseline_artifacts.pipeline.predict([row["text"] for row in plain_rows]))
        retrieval_predictions = list(retrieval_artifacts.pipeline.predict([row["text"] for row in aug_rows]))
        for plain_row, baseline_pred, retrieval_pred in zip(plain_rows, baseline_predictions, retrieval_predictions):
            prediction_rows.append(
                {
                    "id": plain_row["id"],
                    "split": split_name,
                    "gold_template_family": plain_row["label"],
                    "baseline_pred_template_family": baseline_pred,
                    "retrieval_pred_template_family": retrieval_pred,
                    "canonical_topology_family": plain_row["canonical_topology_family"],
                }
            )

    retrieval_examples = []
    for split_name, split_rows in (("val", val_rows), ("test", test_rows)):
        for row in split_rows:
            hits = retriever.retrieve(row["text"], top_k=args.top_k)
            retrieval_examples.append(
                {
                    "id": row["id"],
                    "split": split_name,
                    "gold_template_family": row["label"],
                    "canonical_topology_family": row["canonical_topology_family"],
                    "query_text": row["text"],
                    "retrieved_chunks": [
                        {
                            "id": hit.id,
                            "score": hit.score,
                            "topic_hint": hit.topic_hint,
                            "source_file": hit.source_file,
                            "page_start": hit.page_start,
                            "page_end": hit.page_end,
                            "text_preview": " ".join(hit.text.split())[:300],
                        }
                        for hit in hits
                    ],
                }
            )

    write_json(summary_out, summary)
    write_jsonl(predictions_out, prediction_rows)
    write_jsonl(retrieval_out, retrieval_examples)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

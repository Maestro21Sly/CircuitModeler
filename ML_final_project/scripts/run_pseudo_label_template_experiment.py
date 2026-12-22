#!/usr/bin/env python3
"""Evaluate pseudo-label augmentation for symbolic template selection."""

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
        "--pseudo-labeled-path",
        type=Path,
        required=True,
        help="Pseudo-labeled symbolic training JSONL path.",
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
            summary_out or artifacts_dir / "pseudo_label_template_summary.json",
            predictions_out or artifacts_dir / "pseudo_label_template_predictions.jsonl",
        )
    return (
        summary_out or Path("outputs/pseudo_label_template/pseudo_label_template_summary.json"),
        predictions_out or Path("outputs/pseudo_label_template/pseudo_label_template_predictions.jsonl"),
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


def build_gold_rows(canonical_path: Path) -> list[dict[str, str]]:
    canonical_entries = read_canonical_jsonl(canonical_path)
    return [
        {
            "id": entry.id,
            "text": entry.description,
            "label": label_for_canonical_topology(entry.canonical_topology_family),
            "canonical_topology_family": entry.canonical_topology_family,
            "source": "gold",
        }
        for entry in canonical_entries
    ]


def build_pseudo_rows(pseudo_labeled_path: Path) -> list[dict[str, str]]:
    rows = read_jsonl(pseudo_labeled_path)
    return [
        {
            "id": row["id"],
            "text": row["description"],
            "label": row["symbolic_template_family"],
            "canonical_topology_family": row["canonical_topology_family"],
            "source": "pseudo",
        }
        for row in rows
    ]


def augment_rows(rows: list[dict[str, str]], retriever: SemanticChunkRetriever, *, top_k: int) -> list[dict[str, str]]:
    return [{**row, "text": retriever.augment_text(row["text"], top_k=top_k)} for row in rows]


def metric_delta(base_metrics: dict, augmented_metrics: dict) -> dict[str, float]:
    return {
        "accuracy_delta": augmented_metrics["accuracy"] - base_metrics["accuracy"],
        "macro_f1_delta": augmented_metrics["macro_f1"] - base_metrics["macro_f1"],
    }


def main() -> None:
    args = parse_args()
    summary_out, predictions_out = resolve_outputs(
        args.run_dir,
        args.summary_out,
        args.predictions_out,
    )

    gold_rows = build_gold_rows(args.canonical_path)
    pseudo_rows = build_pseudo_rows(args.pseudo_labeled_path)
    gold_train_rows, gold_val_rows, gold_test_rows = stratified_split(
        gold_rows,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )

    retrieval_chunks = read_jsonl(args.retrieval_chunks)
    retriever = SemanticChunkRetriever(retrieval_chunks, model_name=args.embedding_model)

    gold_train_aug = augment_rows(gold_train_rows, retriever, top_k=args.top_k)
    gold_val_aug = augment_rows(gold_val_rows, retriever, top_k=args.top_k)
    gold_test_aug = augment_rows(gold_test_rows, retriever, top_k=args.top_k)
    pseudo_rows_aug = augment_rows(pseudo_rows, retriever, top_k=args.top_k)

    variants = {
        "gold_only": {
            "train_rows": gold_train_rows,
            "eval_val_rows": gold_val_rows,
            "eval_test_rows": gold_test_rows,
        },
        "gold_plus_pseudo": {
            "train_rows": gold_train_rows + pseudo_rows,
            "eval_val_rows": gold_val_rows,
            "eval_test_rows": gold_test_rows,
        },
        "gold_only_retrieval": {
            "train_rows": gold_train_aug,
            "eval_val_rows": gold_val_aug,
            "eval_test_rows": gold_test_aug,
        },
        "gold_plus_pseudo_retrieval": {
            "train_rows": gold_train_aug + pseudo_rows_aug,
            "eval_val_rows": gold_val_aug,
            "eval_test_rows": gold_test_aug,
        },
    }

    summary_variants: dict[str, dict] = {}
    prediction_rows = []

    for variant_name, variant in variants.items():
        artifacts = train_selector(
            [row["text"] for row in variant["train_rows"]],
            [row["label"] for row in variant["train_rows"]],
        )

        train_metrics = evaluate_selector(
            artifacts,
            [row["text"] for row in variant["train_rows"]],
            [row["label"] for row in variant["train_rows"]],
        )
        val_metrics = evaluate_selector(
            artifacts,
            [row["text"] for row in variant["eval_val_rows"]],
            [row["label"] for row in variant["eval_val_rows"]],
        )
        test_metrics = evaluate_selector(
            artifacts,
            [row["text"] for row in variant["eval_test_rows"]],
            [row["label"] for row in variant["eval_test_rows"]],
        )

        summary_variants[variant_name] = {
            "train_size": len(variant["train_rows"]),
            "gold_train_size": len(gold_train_rows),
            "pseudo_rows_added": max(0, len(variant["train_rows"]) - len(gold_train_rows)),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        }

        val_predictions = list(artifacts.pipeline.predict([row["text"] for row in variant["eval_val_rows"]]))
        test_predictions = list(artifacts.pipeline.predict([row["text"] for row in variant["eval_test_rows"]]))
        for split_name, split_rows, split_predictions in (
            ("val", variant["eval_val_rows"], val_predictions),
            ("test", variant["eval_test_rows"], test_predictions),
        ):
            for row, prediction in zip(split_rows, split_predictions):
                prediction_rows.append(
                    {
                        "variant": variant_name,
                        "split": split_name,
                        "id": row["id"],
                        "gold_template_family": row["label"],
                        "pred_template_family": prediction,
                        "canonical_topology_family": row["canonical_topology_family"],
                    }
                )

    summary = {
        "task": "pseudo_label_template_selection",
        "retrieval": {
            "embedding_model": args.embedding_model,
            "top_k": args.top_k,
            "num_retrieval_chunks": len(retrieval_chunks),
        },
        "split_ratios": {
            "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio,
            "test_ratio": 1.0 - args.train_ratio - args.val_ratio,
        },
        "gold_split_sizes": {
            "train": len(gold_train_rows),
            "val": len(gold_val_rows),
            "test": len(gold_test_rows),
        },
        "pseudo_rows_available": len(pseudo_rows),
        "variants": summary_variants,
        "key_deltas": {
            "gold_plus_pseudo_vs_gold_only_test": metric_delta(
                summary_variants["gold_only"]["test_metrics"],
                summary_variants["gold_plus_pseudo"]["test_metrics"],
            ),
            "gold_only_retrieval_vs_gold_only_test": metric_delta(
                summary_variants["gold_only"]["test_metrics"],
                summary_variants["gold_only_retrieval"]["test_metrics"],
            ),
            "gold_plus_pseudo_retrieval_vs_gold_only_retrieval_test": metric_delta(
                summary_variants["gold_only_retrieval"]["test_metrics"],
                summary_variants["gold_plus_pseudo_retrieval"]["test_metrics"],
            ),
        },
    }

    write_json(summary_out, summary)
    write_jsonl(predictions_out, prediction_rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

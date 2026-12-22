#!/usr/bin/env python3
"""Train and evaluate a learned symbolic-template selector on the canonical benchmark."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.template_selection import evaluate_selector, label_for_canonical_topology, train_selector
from src.utils.benchmark_io import read_canonical_jsonl, write_json, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--canonical-path",
        type=Path,
        default=Path("data/benchmark/gold_questions_canonical.jsonl"),
        help="Derived canonical benchmark JSONL path.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional timestamped run directory. If provided, outputs are written to <run-dir>/artifacts/.",
    )
    parser.add_argument("--seed", type=int, default=13, help="Random seed for the split.")
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="Training split ratio.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Validation split ratio.",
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
        "--model-type",
        choices=["tfidf_logreg", "embedding_logreg"],
        default="tfidf_logreg",
        help="Which learned selector family to train.",
    )
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence-transformers model used when --model-type embedding_logreg.",
    )
    return parser.parse_args()


def resolve_outputs(run_dir: Path | None, summary_out: Path | None, predictions_out: Path | None) -> tuple[Path, Path]:
    if run_dir is not None:
        artifacts_dir = run_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        return (
            summary_out or artifacts_dir / "template_selector_summary.json",
            predictions_out or artifacts_dir / "template_selector_predictions.jsonl",
        )
    return (
        summary_out or Path("outputs/template_selector/template_selector_summary.json"),
        predictions_out or Path("outputs/template_selector/template_selector_predictions.jsonl"),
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


def main() -> None:
    args = parse_args()
    summary_out, predictions_out = resolve_outputs(args.run_dir, args.summary_out, args.predictions_out)

    canonical_entries = read_canonical_jsonl(args.canonical_path)
    rows = [
        {
            "id": entry.id,
            "text": entry.description,
            "label": label_for_canonical_topology(entry.canonical_topology_family),
            "canonical_topology_family": entry.canonical_topology_family,
        }
        for entry in canonical_entries
    ]
    train_rows, val_rows, test_rows = stratified_split(
        rows,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )

    artifacts = train_selector(
        [row["text"] for row in train_rows],
        [row["label"] for row in train_rows],
        model_type=args.model_type,
        embedding_model=args.embedding_model,
    )

    summary = {
        "task": "symbolic_template_selection",
        "model": {
            "model_type": args.model_type,
            "embedding_model": args.embedding_model if args.model_type == "embedding_logreg" else None,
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
        "train_metrics": evaluate_selector(
            artifacts,
            [row["text"] for row in train_rows],
            [row["label"] for row in train_rows],
        ),
        "val_metrics": evaluate_selector(
            artifacts,
            [row["text"] for row in val_rows],
            [row["label"] for row in val_rows],
        ),
        "test_metrics": evaluate_selector(
            artifacts,
            [row["text"] for row in test_rows],
            [row["label"] for row in test_rows],
        ),
    }

    prediction_rows = []
    for split_name, split_rows in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
        predictions = list(artifacts.pipeline.predict([row["text"] for row in split_rows]))
        for row, prediction in zip(split_rows, predictions):
            prediction_rows.append(
                {
                    "id": row["id"],
                    "split": split_name,
                    "gold_template_family": row["label"],
                    "pred_template_family": prediction,
                    "canonical_topology_family": row["canonical_topology_family"],
                }
            )

    write_json(summary_out, summary)
    write_jsonl(predictions_out, prediction_rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

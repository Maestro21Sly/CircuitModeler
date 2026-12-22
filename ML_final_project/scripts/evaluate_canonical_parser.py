#!/usr/bin/env python3
"""Evaluate saved canonical parser predictions against the canonical benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.canonical_evaluator import evaluate_canonical_predictions
from src.schema.canonical_targets import CanonicalPredictionTarget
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
        "--predictions-path",
        type=Path,
        default=None,
        help="Canonical predictions JSONL path.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional timestamped run directory. If provided, default input/output artifacts are resolved under <run-dir>/artifacts/.",
    )
    parser.add_argument(
        "--eval-summary-out",
        type=Path,
        default=None,
        help="Where to save aggregate canonical metrics.",
    )
    parser.add_argument(
        "--error-report-out",
        type=Path,
        default=None,
        help="Where to save the per-example canonical error report.",
    )
    return parser.parse_args()


def resolve_paths(
    *,
    run_dir: Path | None,
    predictions_path: Path | None,
    eval_summary_out: Path | None,
    error_report_out: Path | None,
) -> tuple[Path, Path, Path]:
    """Resolve canonical evaluation paths, preferring a run directory when provided."""
    if run_dir is not None:
        artifacts_dir = run_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        return (
            predictions_path or artifacts_dir / "predictions.jsonl",
            eval_summary_out or artifacts_dir / "eval_summary.json",
            error_report_out or artifacts_dir / "error_report.jsonl",
        )
    return (
        predictions_path or Path("outputs/canonical/predictions.jsonl"),
        eval_summary_out or Path("outputs/canonical/eval_summary.json"),
        error_report_out or Path("outputs/canonical/error_report.jsonl"),
    )


def read_predictions(path: Path) -> list[CanonicalPredictionTarget]:
    predictions: list[CanonicalPredictionTarget] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            predictions.append(CanonicalPredictionTarget.model_validate(json.loads(line)))
    return predictions


def main() -> None:
    args = parse_args()
    predictions_path, eval_summary_out, error_report_out = resolve_paths(
        run_dir=args.run_dir,
        predictions_path=args.predictions_path,
        eval_summary_out=args.eval_summary_out,
        error_report_out=args.error_report_out,
    )
    gold_entries = read_canonical_jsonl(args.canonical_path)
    predictions = read_predictions(predictions_path)
    artifacts = evaluate_canonical_predictions(gold_entries, predictions)
    write_json(eval_summary_out, artifacts.summary)
    write_jsonl(error_report_out, artifacts.error_report)


if __name__ == "__main__":
    main()

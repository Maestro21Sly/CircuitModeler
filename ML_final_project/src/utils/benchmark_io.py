"""IO helpers for benchmark files, predictions, and evaluation outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from src.schema.canonical_targets import CanonicalBenchmarkEntry, CanonicalPredictionTarget
from src.schema.targets import GoldBenchmarkEntry, PredictionTarget


def read_gold_jsonl(path: Path) -> list[GoldBenchmarkEntry]:
    """Read and validate the gold benchmark file."""
    entries: list[GoldBenchmarkEntry] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            entries.append(GoldBenchmarkEntry.model_validate(json.loads(line)))
    return entries


def read_canonical_jsonl(path: Path) -> list[CanonicalBenchmarkEntry]:
    """Read and validate the derived canonical benchmark file."""
    entries: list[CanonicalBenchmarkEntry] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            entries.append(CanonicalBenchmarkEntry.model_validate(json.loads(line)))
    return entries


def write_predictions_jsonl(path: Path, predictions: Iterable[PredictionTarget]) -> None:
    """Write prediction objects to JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction.model_dump(), ensure_ascii=True) + "\n")


def write_canonical_predictions_jsonl(
    path: Path,
    predictions: Iterable[CanonicalPredictionTarget],
) -> None:
    """Write canonical prediction objects to JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction.model_dump(), ensure_ascii=True) + "\n")


def write_json(path: Path, payload: dict) -> None:
    """Write a JSON object with indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    """Write raw JSON rows to JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")

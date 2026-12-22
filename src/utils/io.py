"""File and serialization utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator, Sequence


def ensure_dir(path: Path) -> None:
    """Create a directory if it does not already exist."""
    path.mkdir(parents=True, exist_ok=True)


def iter_pdf_files(input_dirs: Sequence[Path]) -> Iterator[Path]:
    """Yield PDF files from one or more directories."""
    for input_dir in input_dirs:
        if not input_dir.exists():
            raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
        for path in sorted(input_dir.rglob("*.pdf")):
            if path.is_file():
                yield path


def write_json(path: Path, payload: dict) -> None:
    """Write a JSON object with stable formatting."""
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    """Write dictionaries to a JSONL file."""
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_json(path: Path) -> dict:
    """Read a JSON file into a dictionary."""
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file into a list of dictionaries."""
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


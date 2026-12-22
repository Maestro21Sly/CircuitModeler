#!/usr/bin/env python3
"""Build benchmark question candidates from extracted PDF JSON files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from segmentation.question_candidates import build_question_candidates_from_record
from utils.io import read_json, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT / "data" / "extracted",
        help="Directory containing extracted PDF JSON files.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=ROOT / "data" / "benchmark" / "candidates" / "question_candidates.jsonl",
        help="Output JSONL file for question candidates.",
    )
    parser.add_argument(
        "--min-score",
        type=int,
        default=3,
        help="Minimum heuristic score required to keep a question candidate.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows: list[dict] = []
    for path in sorted(args.input_dir.glob("*.json")):
        extracted_record = read_json(path)
        rows.extend(build_question_candidates_from_record(extracted_record, min_score=args.min_score))
    write_jsonl(args.output_file, rows)
    print(f"Wrote {len(rows)} question candidates to {args.output_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

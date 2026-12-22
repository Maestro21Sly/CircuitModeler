#!/usr/bin/env python3
"""Build retrieval corpus chunks from extracted PDF JSON files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from segmentation.retrieval_chunks import build_retrieval_chunks_from_record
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
        default=ROOT / "data" / "retrieval" / "retrieval_chunks.jsonl",
        help="Output JSONL file for retrieval chunks.",
    )
    parser.add_argument("--min-words", type=int, default=100, help="Minimum words per retrieval chunk.")
    parser.add_argument("--max-words", type=int, default=300, help="Maximum words per retrieval chunk.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows: list[dict] = []
    for path in sorted(args.input_dir.glob("*.json")):
        extracted_record = read_json(path)
        rows.extend(
            build_retrieval_chunks_from_record(
                extracted_record,
                min_words=args.min_words,
                max_words=args.max_words,
            )
        )
    write_jsonl(args.output_file, rows)
    print(f"Wrote {len(rows)} retrieval chunks to {args.output_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


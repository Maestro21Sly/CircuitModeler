#!/usr/bin/env python3
"""Create blank annotation templates from question candidates."""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from schemas.records import AnnotationTemplate
from utils.io import read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-file",
        type=Path,
        default=ROOT / "data" / "benchmark" / "candidates" / "question_candidates.jsonl",
        help="Question candidate JSONL file.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=ROOT / "data" / "benchmark" / "candidates" / "annotation_templates.jsonl",
        help="Output JSONL file for blank annotation templates.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    candidates = read_jsonl(args.input_file)
    templates: list[dict] = []
    for candidate in candidates:
        template = AnnotationTemplate(
            id=candidate["id"],
            question_text=candidate["question_text"],
            source_file=candidate["source_file"],
            source_path=candidate["source_path"],
            document_type=candidate["document_type"],
            page_start=candidate["page_start"],
            page_end=candidate["page_end"],
        )
        templates.append(asdict(template))
    write_jsonl(args.output_file, templates)
    print(f"Wrote {len(templates)} annotation templates to {args.output_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

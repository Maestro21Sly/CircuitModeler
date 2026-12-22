#!/usr/bin/env python3
"""Extract text from PDFs into structured JSON files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pdf_extract.extractor import extract_pdf, extracted_pdf_to_dict
from utils.ids import slugify, stable_id
from utils.io import ensure_dir, iter_pdf_files, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        dest="input_dirs",
        action="append",
        required=True,
        help="Input directory containing PDFs. Can be provided multiple times.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "extracted",
        help="Directory where extracted JSON files will be written.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dirs = [Path(path).expanduser().resolve() for path in args.input_dirs]
    output_dir: Path = args.output_dir.resolve()
    ensure_dir(output_dir)

    count = 0
    for pdf_path in iter_pdf_files(input_dirs):
        extracted = extract_pdf(pdf_path)
        stable_name_key = f"{pdf_path.parent.name}::{pdf_path.name}"
        filename = f"{slugify(pdf_path.parent.name)}__{slugify(pdf_path.stem)}__{stable_id(stable_name_key, prefix='pdf', length=8)}.json"
        output_path = output_dir / filename
        write_json(output_path, extracted_pdf_to_dict(extracted))
        count += 1

    print(f"Extracted {count} PDF files into {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

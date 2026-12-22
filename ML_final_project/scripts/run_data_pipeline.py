#!/usr/bin/env python3
"""Run the full CircuitModeler phase-1 data pipeline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        dest="input_dirs",
        action="append",
        required=True,
        help="Input directory containing PDFs. Can be provided multiple times.",
    )
    return parser.parse_args()


def run_step(command: list[str]) -> None:
    """Run a pipeline step and raise if it fails."""
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    args = parse_args()
    input_args: list[str] = []
    for input_dir in args.input_dirs:
        input_args.extend(["--input-dir", input_dir])

    run_step([sys.executable, "scripts/extract_pdfs.py", *input_args])
    run_step([sys.executable, "scripts/build_question_candidates.py"])
    run_step([sys.executable, "scripts/build_retrieval_chunks.py"])
    run_step([sys.executable, "scripts/init_annotation_templates.py"])
    print("Pipeline complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

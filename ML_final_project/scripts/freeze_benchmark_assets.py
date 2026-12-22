#!/usr/bin/env python3
"""Freeze the benchmark file and current baseline outputs into stable reference paths."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-benchmark",
        type=Path,
        default=Path("data/benchmark/gold/gold_v1.jsonl"),
        help="Current benchmark source file.",
    )
    parser.add_argument(
        "--frozen-benchmark",
        type=Path,
        default=Path("data/benchmark/gold_questions_v1.jsonl"),
        help="Frozen benchmark destination.",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory holding the latest baseline outputs.",
    )
    parser.add_argument(
        "--freeze-dir",
        type=Path,
        default=Path("outputs/frozen/rule_based_reference"),
        help="Destination directory for frozen baseline artifacts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.frozen_benchmark.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.source_benchmark, args.frozen_benchmark)

    args.freeze_dir.mkdir(parents=True, exist_ok=True)
    frozen_files = []
    for filename in ("predictions.jsonl", "eval_summary.json", "error_report.jsonl"):
        source = args.outputs_dir / filename
        if source.exists():
            shutil.copy2(source, args.freeze_dir / filename)
            frozen_files.append(filename)

    metadata = {
        "frozen_benchmark": str(args.frozen_benchmark),
        "frozen_outputs_dir": str(args.freeze_dir),
        "copied_output_files": frozen_files,
    }
    (args.freeze_dir / "freeze_manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

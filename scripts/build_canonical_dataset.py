"""Build the derived canonical benchmark view from the frozen gold file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ontology import (  # noqa: E402
    CANONICAL_PROBLEM_TYPES,
    CANONICAL_SUBSKILLS,
    CANONICAL_TASKS,
    CANONICAL_TOPOLOGY_FAMILIES,
    build_canonical_dataset_rows,
)
from src.utils.benchmark_io import read_gold_jsonl, write_json, write_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a derived canonical benchmark view from the frozen gold dataset."
    )
    parser.add_argument(
        "--gold-path",
        type=Path,
        default=PROJECT_ROOT / "data/benchmark/gold_questions_v1.jsonl",
        help="Path to the frozen benchmark JSONL file.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=PROJECT_ROOT / "data/benchmark/gold_questions_canonical.jsonl",
        help="Path for the derived canonical benchmark JSONL file.",
    )
    parser.add_argument(
        "--write-vocab",
        action="store_true",
        help="Also write canonical vocabulary JSON files under data/benchmark/.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gold_entries = read_gold_jsonl(args.gold_path)
    rows = build_canonical_dataset_rows(gold_entries)
    write_jsonl(args.output_path, rows)

    if args.write_vocab:
        benchmark_dir = args.output_path.parent
        write_json(benchmark_dir / "canonical_tasks.json", {"canonical_tasks": CANONICAL_TASKS})
        write_json(
            benchmark_dir / "canonical_subskills.json",
            {"canonical_subskills": CANONICAL_SUBSKILLS},
        )
        write_json(
            benchmark_dir / "canonical_ontology_summary.json",
            {
                "canonical_problem_types": CANONICAL_PROBLEM_TYPES,
                "canonical_topology_families": CANONICAL_TOPOLOGY_FAMILIES,
                "canonical_tasks": CANONICAL_TASKS,
                "canonical_subskills": CANONICAL_SUBSKILLS,
                "row_count": len(rows),
            },
        )

    print(
        json.dumps(
            {
                "gold_path": str(args.gold_path),
                "output_path": str(args.output_path),
                "row_count": len(rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate deterministic symbolic prototype specs from the benchmark."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.symbolic import build_symbolic_specs
from src.utils.benchmark_io import read_canonical_jsonl, read_gold_jsonl, write_json, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gold-path",
        type=Path,
        default=Path("data/benchmark/gold_questions_v1.jsonl"),
        help="Frozen gold benchmark JSONL path.",
    )
    parser.add_argument(
        "--canonical-path",
        type=Path,
        default=Path("data/benchmark/gold_questions_canonical.jsonl"),
        help="Derived canonical benchmark JSONL path.",
    )
    parser.add_argument(
        "--specs-out",
        type=Path,
        default=Path("outputs/symbolic/prototype_specs.jsonl"),
        help="Where to write generated symbolic prototype specs.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("outputs/symbolic/prototype_summary.json"),
        help="Where to write the aggregate symbolic prototype summary.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gold_entries = read_gold_jsonl(args.gold_path)
    canonical_entries = read_canonical_jsonl(args.canonical_path)
    specs = build_symbolic_specs(gold_entries, canonical_entries)

    write_jsonl(args.specs_out, (spec.model_dump() for spec in specs))

    family_counts = Counter(spec.prototype_family for spec in specs)
    support_counts = Counter(spec.support_status for spec in specs)
    supported_examples = [spec.id for spec in specs if spec.support_status == "supported"]
    summary = {
        "num_gold_entries": len(gold_entries),
        "num_canonical_entries": len(canonical_entries),
        "num_symbolic_specs": len(specs),
        "num_specs_with_circuit_ir": sum(1 for spec in specs if spec.circuit_ir is not None),
        "support_counts": dict(support_counts),
        "prototype_family_counts": dict(family_counts),
        "supported_example_ids_preview": supported_examples[:20],
    }
    write_json(args.summary_out, summary)

    print(f"Wrote {len(specs)} symbolic prototype specs to {args.specs_out}")
    print(f"Wrote symbolic prototype summary to {args.summary_out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Assemble solver-oriented symbolic equations from prototype specs."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.symbolic import EquationAssembler, build_symbolic_specs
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
        "--run-dir",
        type=Path,
        default=None,
        help="Optional timestamped run directory. If provided, outputs are written to <run-dir>/artifacts/.",
    )
    parser.add_argument(
        "--assembly-out",
        type=Path,
        default=Path("outputs/symbolic/equation_assembly.jsonl"),
        help="Where to write assembled symbolic-equation bundles.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("outputs/symbolic/equation_assembly_summary.json"),
        help="Where to write the aggregate equation-assembly summary.",
    )
    return parser.parse_args()


def resolve_outputs(
    run_dir: Path | None,
    assembly_out: Path,
    summary_out: Path,
) -> tuple[Path, Path]:
    if run_dir is not None:
        artifacts_dir = run_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        return (
            artifacts_dir / "equation_assembly.jsonl",
            artifacts_dir / "equation_assembly_summary.json",
        )
    return assembly_out, summary_out


def main() -> None:
    args = parse_args()
    assembly_out, summary_out = resolve_outputs(args.run_dir, args.assembly_out, args.summary_out)
    gold_entries = read_gold_jsonl(args.gold_path)
    canonical_entries = read_canonical_jsonl(args.canonical_path)
    specs = build_symbolic_specs(gold_entries, canonical_entries)
    gold_by_id = {entry.id: entry for entry in gold_entries}

    assembler = EquationAssembler()
    results = []
    for spec in specs:
        gold_entry = gold_by_id.get(spec.id)
        source_text = gold_entry.parser_text() if gold_entry is not None else ""
        results.append(assembler.assemble(spec, source_text=source_text))

    write_jsonl(assembly_out, (result.model_dump() for result in results))

    family_counts = Counter(result.prototype_family for result in results)
    assembly_status_counts = Counter(result.assembly_status for result in results)
    equation_count_by_family = Counter()
    warnings_count = 0
    for result in results:
        equation_count_by_family[result.prototype_family] += len(result.equations)
        if result.warnings:
            warnings_count += 1

    summary = {
        "task": "symbolic_equation_assembly",
        "num_results": len(results),
        "assembly_status_counts": dict(assembly_status_counts),
        "prototype_family_counts": dict(family_counts),
        "equation_count_by_family": dict(equation_count_by_family),
        "num_results_with_warnings": warnings_count,
        "assembled_example_ids_preview": [result.spec_id for result in results if result.assembly_status == "assembled"][:20],
    }
    write_json(summary_out, summary)

    print(f"Wrote {len(results)} equation-assembly bundles to {assembly_out}")
    print(f"Wrote equation-assembly summary to {summary_out}")


if __name__ == "__main__":
    main()

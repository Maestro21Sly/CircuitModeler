#!/usr/bin/env python3
"""Run the first-pass symbolic solver on assembled equation bundles."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.symbolic import EquationAssembler, SymbolicEquationSolver, build_symbolic_specs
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
        "--results-out",
        type=Path,
        default=Path("outputs/symbolic/solved_symbolic_results.jsonl"),
        help="Where to write solved symbolic results.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("outputs/symbolic/solved_symbolic_summary.json"),
        help="Where to write the aggregate symbolic solver summary.",
    )
    return parser.parse_args()


def resolve_outputs(run_dir: Path | None, results_out: Path, summary_out: Path) -> tuple[Path, Path]:
    if run_dir is not None:
        artifacts_dir = run_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        return artifacts_dir / "solved_symbolic_results.jsonl", artifacts_dir / "solved_symbolic_summary.json"
    return results_out, summary_out


def main() -> None:
    args = parse_args()
    results_out, summary_out = resolve_outputs(args.run_dir, args.results_out, args.summary_out)
    gold_entries = read_gold_jsonl(args.gold_path)
    canonical_entries = read_canonical_jsonl(args.canonical_path)
    specs = build_symbolic_specs(gold_entries, canonical_entries)
    gold_by_id = {entry.id: entry for entry in gold_entries}

    assembler = EquationAssembler()
    solver = SymbolicEquationSolver()
    solve_results = []
    for spec in specs:
        gold_entry = gold_by_id.get(spec.id)
        source_text = gold_entry.parser_text() if gold_entry is not None else ""
        known_parameters = gold_entry.known_parameters if gold_entry is not None else {}
        assembly = assembler.assemble(spec, source_text=source_text)
        solve_results.append(solver.solve(assembly, known_parameters=known_parameters))

    write_jsonl(results_out, (result.model_dump() for result in solve_results))

    solve_status_counts = Counter(result.solve_status for result in solve_results)
    family_counts = Counter(result.prototype_family for result in solve_results)
    final_target_counts = Counter()
    numeric_target_counts = Counter()
    substituted_target_counts = Counter()
    scenario_result_counts = Counter()
    warnings_count = 0
    for result in solve_results:
        final_target_counts[result.prototype_family] += len(result.final_targets)
        numeric_target_counts[result.prototype_family] += sum(1 for target in result.final_targets if target.numeric_value is not None)
        substituted_target_counts[result.prototype_family] += sum(
            1 for target in result.final_targets if target.substituted_expression is not None
        )
        scenario_result_counts[result.prototype_family] += len(result.scenario_outputs)
        if result.warnings:
            warnings_count += 1

    summary = {
        "task": "symbolic_solver",
        "num_results": len(solve_results),
        "solve_status_counts": dict(solve_status_counts),
        "prototype_family_counts": dict(family_counts),
        "final_target_count_by_family": dict(final_target_counts),
        "numeric_target_count_by_family": dict(numeric_target_counts),
        "substituted_target_count_by_family": dict(substituted_target_counts),
        "scenario_result_count_by_family": dict(scenario_result_counts),
        "num_results_with_warnings": warnings_count,
        "solved_example_ids_preview": [result.spec_id for result in solve_results if result.solve_status == "solved_symbolically"][:20],
    }
    write_json(summary_out, summary)

    print(f"Wrote {len(solve_results)} solved symbolic results to {results_out}")
    print(f"Wrote symbolic solver summary to {summary_out}")


if __name__ == "__main__":
    main()

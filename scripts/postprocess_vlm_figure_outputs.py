#!/usr/bin/env python3
"""Parse raw VLM generations into structured figure-output records."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.io import read_jsonl, write_json, write_jsonl
from src.vlm import parse_vlm_output_record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--predictions-path", type=Path, default=None)
    parser.add_argument("--parsed-out", type=Path, default=None)
    parser.add_argument("--summary-out", type=Path, default=None)
    return parser.parse_args()


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    if args.run_dir is not None:
        artifacts_dir = args.run_dir / "artifacts"
        return (
            args.predictions_path or artifacts_dir / "vlm_figure_predictions.jsonl",
            args.parsed_out or artifacts_dir / "vlm_figure_predictions_parsed.jsonl",
            args.summary_out or artifacts_dir / "vlm_figure_postprocess_summary.json",
        )
    return (
        args.predictions_path or Path("outputs/vlm/vlm_figure_predictions.jsonl"),
        args.parsed_out or Path("outputs/vlm/vlm_figure_predictions_parsed.jsonl"),
        args.summary_out or Path("outputs/vlm/vlm_figure_postprocess_summary.json"),
    )


def main() -> int:
    args = parse_args()
    predictions_path, parsed_out, summary_out = resolve_paths(args)
    rows = read_jsonl(predictions_path)
    parsed_rows = []
    parse_success_count = 0
    topology_canonicalized_count = 0
    parse_errors: dict[str, int] = {}
    for row in rows:
        parsed = parse_vlm_output_record(row)
        if parsed.parse_success:
            parse_success_count += 1
        if parsed.canonical_topology_family is not None:
            topology_canonicalized_count += 1
        if parsed.parse_error:
            parse_errors[parsed.parse_error] = parse_errors.get(parsed.parse_error, 0) + 1
        parsed_rows.append(
            {
                "id": parsed.id,
                "parse_success": parsed.parse_success,
                "parse_error": parsed.parse_error,
                "structured_output": parsed.structured_output,
                "canonical_topology_family": parsed.canonical_topology_family,
                "predicted_component_tags": parsed.predicted_component_tags,
            }
        )
    summary = {
        "num_predictions": len(rows),
        "parse_success_count": parse_success_count,
        "parse_success_rate": parse_success_count / len(rows) if rows else 0.0,
        "topology_canonicalized_count": topology_canonicalized_count,
        "topology_canonicalized_rate": topology_canonicalized_count / len(rows) if rows else 0.0,
        "parse_error_counts": [{"error": error, "count": count} for error, count in sorted(parse_errors.items())],
    }
    write_jsonl(parsed_out, parsed_rows)
    write_json(summary_out, summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Evaluate parsed VLM figure outputs on the rendered figure subset."""

from __future__ import annotations

import argparse
import json
from statistics import mean
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.io import read_jsonl, write_json, write_jsonl
from src.vlm import extract_expected_component_tags


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--manifest-path", type=Path, default=Path("data/vlm/figure_manifest_rendered.jsonl"))
    parser.add_argument("--parsed-predictions-path", type=Path, default=None)
    parser.add_argument("--canonical-path", type=Path, default=Path("data/benchmark/gold_questions_canonical.jsonl"))
    parser.add_argument("--summary-out", type=Path, default=None)
    parser.add_argument("--report-out", type=Path, default=None)
    return parser.parse_args()


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    if args.run_dir is not None:
        artifacts_dir = args.run_dir / "artifacts"
        return (
            args.parsed_predictions_path or artifacts_dir / "vlm_figure_predictions_parsed.jsonl",
            args.summary_out or artifacts_dir / "vlm_figure_eval_summary.json",
            args.report_out or artifacts_dir / "vlm_figure_eval_report.jsonl",
        )
    return (
        args.parsed_predictions_path or Path("outputs/vlm/vlm_figure_predictions_parsed.jsonl"),
        args.summary_out or Path("outputs/vlm/vlm_figure_eval_summary.json"),
        args.report_out or Path("outputs/vlm/vlm_figure_eval_report.jsonl"),
    )


def jaccard_similarity(left: list[str], right: list[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    union = left_set | right_set
    if not union:
        return 1.0
    return len(left_set & right_set) / len(union)


def main() -> int:
    args = parse_args()
    parsed_predictions_path, summary_out, report_out = resolve_paths(args)
    manifest_rows = read_jsonl(args.manifest_path)
    parsed_rows = read_jsonl(parsed_predictions_path)
    gold_rows = read_jsonl(args.canonical_path)

    manifest_by_id = {row["id"]: row for row in manifest_rows}
    parsed_by_id = {row["id"]: row for row in parsed_rows}
    gold_by_id = {row["id"]: row for row in gold_rows}

    topology_scores = []
    component_scores = []
    parse_successes = []
    report_rows = []
    for example_id, manifest_row in manifest_by_id.items():
        gold_row = gold_by_id.get(example_id)
        if gold_row is None:
            continue
        pred_row = parsed_by_id.get(
            example_id,
            {
                "parse_success": False,
                "parse_error": "missing_prediction",
                "canonical_topology_family": None,
                "predicted_component_tags": [],
            },
        )
        gold_topology = gold_row.get("canonical_topology_family")
        pred_topology = pred_row.get("canonical_topology_family")
        topology_score = 1.0 if pred_topology == gold_topology else 0.0
        expected_tags = extract_expected_component_tags(manifest_row)
        predicted_tags = pred_row.get("predicted_component_tags", [])
        component_score = jaccard_similarity(expected_tags, predicted_tags)

        parse_successes.append(1.0 if pred_row.get("parse_success") else 0.0)
        topology_scores.append(topology_score)
        component_scores.append(component_score)
        report_rows.append(
            {
                "id": example_id,
                "parse_success": bool(pred_row.get("parse_success")),
                "parse_error": pred_row.get("parse_error"),
                "gold_canonical_topology_family": gold_topology,
                "pred_canonical_topology_family": pred_topology,
                "topology_exact_match": topology_score,
                "expected_component_tags": expected_tags,
                "predicted_component_tags": predicted_tags,
                "component_tag_jaccard": component_score,
            }
        )

    summary = {
        "num_examples": len(report_rows),
        "parse_success_rate": mean(parse_successes) if parse_successes else 0.0,
        "canonical_topology_exact_match_accuracy": mean(topology_scores) if topology_scores else 0.0,
        "component_tag_jaccard_macro": mean(component_scores) if component_scores else 0.0,
    }
    write_json(summary_out, summary)
    write_jsonl(report_out, report_rows)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

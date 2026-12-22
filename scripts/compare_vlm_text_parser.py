#!/usr/bin/env python3
"""Compare VLM figure-subset topology performance against a text-only canonical parser run."""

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-path", type=Path, default=Path("data/vlm/figure_manifest_rendered.jsonl"))
    parser.add_argument("--vlm-parsed-path", type=Path, required=True)
    parser.add_argument("--text-parser-predictions-path", type=Path, required=True)
    parser.add_argument("--canonical-path", type=Path, default=Path("data/benchmark/gold_questions_canonical.jsonl"))
    parser.add_argument("--summary-out", type=Path, default=Path("outputs/vlm/vlm_text_parser_comparison_summary.json"))
    parser.add_argument("--report-out", type=Path, default=Path("outputs/vlm/vlm_text_parser_comparison_report.jsonl"))
    return parser.parse_args()


def read_canonical_predictions(path: Path) -> dict[str, dict]:
    return {
        row["id"]: row
        for row in read_jsonl(path)
        if isinstance(row, dict) and row.get("id")
    }


def main() -> int:
    args = parse_args()
    manifest_rows = read_jsonl(args.manifest_path)
    vlm_rows = {row["id"]: row for row in read_jsonl(args.vlm_parsed_path)}
    parser_predictions = read_canonical_predictions(args.text_parser_predictions_path)
    gold_rows = {
        row["id"]: row
        for row in read_jsonl(args.canonical_path)
        if isinstance(row, dict) and row.get("id")
    }

    vlm_scores = []
    parser_scores = []
    agreement_scores = []
    report_rows = []
    for manifest_row in manifest_rows:
        example_id = manifest_row["id"]
        gold_row = gold_rows.get(example_id)
        if gold_row is None:
            continue
        vlm_pred = vlm_rows.get(example_id, {})
        text_pred = parser_predictions.get(example_id)
        gold_topology = gold_row.get("canonical_topology_family")
        vlm_topology = vlm_pred.get("canonical_topology_family")
        parser_topology = text_pred.get("canonical_topology_family") if text_pred is not None else None
        vlm_score = 1.0 if vlm_topology == gold_topology else 0.0
        parser_score = 1.0 if parser_topology == gold_topology else 0.0
        agreement = 1.0 if vlm_topology == parser_topology and vlm_topology is not None else 0.0
        vlm_scores.append(vlm_score)
        parser_scores.append(parser_score)
        agreement_scores.append(agreement)
        report_rows.append(
            {
                "id": example_id,
                "gold_canonical_topology_family": gold_topology,
                "vlm_canonical_topology_family": vlm_topology,
                "text_parser_canonical_topology_family": parser_topology,
                "vlm_topology_exact_match": vlm_score,
                "text_parser_topology_exact_match": parser_score,
                "vlm_text_parser_agreement": agreement,
            }
        )

    summary = {
        "num_examples": len(report_rows),
        "vlm_canonical_topology_exact_match_accuracy": mean(vlm_scores) if vlm_scores else 0.0,
        "text_parser_canonical_topology_exact_match_accuracy": mean(parser_scores) if parser_scores else 0.0,
        "vlm_text_parser_topology_agreement_rate": mean(agreement_scores) if agreement_scores else 0.0,
    }
    write_json(args.summary_out, summary)
    write_jsonl(args.report_out, report_rows)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

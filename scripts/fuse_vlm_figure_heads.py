#!/usr/bin/env python3
"""Fuse topology-focused and component-focused VLM parsed outputs into one merged record set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.io import read_jsonl, write_json, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology-run-dir", type=Path, default=None)
    parser.add_argument("--component-run-dir", type=Path, default=None)
    parser.add_argument("--topology-parsed-path", type=Path, default=None)
    parser.add_argument("--component-parsed-path", type=Path, default=None)
    parser.add_argument(
        "--component-merge-mode",
        choices=["union", "component_only"],
        default="union",
        help="How to derive the fused predicted component tags.",
    )
    parser.add_argument(
        "--fused-out",
        type=Path,
        default=Path("outputs/vlm/vlm_figure_predictions_fused.jsonl"),
        help="Output JSONL path for fused parsed predictions.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("outputs/vlm/vlm_figure_fusion_summary.json"),
        help="Output JSON summary path.",
    )
    return parser.parse_args()


def resolve_parsed_path(run_dir: Path | None, parsed_path: Path | None) -> Path:
    if parsed_path is not None:
        return parsed_path
    if run_dir is None:
        raise ValueError("Either a run dir or a parsed-path must be provided.")
    return run_dir / "artifacts" / "vlm_figure_predictions_parsed.jsonl"


def merge_string_lists(*values: object) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, list):
            continue
        for item in value:
            if not isinstance(item, str):
                continue
            normalized = item.strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            merged.append(normalized)
    return merged


def coerce_structured_output(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def choose_parse_error(topology_row: dict, component_row: dict, parse_success: bool) -> str | None:
    if parse_success:
        return None
    errors = []
    for label, row in (("topology", topology_row), ("component", component_row)):
        error = row.get("parse_error")
        if error:
            errors.append(f"{label}:{error}")
    if errors:
        return "; ".join(errors)
    return "missing_prediction"


def main() -> int:
    args = parse_args()
    topology_path = resolve_parsed_path(args.topology_run_dir, args.topology_parsed_path)
    component_path = resolve_parsed_path(args.component_run_dir, args.component_parsed_path)

    topology_rows = {row["id"]: row for row in read_jsonl(topology_path)}
    component_rows = {row["id"]: row for row in read_jsonl(component_path)}
    all_ids = sorted(set(topology_rows) | set(component_rows))

    fused_rows = []
    fused_parse_successes = 0
    topology_from_topology_head = 0
    topology_from_component_head = 0
    ids_with_both_heads = 0
    for example_id in all_ids:
        topology_row = topology_rows.get(example_id, {})
        component_row = component_rows.get(example_id, {})
        if topology_row and component_row:
            ids_with_both_heads += 1

        topology_structured = coerce_structured_output(topology_row.get("structured_output"))
        component_structured = coerce_structured_output(component_row.get("structured_output"))

        canonical_topology = topology_row.get("canonical_topology_family")
        if canonical_topology is not None:
            topology_from_topology_head += 1
        else:
            canonical_topology = component_row.get("canonical_topology_family")
            if canonical_topology is not None:
                topology_from_component_head += 1

        topology_tags = topology_row.get("predicted_component_tags", [])
        component_tags = component_row.get("predicted_component_tags", [])
        if args.component_merge_mode == "component_only":
            fused_tags = component_tags or topology_tags
        else:
            fused_tags = sorted(set(topology_tags) | set(component_tags))

        parse_success = bool(topology_row.get("parse_success") or component_row.get("parse_success"))
        if parse_success:
            fused_parse_successes += 1

        topology_summary = topology_structured.get("grounded_summary")
        component_summary = component_structured.get("grounded_summary")
        grounded_summary = " ".join(
            merge_string_lists(
                [topology_summary] if isinstance(topology_summary, str) else [],
                [component_summary] if isinstance(component_summary, str) else [],
            )
        )

        fused_rows.append(
            {
                "id": example_id,
                "parse_success": parse_success,
                "parse_error": choose_parse_error(topology_row, component_row, parse_success),
                "canonical_topology_family": canonical_topology,
                "predicted_component_tags": fused_tags,
                "structured_output": {
                    "visible_components": merge_string_lists(
                        component_structured.get("visible_components"),
                        topology_structured.get("visible_components"),
                    ),
                    "visible_connections": merge_string_lists(
                        component_structured.get("visible_connections"),
                        topology_structured.get("visible_connections"),
                    ),
                    "visible_labels_or_values": merge_string_lists(
                        component_structured.get("visible_labels_or_values"),
                        topology_structured.get("visible_labels_or_values"),
                    ),
                    "topology_hint": topology_structured.get("topology_hint")
                    or component_structured.get("topology_hint"),
                    "device_data_hint": merge_string_lists(
                        component_structured.get("device_data_hint"),
                        topology_structured.get("device_data_hint"),
                    ),
                    "grounded_summary": grounded_summary,
                },
                "fusion_metadata": {
                    "topology_source": "topology_head"
                    if topology_row.get("canonical_topology_family") is not None
                    else "component_head",
                    "component_merge_mode": args.component_merge_mode,
                    "topology_head_parse_success": bool(topology_row.get("parse_success")),
                    "component_head_parse_success": bool(component_row.get("parse_success")),
                },
            }
        )

    summary = {
        "num_examples": len(fused_rows),
        "topology_parsed_path": str(topology_path),
        "component_parsed_path": str(component_path),
        "component_merge_mode": args.component_merge_mode,
        "ids_with_both_heads": ids_with_both_heads,
        "fused_parse_success_rate": fused_parse_successes / len(fused_rows) if fused_rows else 0.0,
        "topology_from_topology_head_count": topology_from_topology_head,
        "topology_from_component_head_count": topology_from_component_head,
        "fused_out": str(args.fused_out),
    }
    write_jsonl(args.fused_out, fused_rows)
    write_json(args.summary_out, summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Build filtered pseudo-labeled datasets from auto-labeled question candidates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.benchmark_io import write_json, write_jsonl
from src.utils.io import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--auto-labeled-path",
        type=Path,
        default=Path("outputs/auto_labeling/auto_labeled_candidates.jsonl"),
        help="Path to auto-labeled candidate rows.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional timestamped run directory. If provided, outputs are written to <run-dir>/artifacts/.",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default="pseudo_labeled_candidates",
        help="Prefix used for dataset output filenames.",
    )
    return parser.parse_args()


def resolve_outputs(run_dir: Path | None, prefix: str) -> tuple[Path, Path]:
    if run_dir is not None:
        artifacts_dir = run_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        return (
            artifacts_dir / f"{prefix}.json",
            artifacts_dir / f"{prefix}_datasets",
        )
    base_dir = Path("outputs/pseudo_labeling")
    base_dir.mkdir(parents=True, exist_ok=True)
    return (
        base_dir / f"{prefix}.json",
        base_dir / f"{prefix}_datasets",
    )


def filtered_rows(
    rows: list[dict],
    *,
    require_supported: bool = False,
    require_text_only: bool = False,
    allowed_confidence_bands: set[str] | None = None,
) -> list[dict]:
    selected = []
    for row in rows:
        if require_supported and row["auto_symbolic_template_family"] == "unsupported":
            continue
        if require_text_only and row["figure_dependent"]:
            continue
        if allowed_confidence_bands is not None and row["auto_confidence_band"] not in allowed_confidence_bands:
            continue
        selected.append(row)
    return selected


def canonical_training_view(rows: list[dict]) -> list[dict]:
    return [
        {
            "id": row["id"],
            "description": row["question_text"],
            "canonical_problem_type": row["auto_canonical_problem_type"],
            "canonical_topology_family": row["auto_canonical_topology_family"],
            "canonical_tasks": row["auto_canonical_tasks"],
            "canonical_subskills": row["auto_canonical_subskills"],
            "auto_confidence": row["auto_confidence"],
            "auto_confidence_band": row["auto_confidence_band"],
            "figure_dependent": row["figure_dependent"],
        }
        for row in rows
    ]


def symbolic_training_view(rows: list[dict]) -> list[dict]:
    return [
        {
            "id": row["id"],
            "description": row["question_text"],
            "symbolic_template_family": row["auto_symbolic_template_family"],
            "canonical_topology_family": row["auto_canonical_topology_family"],
            "auto_confidence": row["auto_confidence"],
            "auto_confidence_band": row["auto_confidence_band"],
            "figure_dependent": row["figure_dependent"],
        }
        for row in rows
    ]


def write_dataset_bundle(base_dir: Path, name: str, rows: list[dict]) -> dict:
    base_dir.mkdir(parents=True, exist_ok=True)
    raw_path = base_dir / f"{name}.jsonl"
    canonical_path = base_dir / f"{name}_canonical_training.jsonl"
    symbolic_path = base_dir / f"{name}_symbolic_training.jsonl"

    write_jsonl(raw_path, rows)
    write_jsonl(canonical_path, canonical_training_view(rows))
    write_jsonl(symbolic_path, symbolic_training_view(rows))

    return {
        "rows": len(rows),
        "raw_path": str(raw_path),
        "canonical_training_path": str(canonical_path),
        "symbolic_training_path": str(symbolic_path),
    }


def main() -> None:
    args = parse_args()
    summary_path, datasets_dir = resolve_outputs(args.run_dir, args.output_prefix)
    rows = read_jsonl(args.auto_labeled_path)

    bundles = {
        "all_rows": write_dataset_bundle(datasets_dir, "all_rows", rows),
        "high_confidence": write_dataset_bundle(
            datasets_dir,
            "high_confidence",
            filtered_rows(rows, allowed_confidence_bands={"high"}),
        ),
        "supported_high_confidence": write_dataset_bundle(
            datasets_dir,
            "supported_high_confidence",
            filtered_rows(rows, require_supported=True, allowed_confidence_bands={"high"}),
        ),
        "supported_high_confidence_text_only": write_dataset_bundle(
            datasets_dir,
            "supported_high_confidence_text_only",
            filtered_rows(
                rows,
                require_supported=True,
                require_text_only=True,
                allowed_confidence_bands={"high"},
            ),
        ),
        "supported_medium_or_high": write_dataset_bundle(
            datasets_dir,
            "supported_medium_or_high",
            filtered_rows(
                rows,
                require_supported=True,
                allowed_confidence_bands={"medium", "high"},
            ),
        ),
        "supported_medium_or_high_text_only": write_dataset_bundle(
            datasets_dir,
            "supported_medium_or_high_text_only",
            filtered_rows(
                rows,
                require_supported=True,
                require_text_only=True,
                allowed_confidence_bands={"medium", "high"},
            ),
        ),
    }

    summary = {
        "task": "build_pseudo_label_dataset",
        "input_rows": len(rows),
        "bundles": bundles,
    }

    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

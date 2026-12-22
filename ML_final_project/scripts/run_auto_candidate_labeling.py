#!/usr/bin/env python3
"""Auto-label extracted question candidates with canonical and symbolic metadata."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.parsing.canonical_rule_based import (  # noqa: E402
    CanonicalLabelOntology,
    CanonicalRuleBasedParser,
    build_canonical_prior_maps,
)
from src.schema.canonical_targets import CanonicalBenchmarkEntry  # noqa: E402
from src.template_selection import label_for_canonical_topology  # noqa: E402
from src.utils.benchmark_io import read_canonical_jsonl, write_json, write_jsonl  # noqa: E402
from src.utils.io import read_jsonl  # noqa: E402


FIGURE_CUE_RE = re.compile(
    r"\b(fig(?:ure)?\.?|shown below|as shown|illustrated|waveform|plot|graph|schematic|table|see fig|in fig)\b",
    re.IGNORECASE,
)
IMAGE_DEPENDENT_CUE_RE = re.compile(
    r"\b(redraw|draw the circuit|sketch|from the figure|in the figure|shown in fig|see table|from the graph)\b",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--canonical-path",
        type=Path,
        default=Path("data/benchmark/gold_questions_canonical.jsonl"),
        help="Derived canonical benchmark JSONL path used to construct the ontology.",
    )
    parser.add_argument(
        "--candidates-path",
        type=Path,
        default=Path("data/benchmark/candidates/question_candidates.jsonl"),
        help="Auto-extracted question candidates JSONL path.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional timestamped run directory. If provided, outputs are written to <run-dir>/artifacts/.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Where to save the pseudo-labeled candidate rows.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Where to save the aggregate summary JSON.",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.0,
        help="Only write rows whose confidence is at least this value.",
    )
    return parser.parse_args()


def resolve_outputs(
    run_dir: Path | None,
    output_path: Path | None,
    summary_out: Path | None,
) -> tuple[Path, Path]:
    if run_dir is not None:
        artifacts_dir = run_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        return (
            output_path or artifacts_dir / "auto_labeled_candidates.jsonl",
            summary_out or artifacts_dir / "auto_labeled_candidates_summary.json",
        )
    return (
        output_path or Path("outputs/auto_labeling/auto_labeled_candidates.jsonl"),
        summary_out or Path("outputs/auto_labeling/auto_labeled_candidates_summary.json"),
    )


def build_parser(canonical_entries: list[CanonicalBenchmarkEntry]) -> CanonicalRuleBasedParser:
    problem_types = sorted({entry.canonical_problem_type for entry in canonical_entries if entry.canonical_problem_type})
    topologies = sorted(
        {entry.canonical_topology_family for entry in canonical_entries if entry.canonical_topology_family}
    )
    tasks = sorted({task for entry in canonical_entries for task in entry.canonical_tasks if task})
    subskills = sorted({item for entry in canonical_entries for item in entry.canonical_subskills if item})
    prior_maps = build_canonical_prior_maps(canonical_entries)
    return CanonicalRuleBasedParser(
        ontology=CanonicalLabelOntology(
            problem_types=problem_types,
            topologies=topologies,
            tasks=tasks,
            subskills=subskills,
            tasks_by_problem_type=prior_maps["tasks_by_problem_type"],
            tasks_by_topology=prior_maps["tasks_by_topology"],
            subskills_by_problem_type=prior_maps["subskills_by_problem_type"],
            subskills_by_topology=prior_maps["subskills_by_topology"],
        )
    )


def candidate_to_entry(candidate: dict) -> CanonicalBenchmarkEntry:
    text = candidate["question_text"]
    return CanonicalBenchmarkEntry(
        id=candidate["id"],
        source_problem_label=candidate["id"],
        reference_device_data_ids=[],
        description=text,
        original_problem_type="auto_candidate",
        original_topology="auto_candidate",
        original_tasks=[],
        original_subskills=[],
        canonical_problem_type="bias_analysis",
        canonical_topology_family="generic_device_case",
        canonical_tasks=[],
        canonical_subskills=[],
    )


def detect_figure_dependency(text: str) -> tuple[bool, list[str]]:
    signals: list[str] = []
    if FIGURE_CUE_RE.search(text):
        signals.append("figure_reference")
    if IMAGE_DEPENDENT_CUE_RE.search(text):
        signals.append("explicit_image_dependency")
    return bool(signals), signals


def confidence_score(candidate: dict, prediction) -> float:
    score = 0.0

    heuristic_score = float(candidate.get("heuristic_score", 0))
    score += min(heuristic_score / 6.0, 1.0) * 0.35

    if prediction.canonical_topology_family != "generic_device_case":
        score += 0.2
    if prediction.canonical_problem_type not in {"bias_analysis"}:
        score += 0.1

    task_count = len(prediction.canonical_tasks)
    subskill_count = len(prediction.canonical_subskills)
    score += min(task_count / 4.0, 1.0) * 0.2
    score += min(subskill_count / 5.0, 1.0) * 0.15

    figure_dependent, signals = detect_figure_dependency(candidate["question_text"])
    if figure_dependent:
        if "explicit_image_dependency" in signals:
            score -= 0.2
        else:
            score -= 0.1

    return max(0.0, min(score, 1.0))


def confidence_band(score: float) -> str:
    if score >= 0.8:
        return "high"
    if score >= 0.6:
        return "medium"
    return "low"


def main() -> None:
    args = parse_args()
    output_path, summary_path = resolve_outputs(args.run_dir, args.output_path, args.summary_out)

    canonical_entries = read_canonical_jsonl(args.canonical_path)
    parser = build_parser(canonical_entries)
    candidates = read_jsonl(args.candidates_path)

    rows = []
    written = 0
    figure_dependent_count = 0
    confidence_counts = {"high": 0, "medium": 0, "low": 0}
    topology_counts: dict[str, int] = {}
    symbolic_family_counts: dict[str, int] = {}

    for candidate in candidates:
        entry = candidate_to_entry(candidate)
        prediction = parser.predict(entry)
        figure_dependent, figure_signals = detect_figure_dependency(candidate["question_text"])
        confidence = confidence_score(candidate, prediction)
        band = confidence_band(confidence)
        symbolic_family = label_for_canonical_topology(prediction.canonical_topology_family)

        row = {
            "id": candidate["id"],
            "source_file": candidate["source_file"],
            "source_path": candidate["source_path"],
            "document_type": candidate["document_type"],
            "page_start": candidate["page_start"],
            "page_end": candidate["page_end"],
            "question_text": candidate["question_text"],
            "heuristic_score": candidate.get("heuristic_score", 0),
            "heuristic_signals": candidate.get("heuristic_signals", []),
            "figure_dependent": figure_dependent,
            "figure_dependency_signals": figure_signals,
            "auto_canonical_problem_type": prediction.canonical_problem_type,
            "auto_canonical_topology_family": prediction.canonical_topology_family,
            "auto_canonical_tasks": prediction.canonical_tasks,
            "auto_canonical_subskills": prediction.canonical_subskills,
            "auto_symbolic_template_family": symbolic_family,
            "auto_confidence": confidence,
            "auto_confidence_band": band,
        }

        if confidence < args.min_confidence:
            continue

        rows.append(row)
        written += 1
        confidence_counts[band] += 1
        if figure_dependent:
            figure_dependent_count += 1
        topology_counts[prediction.canonical_topology_family] = (
            topology_counts.get(prediction.canonical_topology_family, 0) + 1
        )
        symbolic_family_counts[symbolic_family] = symbolic_family_counts.get(symbolic_family, 0) + 1

    topology_counts = dict(sorted(topology_counts.items(), key=lambda item: item[1], reverse=True))
    symbolic_family_counts = dict(
        sorted(symbolic_family_counts.items(), key=lambda item: item[1], reverse=True)
    )

    summary = {
        "task": "auto_candidate_labeling",
        "input_candidates": len(candidates),
        "written_candidates": written,
        "min_confidence": args.min_confidence,
        "figure_dependent_written": figure_dependent_count,
        "confidence_band_counts": confidence_counts,
        "predicted_topology_counts": topology_counts,
        "predicted_symbolic_template_family_counts": symbolic_family_counts,
    }

    write_jsonl(output_path, rows)
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

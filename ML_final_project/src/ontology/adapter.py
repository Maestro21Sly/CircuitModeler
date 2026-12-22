"""Adapter from the frozen benchmark schema to the canonical derived view."""

from __future__ import annotations

from src.ontology.canonical_maps import (
    canonical_problem_type,
    canonical_subskills,
    canonical_tasks,
    canonical_topology_family,
)
from src.schema.canonical_targets import CanonicalBenchmarkEntry
from src.schema.targets import GoldBenchmarkEntry


def adapt_entry_to_canonical(entry: GoldBenchmarkEntry) -> CanonicalBenchmarkEntry:
    """Project one frozen benchmark row into the approved canonical layer."""
    original_problem_type = entry.primary_problem_type()
    original_tasks = entry.primary_tasks()
    description = entry.parser_text()

    canonical_problem_type_label = canonical_problem_type(
        original_problem_type=original_problem_type,
        analysis_types=entry.analysis_type,
        requested_outputs=entry.requested_outputs,
        topology=entry.topology,
    )
    canonical_topology_label = canonical_topology_family(entry.topology)
    canonical_tasks_list = canonical_tasks(
        requested_outputs=entry.requested_outputs,
        solve_subparts_needed=entry.solve_subparts_needed,
        canonical_problem_type_label=canonical_problem_type_label,
    )
    canonical_subskills_list = canonical_subskills(
        solve_subparts_needed=entry.solve_subparts_needed,
        canonical_tasks_list=canonical_tasks_list,
    )

    return CanonicalBenchmarkEntry(
        id=entry.id,
        source_problem_label=entry.source_problem_label,
        reference_device_data_ids=entry.reference_device_data_ids,
        description=description,
        original_problem_type=original_problem_type,
        original_topology=entry.topology,
        original_tasks=original_tasks,
        original_subskills=entry.solve_subparts_needed,
        canonical_problem_type=canonical_problem_type_label,
        canonical_topology_family=canonical_topology_label,
        canonical_tasks=canonical_tasks_list,
        canonical_subskills=canonical_subskills_list,
    )


def build_canonical_dataset_rows(entries: list[GoldBenchmarkEntry]) -> list[dict]:
    """Adapt the full frozen benchmark into JSON-serializable canonical rows."""
    return [adapt_entry_to_canonical(entry).model_dump() for entry in entries]

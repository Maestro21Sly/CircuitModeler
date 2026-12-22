"""Utilities for VLM figure-output postprocessing and evaluation."""

from .helpers import (
    canonicalize_topology_hint,
    extract_expected_component_tags,
    extract_predicted_component_tags,
    parse_vlm_output_record,
)

__all__ = [
    "canonicalize_topology_hint",
    "extract_expected_component_tags",
    "extract_predicted_component_tags",
    "parse_vlm_output_record",
]

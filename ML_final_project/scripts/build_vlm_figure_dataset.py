#!/usr/bin/env python3
"""Build a figure-grounded manifest for first-pass VLM experiments."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io import read_jsonl, write_json, write_jsonl  # noqa: E402


FIGURE_TOKEN_RE = re.compile(
    r"\b(?:fig(?:ure)?\.?\s*)?([ep]\s*\d+\.\d+)\b",
    re.IGNORECASE,
)
FIGURE_WORD_RE = re.compile(r"\b(fig(?:ure)?\.?)\b", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gold-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "benchmark" / "gold_questions_v1.jsonl",
        help="Frozen benchmark JSONL path.",
    )
    parser.add_argument(
        "--reference-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "benchmark" / "reference" / "reference_device_data.jsonl",
        help="Reference device-data JSONL path.",
    )
    parser.add_argument(
        "--extracted-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "extracted",
        help="Extracted PDF JSON directory.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "vlm" / "figure_manifest.jsonl",
        help="Output JSONL manifest for VLM figure experiments.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=PROJECT_ROOT / "data" / "vlm" / "figure_manifest_summary.json",
        help="Output JSON summary for the manifest build.",
    )
    parser.add_argument(
        "--max-candidate-pages",
        type=int,
        default=5,
        help="Maximum ranked source pages to keep per example.",
    )
    parser.add_argument(
        "--include-homework",
        action="store_true",
        help="Keep homework-source page hits instead of filtering them out.",
    )
    return parser.parse_args()


def normalize_figure_ref(value: str) -> str | None:
    cleaned = WHITESPACE_RE.sub("", value or "").upper()
    match = re.fullmatch(r"([EP])(\d+\.\d+)", cleaned)
    if not match:
        return None
    prefix, suffix = match.groups()
    return f"{prefix}{suffix}"


def figure_ref_from_reference_id(reference_id: str) -> str | None:
    match = re.search(r"fig_([ep])(\d+)_(\d+)_data", reference_id, re.IGNORECASE)
    if not match:
        return None
    prefix, major, minor = match.groups()
    return f"{prefix.upper()}{major}.{minor}"


def extract_figure_refs(row: dict, reference_lookup: dict[str, dict]) -> list[str]:
    refs: set[str] = set()
    for field in (
        "source_problem_label",
        "clean_question_text",
        "circuit_description",
        "global_device_data_used",
        "source",
    ):
        text = row.get(field)
        if not isinstance(text, str):
            continue
        for raw_match in FIGURE_TOKEN_RE.findall(text):
            normalized = normalize_figure_ref(raw_match)
            if normalized:
                refs.add(normalized)

    source_problem_label = row.get("source_problem_label")
    if isinstance(source_problem_label, str):
        normalized = normalize_figure_ref(source_problem_label)
        figureish_context = any(
            isinstance(row.get(field), str) and FIGURE_WORD_RE.search(row.get(field, ""))
            for field in ("clean_question_text", "circuit_description", "global_device_data_used")
        )
        if normalized and figureish_context:
            refs.add(normalized)

    for reference_id in row.get("reference_device_data_ids", []) or []:
        if not isinstance(reference_id, str):
            continue
        ref_row = reference_lookup.get(reference_id)
        if ref_row is not None:
            source = str(ref_row.get("source", ""))
            for raw_match in FIGURE_TOKEN_RE.findall(source):
                normalized = normalize_figure_ref(raw_match)
                if normalized:
                    refs.add(normalized)
        normalized = figure_ref_from_reference_id(reference_id)
        if normalized:
            refs.add(normalized)

    return sorted(refs)


def is_figure_dependent(row: dict, figure_refs: list[str], reference_lookup: dict[str, dict]) -> bool:
    if figure_refs:
        return True
    global_device_text = str(row.get("global_device_data_used", ""))
    if "figure" in global_device_text.lower() or "fig." in global_device_text.lower():
        return True
    for reference_id in row.get("reference_device_data_ids", []) or []:
        ref_row = reference_lookup.get(reference_id)
        if ref_row and "figure" in str(ref_row.get("source", "")).lower():
            return True
    return False


def make_ref_patterns(figure_ref: str) -> list[tuple[str, re.Pattern[str], int]]:
    escaped = re.escape(figure_ref)
    suffix = re.escape(figure_ref[1:]) if len(figure_ref) > 1 else escaped
    return [
        ("figure_full", re.compile(rf"\bfigure\s*{escaped}\b", re.IGNORECASE), 140),
        ("fig_full", re.compile(rf"\bfig\.?\s*{escaped}\b", re.IGNORECASE), 120),
        ("bare_full", re.compile(rf"\b{escaped}\b", re.IGNORECASE), 100),
        ("figure_suffix", re.compile(rf"\bfigure\s*{suffix}\b", re.IGNORECASE), 80),
        ("fig_suffix", re.compile(rf"\bfig\.?\s*{suffix}\b", re.IGNORECASE), 70),
    ]


def extract_snippet(text: str, match: re.Match[str] | None, *, radius: int = 180) -> str:
    compact = " ".join(text.split())
    if not compact:
        return ""
    if match is None:
        return compact[: radius * 2].strip()
    start = max(match.start() - radius, 0)
    end = min(match.end() + radius, len(text))
    snippet = " ".join(text[start:end].split())
    return snippet.strip()


def page_rank_bonus(document_type: str, source_path: str) -> int:
    path_lower = source_path.lower()
    if "homework" in path_lower:
        return -30
    if document_type == "textbook":
        return 20
    if document_type == "lecture":
        return 8
    if document_type == "extra_content" or document_type == "extra-content":
        return 5
    return 0


def find_page_matches(
    extracted_dir: Path,
    figure_refs: Iterable[str],
    *,
    include_homework: bool,
) -> dict[str, list[dict]]:
    refs = sorted(set(figure_refs))
    patterns_by_ref = {figure_ref: make_ref_patterns(figure_ref) for figure_ref in refs}
    matches_by_ref: dict[str, list[dict]] = defaultdict(list)

    for path in sorted(extracted_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        document_type = str(record.get("document_type", ""))
        source_path = str(record.get("source_path", ""))
        if not include_homework and "homework" in source_path.lower():
            continue

        for page in record.get("pages", []):
            page_num = int(page["page_num"])
            text = str(page.get("text", ""))
            if not text.strip():
                continue
            for figure_ref, patterns in patterns_by_ref.items():
                best_match = None
                best_kind = None
                best_score = None
                for kind, pattern, score in patterns:
                    match = pattern.search(text)
                    if match:
                        best_match = match
                        best_kind = kind
                        best_score = score
                        break
                if best_match is None or best_kind is None or best_score is None:
                    continue
                total_score = best_score + page_rank_bonus(document_type, source_path)
                matches_by_ref[figure_ref].append(
                    {
                        "source_file": record["source_file"],
                        "source_path": source_path,
                        "document_type": document_type,
                        "page_num": page_num,
                        "match_type": best_kind,
                        "match_score": total_score,
                        "snippet": extract_snippet(text, best_match),
                    }
                )

    for figure_ref, rows in matches_by_ref.items():
        rows.sort(
            key=lambda row: (
                -int(row["match_score"]),
                row["document_type"] != "textbook",
                row["source_file"],
                int(row["page_num"]),
            )
        )
        deduped: list[dict] = []
        seen = set()
        for row in rows:
            key = (row["source_file"], int(row["page_num"]))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(row)
        matches_by_ref[figure_ref] = deduped
    return matches_by_ref


def summarize_rows(rows: list[dict]) -> dict:
    entries_with_candidates = sum(1 for row in rows if row["candidate_pages"])
    entries_with_reference_data = sum(1 for row in rows if row["reference_device_data"])
    total_candidate_pages = sum(len(row["candidate_pages"]) for row in rows)
    figure_ref_counter = Counter(ref for row in rows for ref in row["figure_refs"])
    document_type_counter = Counter(
        candidate["document_type"]
        for row in rows
        for candidate in row["candidate_pages"]
    )
    return {
        "total_examples": len(rows),
        "entries_with_candidate_pages": entries_with_candidates,
        "entries_with_reference_device_data": entries_with_reference_data,
        "total_candidate_pages": total_candidate_pages,
        "figure_ref_counts": dict(sorted(figure_ref_counter.items())),
        "candidate_document_type_counts": dict(sorted(document_type_counter.items())),
        "example_ids_preview": [row["id"] for row in rows[:20]],
    }


def main() -> int:
    args = parse_args()
    gold_rows = read_jsonl(args.gold_path)
    reference_rows = read_jsonl(args.reference_path)
    reference_lookup = {row["reference_id"]: row for row in reference_rows if "reference_id" in row}
    reference_rows_by_figure_ref: dict[str, list[dict]] = defaultdict(list)
    for reference_row in reference_rows:
        reference_id = reference_row.get("reference_id")
        if not isinstance(reference_id, str):
            continue
        figure_ref = figure_ref_from_reference_id(reference_id)
        if figure_ref is not None:
            reference_rows_by_figure_ref[figure_ref].append(reference_row)

    manifest_rows: list[dict] = []
    all_figure_refs: set[str] = set()
    for row in gold_rows:
        figure_refs = extract_figure_refs(row, reference_lookup)
        if not is_figure_dependent(row, figure_refs, reference_lookup):
            continue
        all_figure_refs.update(figure_refs)

    page_matches = find_page_matches(
        args.extracted_dir,
        all_figure_refs,
        include_homework=args.include_homework,
    )

    for row in gold_rows:
        figure_refs = extract_figure_refs(row, reference_lookup)
        if not is_figure_dependent(row, figure_refs, reference_lookup):
            continue

        reference_device_rows = []
        seen_reference_ids: set[str] = set()
        for reference_id in row.get("reference_device_data_ids", []) or []:
            reference_row = reference_lookup.get(reference_id)
            if reference_row is not None:
                seen_reference_ids.add(reference_id)
                reference_device_rows.append(reference_row)
        for figure_ref in figure_refs:
            for reference_row in reference_rows_by_figure_ref.get(figure_ref, []):
                reference_id = str(reference_row.get("reference_id", ""))
                if not reference_id or reference_id in seen_reference_ids:
                    continue
                seen_reference_ids.add(reference_id)
                reference_device_rows.append(reference_row)

        candidate_pages: list[dict] = []
        for figure_ref in figure_refs:
            for candidate in page_matches.get(figure_ref, []):
                candidate_pages.append({"figure_ref": figure_ref, **candidate})

        candidate_pages.sort(
            key=lambda row: (
                -int(row["match_score"]),
                row["document_type"] != "textbook",
                row["source_file"],
                int(row["page_num"]),
            )
        )
        deduped_candidates: list[dict] = []
        seen_pages = set()
        for candidate in candidate_pages:
            key = (candidate["source_file"], int(candidate["page_num"]))
            if key in seen_pages:
                continue
            seen_pages.add(key)
            deduped_candidates.append(candidate)
            if len(deduped_candidates) >= args.max_candidate_pages:
                break

        manifest_rows.append(
            {
                "id": row["id"],
                "source_problem_label": row.get("source_problem_label"),
                "clean_question_text": row.get("clean_question_text"),
                "circuit_description": row.get("circuit_description"),
                "global_device_data_used": row.get("global_device_data_used"),
                "reference_device_data_ids": row.get("reference_device_data_ids", []),
                "figure_refs": figure_refs,
                "matched_reference_device_data_ids": [
                    reference_row["reference_id"] for reference_row in reference_device_rows if "reference_id" in reference_row
                ],
                "reference_device_data": reference_device_rows,
                "candidate_pages": deduped_candidates,
            }
        )

    summary = summarize_rows(manifest_rows)
    summary.update(
        {
            "gold_path": str(args.gold_path),
            "reference_path": str(args.reference_path),
            "extracted_dir": str(args.extracted_dir),
            "output_path": str(args.output_path),
            "summary_out": str(args.summary_out),
            "max_candidate_pages": args.max_candidate_pages,
            "include_homework": args.include_homework,
        }
    )

    write_jsonl(args.output_path, manifest_rows)
    write_json(args.summary_out, summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

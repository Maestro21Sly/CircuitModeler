#!/usr/bin/env python3
"""Render candidate figure pages from a VLM figure manifest to PNG files."""

from __future__ import annotations

import argparse
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io import read_jsonl, write_json, write_jsonl  # noqa: E402


SEARCH_ROOTS = [
    PROJECT_ROOT,
    PROJECT_ROOT.parent,
    PROJECT_ROOT.parent / "Textbook docs",
    PROJECT_ROOT.parent / "extra_content",
    PROJECT_ROOT.parent / "Homework problems",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "vlm" / "figure_manifest.jsonl",
        help="Input figure-manifest JSONL path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "vlm" / "rendered_pages",
        help="Directory where rendered page PNGs are written.",
    )
    parser.add_argument(
        "--rendered-manifest-out",
        type=Path,
        default=PROJECT_ROOT / "data" / "vlm" / "figure_manifest_rendered.jsonl",
        help="Output JSONL path with rendered image metadata attached.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=PROJECT_ROOT / "data" / "vlm" / "rendered_pages_summary.json",
        help="Output JSON summary path.",
    )
    parser.add_argument(
        "--max-pages-per-example",
        type=int,
        default=2,
        help="Maximum candidate pages to render per benchmark example.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=160,
        help="PNG render DPI.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on how many manifest rows to process.",
    )
    return parser.parse_args()


def slugify(value: str) -> str:
    cleaned = []
    for char in value.lower():
        if char.isalnum():
            cleaned.append(char)
        else:
            cleaned.append("_")
    slug = re.sub(r"_+", "_", "".join(cleaned)).strip("_")
    return slug or "page"


def render_page(pdf_path: Path, page_num: int, output_path: Path, *, dpi: int) -> None:
    try:
        import fitz
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise RuntimeError("PyMuPDF is required to render VLM figure pages.") from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    try:
        page = doc.load_page(page_num - 1)
        scale = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        pix.save(output_path)
    finally:
        doc.close()


@lru_cache(maxsize=512)
def resolve_pdf_path(source_path: str, source_file: str) -> Path | None:
    candidate = Path(source_path)
    if candidate.exists():
        return candidate

    for search_root in SEARCH_ROOTS:
        if not search_root.exists():
            continue
        direct = search_root / source_file
        if direct.exists():
            return direct

    for search_root in SEARCH_ROOTS:
        if not search_root.exists():
            continue
        matches = list(search_root.rglob(source_file))
        if matches:
            return matches[0]
    return None


def main() -> int:
    args = parse_args()
    rows = read_jsonl(args.manifest_path)
    if args.limit is not None:
        rows = rows[: args.limit]

    rendered_rows: list[dict] = []
    rendered_count = 0
    skipped_count = 0

    for row in rows:
        rendered_candidates: list[dict] = []
        for candidate in row.get("candidate_pages", [])[: args.max_pages_per_example]:
            pdf_path = resolve_pdf_path(
                str(candidate.get("source_path", "")),
                str(candidate.get("source_file", "")),
            )
            if pdf_path is None:
                skipped_count += 1
                rendered_candidates.append(
                    {
                        **candidate,
                        "rendered_image_path": None,
                        "render_status": "missing_source_pdf",
                    }
                )
                continue

            source_slug = slugify(candidate["source_file"])
            image_path = (
                args.output_dir
                / row["id"]
                / f"{source_slug}_page_{int(candidate['page_num']):04d}.png"
            )
            render_page(pdf_path, int(candidate["page_num"]), image_path, dpi=args.dpi)
            rendered_count += 1
            rendered_candidates.append(
                {
                    **candidate,
                    "resolved_source_path": str(pdf_path),
                    "rendered_image_path": str(image_path),
                    "render_status": "rendered",
                }
            )

        rendered_rows.append({**row, "rendered_candidate_pages": rendered_candidates})

    summary = {
        "manifest_path": str(args.manifest_path),
        "output_dir": str(args.output_dir),
        "rendered_manifest_out": str(args.rendered_manifest_out),
        "summary_out": str(args.summary_out),
        "processed_examples": len(rendered_rows),
        "rendered_page_count": rendered_count,
        "skipped_page_count": skipped_count,
        "max_pages_per_example": args.max_pages_per_example,
        "dpi": args.dpi,
        "limit": args.limit,
    }
    write_jsonl(args.rendered_manifest_out, rendered_rows)
    write_json(args.summary_out, summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

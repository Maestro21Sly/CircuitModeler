"""PDF extraction pipeline."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import fitz
import pdfplumber

from cleaning.text_cleaner import clean_page_text, detect_repeated_edge_lines
from schemas.records import ExtractedPage, ExtractedPdf


def infer_document_type(source_path: Path) -> str:
    """Infer a coarse document category from the path."""
    lowered = str(source_path).lower()
    name = source_path.name.lower()
    if "homework" in lowered or "practice" in lowered or "_pset" in name:
        return "homework_or_practice"
    if "lecture" in lowered or "_lec" in name:
        return "lecture"
    if "textbook" in lowered:
        return "textbook"
    if "_rec" in name:
        return "recitation"
    if "_tutor" in name:
        return "tutorial"
    if "_ex" in name or "quiz" in name or "final" in name:
        return "exam_or_quiz"
    if "_lab" in name:
        return "lab"
    if "project" in name or "_prj" in name:
        return "project"
    if "fonstad" in name or "microelectronic" in name or "electrobook" in name or name.startswith("l-") or "book" in name:
        return "book_or_reference"
    return "reference"


def _extract_with_pdfplumber(pdf_path: Path) -> list[str]:
    """Extract page text with pdfplumber."""
    page_texts: list[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_texts.append(page.extract_text() or "")
    return page_texts


def _extract_with_pymupdf(pdf_path: Path) -> list[str]:
    """Fallback extraction with PyMuPDF."""
    page_texts: list[str] = []
    document = fitz.open(pdf_path)
    try:
        for page in document:
            page_texts.append(page.get_text("text") or "")
    finally:
        document.close()
    return page_texts


def extract_pdf(pdf_path: Path) -> ExtractedPdf:
    """Extract and clean text from a single PDF."""
    page_texts = _extract_with_pdfplumber(pdf_path)
    if not any(text.strip() for text in page_texts):
        page_texts = _extract_with_pymupdf(pdf_path)

    repeated_headers, repeated_footers = detect_repeated_edge_lines(page_texts)
    pages: list[ExtractedPage] = []
    for index, raw_text in enumerate(page_texts, start=1):
        cleaned_text = clean_page_text(raw_text, repeated_headers, repeated_footers)
        pages.append(ExtractedPage(page_num=index, text=cleaned_text, raw_text=raw_text))

    return ExtractedPdf(
        source_file=pdf_path.name,
        source_path=str(pdf_path.resolve()),
        document_type=infer_document_type(pdf_path),
        num_pages=len(pages),
        pages=pages,
    )


def extracted_pdf_to_dict(extracted_pdf: ExtractedPdf) -> dict:
    """Convert an extracted PDF dataclass to a JSON-serializable dictionary."""
    return asdict(extracted_pdf)

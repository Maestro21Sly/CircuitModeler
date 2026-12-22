"""Build retrieval-friendly theory chunks from extracted text."""

from __future__ import annotations

from dataclasses import asdict

from schemas.records import RetrievalChunk
from segmentation.question_candidates import score_question_block
from utils.ids import stable_id
from utils.text import first_nonempty_line, normalize_text, split_paragraphs, top_domain_terms, word_count


TOPIC_CANDIDATES = [
    "mosfet small-signal model",
    "bjt hybrid-pi model",
    "ac grounding",
    "transconductance",
    "output resistance",
    "input resistance",
    "forward active",
    "saturation",
    "cascode",
    "differential amplifier",
    "common source",
    "common emitter",
    "miller capacitance",
    "current mirror",
    "bandgap reference",
    "logic gates",
]

DOMAIN_KEYWORDS = [
    "mosfet",
    "bjt",
    "diode",
    "small signal",
    "large signal",
    "hybrid-pi",
    "transconductance",
    "output resistance",
    "input resistance",
    "current mirror",
    "cascode",
    "amplifier",
    "forward active",
    "saturation",
    "cutoff",
    "common source",
    "common emitter",
    "logic gate",
    "cmos",
    "nmos",
    "pmos",
    "bandgap",
    "miller capacitance",
]


def _topic_hint(text: str) -> str:
    """Infer a lightweight topic hint for a retrieval chunk."""
    matches = top_domain_terms(text, TOPIC_CANDIDATES, limit=2)
    if matches:
        return ", ".join(matches)
    return first_nonempty_line(text)[:80]


def _is_explanatory_paragraph(paragraph: str) -> bool:
    """Decide whether a paragraph is better suited for retrieval than benchmark data."""
    score, _ = score_question_block(paragraph)
    words = word_count(paragraph)
    if words < 25:
        return False
    lowered = paragraph.lower()
    if not any(keyword in lowered for keyword in DOMAIN_KEYWORDS):
        return False
    return score < 3


def build_retrieval_chunks_from_record(
    extracted_record: dict,
    min_words: int = 100,
    max_words: int = 300,
) -> list[dict]:
    """Build retrieval chunks from one extracted PDF."""
    if extracted_record.get("document_type") in {"homework_or_practice", "exam_or_quiz", "lab"}:
        return []
    chunks: list[dict] = []
    active_paragraphs: list[str] = []
    active_pages: list[int] = []

    def flush() -> None:
        if not active_paragraphs:
            return
        text = "\n\n".join(active_paragraphs).strip()
        total_words = word_count(text)
        if total_words < min_words:
            return
        chunk = RetrievalChunk(
            id=stable_id(extracted_record["source_file"], active_pages[0], active_pages[-1], text[:200], prefix="rchunk"),
            source_file=extracted_record["source_file"],
            source_path=extracted_record["source_path"],
            document_type=extracted_record.get("document_type", "unknown"),
            page_start=active_pages[0],
            page_end=active_pages[-1],
            topic_hint=_topic_hint(text),
            text=text,
            word_count=total_words,
        )
        chunks.append(asdict(chunk))

    for page in extracted_record.get("pages", []):
        page_num = page["page_num"]
        paragraphs = [p for p in split_paragraphs(normalize_text(page.get("text", ""))) if _is_explanatory_paragraph(p)]
        for paragraph in paragraphs:
            paragraph_words = word_count(paragraph)
            current_words = sum(word_count(item) for item in active_paragraphs)
            if active_paragraphs and current_words + paragraph_words > max_words:
                flush()
                active_paragraphs = []
                active_pages = []
            active_paragraphs.append(paragraph)
            active_pages.append(page_num)
        if active_paragraphs and sum(word_count(item) for item in active_paragraphs) >= min_words:
            flush()
            active_paragraphs = []
            active_pages = []

    if active_paragraphs:
        flush()
    return chunks

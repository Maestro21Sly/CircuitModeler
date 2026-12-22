"""Heuristic extraction of question-like blocks."""

from __future__ import annotations

import re
from dataclasses import asdict

from schemas.records import QuestionCandidate
from utils.ids import stable_id
from utils.text import normalize_text, split_paragraphs, word_count


QUESTION_START_RE = re.compile(
    r"^\s*(?:problem|question|exercise|example)?\s*(?:\d+[\).\:-]?|[A-Z][\).\:-])\s+",
    re.IGNORECASE,
)
IMPERATIVE_RE = re.compile(
    r"^\s*(find|determine|construct|calculate|draw|derive|explain|obtain|show|identify|sketch|compute)\b",
    re.IGNORECASE,
)
QUESTION_PHRASE_RE = re.compile(
    r"\b(small-signal model|large-signal model|find gain|determine operating region|operating region|voltage gain|output resistance|input resistance|hybrid-pi|equivalent circuit|transconductance|forward active|saturation)\b",
    re.IGNORECASE,
)
EXPLANATION_CUE_RE = re.compile(
    r"\b(figure|chapter|lecture|introduction|summary|objective|in this section|we now|consider the following model)\b",
    re.IGNORECASE,
)
NEGATIVE_START_RE = re.compile(r"^\s*(summary|example|classification|introduction)\b", re.IGNORECASE)


def score_question_block(block: str) -> tuple[int, list[str]]:
    """Score a block for question-likeness."""
    score = 0
    signals: list[str] = []
    stripped = block.strip()
    if not stripped:
        return score, signals

    words = word_count(stripped)
    if 10 <= words <= 220:
        score += 1
        signals.append("reasonable_length")
    if QUESTION_START_RE.search(stripped):
        score += 2
        signals.append("numbered_problem_format")
    if IMPERATIVE_RE.search(stripped):
        score += 2
        signals.append("imperative_start")
    if "?" in stripped:
        score += 1
        signals.append("question_mark")
    if QUESTION_PHRASE_RE.search(stripped):
        score += 3
        signals.append("domain_question_phrase")
    if EXPLANATION_CUE_RE.search(stripped):
        score -= 1
        signals.append("explanation_cue_present")
    return score, signals


def build_question_candidates_from_record(extracted_record: dict, min_score: int = 3) -> list[dict]:
    """Generate question candidate records from one extracted PDF."""
    candidates: list[dict] = []
    document_type = extracted_record.get("document_type", "unknown")
    for page in extracted_record.get("pages", []):
        page_num = page["page_num"]
        page_text = normalize_text(page.get("text", ""))
        for block in split_paragraphs(page_text):
            score, signals = score_question_block(block)
            lowered = block.lower()
            has_imperative = "imperative_start" in signals
            has_question_mark = "question_mark" in signals
            has_numbering = "numbered_problem_format" in signals
            has_domain_phrase = "domain_question_phrase" in signals
            has_explanation_cue = "explanation_cue_present" in signals

            if score < min_score:
                continue
            if NEGATIVE_START_RE.search(block) and not has_imperative and not has_question_mark:
                continue
            if has_explanation_cue and not (has_imperative or has_question_mark):
                continue
            if document_type in {"homework_or_practice", "exam_or_quiz", "lab", "project"}:
                if not (has_imperative or has_question_mark or has_numbering):
                    continue
            else:
                if not (has_imperative or has_question_mark or (has_numbering and has_domain_phrase)):
                    continue
            if "questions for" in lowered and not has_question_mark:
                continue
            candidate = QuestionCandidate(
                id=stable_id(extracted_record["source_file"], page_num, block, prefix="qcand"),
                source_file=extracted_record["source_file"],
                source_path=extracted_record["source_path"],
                document_type=document_type,
                page_start=page_num,
                page_end=page_num,
                question_text=block,
                heuristic_score=score,
                heuristic_signals=signals,
            )
            candidates.append(asdict(candidate))
    return candidates

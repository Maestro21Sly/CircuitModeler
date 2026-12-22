"""Text normalization and chunking helpers."""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable


WHITESPACE_RE = re.compile(r"[ \t]+")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_line(line: str) -> str:
    """Normalize a single line while preserving the line boundary."""
    return WHITESPACE_RE.sub(" ", line).strip()


def normalize_text(text: str) -> str:
    """Normalize whitespace conservatively while preserving paragraphs."""
    lines = [normalize_line(line) for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    normalized = "\n".join(lines)
    normalized = MULTI_NEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()


def split_paragraphs(text: str) -> list[str]:
    """Split text into non-empty paragraphs."""
    return [paragraph.strip() for paragraph in re.split(r"\n\s*\n", text) if paragraph.strip()]


def word_count(text: str) -> int:
    """Count approximate words."""
    return len(re.findall(r"\b\w+\b", text))


def first_nonempty_line(text: str) -> str:
    """Return the first non-empty line from a block."""
    for line in text.splitlines():
        candidate = normalize_line(line)
        if candidate:
            return candidate
    return ""


def top_domain_terms(text: str, candidates: Iterable[str], limit: int = 3) -> list[str]:
    """Find the most frequent domain phrases present in a chunk."""
    lowered = text.lower()
    counts = Counter(term for term in candidates if term in lowered)
    return [term for term, _ in counts.most_common(limit)]


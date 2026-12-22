"""Conservative text cleaning for PDF extraction output."""

from __future__ import annotations

from collections import Counter

from utils.text import normalize_line, normalize_text


MIN_REPEAT_PAGES = 3
MAX_HEADER_FOOTER_LINES = 2


def detect_repeated_edge_lines(page_texts: list[str]) -> tuple[set[str], set[str]]:
    """Detect obvious repeated headers and footers across pages."""
    header_counter: Counter[str] = Counter()
    footer_counter: Counter[str] = Counter()

    for page_text in page_texts:
        lines = [normalize_line(line) for line in page_text.splitlines() if normalize_line(line)]
        if not lines:
            continue
        for line in lines[:MAX_HEADER_FOOTER_LINES]:
            if len(line) >= 4:
                header_counter[line] += 1
        for line in lines[-MAX_HEADER_FOOTER_LINES:]:
            if len(line) >= 4:
                footer_counter[line] += 1

    repeated_headers = {line for line, count in header_counter.items() if count >= MIN_REPEAT_PAGES}
    repeated_footers = {line for line, count in footer_counter.items() if count >= MIN_REPEAT_PAGES}
    return repeated_headers, repeated_footers


def clean_page_text(page_text: str, repeated_headers: set[str], repeated_footers: set[str]) -> str:
    """Clean page text conservatively."""
    cleaned_lines: list[str] = []
    raw_lines = page_text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    nonempty_positions = [index for index, line in enumerate(raw_lines) if normalize_line(line)]

    first_indices = set(nonempty_positions[:MAX_HEADER_FOOTER_LINES])
    last_indices = set(nonempty_positions[-MAX_HEADER_FOOTER_LINES:])

    for index, raw_line in enumerate(raw_lines):
        line = normalize_line(raw_line)
        if not line:
            cleaned_lines.append("")
            continue
        if index in first_indices and line in repeated_headers:
            continue
        if index in last_indices and line in repeated_footers:
            continue
        cleaned_lines.append(raw_line)

    return normalize_text("\n".join(cleaned_lines))


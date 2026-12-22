"""Utilities for extracting and parsing JSON from raw LLM output."""

from __future__ import annotations

import json


def extract_first_json_object(text: str) -> str:
    """Extract the first top-level JSON object from a string."""
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in response.")

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]

    raise ValueError("Unterminated JSON object in response.")


def parse_json_object(text: str) -> dict:
    """Parse the first JSON object embedded in a raw response string."""
    json_text = extract_first_json_object(text)
    value = json.loads(json_text)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object.")
    return value

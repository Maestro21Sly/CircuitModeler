"""Stable identifier helpers."""

from __future__ import annotations

import hashlib
import re


def slugify(text: str) -> str:
    """Create a stable ASCII-friendly slug."""
    lowered = text.lower().strip()
    cleaned = re.sub(r"[^a-z0-9]+", "-", lowered)
    return cleaned.strip("-") or "item"


def stable_id(*parts: object, prefix: str = "item", length: int = 12) -> str:
    """Create a deterministic short identifier from arbitrary parts."""
    joined = "||".join(str(part) for part in parts)
    digest = hashlib.sha1(joined.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}_{digest}"


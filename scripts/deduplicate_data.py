#!/usr/bin/env python3
"""Deduplicate extracted and derived data artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from utils.io import ensure_dir


def _preferred_path(paths: list[Path]) -> Path:
    """Pick the preferred extracted JSON for a duplicated source PDF."""
    def score(path: Path) -> tuple[int, int, str]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        source_path = payload.get("source_path", "")
        prefer_local = 1 if source_path.startswith("/Users/") else 0
        return (prefer_local, path.stat().st_mtime_ns, path.name)

    return sorted(paths, key=score, reverse=True)[0]


def deduplicate_extracted(extracted_dir: Path, dry_run: bool = False) -> tuple[list[Path], list[Path]]:
    """Remove duplicate extracted files that refer to the same source PDF."""
    groups: dict[str, list[Path]] = defaultdict(list)
    for path in extracted_dir.glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        key = payload.get("source_file", path.name)
        groups[key].append(path)

    keep: list[Path] = []
    remove: list[Path] = []
    for _, paths in groups.items():
        if len(paths) == 1:
            keep.extend(paths)
            continue
        winner = _preferred_path(paths)
        keep.append(winner)
        for path in paths:
            if path != winner:
                remove.append(path)

    if not dry_run:
        for path in remove:
            path.unlink()
    return keep, remove


def create_benchmark_dirs(benchmark_dir: Path) -> None:
    """Ensure benchmark subdirectories exist."""
    for child in ["candidates", "gold", "reference", "archive"]:
        ensure_dir(benchmark_dir / child)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Report what would change without modifying files.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    extracted_dir = ROOT / "data" / "extracted"
    benchmark_dir = ROOT / "data" / "benchmark"
    create_benchmark_dirs(benchmark_dir)
    keep, remove = deduplicate_extracted(extracted_dir, dry_run=args.dry_run)
    print(f"Kept {len(keep)} extracted JSON files")
    print(f"{'Would remove' if args.dry_run else 'Removed'} {len(remove)} duplicate extracted JSON files")
    if remove:
        for path in remove[:20]:
            print(f" - {path.name}")
        if len(remove) > 20:
            print(f" - ... and {len(remove) - 20} more")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

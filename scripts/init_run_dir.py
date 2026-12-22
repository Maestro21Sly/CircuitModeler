#!/usr/bin/env python3
"""Create a timestamped experiment directory under outputs/runs/."""

from __future__ import annotations

import argparse
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--label",
        required=True,
        help="Short experiment label appended to the timestamped run directory name.",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=ROOT / "outputs" / "runs",
        help="Base directory where timestamped run folders are created.",
    )
    parser.add_argument(
        "--notes",
        default="",
        help="Optional free-form notes to store in manifest.json.",
    )
    return parser.parse_args()


def slugify(label: str) -> str:
    cleaned = []
    for char in label.strip().lower():
        if char.isalnum():
            cleaned.append(char)
        elif char in {" ", "-", "_"}:
            cleaned.append("_")
    slug = "".join(cleaned).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    if not slug:
        raise ValueError("Label must contain at least one alphanumeric character.")
    return slug


def create_run_dir(*, label: str, base_dir: Path, notes: str = "") -> tuple[Path, dict]:
    """Create a timestamped run directory and return the path plus manifest payload."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    label_slug = slugify(label)
    run_dir = base_dir / f"{timestamp}_{label_slug}"
    logs_dir = run_dir / "logs"
    artifacts_dir = run_dir / "artifacts"

    logs_dir.mkdir(parents=True, exist_ok=False)
    artifacts_dir.mkdir(parents=True, exist_ok=False)

    manifest = {
        "created_at_utc": timestamp,
        "label": label_slug,
        "notes": notes,
        "run_dir": str(run_dir),
        "logs_dir": str(logs_dir),
        "artifacts_dir": str(artifacts_dir),
        "cwd": str(Path.cwd()),
        "project_root": str(ROOT),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "pid": os.getpid(),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (run_dir / "run_paths.env").write_text(
        "\n".join(
            [
                f"RUN_DIR={run_dir}",
                f"LOGS_DIR={logs_dir}",
                f"ARTIFACTS_DIR={artifacts_dir}",
                f"PREDICTIONS_OUT={artifacts_dir / 'predictions.jsonl'}",
                f"EVAL_SUMMARY_OUT={artifacts_dir / 'eval_summary.json'}",
                f"ERROR_REPORT_OUT={artifacts_dir / 'error_report.jsonl'}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return run_dir, manifest


def main() -> int:
    args = parse_args()
    run_dir, _ = create_run_dir(label=args.label, base_dir=args.base_dir, notes=args.notes)

    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

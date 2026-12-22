#!/usr/bin/env python3
"""Build supervised fine-tuning datasets for the canonical parser."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.prompts.canonical_templates import (  # noqa: E402
    build_canonical_few_shot_prompt,
    build_canonical_zero_shot_prompt,
)


def read_canonical_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_canonical_vocab(path: Path) -> tuple[list[str], list[str], list[str], list[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return (
        payload["canonical_problem_types"],
        payload["canonical_topology_families"],
        payload["canonical_tasks"],
        payload["canonical_subskills"],
    )


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--canonical-path",
        type=Path,
        default=ROOT / "data" / "benchmark" / "gold_questions_canonical.jsonl",
        help="Canonical benchmark JSONL used to build the SFT dataset.",
    )
    parser.add_argument(
        "--canonical-vocab-path",
        type=Path,
        default=ROOT / "data" / "benchmark" / "canonical_ontology_summary.json",
        help="Vocabulary summary JSON used to build constrained prompts without importing project-only packages.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "training" / "canonical_parser_sft",
        help="Directory where split JSONL files and summary artifacts are written.",
    )
    parser.add_argument(
        "--prompt-style",
        choices=["zero_shot", "few_shot"],
        default="zero_shot",
        help="Prompt style used to render the training input.",
    )
    parser.add_argument(
        "--stratify-by",
        choices=["none", "canonical_problem_type", "canonical_topology_family"],
        default="canonical_problem_type",
        help="Label used for deterministic split balancing.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--suggested-base-model",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Recorded in the scaffold config as the first LoRA/SFT base-model suggestion.",
    )
    return parser.parse_args()


def validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Split ratios must sum to 1.0, got {total}.")


def build_prompt(
    entry: dict,
    prompt_style: str,
    *,
    problem_types: list[str],
    topology_families: list[str],
    tasks: list[str],
    subskills: list[str],
) -> str:
    builder = build_canonical_zero_shot_prompt
    if prompt_style == "few_shot":
        builder = build_canonical_few_shot_prompt
    return builder(
        entry["description"],
        problem_types,
        topology_families,
        tasks,
        subskills,
    )


def build_target_json(entry: dict) -> str:
    payload = {
        "canonical_problem_type": entry["canonical_problem_type"],
        "canonical_topology_family": entry["canonical_topology_family"],
        "canonical_tasks": entry["canonical_tasks"],
        "canonical_subskills": entry["canonical_subskills"],
    }
    return json.dumps(payload, ensure_ascii=True)


def split_entries(
    entries: list[dict],
    *,
    stratify_by: str,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict[str, list[dict]]:
    rng = random.Random(seed)

    if stratify_by == "none":
        shuffled = list(entries)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        n_train = min(max(n_train, 1), n)
        n_val = min(max(n_val, 0), max(0, n - n_train))
        return {
            "train": shuffled[:n_train],
            "val": shuffled[n_train : n_train + n_val],
            "test": shuffled[n_train + n_val :],
        }

    grouped: dict[str, list[dict]] = defaultdict(list)
    for entry in entries:
        label = entry[stratify_by]
        grouped[label].append(entry)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for label in sorted(grouped):
        group = list(grouped[label])
        rng.shuffle(group)
        n = len(group)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))

        if n > 0 and n_train == 0:
            n_train = 1
        n_train = min(n_train, n)
        n_val = min(n_val, max(0, n - n_train))

        splits["train"].extend(group[:n_train])
        splits["val"].extend(group[n_train : n_train + n_val])
        splits["test"].extend(group[n_train + n_val :])

    for split_name in splits:
        splits[split_name].sort(key=lambda entry: entry["id"])
    return splits


def build_rows(
    entries: list[dict],
    *,
    split_name: str,
    prompt_style: str,
    problem_types: list[str],
    topology_families: list[str],
    tasks: list[str],
    subskills: list[str],
) -> list[dict]:
    rows: list[dict] = []
    for entry in entries:
        prompt = build_prompt(
            entry,
            prompt_style,
            problem_types=problem_types,
            topology_families=topology_families,
            tasks=tasks,
            subskills=subskills,
        )
        target_json = build_target_json(entry)
        rows.append(
            {
                "id": entry["id"],
                "split": split_name,
                "source_problem_label": entry["source_problem_label"],
                "instruction": prompt,
                "input": entry["description"],
                "output": target_json,
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": target_json},
                ],
                "target": {
                    "canonical_problem_type": entry["canonical_problem_type"],
                    "canonical_topology_family": entry["canonical_topology_family"],
                    "canonical_tasks": entry["canonical_tasks"],
                    "canonical_subskills": entry["canonical_subskills"],
                },
                "metadata": {
                    "prompt_style": prompt_style,
                    "original_problem_type": entry["original_problem_type"],
                    "original_topology": entry["original_topology"],
                    "reference_device_data_ids": entry["reference_device_data_ids"],
                },
            }
        )
    return rows


def build_summary(
    splits: dict[str, list[dict]],
    *,
    canonical_path: Path,
    prompt_style: str,
    stratify_by: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    output_dir: Path,
) -> dict:
    split_sizes = {name: len(rows) for name, rows in splits.items()}

    def distribution(entries: list[dict], field: str) -> dict[str, int]:
        counts = Counter(entry[field] for entry in entries)
        return dict(sorted(counts.items()))

    return {
        "task": "canonical_parser_sft_dataset_build",
        "canonical_path": str(canonical_path),
        "output_dir": str(output_dir),
        "prompt_style": prompt_style,
        "stratify_by": stratify_by,
        "seed": seed,
        "split_ratios": {
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
        },
        "split_sizes": split_sizes,
        "total_examples": sum(split_sizes.values()),
        "problem_type_distribution_by_split": {
            name: distribution(rows, "canonical_problem_type") for name, rows in splits.items()
        },
        "topology_distribution_by_split": {
            name: distribution(rows, "canonical_topology_family") for name, rows in splits.items()
        },
        "example_ids_preview": [entry["id"] for entry in splits["train"][:10]],
    }


def build_training_scaffold(
    *,
    output_dir: Path,
    prompt_style: str,
    stratify_by: str,
    seed: int,
    suggested_base_model: str,
) -> dict:
    return {
        "task": "canonical_parser_lora_scaffold",
        "status": "scaffold_only_not_yet_trained",
        "dataset_format": "jsonl_with_instruction_output_and_messages",
        "suggested_training_method": "lora_sft",
        "suggested_base_model": suggested_base_model,
        "prompt_style": prompt_style,
        "stratify_by": stratify_by,
        "seed": seed,
        "files": {
            "train_jsonl": str(output_dir / "train.jsonl"),
            "val_jsonl": str(output_dir / "val.jsonl"),
            "test_jsonl": str(output_dir / "test.jsonl"),
            "all_jsonl": str(output_dir / "all.jsonl"),
            "dataset_summary_json": str(output_dir / "dataset_summary.json"),
        },
        "recommended_hyperparameters": {
            "num_train_epochs": 3,
            "learning_rate": 0.0002,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "max_seq_length": 2048,
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "weight_decay": 0.0,
            "warmup_ratio": 0.03,
        },
        "notes": [
            "Train against the JSON-only canonical target.",
            "Prefer the zero-shot prompt-style dataset first so the model learns the schema without embedded demonstrations.",
            "Compare any trained checkpoint against the saved rule-based parser and Qwen 14B few-shot prompted baseline.",
        ],
    }


def main() -> None:
    args = parse_args()
    validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

    entries = read_canonical_rows(args.canonical_path)
    problem_types, topology_families, tasks, subskills = read_canonical_vocab(args.canonical_vocab_path)
    splits = split_entries(
        entries,
        stratify_by=args.stratify_by,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    for split_name in ("train", "val", "test"):
        rows = build_rows(
            splits[split_name],
            split_name=split_name,
            prompt_style=args.prompt_style,
            problem_types=problem_types,
            topology_families=topology_families,
            tasks=tasks,
            subskills=subskills,
        )
        all_rows.extend(rows)
        write_jsonl(args.output_dir / f"{split_name}.jsonl", rows)

    write_jsonl(args.output_dir / "all.jsonl", all_rows)

    summary = build_summary(
        splits,
        canonical_path=args.canonical_path,
        prompt_style=args.prompt_style,
        stratify_by=args.stratify_by,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    scaffold = build_training_scaffold(
        output_dir=args.output_dir,
        prompt_style=args.prompt_style,
        stratify_by=args.stratify_by,
        seed=args.seed,
        suggested_base_model=args.suggested_base_model,
    )

    write_json(args.output_dir / "dataset_summary.json", summary)
    write_json(args.output_dir / "lora_scaffold.json", scaffold)

    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "prompt_style": args.prompt_style,
                "stratify_by": args.stratify_by,
                "split_sizes": summary["split_sizes"],
                "total_examples": summary["total_examples"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

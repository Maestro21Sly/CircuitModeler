#!/usr/bin/env python3
"""Create a tracked run directory and execute a canonical Hugging Face LLM parser experiment."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.init_run_dir import create_run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--label",
        default=None,
        help="Optional run label. Defaults to a name derived from model and prompt style.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional existing run directory. If omitted, a new timestamped run directory is created.",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=ROOT / "outputs" / "runs",
        help="Base directory where new timestamped run folders are created.",
    )
    parser.add_argument(
        "--notes",
        default="",
        help="Optional notes stored in the run manifest.",
    )
    parser.add_argument(
        "--canonical-path",
        type=Path,
        default=Path("data/benchmark/gold_questions_canonical.jsonl"),
        help="Derived canonical benchmark JSONL path.",
    )
    parser.add_argument(
        "--prompt-style",
        choices=["zero_shot", "few_shot", "retrieval_augmented", "schema_strict"],
        default="zero_shot",
        help="Prompt template to use for canonical LLM parsing.",
    )
    parser.add_argument(
        "--retrieval-chunks",
        type=Path,
        default=Path("data/retrieval/retrieval_chunks.jsonl"),
        help="Retrieval chunks JSONL for parser-side retrieval augmentation.",
    )
    parser.add_argument(
        "--retrieval-top-k",
        type=int,
        default=3,
        help="How many retrieved chunks to inject when using retrieval-augmented parsing.",
    )
    parser.add_argument(
        "--retrieval-embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Embedding model used for parser-side retrieval augmentation.",
    )
    parser.add_argument(
        "--hf-model",
        required=True,
        help="Hugging Face model name or local checkpoint path.",
    )
    parser.add_argument("--hf-max-new-tokens", type=int, default=256)
    parser.add_argument("--hf-temperature", type=float, default=0.0)
    parser.add_argument("--hf-top-p", type=float, default=1.0)
    parser.add_argument("--hf-device-map", default="auto")
    parser.add_argument("--hf-torch-dtype", default="auto")
    parser.add_argument("--hf-trust-remote-code", action="store_true")
    parser.add_argument("--hf-local-files-only", action="store_true")
    parser.add_argument(
        "--disable-fallback",
        action="store_true",
        help="Disable rule-based fallback so raw LLM parse robustness can be measured directly.",
    )
    parser.add_argument(
        "--llm-debug-max-failures",
        type=int,
        default=100,
        help="Maximum number of raw failed LLM outputs to retain in diagnostics.",
    )
    parser.add_argument(
        "--vlm-hints-path",
        type=Path,
        default=None,
        help="Optional parsed VLM hints JSONL to append to canonical descriptions by matching id.",
    )
    parser.add_argument(
        "--restrict-to-vlm-hint-ids",
        action="store_true",
        help="If set, evaluate only entries whose ids appear in --vlm-hints-path.",
    )
    parser.add_argument("--first-n", type=int, default=None)
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def default_label(model_name_or_path: str, prompt_style: str) -> str:
    model_tail = Path(model_name_or_path).name or model_name_or_path.rsplit("/", maxsplit=1)[-1]
    cleaned = model_tail.replace(".", "_").replace("-", "_").replace("/", "_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return f"canonical_hf_{cleaned}_{prompt_style}"


def update_manifest(run_dir: Path, payload: dict) -> None:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(payload)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def write_run_config(run_dir: Path, payload: dict) -> None:
    config_path = run_dir / "artifacts" / "run_config.json"
    config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def build_command(args: argparse.Namespace, run_dir: Path) -> list[str]:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_canonical_parser.py"),
        "--parser-type",
        "llm",
        "--llm-provider",
        "huggingface",
        "--canonical-path",
        str(args.canonical_path),
        "--prompt-style",
        args.prompt_style,
        "--hf-model",
        args.hf_model,
        "--hf-max-new-tokens",
        str(args.hf_max_new_tokens),
        "--hf-temperature",
        str(args.hf_temperature),
        "--hf-top-p",
        str(args.hf_top_p),
        "--hf-device-map",
        args.hf_device_map,
        "--hf-torch-dtype",
        args.hf_torch_dtype,
        "--run-dir",
        str(run_dir),
        "--log-level",
        args.log_level,
    ]
    if args.first_n is not None:
        cmd.extend(["--first-n", str(args.first_n)])
    if args.sample_size is not None:
        cmd.extend(["--sample-size", str(args.sample_size)])
    if args.seed is not None:
        cmd.extend(["--seed", str(args.seed)])
    if args.hf_trust_remote_code:
        cmd.append("--hf-trust-remote-code")
    if args.hf_local_files_only:
        cmd.append("--hf-local-files-only")
    if args.disable_fallback:
        cmd.append("--disable-fallback")
    if args.vlm_hints_path is not None:
        cmd.extend(["--vlm-hints-path", str(args.vlm_hints_path)])
    if args.restrict_to_vlm_hint_ids:
        cmd.append("--restrict-to-vlm-hint-ids")
    if args.prompt_style == "retrieval_augmented":
        cmd.extend([
            "--retrieval-chunks", str(args.retrieval_chunks),
            "--retrieval-top-k", str(args.retrieval_top_k),
            "--retrieval-embedding-model", args.retrieval_embedding_model,
        ])
    cmd.extend([
        "--llm-debug-max-failures", str(args.llm_debug_max_failures)
    ])
    return cmd


def main() -> int:
    args = parse_args()
    if args.run_dir is None:
        label = args.label or default_label(args.hf_model, args.prompt_style)
        run_dir, _ = create_run_dir(label=label, base_dir=args.base_dir, notes=args.notes)
    else:
        run_dir = args.run_dir

    metadata = {
        "parser_type": "llm",
        "llm_provider": "huggingface",
        "hf_model": args.hf_model,
        "prompt_style": args.prompt_style,
        "hf_max_new_tokens": args.hf_max_new_tokens,
        "hf_temperature": args.hf_temperature,
        "hf_top_p": args.hf_top_p,
        "hf_device_map": args.hf_device_map,
        "hf_torch_dtype": args.hf_torch_dtype,
        "hf_trust_remote_code": args.hf_trust_remote_code,
        "hf_local_files_only": args.hf_local_files_only,
        "disable_fallback": args.disable_fallback,
        "llm_debug_max_failures": args.llm_debug_max_failures,
        "vlm_hints_path": str(args.vlm_hints_path) if args.vlm_hints_path is not None else None,
        "restrict_to_vlm_hint_ids": args.restrict_to_vlm_hint_ids,
        "canonical_path": str(args.canonical_path),
        "first_n": args.first_n,
        "sample_size": args.sample_size,
        "seed": args.seed,
    }
    
    if args.prompt_style == "retrieval_augmented":
        metadata["retrieval_chunks"] = str(args.retrieval_chunks)
        metadata["retrieval_top_k"] = args.retrieval_top_k
        metadata["retrieval_embedding_model"] = args.retrieval_embedding_model

    update_manifest(run_dir, metadata)
    write_run_config(run_dir, metadata)

    cmd = build_command(args, run_dir)
    completed = subprocess.run(cmd, cwd=ROOT, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())

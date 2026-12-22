#!/usr/bin/env python3
"""Run structured parsing baselines over a normalized gold benchmark."""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.evaluator import evaluate_predictions
from src.parsing.llm_clients import (
    HuggingFaceGenerationConfig,
    HuggingFaceTextGenerationClient,
    MockLLMClient,
    UnimplementedLLMClient,
)
from src.parsing.llm_parser import LLMStructuredParser
from src.parsing.rule_based import LabelOntology, RuleBasedParser, build_label_prior_maps
from src.schema.targets import GoldBenchmarkEntry, PredictionTarget
from src.utils.benchmark_io import (
    read_gold_jsonl,
    write_json,
    write_jsonl,
    write_predictions_jsonl,
)


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gold-path",
        type=Path,
        default=Path("data/benchmark/gold/gold_v1.jsonl"),
        help="Normalized gold benchmark JSONL path.",
    )
    parser.add_argument(
        "--parser-type",
        choices=["rule_based", "mock_llm", "llm"],
        default="rule_based",
        help="Which parser baseline to run.",
    )
    parser.add_argument(
        "--prompt-style",
        choices=["zero_shot", "few_shot"],
        default="zero_shot",
        help="Prompt template to use for LLM-backed parsers.",
    )
    parser.add_argument(
        "--llm-provider",
        choices=["stub", "huggingface"],
        default="stub",
        help="Live LLM backend to use when --parser-type llm.",
    )
    parser.add_argument(
        "--hf-model",
        default=None,
        help="Hugging Face model name or local path for --llm-provider huggingface.",
    )
    parser.add_argument(
        "--hf-max-new-tokens",
        type=int,
        default=256,
        help="Maximum new tokens to generate for Hugging Face inference.",
    )
    parser.add_argument(
        "--hf-temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for Hugging Face inference. Use 0 for greedy decoding.",
    )
    parser.add_argument(
        "--hf-top-p",
        type=float,
        default=1.0,
        help="Top-p nucleus sampling value for Hugging Face inference.",
    )
    parser.add_argument(
        "--hf-device-map",
        default="auto",
        help="Transformers device_map value for Hugging Face inference.",
    )
    parser.add_argument(
        "--hf-torch-dtype",
        default="auto",
        help="Torch dtype for Hugging Face inference: auto, float32, float16, or bfloat16.",
    )
    parser.add_argument(
        "--hf-trust-remote-code",
        action="store_true",
        help="Allow custom model code when loading Hugging Face checkpoints.",
    )
    parser.add_argument(
        "--hf-local-files-only",
        action="store_true",
        help="Require model files to exist locally instead of downloading them from Hugging Face.",
    )
    parser.add_argument("--first-n", type=int, default=None, help="Evaluate only the first N examples.")
    parser.add_argument("--sample-size", type=int, default=None, help="Evaluate a random subset of size N.")
    parser.add_argument("--seed", type=int, default=13, help="Random seed for subset sampling.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional timestamped run directory. If provided, default outputs are written under <run-dir>/artifacts/.",
    )
    parser.add_argument(
        "--predictions-out",
        type=Path,
        default=None,
        help="Where to save predictions.",
    )
    parser.add_argument(
        "--eval-summary-out",
        type=Path,
        default=None,
        help="Where to save aggregate metrics.",
    )
    parser.add_argument(
        "--error-report-out",
        type=Path,
        default=None,
        help="Where to save the per-example error report.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return parser.parse_args()


def resolve_output_paths(
    *,
    run_dir: Path | None,
    predictions_out: Path | None,
    eval_summary_out: Path | None,
    error_report_out: Path | None,
) -> tuple[Path, Path, Path]:
    """Resolve output artifact paths, preferring a run directory when provided."""
    if run_dir is not None:
        artifacts_dir = run_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        return (
            predictions_out or artifacts_dir / "predictions.jsonl",
            eval_summary_out or artifacts_dir / "eval_summary.json",
            error_report_out or artifacts_dir / "error_report.jsonl",
        )
    return (
        predictions_out or Path("outputs/predictions.jsonl"),
        eval_summary_out or Path("outputs/eval_summary.json"),
        error_report_out or Path("outputs/error_report.jsonl"),
    )


def select_subset(entries: list[GoldBenchmarkEntry], first_n: int | None, sample_size: int | None, seed: int) -> list[GoldBenchmarkEntry]:
    """Apply subset selection to the dataset."""
    selected = entries
    if first_n is not None:
        selected = selected[:first_n]
    if sample_size is not None:
        rng = random.Random(seed)
        if sample_size > len(selected):
            raise ValueError("--sample-size cannot exceed the available number of examples.")
        selected = rng.sample(selected, sample_size)
    return selected


def build_vocab(entries: list[GoldBenchmarkEntry]) -> tuple[list[str], list[str], list[str], list[str]]:
    """Extract sorted vocabularies from the gold dataset."""
    problem_types = sorted({entry.primary_problem_type() for entry in entries if entry.primary_problem_type()})
    topologies = sorted({entry.topology for entry in entries if entry.topology})
    tasks = sorted({task for entry in entries for task in entry.primary_tasks() if task})
    subskills = sorted(
        {subskill for entry in entries for subskill in entry.solve_subparts_needed if subskill}
    )
    return problem_types, topologies, tasks, subskills



def build_parser(
    parser_type: str,
    *,
    prompt_style: str,
    llm_provider: str,
    hf_model: str | None,
    hf_max_new_tokens: int,
    hf_temperature: float,
    hf_top_p: float,
    hf_device_map: str,
    hf_torch_dtype: str,
    hf_trust_remote_code: bool,
    hf_local_files_only: bool,
    problem_type_vocab: list[str],
    topology_vocab: list[str],
    task_vocab: list[str],
    subskill_vocab: list[str],
    label_prior_maps: dict[str, dict[str, list[str]]],
):
    """Construct the requested parser baseline."""
    rule_based = RuleBasedParser(
        ontology=LabelOntology(
            problem_types=problem_type_vocab,
            topologies=topology_vocab,
            tasks=task_vocab,
            solve_subparts_needed=subskill_vocab,
            tasks_by_problem_type=label_prior_maps["tasks_by_problem_type"],
            tasks_by_topology=label_prior_maps["tasks_by_topology"],
            subskills_by_problem_type=label_prior_maps["subskills_by_problem_type"],
            subskills_by_topology=label_prior_maps["subskills_by_topology"],
        )
    )
    if parser_type == "rule_based":
        return rule_based
    if parser_type == "mock_llm":
        client = MockLLMClient(
            lambda _prompt, metadata: rule_based.predict(
                GoldBenchmarkEntry(
                    id=metadata["id"],
                    source_problem_label=metadata["id"],
                    reference_device_data_ids=[],
                    problem_type="placeholder",
                    topology="placeholder",
                    description=metadata["input_text"],
                    tasks=[],
                    solve_subparts_needed=[],
                )
            ).model_dump(exclude={"id"})
        )
        return LLMStructuredParser(
            client,
            problem_type_vocab=problem_type_vocab,
            topology_vocab=topology_vocab,
            task_vocab=task_vocab,
            subskill_vocab=subskill_vocab,
            prompt_style=prompt_style,
            fallback_parser=rule_based,
        )
    if llm_provider == "huggingface":
        if not hf_model:
            raise ValueError("--hf-model is required when using --parser-type llm --llm-provider huggingface.")
        client = HuggingFaceTextGenerationClient(
            HuggingFaceGenerationConfig(
                model_name_or_path=hf_model,
                max_new_tokens=hf_max_new_tokens,
                temperature=hf_temperature,
                top_p=hf_top_p,
                do_sample=hf_temperature > 0.0,
                device_map=hf_device_map,
                torch_dtype=hf_torch_dtype,
                trust_remote_code=hf_trust_remote_code,
                local_files_only=hf_local_files_only,
            )
        )
        return LLMStructuredParser(
            client,
            problem_type_vocab=problem_type_vocab,
            topology_vocab=topology_vocab,
            task_vocab=task_vocab,
            subskill_vocab=subskill_vocab,
            prompt_style=prompt_style,
            fallback_parser=rule_based,
        )
    return LLMStructuredParser(
        UnimplementedLLMClient(),
        problem_type_vocab=problem_type_vocab,
        topology_vocab=topology_vocab,
        task_vocab=task_vocab,
        subskill_vocab=subskill_vocab,
        prompt_style=prompt_style,
        fallback_parser=None,
    )


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s %(name)s: %(message)s")
    predictions_out, eval_summary_out, error_report_out = resolve_output_paths(
        run_dir=args.run_dir,
        predictions_out=args.predictions_out,
        eval_summary_out=args.eval_summary_out,
        error_report_out=args.error_report_out,
    )

    gold_entries = read_gold_jsonl(args.gold_path)
    selected_entries = select_subset(gold_entries, args.first_n, args.sample_size, args.seed)
    problem_type_vocab, topology_vocab, task_vocab, subskill_vocab = build_vocab(gold_entries)
    label_prior_maps = build_label_prior_maps(gold_entries)
    parser = build_parser(
        args.parser_type,
        prompt_style=args.prompt_style,
        llm_provider=args.llm_provider,
        hf_model=args.hf_model,
        hf_max_new_tokens=args.hf_max_new_tokens,
        hf_temperature=args.hf_temperature,
        hf_top_p=args.hf_top_p,
        hf_device_map=args.hf_device_map,
        hf_torch_dtype=args.hf_torch_dtype,
        hf_trust_remote_code=args.hf_trust_remote_code,
        hf_local_files_only=args.hf_local_files_only,
        problem_type_vocab=problem_type_vocab,
        topology_vocab=topology_vocab,
        task_vocab=task_vocab,
        subskill_vocab=subskill_vocab,
        label_prior_maps=label_prior_maps,
    )

    predictions: list[PredictionTarget] = []
    for entry in selected_entries:
        LOGGER.info("Parsing %s", entry.id)
        predictions.append(parser.predict(entry))

    artifacts = evaluate_predictions(selected_entries, predictions)

    write_predictions_jsonl(predictions_out, predictions)
    write_json(eval_summary_out, artifacts.summary)
    write_jsonl(error_report_out, artifacts.error_report)

    LOGGER.info("Saved predictions to %s", predictions_out)
    LOGGER.info("Saved summary to %s", eval_summary_out)
    LOGGER.info("Saved error report to %s", error_report_out)


if __name__ == "__main__":
    main()

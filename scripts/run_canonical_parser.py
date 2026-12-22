#!/usr/bin/env python3
"""Run canonical parsing baselines over the derived canonical benchmark."""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.canonical_evaluator import evaluate_canonical_predictions
from src.parsing.canonical_llm_parser import CanonicalLLMStructuredParser
from src.parsing.canonical_rule_based import (
    CanonicalLabelOntology,
    CanonicalRuleBasedParser,
    build_canonical_prior_maps,
)
from src.parsing.canonical_validator import validate_canonical_prediction
from src.parsing.llm_clients import (
    HuggingFaceGenerationConfig,
    HuggingFaceTextGenerationClient,
    MockLLMClient,
    OpenAICompatibleConfig,
    OpenAICompatibleLLMClient,
    UnimplementedLLMClient,
)
from src.retrieval import SemanticChunkRetriever
from src.schema.canonical_targets import CanonicalBenchmarkEntry, CanonicalPredictionTarget
from src.utils.benchmark_io import (
    read_canonical_jsonl,
    write_canonical_predictions_jsonl,
    write_json,
    write_jsonl,
)
from src.utils.io import read_jsonl


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--canonical-path",
        type=Path,
        default=Path("data/benchmark/gold_questions_canonical.jsonl"),
        help="Derived canonical benchmark JSONL path.",
    )
    parser.add_argument(
        "--parser-type",
        choices=["rule_based", "mock_llm", "llm"],
        default="rule_based",
        help="Which canonical parser baseline to run.",
    )
    parser.add_argument(
        "--prompt-style",
        choices=["zero_shot", "few_shot", "retrieval_augmented", "schema_strict"],
        default="zero_shot",
        help="Prompt template to use for LLM-backed parsers.",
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
        "--llm-provider",
        choices=["stub", "huggingface", "openai_compatible"],
        default="stub",
        help=(
            "Live LLM backend to use when --parser-type llm. 'huggingface' loads a local "
            "checkpoint (needs a GPU); 'openai_compatible' calls any remote OpenAI-style "
            "/chat/completions endpoint (self-hosted vLLM/Ollama, a hosted NIM, or a model gateway)."
        ),
    )
    parser.add_argument(
        "--hf-model",
        default=None,
        help="Hugging Face model name or local path for --llm-provider huggingface.",
    )
    parser.add_argument(
        "--llm-base-url",
        default=None,
        help=(
            "Base URL for --llm-provider openai_compatible, e.g. http://host:8000/v1. "
            "Provider-neutral: point it at any OpenAI-compatible server."
        ),
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="Model name to request from the openai_compatible endpoint (e.g. qwen2.5-14b-instruct).",
    )
    parser.add_argument(
        "--llm-api-key-env",
        default="CM_LLM_API_KEY",
        help=(
            "Name of the environment variable holding the API key for the openai_compatible "
            "endpoint. The key value is read from the environment, never passed on the command line. "
            "Leave the variable unset for endpoints that require no auth."
        ),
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
    parser.add_argument(
        "--disable-fallback",
        action="store_true",
        help="Disable rule-based fallback for LLM parser debugging runs.",
    )
    parser.add_argument(
        "--llm-debug-max-failures",
        type=int,
        default=100,
        help="Maximum number of raw failed LLM outputs to store in diagnostics.",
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
        help="Where to save canonical predictions.",
    )
    parser.add_argument(
        "--eval-summary-out",
        type=Path,
        default=None,
        help="Where to save aggregate canonical metrics.",
    )
    parser.add_argument(
        "--error-report-out",
        type=Path,
        default=None,
        help="Where to save the per-example canonical error report.",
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
    """Resolve canonical output artifact paths, preferring a run directory when provided."""
    if run_dir is not None:
        artifacts_dir = run_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        return (
            predictions_out or artifacts_dir / "predictions.jsonl",
            eval_summary_out or artifacts_dir / "eval_summary.json",
            error_report_out or artifacts_dir / "error_report.jsonl",
        )
    return (
        predictions_out or Path("outputs/canonical/predictions.jsonl"),
        eval_summary_out or Path("outputs/canonical/eval_summary.json"),
        error_report_out or Path("outputs/canonical/error_report.jsonl"),
    )


def select_subset(
    entries: list[CanonicalBenchmarkEntry],
    first_n: int | None,
    sample_size: int | None,
    seed: int,
) -> list[CanonicalBenchmarkEntry]:
    """Apply subset selection to the canonical dataset."""
    selected = entries
    if first_n is not None:
        selected = selected[:first_n]
    if sample_size is not None:
        rng = random.Random(seed)
        if sample_size > len(selected):
            raise ValueError("--sample-size cannot exceed the available number of examples.")
        selected = rng.sample(selected, sample_size)
    return selected


def load_vlm_hints(path: Path | None) -> dict[str, dict]:
    if path is None:
        return {}
    rows = read_jsonl(path)
    return {
        row["id"]: row
        for row in rows
        if isinstance(row, dict) and row.get("id")
    }


def _truncate_list(values: object, *, limit: int) -> list[str]:
    if not isinstance(values, list):
        return []
    items = [item.strip() for item in values if isinstance(item, str) and item.strip()]
    return items[:limit]


def build_vlm_hint_block(hint_row: dict) -> str:
    structured = hint_row.get("structured_output")
    structured = structured if isinstance(structured, dict) else {}
    lines = ["Figure-grounded VLM hints:"]

    topology = hint_row.get("canonical_topology_family")
    if isinstance(topology, str) and topology.strip():
        lines.append(f"- topology_hint_family: {topology.strip()}")

    predicted_tags = _truncate_list(hint_row.get("predicted_component_tags"), limit=8)
    if predicted_tags:
        lines.append(f"- component_tags: {', '.join(predicted_tags)}")

    visible_components = _truncate_list(structured.get("visible_components"), limit=8)
    if visible_components:
        lines.append(f"- visible_components: {', '.join(visible_components)}")

    visible_connections = _truncate_list(structured.get("visible_connections"), limit=6)
    if visible_connections:
        lines.append(f"- visible_connections: {', '.join(visible_connections)}")

    visible_labels = _truncate_list(structured.get("visible_labels_or_values"), limit=8)
    if visible_labels:
        lines.append(f"- visible_labels_or_values: {', '.join(visible_labels)}")

    device_data = _truncate_list(structured.get("device_data_hint"), limit=6)
    if device_data:
        lines.append(f"- device_data_hint: {', '.join(device_data)}")

    grounded_summary = structured.get("grounded_summary")
    if isinstance(grounded_summary, str) and grounded_summary.strip():
        lines.append(f"- grounded_summary: {grounded_summary.strip()}")

    return "\n".join(lines)


def apply_vlm_hints(
    entries: list[CanonicalBenchmarkEntry],
    hint_rows: dict[str, dict],
    *,
    restrict_to_hint_ids: bool,
) -> list[CanonicalBenchmarkEntry]:
    working_entries = entries
    if restrict_to_hint_ids:
        working_entries = [entry for entry in entries if entry.id in hint_rows]

    augmented_entries: list[CanonicalBenchmarkEntry] = []
    for entry in working_entries:
        hint_row = hint_rows.get(entry.id)
        if hint_row is None:
            augmented_entries.append(entry)
            continue
        hint_block = build_vlm_hint_block(hint_row)
        augmented_entries.append(
            entry.model_copy(
                update={
                    "description": f"{entry.description}\n\n{hint_block}",
                }
            )
        )
    return augmented_entries


def build_vocab(entries: list[CanonicalBenchmarkEntry]) -> tuple[list[str], list[str], list[str], list[str]]:
    """Extract sorted vocabularies from the canonical dataset."""
    problem_types = sorted({entry.canonical_problem_type for entry in entries if entry.canonical_problem_type})
    topologies = sorted(
        {entry.canonical_topology_family for entry in entries if entry.canonical_topology_family}
    )
    tasks = sorted({task for entry in entries for task in entry.canonical_tasks if task})
    subskills = sorted({item for entry in entries for item in entry.canonical_subskills if item})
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
    llm_base_url: str | None = None,
    llm_model: str | None = None,
    llm_api_key_env: str | None = "CM_LLM_API_KEY",
    disable_fallback: bool,
    llm_debug_max_failures: int,
    problem_type_vocab: list[str],
    topology_vocab: list[str],
    task_vocab: list[str],
    subskill_vocab: list[str],
    label_prior_maps: dict[str, dict[str, list[str]]],
    retriever: SemanticChunkRetriever | None,
    retrieval_top_k: int,
):
    """Construct the requested canonical parser baseline."""
    rule_based = CanonicalRuleBasedParser(
        ontology=CanonicalLabelOntology(
            problem_types=problem_type_vocab,
            topologies=topology_vocab,
            tasks=task_vocab,
            subskills=subskill_vocab,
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
                CanonicalBenchmarkEntry(
                    id=metadata["id"],
                    source_problem_label=metadata["id"],
                    reference_device_data_ids=[],
                    description=metadata["input_text"],
                    original_problem_type="placeholder",
                    original_topology="placeholder",
                    original_tasks=[],
                    original_subskills=[],
                    canonical_problem_type="bias_analysis",
                    canonical_topology_family="generic_device_case",
                    canonical_tasks=[],
                    canonical_subskills=[],
                )
            ).model_dump(exclude={"id"})
        )
        return CanonicalLLMStructuredParser(
            client,
            problem_type_vocab=problem_type_vocab,
            topology_vocab=topology_vocab,
            task_vocab=task_vocab,
            subskill_vocab=subskill_vocab,
            prompt_style=prompt_style,
            fallback_parser=None if disable_fallback else rule_based,
            retriever=retriever,
            retrieval_top_k=retrieval_top_k,
            max_raw_failures=llm_debug_max_failures,
        )
    if llm_provider == "openai_compatible":
        if not llm_base_url:
            raise ValueError(
                "--llm-base-url is required when using --parser-type llm --llm-provider openai_compatible."
            )
        if not llm_model:
            raise ValueError(
                "--llm-model is required when using --parser-type llm --llm-provider openai_compatible."
            )
        client = OpenAICompatibleLLMClient(
            OpenAICompatibleConfig(
                base_url=llm_base_url,
                model=llm_model,
                api_key_env=llm_api_key_env,
                max_tokens=hf_max_new_tokens,
                temperature=hf_temperature,
                top_p=hf_top_p,
            )
        )
        return CanonicalLLMStructuredParser(
            client,
            problem_type_vocab=problem_type_vocab,
            topology_vocab=topology_vocab,
            task_vocab=task_vocab,
            subskill_vocab=subskill_vocab,
            prompt_style=prompt_style,
            fallback_parser=None if disable_fallback else rule_based,
            retriever=retriever,
            retrieval_top_k=retrieval_top_k,
            max_raw_failures=llm_debug_max_failures,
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
        return CanonicalLLMStructuredParser(
            client,
            problem_type_vocab=problem_type_vocab,
            topology_vocab=topology_vocab,
            task_vocab=task_vocab,
            subskill_vocab=subskill_vocab,
            prompt_style=prompt_style,
            fallback_parser=None if disable_fallback else rule_based,
            retriever=retriever,
            retrieval_top_k=retrieval_top_k,
            max_raw_failures=llm_debug_max_failures,
        )
    return CanonicalLLMStructuredParser(
        UnimplementedLLMClient(),
        problem_type_vocab=problem_type_vocab,
        topology_vocab=topology_vocab,
        task_vocab=task_vocab,
        subskill_vocab=subskill_vocab,
        prompt_style=prompt_style,
        fallback_parser=None,
        retriever=retriever,
        retrieval_top_k=retrieval_top_k,
        max_raw_failures=llm_debug_max_failures,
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

    canonical_entries = read_canonical_jsonl(args.canonical_path)
    selected_entries = select_subset(canonical_entries, args.first_n, args.sample_size, args.seed)
    vlm_hints = load_vlm_hints(args.vlm_hints_path)
    selected_entries = apply_vlm_hints(
        selected_entries,
        vlm_hints,
        restrict_to_hint_ids=args.restrict_to_vlm_hint_ids,
    )
    problem_type_vocab, topology_vocab, task_vocab, subskill_vocab = build_vocab(canonical_entries)
    label_prior_maps = build_canonical_prior_maps(canonical_entries)
    retriever = None
    if args.prompt_style == "retrieval_augmented":
        retrieval_chunks = read_jsonl(args.retrieval_chunks)
        retriever = SemanticChunkRetriever(
            retrieval_chunks,
            model_name=args.retrieval_embedding_model,
        )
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
        llm_base_url=args.llm_base_url,
        llm_model=args.llm_model,
        llm_api_key_env=args.llm_api_key_env,
        disable_fallback=args.disable_fallback,
        llm_debug_max_failures=args.llm_debug_max_failures,
        problem_type_vocab=problem_type_vocab,
        topology_vocab=topology_vocab,
        task_vocab=task_vocab,
        subskill_vocab=subskill_vocab,
        label_prior_maps=label_prior_maps,
        retriever=retriever,
        retrieval_top_k=args.retrieval_top_k,
    )

    predictions: list[CanonicalPredictionTarget] = []
    for entry in selected_entries:
        LOGGER.info("Canonical parsing %s", entry.id)
        prediction = parser.predict(entry)
        predictions.append(
            validate_canonical_prediction(
                prediction.model_dump(),
                problem_type_vocab=problem_type_vocab,
                topology_vocab=topology_vocab,
                task_vocab=task_vocab,
                subskill_vocab=subskill_vocab,
            )
        )

    artifacts = evaluate_canonical_predictions(selected_entries, predictions)
    llm_parser_stats = getattr(parser, "stats", None)
    if llm_parser_stats is not None:
        artifacts.summary.update(llm_parser_stats.as_dict())
        if args.prompt_style == "retrieval_augmented":
            artifacts.summary["parser_side_retrieval"] = {
                "embedding_model": args.retrieval_embedding_model,
                "top_k": args.retrieval_top_k,
            }
        if args.vlm_hints_path is not None:
            artifacts.summary["vlm_hints"] = {
                "hints_path": str(args.vlm_hints_path),
                "restrict_to_hint_ids": args.restrict_to_vlm_hint_ids,
                "matched_hint_ids": len([entry for entry in selected_entries if entry.id in vlm_hints]),
            }
        diagnostics_rows = [
            {
                "id": event.id,
                "used_fallback": event.used_fallback,
                "status": event.status,
                "error": event.error,
            }
            for event in llm_parser_stats.events
        ]
        raw_failure_rows = [
            {
                "id": event.id,
                "status": event.status,
                "error": event.error,
                "raw_response": event.raw_response,
            }
            for event in llm_parser_stats.events
            if event.raw_response is not None
        ]
        diagnostics_path = predictions_out.parent / "llm_diagnostics.json"
        diagnostics_events_path = predictions_out.parent / "llm_diagnostics_events.jsonl"
        raw_failures_path = predictions_out.parent / "raw_failed_llm_outputs.jsonl"
        write_json(diagnostics_path, llm_parser_stats.as_dict())
        write_jsonl(diagnostics_events_path, diagnostics_rows)
        write_jsonl(raw_failures_path, raw_failure_rows)
        LOGGER.info("Saved LLM diagnostics summary to %s", diagnostics_path)
        LOGGER.info("Saved LLM diagnostics events to %s", diagnostics_events_path)
        LOGGER.info("Saved raw failed LLM outputs to %s", raw_failures_path)

    write_canonical_predictions_jsonl(predictions_out, predictions)
    write_json(eval_summary_out, artifacts.summary)
    write_jsonl(error_report_out, artifacts.error_report)

    LOGGER.info("Saved canonical predictions to %s", predictions_out)
    LOGGER.info("Saved canonical summary to %s", eval_summary_out)
    LOGGER.info("Saved canonical error report to %s", error_report_out)


if __name__ == "__main__":
    main()

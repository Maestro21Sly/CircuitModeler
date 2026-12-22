#!/usr/bin/env python3
"""Feed a circuit question; get a solved, context-grounded, explained answer.

This is the headless end-to-end entry point for the product behavior:
    question --> parse --> retrieve context --> route --> build/assemble/solve
            --> grounded step-by-step explanation + final answer.

It reuses the exact pipeline the Gradio app uses, but needs no browser. The
explanation is deterministic by default (no GPU, no external model). If a model
endpoint is configured (CM_LLM_BASE_URL + CM_LLM_MODEL, e.g. a Duke GPU node or
any OpenAI-compatible server), the explanation is additionally rewritten into
fluent prose; otherwise it falls back to the deterministic text.

Examples:
    python3 scripts/explain_question.py "A common-source NMOS amp with gm=2mS and RD=10k. Find Av."
    python3 scripts/explain_question.py --benchmark-id nmos_cs_e8_8
    python3 scripts/explain_question.py --benchmark-id bjt_diffpair_e11_4 --json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.diagrams import get_diagrams
from src.explanation import build_explanation, make_llm_explainer_from_env
from src.solving import make_llm_solver_from_env, solve_numeric

_NUMERIC_TOPOLOGY = {
    "mos_device_parameter_extraction": "generic_device_case",
    "single_transistor_common_source": "common_source",
    "single_transistor_common_emitter": "common_emitter",
}
from src.parsing.canonical_rule_based import (
    CanonicalLabelOntology,
    CanonicalRuleBasedParser,
    build_canonical_prior_maps,
)
from src.retrieval import SemanticChunkRetriever
from src.schema.canonical_targets import CanonicalBenchmarkEntry
from src.schema.targets import GoldBenchmarkEntry
from src.symbolic import EquationAssembler, SymbolicEquationSolver
from src.symbolic.builder import BenchmarkBundle, SUPPORTED_FAMILIES, SymbolicTemplateBuilder
from src.template_selection import label_for_canonical_topology, train_selector
from src.utils.benchmark_io import read_canonical_jsonl, read_gold_jsonl
from src.utils.io import read_jsonl

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVERSE_TEMPLATE_FAMILY_MAP = {
    "single_transistor_common_source": "common_source",
    "matched_differential_pair": "differential_pair",
    "single_transistor_follower": "follower",
    "two_stage_amplifier": "multistage_amplifier",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", default=None, help="Free-text circuit question.")
    parser.add_argument("--benchmark-id", default=None, help="Use a frozen benchmark row (brings its known parameters, so answers are numeric).")
    parser.add_argument("--top-k", type=int, default=3, help="How many textbook chunks to retrieve for context.")
    parser.add_argument("--json", action="store_true", help="Emit the full explanation as JSON instead of markdown.")
    parser.add_argument("--use-llm", dest="use_llm", action="store_true", default=None, help="Force the LLM refiner on (requires a configured endpoint).")
    parser.add_argument("--no-llm", dest="use_llm", action="store_false", help="Disable the LLM refiner (deterministic only).")
    parser.add_argument("--llm-base-url", default=None, help="Override CM_LLM_BASE_URL for the explanation refiner.")
    parser.add_argument("--llm-model", default=None, help="Override CM_LLM_MODEL for the explanation refiner.")
    parser.add_argument("--llm-api-key-env", default="CM_LLM_API_KEY", help="Env var name holding the endpoint API key.")
    parser.add_argument("--image", default=None, help="Path to a circuit figure. Runs the VLM (requires a vision endpoint) and folds figure hints into the parse + explanation.")
    parser.add_argument("--vlm-model", default=None, help="Multimodal model name for --image (defaults to CM_VLM_MODEL).")
    parser.add_argument("--diagrams-dir", default=None, help="If set, write the schematic and equivalent-model SVGs for the routed family into this directory.")
    return parser.parse_args()


FIGURE_PROMPT = (
    "You are reading a circuit schematic for an analog-electronics problem. "
    "Return ONLY a JSON object with keys: visible_components (list of strings), "
    "visible_connections (list of strings), topology_hint (string), "
    "grounded_summary (string). Describe only what is visible in the image."
)


def run_vlm(args, base_url: str | None, api_key_env: str):
    """Run the vision provider on --image; return parsed hints (dict|str) or None."""
    vlm_model = args.vlm_model or os.environ.get("CM_VLM_MODEL") or args.llm_model
    if not base_url or not vlm_model:
        print(
            "[note] --image given but no vision endpoint configured. Set CM_LLM_BASE_URL and "
            "CM_VLM_MODEL (or --llm-base-url/--vlm-model). Skipping figure analysis.",
            file=sys.stderr,
        )
        return None
    from src.vlm.remote_client import OpenAICompatibleVisionClient, OpenAICompatibleVisionConfig

    client = OpenAICompatibleVisionClient(
        OpenAICompatibleVisionConfig(base_url=base_url, model=vlm_model, api_key_env=api_key_env, max_tokens=600)
    )
    try:
        raw = client.generate(prompt=FIGURE_PROMPT, image_path=args.image)
    except Exception as exc:  # network / endpoint issues -> degrade gracefully
        print(f"[note] VLM call failed ({exc}); continuing without figure hints.", file=sys.stderr)
        return None
    try:
        return json.loads(raw)
    except Exception:
        return raw.strip()


def _figure_text(hints) -> str:
    if isinstance(hints, dict):
        bits = [str(hints.get("topology_hint") or ""), str(hints.get("grounded_summary") or "")]
        comps = hints.get("visible_components")
        if isinstance(comps, list):
            bits.append(", ".join(str(c) for c in comps))
        return " ".join(b for b in bits if b).strip()
    return str(hints).strip()


@lru_cache(maxsize=1)
def build_resources() -> dict:
    canonical_entries = read_canonical_jsonl(ROOT / "data/benchmark/gold_questions_canonical.jsonl")
    problem_types = sorted({e.canonical_problem_type for e in canonical_entries if e.canonical_problem_type})
    topologies = sorted({e.canonical_topology_family for e in canonical_entries if e.canonical_topology_family})
    tasks = sorted({t for e in canonical_entries for t in e.canonical_tasks if t})
    subskills = sorted({s for e in canonical_entries for s in e.canonical_subskills if s})
    prior_maps = build_canonical_prior_maps(canonical_entries)
    parser = CanonicalRuleBasedParser(
        ontology=CanonicalLabelOntology(
            problem_types=problem_types,
            topologies=topologies,
            tasks=tasks,
            subskills=subskills,
            tasks_by_problem_type=prior_maps["tasks_by_problem_type"],
            tasks_by_topology=prior_maps["tasks_by_topology"],
            subskills_by_problem_type=prior_maps["subskills_by_problem_type"],
            subskills_by_topology=prior_maps["subskills_by_topology"],
        )
    )
    retrieval_chunks = read_jsonl(ROOT / "data/retrieval/retrieval_chunks.jsonl")
    retriever = SemanticChunkRetriever(retrieval_chunks, model_name=EMBEDDING_MODEL)
    selector_rows = [
        (retriever.augment_text(e.description, top_k=3), label_for_canonical_topology(e.canonical_topology_family))
        for e in canonical_entries
    ]
    selector = train_selector([t for t, _ in selector_rows], [lab for _, lab in selector_rows])
    return {
        "canonical_entries": canonical_entries,
        "canonical_by_id": {e.id: e for e in canonical_entries},
        "parser": parser,
        "retriever": retriever,
        "selector": selector,
        "builder": SymbolicTemplateBuilder(),
        "assembler": EquationAssembler(),
        "solver": SymbolicEquationSolver(),
    }


def routing_probabilities(selector, text: str) -> list[dict]:
    pipeline = selector.pipeline
    clf = pipeline.named_steps["clf"]
    classes = list(clf.classes_)
    probs = pipeline.predict_proba([text])[0]
    ranked = sorted(zip(classes, probs), key=lambda item: item[1], reverse=True)
    return [{"label": label, "probability": float(prob)} for label, prob in ranked]


def _demo_entries(question_text: str) -> tuple[GoldBenchmarkEntry, CanonicalBenchmarkEntry]:
    gold = GoldBenchmarkEntry(
        id="cli_input",
        source_problem_label="cli_input",
        reference_device_data_ids=[],
        problem_type="cli_problem",
        topology="cli_topology",
        description=question_text,
        tasks=[],
        solve_subparts_needed=[],
        clean_question_text=question_text,
        circuit_description="",
        analysis_type=["unknown"],
        requested_outputs=[],
        required_symbolic_elements=[],
        assumptions=[],
    )
    canonical = CanonicalBenchmarkEntry(
        id="cli_input",
        source_problem_label="cli_input",
        reference_device_data_ids=[],
        description=question_text,
        original_problem_type="cli_problem",
        original_topology="cli_topology",
        original_tasks=[],
        original_subskills=[],
        canonical_problem_type="bias_analysis",
        canonical_topology_family="generic_device_case",
        canonical_tasks=[],
        canonical_subskills=[],
    )
    return gold, canonical


def _resolve_entries(args, resources):
    if args.benchmark_id:
        canonical = resources["canonical_by_id"].get(args.benchmark_id)
        if canonical is None:
            raise SystemExit(f"Unknown --benchmark-id '{args.benchmark_id}'.")
        gold_rows = {g.id: g for g in read_gold_jsonl(ROOT / "data/benchmark/gold_questions_v1.jsonl")}
        gold = gold_rows.get(args.benchmark_id)
        if gold is None:
            raise SystemExit(f"--benchmark-id '{args.benchmark_id}' not found in the frozen gold benchmark.")
        return gold, canonical, canonical.description
    if not args.question:
        raise SystemExit("Provide a QUESTION argument or --benchmark-id. See --help.")
    gold, canonical = _demo_entries(args.question)
    return gold, canonical, args.question


def main() -> int:
    args = parse_args()
    resources = build_resources()
    parser = resources["parser"]
    retriever = resources["retriever"]
    selector = resources["selector"]

    gold_entry, canonical_entry, question_text = _resolve_entries(args, resources)

    # Optional figure understanding: fold VLM hints into the text the pipeline sees.
    figure_hints = None
    if args.image:
        base_url = args.llm_base_url or os.environ.get("CM_LLM_BASE_URL")
        figure_hints = run_vlm(args, base_url, args.llm_api_key_env)
        if figure_hints:
            question_text = f"{question_text}\n\nFigure hints: {_figure_text(figure_hints)}"
            canonical_entry = canonical_entry.model_copy(update={"description": question_text})

    prediction = parser.predict(canonical_entry)
    hits = retriever.retrieve(question_text, top_k=args.top_k)
    augmented = retriever.augment_text(question_text, top_k=args.top_k)
    routing_scores = routing_probabilities(selector, augmented)
    learned_family = routing_scores[0]["label"] if routing_scores else "unsupported"

    numeric = solve_numeric(question_text)
    if numeric is None and args.use_llm is not False:
        llm_solver = make_llm_solver_from_env(base_url=args.llm_base_url, model=args.llm_model, api_key_env=args.llm_api_key_env)
        if llm_solver is not None:
            numeric = llm_solver.solve(question_text, context_chunks=hits)

    override_used = (
        prediction.canonical_topology_family not in SUPPORTED_FAMILIES
        and learned_family in REVERSE_TEMPLATE_FAMILY_MAP
    )
    symbolic_prediction = prediction
    if numeric is not None and numeric.family in _NUMERIC_TOPOLOGY:
        symbolic_prediction = prediction.model_copy(update={"canonical_topology_family": _NUMERIC_TOPOLOGY[numeric.family]})
    elif override_used:
        symbolic_prediction = prediction.model_copy(
            update={"canonical_topology_family": REVERSE_TEMPLATE_FAMILY_MAP[learned_family]}
        )

    spec = resources["builder"].build(
        BenchmarkBundle(gold=gold_entry, canonical=canonical_entry), symbolic_prediction
    )
    assembly = resources["assembler"].assemble(spec, source_text=gold_entry.parser_text())
    solve_result = resources["solver"].solve(assembly, known_parameters=gold_entry.known_parameters)

    diagram_family = numeric.family if numeric is not None else spec.prototype_family
    explanation = build_explanation(
        question=question_text,
        prediction=prediction,
        routing_scores=routing_scores,
        learned_family=learned_family,
        override_used=override_used,
        hits=hits,
        spec=spec,
        assembly=assembly,
        solve_result=solve_result,
        figure_hints=figure_hints,
        diagrams=get_diagrams(diagram_family),
        numeric=numeric,
    )

    if args.diagrams_dir:
        ddir = Path(args.diagrams_dir)
        ddir.mkdir(parents=True, exist_ok=True)
        if explanation.schematic_svg:
            (ddir / f"{diagram_family}_schematic.svg").write_text(explanation.schematic_svg, encoding="utf-8")
        if explanation.model_svg:
            (ddir / f"{diagram_family}_model.svg").write_text(explanation.model_svg, encoding="utf-8")
        print(f"[diagrams] wrote schematic + model SVGs for '{diagram_family}' to {ddir}", file=sys.stderr)

    # LLM refinement is opt-in via env or flag; deterministic by default.
    if args.use_llm is not False:
        explainer = make_llm_explainer_from_env(
            base_url=args.llm_base_url, model=args.llm_model, api_key_env=args.llm_api_key_env
        )
        if explainer is not None:
            explanation = explainer.refine(explanation)
        elif args.use_llm is True:
            print(
                "[note] --use-llm requested but no endpoint configured "
                "(set CM_LLM_BASE_URL + CM_LLM_MODEL). Showing deterministic explanation.",
                file=sys.stderr,
            )

    if args.json:
        print(json.dumps(explanation.to_dict(), indent=2))
    else:
        print(explanation.to_markdown())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

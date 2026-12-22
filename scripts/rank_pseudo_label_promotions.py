#!/usr/bin/env python3
"""Rank pseudo-labeled candidates for promote/review/defer decisions."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval import SemanticChunkRetriever
from src.template_selection import (
    label_for_canonical_topology,
    predict_with_confidence,
    train_selector,
)
from src.utils.io import read_jsonl, write_json, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--canonical-path",
        type=Path,
        default=Path("data/benchmark/gold_questions_canonical.jsonl"),
        help="Gold canonical benchmark used to train the promotion selector.",
    )
    parser.add_argument(
        "--auto-labeled-path",
        type=Path,
        default=Path("outputs/auto_labeling/auto_labeled_candidates.jsonl"),
        help="Auto-labeled candidate rows produced by run_auto_candidate_labeling.py.",
    )
    parser.add_argument(
        "--retrieval-chunks",
        type=Path,
        default=Path("data/retrieval/retrieval_chunks.jsonl"),
        help="Optional retrieval chunk corpus used when --augment-with-retrieval is enabled.",
    )
    parser.add_argument(
        "--augment-with-retrieval",
        action="store_true",
        help="Augment gold and candidate text with retrieval context before selector scoring.",
    )
    parser.add_argument("--top-k", type=int, default=3, help="How many chunks to retrieve per text when augmenting.")
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence-transformers embedding model name when using embedding_logreg or retrieval augmentation.",
    )
    parser.add_argument(
        "--model-type",
        choices=["tfidf_logreg", "embedding_logreg"],
        default="tfidf_logreg",
        help="Which selector family to use for ranking pseudo-label promotions.",
    )
    parser.add_argument(
        "--promote-threshold",
        type=float,
        default=0.75,
        help="Minimum promotion score for automatic promote decisions.",
    )
    parser.add_argument(
        "--review-threshold",
        type=float,
        default=0.45,
        help="Minimum promotion score for review decisions. Lower scores defer.",
    )
    parser.add_argument(
        "--promote-text-only-only",
        action="store_true",
        help="If set, figure-dependent rows can still be reviewed but are never auto-promoted.",
    )
    parser.add_argument(
        "--deduplicate-promote-by-text",
        action="store_true",
        help="If set, keep only the highest-ranked promoted row for each normalized question text.",
    )
    parser.add_argument(
        "--retrieval-consensus-ranking",
        action="store_true",
        help="Train a second selector on retrieval-augmented text and fold its agreement into promotion scoring.",
    )
    parser.add_argument(
        "--require-retrieval-consensus-for-promote",
        action="store_true",
        help="When retrieval-consensus ranking is enabled, only auto-promote rows that also satisfy retrieval agreement.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional timestamped run directory. If provided, outputs are written to <run-dir>/artifacts/.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Where to save the summary JSON.",
    )
    parser.add_argument(
        "--ranked-out",
        type=Path,
        default=None,
        help="Where to save the full ranked queue JSONL.",
    )
    parser.add_argument(
        "--promote-out",
        type=Path,
        default=None,
        help="Where to save promoted rows JSONL.",
    )
    parser.add_argument(
        "--review-out",
        type=Path,
        default=None,
        help="Where to save review rows JSONL.",
    )
    parser.add_argument(
        "--defer-out",
        type=Path,
        default=None,
        help="Where to save deferred rows JSONL.",
    )
    parser.add_argument(
        "--promote-symbolic-training-out",
        type=Path,
        default=None,
        help="Where to save promoted symbolic training rows JSONL.",
    )
    parser.add_argument(
        "--promote-canonical-training-out",
        type=Path,
        default=None,
        help="Where to save promoted canonical training rows JSONL.",
    )
    return parser.parse_args()


def resolve_outputs(
    run_dir: Path | None,
    summary_out: Path | None,
    ranked_out: Path | None,
    promote_out: Path | None,
    review_out: Path | None,
    defer_out: Path | None,
    promote_symbolic_training_out: Path | None,
    promote_canonical_training_out: Path | None,
) -> dict[str, Path]:
    if run_dir is not None:
        artifacts_dir = run_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        outputs = {
            "summary_out": summary_out or artifacts_dir / "pseudo_label_promotion_summary.json",
            "ranked_out": ranked_out or artifacts_dir / "pseudo_label_promotion_ranked.jsonl",
            "promote_out": promote_out or artifacts_dir / "pseudo_label_promote.jsonl",
            "review_out": review_out or artifacts_dir / "pseudo_label_review.jsonl",
            "defer_out": defer_out or artifacts_dir / "pseudo_label_defer.jsonl",
            "promote_symbolic_training_out": promote_symbolic_training_out
            or artifacts_dir / "pseudo_label_promote_symbolic_training.jsonl",
            "promote_canonical_training_out": promote_canonical_training_out
            or artifacts_dir / "pseudo_label_promote_canonical_training.jsonl",
        }
        return outputs

    base_dir = Path("outputs/pseudo_label_promotion")
    base_dir.mkdir(parents=True, exist_ok=True)
    return {
        "summary_out": summary_out or base_dir / "pseudo_label_promotion_summary.json",
        "ranked_out": ranked_out or base_dir / "pseudo_label_promotion_ranked.jsonl",
        "promote_out": promote_out or base_dir / "pseudo_label_promote.jsonl",
        "review_out": review_out or base_dir / "pseudo_label_review.jsonl",
        "defer_out": defer_out or base_dir / "pseudo_label_defer.jsonl",
        "promote_symbolic_training_out": promote_symbolic_training_out
        or base_dir / "pseudo_label_promote_symbolic_training.jsonl",
        "promote_canonical_training_out": promote_canonical_training_out
        or base_dir / "pseudo_label_promote_canonical_training.jsonl",
    }


def canonical_training_view(rows: list[dict]) -> list[dict]:
    return [
        {
            "id": row["id"],
            "description": row["question_text"],
            "canonical_problem_type": row["auto_canonical_problem_type"],
            "canonical_topology_family": row["auto_canonical_topology_family"],
            "canonical_tasks": row["auto_canonical_tasks"],
            "canonical_subskills": row["auto_canonical_subskills"],
            "auto_confidence": row["auto_confidence"],
            "auto_confidence_band": row["auto_confidence_band"],
            "figure_dependent": row["figure_dependent"],
            "promotion_score": row["promotion_score"],
            "promotion_decision": row["promotion_decision"],
        }
        for row in rows
    ]


def symbolic_training_view(rows: list[dict]) -> list[dict]:
    return [
        {
            "id": row["id"],
            "description": row["question_text"],
            "symbolic_template_family": row["auto_symbolic_template_family"],
            "canonical_topology_family": row["auto_canonical_topology_family"],
            "selector_template_family": row["selector_template_family"],
            "selector_confidence": row["selector_confidence"],
            "selector_margin": row["selector_margin"],
            "promotion_score": row["promotion_score"],
            "promotion_decision": row["promotion_decision"],
            "figure_dependent": row["figure_dependent"],
        }
        for row in rows
    ]


def maybe_augment_texts(
    texts: list[str],
    *,
    retrieval_chunks_path: Path,
    augment_with_retrieval: bool,
    embedding_model: str,
    top_k: int,
) -> list[str]:
    if not augment_with_retrieval:
        return texts
    chunks = read_jsonl(retrieval_chunks_path)
    retriever = SemanticChunkRetriever(chunks, model_name=embedding_model)
    return [retriever.augment_text(text, top_k=top_k) for text in texts]


def build_gold_training_rows(canonical_path: Path) -> list[dict[str, str]]:
    canonical_entries = read_jsonl(canonical_path)
    return [
        {
            "id": entry["id"],
            "text": entry["description"],
            "label": label_for_canonical_topology(entry["canonical_topology_family"]),
        }
        for entry in canonical_entries
    ]


def _normalize_confidence_band(value: str) -> float:
    return {"high": 1.0, "medium": 0.65, "low": 0.3}.get(value, 0.0)


def _bounded(value: float) -> float:
    return max(0.0, min(value, 1.0))


def _normalize_question_text(text: str) -> str:
    collapsed = re.sub(r"\s+", " ", text.strip().lower())
    return collapsed


def score_promotion(row: dict) -> tuple[float, list[str]]:
    reasons: list[str] = []

    auto_confidence = float(row["auto_confidence"])
    selector_confidence = float(row["selector_confidence"])
    selector_margin = float(row["selector_margin"])
    agreement = row["selector_template_family"] == row["auto_symbolic_template_family"]
    figure_dependent = bool(row["figure_dependent"])
    unsupported = row["auto_symbolic_template_family"] == "unsupported"

    score = 0.45 * auto_confidence
    score += 0.35 * selector_confidence
    score += 0.10 * _bounded(selector_margin / 0.5)
    score += 0.10 * _normalize_confidence_band(row["auto_confidence_band"])

    if agreement:
        score += 0.15
        reasons.append("selector_agrees_with_auto_label")
    else:
        score -= 0.25
        reasons.append("selector_disagrees_with_auto_label")

    if unsupported:
        score -= 0.20
        reasons.append("auto_label_is_unsupported")
    else:
        reasons.append("auto_label_is_supported")

    if figure_dependent:
        score -= 0.05
        reasons.append("figure_dependent_requires_review")

    if selector_confidence >= 0.85:
        reasons.append("selector_high_confidence")
    elif selector_confidence <= 0.5:
        reasons.append("selector_low_confidence")

    if auto_confidence >= 0.8:
        reasons.append("heuristic_high_confidence")
    elif auto_confidence <= 0.5:
        reasons.append("heuristic_low_confidence")

    retrieval_label = row.get("retrieval_selector_template_family")
    if retrieval_label is not None:
        retrieval_confidence = float(row.get("retrieval_selector_confidence", 0.0))
        retrieval_margin = float(row.get("retrieval_selector_margin", 0.0))
        retrieval_agrees_with_auto = retrieval_label == row["auto_symbolic_template_family"]
        retrieval_agrees_with_base = retrieval_label == row["selector_template_family"]

        score += 0.15 * retrieval_confidence
        score += 0.05 * _bounded(retrieval_margin / 0.5)

        if retrieval_agrees_with_auto:
            score += 0.10
            reasons.append("retrieval_selector_agrees_with_auto_label")
        else:
            score -= 0.15
            reasons.append("retrieval_selector_disagrees_with_auto_label")

        if retrieval_agrees_with_base:
            score += 0.05
            reasons.append("retrieval_selector_agrees_with_base_selector")
        else:
            score -= 0.10
            reasons.append("retrieval_selector_disagrees_with_base_selector")

    return _bounded(score), reasons


def assign_decision(
    row: dict,
    *,
    promote_threshold: float,
    review_threshold: float,
    promote_text_only_only: bool,
    require_retrieval_consensus_for_promote: bool,
) -> str:
    score = float(row["promotion_score"])
    agreement = row["selector_template_family"] == row["auto_symbolic_template_family"]
    unsupported = row["auto_symbolic_template_family"] == "unsupported"
    figure_dependent = bool(row["figure_dependent"])
    retrieval_label = row.get("retrieval_selector_template_family")
    retrieval_ok = retrieval_label is None or retrieval_label == row["auto_symbolic_template_family"]

    if agreement and not unsupported and score >= promote_threshold:
        if promote_text_only_only and figure_dependent:
            return "review"
        if require_retrieval_consensus_for_promote and not retrieval_ok:
            return "review"
        return "promote"
    if score >= review_threshold:
        return "review"
    return "defer"


def deduplicate_promote_rows(rows: list[dict]) -> tuple[list[dict], int]:
    kept: list[dict] = []
    seen: set[str] = set()
    removed = 0
    for row in rows:
        key = _normalize_question_text(str(row.get("question_text", "")))
        if not key:
            kept.append(row)
            continue
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        kept.append(row)
    return kept, removed


def main() -> None:
    args = parse_args()
    outputs = resolve_outputs(
        args.run_dir,
        args.summary_out,
        args.ranked_out,
        args.promote_out,
        args.review_out,
        args.defer_out,
        args.promote_symbolic_training_out,
        args.promote_canonical_training_out,
    )

    gold_rows = build_gold_training_rows(args.canonical_path)
    candidate_rows = read_jsonl(args.auto_labeled_path)

    gold_texts = [row["text"] for row in gold_rows]
    candidate_texts = [row["question_text"] for row in candidate_rows]
    gold_labels = [row["label"] for row in gold_rows]

    gold_texts_with_retrieval = maybe_augment_texts(
        gold_texts,
        retrieval_chunks_path=args.retrieval_chunks,
        augment_with_retrieval=args.augment_with_retrieval,
        embedding_model=args.embedding_model,
        top_k=args.top_k,
    )
    candidate_texts_with_retrieval = maybe_augment_texts(
        candidate_texts,
        retrieval_chunks_path=args.retrieval_chunks,
        augment_with_retrieval=args.augment_with_retrieval,
        embedding_model=args.embedding_model,
        top_k=args.top_k,
    )

    selector = train_selector(
        gold_texts_with_retrieval,
        gold_labels,
        model_type=args.model_type,
        embedding_model=args.embedding_model,
    )
    selector_predictions = predict_with_confidence(selector, candidate_texts_with_retrieval)

    retrieval_selector_predictions = None
    if args.retrieval_consensus_ranking:
        retrieval_gold_texts = maybe_augment_texts(
            gold_texts,
            retrieval_chunks_path=args.retrieval_chunks,
            augment_with_retrieval=True,
            embedding_model=args.embedding_model,
            top_k=args.top_k,
        )
        retrieval_candidate_texts = maybe_augment_texts(
            candidate_texts,
            retrieval_chunks_path=args.retrieval_chunks,
            augment_with_retrieval=True,
            embedding_model=args.embedding_model,
            top_k=args.top_k,
        )
        retrieval_selector = train_selector(
            retrieval_gold_texts,
            gold_labels,
            model_type=args.model_type,
            embedding_model=args.embedding_model,
        )
        retrieval_selector_predictions = predict_with_confidence(retrieval_selector, retrieval_candidate_texts)

    ranked_rows: list[dict] = []
    for index, (row, selector_prediction) in enumerate(zip(candidate_rows, selector_predictions)):
        ranked = dict(row)
        ranked["selector_template_family"] = selector_prediction.label
        ranked["selector_confidence"] = selector_prediction.confidence
        ranked["selector_margin"] = selector_prediction.margin
        ranked["selector_agrees_with_auto_label"] = (
            selector_prediction.label == ranked["auto_symbolic_template_family"]
        )
        if retrieval_selector_predictions is not None:
            retrieval_prediction = retrieval_selector_predictions[index]
            ranked["retrieval_selector_template_family"] = retrieval_prediction.label
            ranked["retrieval_selector_confidence"] = retrieval_prediction.confidence
            ranked["retrieval_selector_margin"] = retrieval_prediction.margin
            ranked["retrieval_selector_agrees_with_auto_label"] = (
                retrieval_prediction.label == ranked["auto_symbolic_template_family"]
            )
            ranked["retrieval_selector_agrees_with_base_selector"] = (
                retrieval_prediction.label == ranked["selector_template_family"]
            )
        promotion_score, reasons = score_promotion(ranked)
        ranked["promotion_score"] = promotion_score
        ranked["promotion_reasons"] = reasons
        ranked["promotion_decision"] = assign_decision(
            ranked,
            promote_threshold=args.promote_threshold,
            review_threshold=args.review_threshold,
            promote_text_only_only=args.promote_text_only_only,
            require_retrieval_consensus_for_promote=args.require_retrieval_consensus_for_promote,
        )
        ranked_rows.append(ranked)

    ranked_rows.sort(
        key=lambda row: (
            {"promote": 2, "review": 1, "defer": 0}[row["promotion_decision"]],
            row["promotion_score"],
            row["selector_confidence"],
            row["auto_confidence"],
        ),
        reverse=True,
    )

    promote_rows = [row for row in ranked_rows if row["promotion_decision"] == "promote"]
    review_rows = [row for row in ranked_rows if row["promotion_decision"] == "review"]
    defer_rows = [row for row in ranked_rows if row["promotion_decision"] == "defer"]

    deduplicated_promote_count = 0
    if args.deduplicate_promote_by_text:
        original_promote_ids = {row["id"] for row in promote_rows}
        promote_rows, deduplicated_promote_count = deduplicate_promote_rows(promote_rows)
        kept_promote_ids = {row["id"] for row in promote_rows}
        demoted_ids = original_promote_ids - kept_promote_ids
        if demoted_ids:
            for row in ranked_rows:
                if row["id"] in demoted_ids:
                    row["promotion_decision"] = "review"
                    row.setdefault("promotion_reasons", []).append("demoted_by_text_deduplication")
            review_rows = [row for row in ranked_rows if row["promotion_decision"] == "review"]
            defer_rows = [row for row in ranked_rows if row["promotion_decision"] == "defer"]

    write_jsonl(outputs["ranked_out"], ranked_rows)
    write_jsonl(outputs["promote_out"], promote_rows)
    write_jsonl(outputs["review_out"], review_rows)
    write_jsonl(outputs["defer_out"], defer_rows)
    write_jsonl(outputs["promote_symbolic_training_out"], symbolic_training_view(promote_rows))
    write_jsonl(outputs["promote_canonical_training_out"], canonical_training_view(promote_rows))

    decision_counts = Counter(row["promotion_decision"] for row in ranked_rows)
    agreement_counts = Counter(
        "agree" if row["selector_agrees_with_auto_label"] else "disagree" for row in ranked_rows
    )
    decision_by_band: dict[str, dict[str, int]] = {}
    for row in ranked_rows:
        band = row["auto_confidence_band"]
        band_counts = decision_by_band.setdefault(band, {"promote": 0, "review": 0, "defer": 0})
        band_counts[row["promotion_decision"]] += 1

    summary = {
        "task": "pseudo_label_promotion_ranking",
        "input_rows": len(candidate_rows),
        "selector_model_type": args.model_type,
        "augment_with_retrieval": args.augment_with_retrieval,
        "retrieval_consensus_ranking": args.retrieval_consensus_ranking,
        "require_retrieval_consensus_for_promote": args.require_retrieval_consensus_for_promote,
        "top_k": args.top_k if args.augment_with_retrieval else 0,
        "promote_threshold": args.promote_threshold,
        "review_threshold": args.review_threshold,
        "promote_text_only_only": args.promote_text_only_only,
        "deduplicate_promote_by_text": args.deduplicate_promote_by_text,
        "deduplicated_promote_count": deduplicated_promote_count,
        "decision_counts": dict(decision_counts),
        "agreement_counts": dict(agreement_counts),
        "decision_counts_by_auto_confidence_band": decision_by_band,
        "top_promote_preview": [
            {
                "id": row["id"],
                "auto_symbolic_template_family": row["auto_symbolic_template_family"],
                "selector_template_family": row["selector_template_family"],
                "promotion_score": row["promotion_score"],
                "selector_confidence": row["selector_confidence"],
                "auto_confidence": row["auto_confidence"],
            }
            for row in promote_rows[:10]
        ],
        "outputs": {name: str(path) for name, path in outputs.items()},
    }

    write_json(outputs["summary_out"], summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

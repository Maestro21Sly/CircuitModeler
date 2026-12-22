"""Lightweight learned selector for symbolic template families."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any


SUPPORTED_PROTOTYPE_FAMILIES = {
    "common_source": "single_transistor_common_source",
    "differential_pair": "matched_differential_pair",
    "follower": "single_transistor_follower",
    "multistage_amplifier": "two_stage_amplifier",
}


def label_for_canonical_topology(topology: str) -> str:
    """Map canonical topology family into a symbolic prototype-family label."""
    return SUPPORTED_PROTOTYPE_FAMILIES.get(topology, "unsupported")


@dataclass(frozen=True)
class TemplateSelectionArtifacts:
    """Trained selector plus preprocessing pipeline."""

    pipeline: object
    class_labels: list[str]
    model_type: str


@dataclass(frozen=True)
class SelectorPrediction:
    """Prediction plus confidence diagnostics for one selector output."""

    label: str
    confidence: float
    margin: float


class EmbeddingLogisticSelector:
    """Sentence-embedding selector with a logistic-regression head."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._encoder: Any | None = None
        self._classifier: Any | None = None

    def fit(self, texts: list[str], labels: list[str]) -> "EmbeddingLogisticSelector":
        try:
            from sentence_transformers import SentenceTransformer # type: ignore
            from sklearn.linear_model import LogisticRegression # type: ignore
        except ImportError as exc:  # pragma: no cover - handled at runtime
            raise RuntimeError(
                "Embedding selector dependencies are missing. Install sentence-transformers and scikit-learn "
                "in the active environment."
            ) from exc

        self._encoder = SentenceTransformer(self.model_name)
        embeddings = self._encoder.encode( # type: ignore
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self._classifier = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=13,
        )
        self._classifier.fit(embeddings, labels)
        return self

    def predict(self, texts: list[str]) -> list[str]:
        if self._encoder is None or self._classifier is None:
            raise RuntimeError("EmbeddingLogisticSelector must be fit before prediction.")
        embeddings = self._encoder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return list(self._classifier.predict(embeddings))

    def predict_proba(self, texts: list[str]):
        if self._encoder is None or self._classifier is None:
            raise RuntimeError("EmbeddingLogisticSelector must be fit before prediction.")
        embeddings = self._encoder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        if not hasattr(self._classifier, "predict_proba"):
            raise RuntimeError("EmbeddingLogisticSelector classifier does not support probability estimates.")
        return self._classifier.predict_proba(embeddings)


def train_selector(
    texts: list[str],
    labels: list[str],
    *,
    model_type: str = "tfidf_logreg",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> TemplateSelectionArtifacts:
    """Train a learned selector baseline."""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
    except ImportError as exc:  # pragma: no cover - handled at runtime
        raise RuntimeError(
            "Template selector dependencies are missing. Install scikit-learn in the active environment."
        ) from exc

    class_labels = sorted(set(labels))
    if model_type == "tfidf_logreg":
        pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 2),
                        min_df=1,
                        max_features=5000,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=13,
                    ),
                ),
            ]
        )
        pipeline.fit(texts, labels)
        return TemplateSelectionArtifacts(
            pipeline=pipeline,
            class_labels=class_labels,
            model_type=model_type,
        )

    if model_type == "embedding_logreg":
        pipeline = EmbeddingLogisticSelector(embedding_model).fit(texts, labels)
        return TemplateSelectionArtifacts(
            pipeline=pipeline,
            class_labels=class_labels,
            model_type=model_type,
        )

    raise ValueError(
        "Unsupported model_type. Use one of: tfidf_logreg, embedding_logreg."
    )


def evaluate_selector(artifacts: TemplateSelectionArtifacts, texts: list[str], labels: list[str]) -> dict:
    """Evaluate selector outputs on one split."""
    predictions = list(artifacts.pipeline.predict(texts)) # type: ignore
    accuracy = _accuracy(labels, predictions)
    macro_f1 = _macro_f1(labels, predictions)
    confusion = _confusion(labels, predictions)
    return {
        "num_examples": len(labels),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "label_distribution": dict(Counter(labels)),
        "prediction_distribution": dict(Counter(predictions)),
        "confusion": confusion,
    }


def predict_with_confidence(artifacts: TemplateSelectionArtifacts, texts: list[str]) -> list[SelectorPrediction]:
    """Return predicted labels plus simple confidence diagnostics."""
    pipeline = artifacts.pipeline
    labels = list(pipeline.predict(texts)) # type: ignore

    probabilities = None
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(texts) # type: ignore

    predictions: list[SelectorPrediction] = []
    for index, label in enumerate(labels):
        confidence = 1.0
        margin = 1.0
        if probabilities is not None:
            row = list(probabilities[index])
            sorted_probs = sorted((float(value) for value in row), reverse=True)
            confidence = sorted_probs[0] if sorted_probs else 1.0
            margin = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) >= 2 else confidence
        predictions.append(
            SelectorPrediction(
                label=label,
                confidence=confidence,
                margin=margin,
            )
        )
    return predictions


def _accuracy(gold: list[str], pred: list[str]) -> float:
    if not gold:
        return 0.0
    correct = sum(1 for g, p in zip(gold, pred) if g == p)
    return correct / len(gold)


def _macro_f1(gold: list[str], pred: list[str]) -> float:
    labels = sorted(set(gold) | set(pred))
    if not labels:
        return 0.0
    scores: list[float] = []
    for label in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold, pred) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold, pred) if g == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        if precision + recall == 0.0:
            scores.append(0.0)
        else:
            scores.append(2 * precision * recall / (precision + recall))
    return sum(scores) / len(scores)


def _confusion(gold: list[str], pred: list[str]) -> list[dict[str, object]]:
    counts = Counter(zip(gold, pred))
    rows = [
        {"gold": gold_label, "pred": pred_label, "count": count}
        for (gold_label, pred_label), count in counts.items()
    ]
    rows.sort(key=lambda row: row["count"], reverse=True)
    return rows

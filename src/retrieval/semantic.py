"""Embedding-based semantic retrieval over retrieval chunks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RetrievalHit:
    """One retrieved chunk with score and metadata."""

    id: str
    score: float
    topic_hint: str
    source_file: str
    page_start: int
    page_end: int
    text: str


class SemanticChunkRetriever:
    """Sentence-transformer retriever for retrieval chunks."""

    def __init__(
        self,
        chunks: list[dict],
        *,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 32,
    ) -> None:
        self._chunks = chunks
        self._model_name = model_name
        self._batch_size = batch_size
        self._model = self._load_model(model_name)
        self._chunk_texts = [self._chunk_text(chunk) for chunk in chunks]
        self._chunk_embeddings = self._encode(self._chunk_texts)

    @property
    def model_name(self) -> str:
        return self._model_name

    def retrieve(self, query: str, *, top_k: int = 3) -> list[RetrievalHit]:
        """Return the top-k most similar retrieval chunks for one query."""
        if top_k <= 0:
            return []
        query_embedding = self._encode([query])[0]
        scores = self._chunk_embeddings @ query_embedding
        top_indices = np.argsort(scores)[::-1][:top_k]
        hits: list[RetrievalHit] = []
        for idx in top_indices:
            chunk = self._chunks[int(idx)]
            hits.append(
                RetrievalHit(
                    id=chunk["id"],
                    score=float(scores[int(idx)]),
                    topic_hint=chunk["topic_hint"],
                    source_file=chunk["source_file"],
                    page_start=int(chunk["page_start"]),
                    page_end=int(chunk["page_end"]),
                    text=chunk["text"],
                )
            )
        return hits

    def augment_text(self, query: str, *, top_k: int = 3, max_chunk_chars: int = 350) -> str:
        """Concatenate the question with the top retrieved chunk texts."""
        hits = self.retrieve(query, top_k=top_k)
        if not hits:
            return query
        retrieval_lines = []
        for rank, hit in enumerate(hits, start=1):
            snippet = " ".join(hit.text.split())
            snippet = snippet[:max_chunk_chars].rstrip()
            retrieval_lines.append(f"[Retrieved {rank}] {hit.topic_hint}: {snippet}")
        return f"{query}\n\nRetrieved context:\n" + "\n".join(retrieval_lines)

    def _encode(self, texts: list[str]) -> np.ndarray:
        embeddings = self._model.encode(
            texts,
            batch_size=self._batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(embeddings, dtype=np.float32)

    @staticmethod
    def _chunk_text(chunk: dict) -> str:
        topic_hint = chunk.get("topic_hint", "").strip()
        body = chunk.get("text", "").strip()
        if topic_hint:
            return f"{topic_hint}\n\n{body}"
        return body

    @staticmethod
    def _load_model(model_name: str):
        try:
            from sentence_transformers import SentenceTransformer # type: ignore
        except ImportError as exc:  # pragma: no cover - handled at runtime
            raise RuntimeError(
                "Semantic retrieval dependencies are missing. Install sentence-transformers in the active environment."
            ) from exc
        return SentenceTransformer(model_name)

"""LLM-backed structured parser with validation and fallback support."""

from __future__ import annotations

import logging

from src.prompts.templates import build_few_shot_prompt, build_zero_shot_prompt
from src.schema.targets import GoldBenchmarkEntry, PredictionTarget

from .json_utils import parse_json_object
from .llm_clients import BaseLLMClient
from .validator import PredictionValidationError, validate_prediction


LOGGER = logging.getLogger(__name__)


class LLMStructuredParser:
    """Structured parser that delegates prediction to an LLM client."""

    def __init__(
        self,
        client: BaseLLMClient,
        *,
        problem_type_vocab: list[str],
        topology_vocab: list[str],
        task_vocab: list[str],
        subskill_vocab: list[str],
        prompt_style: str = "zero_shot",
        fallback_parser: object | None = None,
    ) -> None:
        if prompt_style not in {"zero_shot", "few_shot"}:
            raise ValueError("prompt_style must be 'zero_shot' or 'few_shot'.")
        self.client = client
        self.problem_type_vocab = problem_type_vocab
        self.topology_vocab = topology_vocab
        self.task_vocab = task_vocab
        self.subskill_vocab = subskill_vocab
        self.prompt_style = prompt_style
        self.fallback_parser = fallback_parser

    def predict(self, entry: GoldBenchmarkEntry) -> PredictionTarget:
        prompt = self._build_prompt(entry.parser_text())
        try:
            raw_response = self.client.generate(
                prompt,
                metadata={"id": entry.id, "input_text": entry.parser_text()},
            )
            payload = parse_json_object(raw_response)
            payload.setdefault("id", entry.id)
            prediction = validate_prediction(payload)
            return prediction
        except Exception as exc:  # noqa: BLE001 - this is intentional for robust fallbacks.
            LOGGER.warning("LLM parse failed for %s: %s", entry.id, exc)
            if self.fallback_parser is None:
                raise
            fallback_prediction = self.fallback_parser.predict(entry)
            try:
                return validate_prediction(fallback_prediction.model_dump())
            except PredictionValidationError as validation_error:
                raise RuntimeError(
                    f"Fallback parser also failed for {entry.id}: {validation_error}"
                ) from validation_error

    def _build_prompt(self, problem_text: str) -> str:
        if self.prompt_style == "few_shot":
            return build_few_shot_prompt(
                problem_text,
                self.problem_type_vocab,
                self.topology_vocab,
                self.task_vocab,
                self.subskill_vocab,
            )
        return build_zero_shot_prompt(
            problem_text,
            self.problem_type_vocab,
            self.topology_vocab,
            self.task_vocab,
            self.subskill_vocab,
        )

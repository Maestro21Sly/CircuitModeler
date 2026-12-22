"""LLM-backed circuit solver: actually reason through a question with an LLM.

Unlike the explanation *refiner* (which only rewords the deterministic result),
this asks the model to SOLVE the problem from scratch, grounded in the retrieved
textbook context, and return a structured worked solution. It returns the same
``NumericSolution`` shape the deterministic solver uses, so it flows through the
exact same explanation/answer/diagram path.

It is provider-neutral (any OpenAI-compatible endpoint via OpenAICompatibleLLMClient)
and entirely optional: with no endpoint configured, callers fall back to the
deterministic numeric/symbolic engine.
"""

from __future__ import annotations

import os
from typing import Any

from .numeric import NumericSolution

# Families the model is asked to pick from, so its choice maps to a real diagram.
_FAMILIES = [
    "single_transistor_common_source",
    "single_transistor_common_emitter",
    "single_transistor_common_gate",
    "single_transistor_follower",
    "matched_differential_pair",
    "two_stage_amplifier",
    "current_mirror_bias_or_load",
    "cascode_amplifier",
    "cmos_inverter",
    "mos_capacitor",
    "mos_device_parameter_extraction",
]

_SYSTEM = (
    "You are an expert analog/microelectronics circuit-design tutor. Solve the student's "
    "problem from first principles using established circuit theory (square-law MOS model, "
    "hybrid-π BJT model, small-signal and large-signal analysis). You MAY use the provided "
    "textbook context, but rely on correct physics. Show the worked steps with the actual "
    "numbers and units. Do NOT invent values that were not given or implied. If a quantity "
    "cannot be determined, say so rather than guessing."
)


def _build_prompt(question: str, context_chunks: list[Any], deterministic_hint: Any) -> str:
    ctx = ""
    for i, hit in enumerate(context_chunks[:4], 1):
        text = " ".join((getattr(hit, "text", "") or "").split())[:400]
        topic = getattr(hit, "topic_hint", "") or "context"
        ctx += f"[{i}] ({topic}) {text}\n"
    hint = ""
    if deterministic_hint is not None and getattr(deterministic_hint, "answers", None):
        hint = "\nA deterministic engine computed (cross-check, may be partial): " + "; ".join(
            f"{a['label']} = {a['value']}" for a in deterministic_hint.answers[:8]
        )
    families = ", ".join(_FAMILIES)
    return (
        f"{_SYSTEM}\n\n"
        f"Question:\n{question}\n\n"
        f"Retrieved textbook context (optional support):\n{ctx or '(none)'}\n"
        f"{hint}\n\n"
        "Return ONLY a JSON object with these keys:\n"
        '  "family": one of [' + families + "] (closest circuit family),\n"
        '  "headline": a one-line summary of the key result(s),\n'
        '  "answers": a list of {"label": str, "value": str (number with unit, or expression), "detail": str (the formula used)},\n'
        '  "steps": a list of short strings, the worked derivation with numbers,\n'
        '  "assumptions": a list of short strings.\n'
        "Output only the JSON object, no markdown fences."
    )


class LLMCircuitSolver:
    """Solve a circuit question with an LLM client (``generate(prompt, metadata=)``)."""

    def __init__(self, client: Any) -> None:
        self.client = client

    def solve(self, question: str, context_chunks: list[Any] | None = None, deterministic_hint: Any = None) -> NumericSolution | None:
        from src.parsing.json_utils import parse_json_object

        prompt = _build_prompt(question, context_chunks or [], deterministic_hint)
        try:
            raw = self.client.generate(prompt, metadata={"id": "llm_solve"})
        except Exception:
            return None
        try:
            data = parse_json_object(raw)
        except Exception:
            return None

        family = data.get("family") if isinstance(data, dict) else None
        if family not in _FAMILIES:
            family = "mos_device_parameter_extraction"
        answers = []
        for a in (data.get("answers") or []):
            if isinstance(a, dict) and a.get("label") and a.get("value") is not None:
                answers.append({"label": str(a["label"]), "value": str(a["value"]), "detail": str(a.get("detail", ""))})
        steps = [str(s) for s in (data.get("steps") or []) if str(s).strip()]
        if not answers and not steps:
            return None
        return NumericSolution(
            family=family,
            headline=str(data.get("headline") or "LLM-derived solution"),
            answers=answers,
            steps=steps,
            assumptions=[str(s) for s in (data.get("assumptions") or [])] + ["Solved by an LLM grounded in retrieved textbook context; verify the algebra."],
        )


def make_llm_solver_from_env(
    *, base_url: str | None = None, model: str | None = None, api_key_env: str = "CM_LLM_API_KEY"
) -> LLMCircuitSolver | None:
    """Build an LLM solver from explicit args or CM_LLM_* env vars; else None."""
    base_url = base_url or os.environ.get("CM_LLM_BASE_URL")
    model = model or os.environ.get("CM_LLM_MODEL")
    if not base_url or not model:
        return None
    from src.parsing.llm_clients import OpenAICompatibleConfig, OpenAICompatibleLLMClient

    client = OpenAICompatibleLLMClient(
        OpenAICompatibleConfig(base_url=base_url, model=model, api_key_env=api_key_env, max_tokens=1200)
    )
    return LLMCircuitSolver(client)

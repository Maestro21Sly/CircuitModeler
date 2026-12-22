"""Build a grounded, step-by-step explanation of a CircuitModeler solve.

The deterministic builder needs no model and runs on CPU: it composes a worked
solution from the canonical parse, the chosen symbolic family, the assembled
equations / reductions, the solver's final answers, and the retrieved textbook
context (as citations). An optional LLM refiner rewrites that scaffold into fluent
tutor prose using ONLY the supplied facts -- it turns on when a model endpoint is
configured (e.g. a Duke GPU node or any OpenAI-compatible server) and otherwise
falls back to the deterministic text. This keeps the end product -- feed a
question, get a complete, context-grounded, explained answer -- working with no
external model, while staying ready to upgrade the prose quality on a GPU.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any


def _humanize(label: str) -> str:
    return (label or "").replace("_", " ").strip()


def _figure_section(figure_hints: Any) -> "ExplanationSection | None":
    """Render VLM figure hints (dict or raw string) into a grounded section."""
    if not figure_hints:
        return None
    section = ExplanationSection("From the figure (VLM)")
    if isinstance(figure_hints, dict):
        topo = figure_hints.get("topology_hint")
        if topo:
            section.lines.append(f"Topology read from the schematic: **{topo}**.")
        components = figure_hints.get("visible_components")
        if isinstance(components, list) and components:
            section.lines.append("Visible components: " + ", ".join(str(c) for c in components[:12]) + ".")
        connections = figure_hints.get("visible_connections")
        if isinstance(connections, list) and connections:
            section.lines.append("Visible connections: " + "; ".join(str(c) for c in connections[:8]) + ".")
        summary = figure_hints.get("grounded_summary")
        if summary:
            section.lines.append(str(summary))
    else:
        section.lines.append(str(figure_hints)[:600])
    return section if section.lines else None


@dataclass
class ExplanationSection:
    heading: str
    lines: list[str] = field(default_factory=list)


@dataclass
class Explanation:
    question: str
    headline: str
    family: str
    support_status: str
    solve_status: str
    sections: list[ExplanationSection] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    final_answers: list[dict] = field(default_factory=list)
    used_llm: bool = False
    llm_narrative: str | None = None
    schematic_svg: str | None = None
    model_svg: str | None = None
    model_kind: str | None = None
    diagram_caption: str | None = None
    diagram_grounding: str | None = None

    def to_markdown(self) -> str:
        parts: list[str] = []
        parts.append(f"## Solution\n\n**{self.headline}**\n")
        if self.llm_narrative:
            parts.append(self.llm_narrative.strip() + "\n")
            parts.append("---\n\n*Structured derivation below (the facts the explanation is grounded in):*\n")
        for section in self.sections:
            if not section.lines:
                continue
            parts.append(f"### {section.heading}\n")
            for line in section.lines:
                parts.append(f"- {line}")
            parts.append("")
        if self.citations:
            parts.append("### Sources (retrieved context)\n")
            for index, cite in enumerate(self.citations, start=1):
                loc = cite.get("location", "")
                parts.append(f"- **[{index}] {cite.get('topic', 'context')}** — {loc}")
                snippet = cite.get("snippet", "")
                if snippet:
                    parts.append(f"  > {snippet}")
            parts.append("")
        return "\n".join(parts).strip() + "\n"

    def to_text(self) -> str:
        # Markdown is already readable in a terminal; strip the heaviest markers.
        text = self.to_markdown()
        for token in ("## ", "### ", "**", "> "):
            text = text.replace(token, "")
        return text

    def to_dict(self, *, include_svg: bool = True) -> dict[str, Any]:
        data = {
            "question": self.question,
            "headline": self.headline,
            "family": self.family,
            "support_status": self.support_status,
            "solve_status": self.solve_status,
            "used_llm": self.used_llm,
            "llm_narrative": self.llm_narrative,
            "final_answers": self.final_answers,
            "sections": [{"heading": s.heading, "lines": s.lines} for s in self.sections],
            "citations": self.citations,
            "model_kind": self.model_kind,
            "diagram_caption": self.diagram_caption,
            "diagram_grounding": self.diagram_grounding,
        }
        if include_svg:
            data["schematic_svg"] = self.schematic_svg
            data["model_svg"] = self.model_svg
        return data


def build_explanation(
    *,
    question: str,
    prediction: Any,
    routing_scores: list[dict] | None,
    learned_family: str,
    override_used: bool,
    hits: list[Any],
    spec: Any,
    assembly: Any,
    solve_result: Any,
    figure_hints: Any = None,
    diagrams: Any = None,
    numeric: Any = None,
) -> Explanation:
    """Compose a deterministic, grounded worked-solution explanation.

    ``figure_hints`` (optional) is the output of the VLM figure stage for an
    image-grounded question -- a dict with keys like ``visible_components`` /
    ``topology_hint`` / ``grounded_summary``, or a raw string. When present it is
    surfaced as its own grounded section and folded into the LLM scaffold.
    """

    routing_scores = routing_scores or []
    top_conf = routing_scores[0]["probability"] if routing_scores else 0.0
    supported = getattr(spec, "support_status", "unsupported") == "supported"

    sections: list[ExplanationSection] = []

    # 1) What is being asked.
    asked = ExplanationSection("What's being asked")
    asked.lines.append(
        f"Interpreted as **{_humanize(prediction.canonical_problem_type)}** of a "
        f"**{_humanize(prediction.canonical_topology_family)}** circuit."
    )
    if prediction.canonical_tasks:
        asked.lines.append(
            "Requested quantities / tasks: "
            + ", ".join(_humanize(t) for t in prediction.canonical_tasks[:8])
            + "."
        )
    sections.append(asked)

    # 1b) From the figure (only when a VLM analyzed an image).
    figure_section = _figure_section(figure_hints)
    if figure_section is not None:
        sections.append(figure_section)

    # 2) Approach / chosen model.
    approach = ExplanationSection("Approach")
    if supported:
        approach.lines.append(
            f"Mapped to the symbolic family **{_humanize(spec.prototype_family)}** and analyzed with its "
            "small-signal / bias model."
        )
    else:
        approach.lines.append(
            f"The parsed topology (**{_humanize(prediction.canonical_topology_family)}**) is not one of the six "
            "symbolic prototype families this checkpoint solves end-to-end, so a closed-form answer is not "
            "produced. The structured parse and grounded context below still explain how to set the problem up."
        )
    if routing_scores:
        approach.lines.append(
            f"Learned router suggested **{_humanize(learned_family)}** (confidence {top_conf:.2f})"
            + (" and overrode an unsupported rule-based topology." if override_used else ".")
        )
    assumptions = list(getattr(spec, "assumptions", []) or [])
    if assumptions:
        approach.lines.append("Modeling assumptions: " + "; ".join(assumptions[:5]) + ".")
    sections.append(approach)

    # 3) Worked derivation (reductions -> intermediate relations -> final targets).
    equations = list(getattr(assembly, "equations", []) or [])
    reductions = list(getattr(assembly, "reduced_equivalents", []) or [])
    derivation = ExplanationSection("Worked derivation")
    for reduction in reductions[:6]:
        desc = f" — {reduction.description}" if getattr(reduction, "description", "") else ""
        derivation.lines.append(f"Reduce: `{reduction.label} = {reduction.expression}`{desc}")
    intermediate = [eq for eq in equations if not getattr(eq, "is_final_target", False)]
    for eq in intermediate[:8]:
        desc = f" — {eq.description}" if getattr(eq, "description", "") else ""
        derivation.lines.append(f"`{eq.expression}`{desc}")
    final_eqs = [eq for eq in equations if getattr(eq, "is_final_target", False)]
    for eq in final_eqs[:6]:
        derivation.lines.append(f"**Target** `{eq.expression}`")
    resolved = dict(getattr(solve_result, "resolved_parameter_values", {}) or {})
    if resolved:
        shown = ", ".join(f"{k} = {v}" for k, v in list(resolved.items())[:10])
        derivation.lines.append(f"Substitute known/derived values: {shown}.")
    if not derivation.lines:
        derivation.lines.append("No symbolic relations were assembled for this input.")
    sections.append(derivation)

    # 4) Final answer(s).
    answers = ExplanationSection("Final answer")
    final_answers: list[dict] = []
    answer_objects = list(getattr(solve_result, "answer_objects", []) or [])
    for ans in answer_objects:
        label = _humanize(ans.target_label)
        if ans.numeric_value:
            answers.lines.append(f"**{label} = {ans.numeric_value}** (numeric)")
        elif ans.grounded_expression:
            answers.lines.append(f"**{label}**: `{ans.grounded_expression}` (symbolic, parameters substituted where known)")
        else:
            answers.lines.append(f"**{label}**: `{ans.symbolic_expression}` (symbolic closed form)")
        final_answers.append(
            {
                "target": ans.target_label,
                "short_answer": ans.short_answer,
                "numeric_value": ans.numeric_value,
                "grounded_expression": ans.grounded_expression,
                "symbolic_expression": ans.symbolic_expression,
                "status": ans.status,
            }
        )
    scenario_outputs = list(getattr(solve_result, "scenario_outputs", []) or [])
    for scenario in scenario_outputs[:4]:
        if scenario.answer_lines:
            answers.lines.append(
                f"_Case {scenario.scenario_label}_: " + "; ".join(scenario.answer_lines[:4])
            )
    if not answers.lines:
        answers.lines.append(
            "No closed-form answer for this family yet. Provide device parameters (g_m, r_o, loads) "
            "or use a supported topology to get numeric results."
        )
    sections.append(answers)

    # 5) Citations from retrieved context.
    citations: list[dict] = []
    for hit in hits or []:
        snippet = " ".join((getattr(hit, "text", "") or "").split())[:280].rstrip()
        location = f"{getattr(hit, 'source_file', '')}".strip()
        page_start = getattr(hit, "page_start", None)
        page_end = getattr(hit, "page_end", None)
        if page_start is not None:
            location += f" pp. {page_start}–{page_end}" if page_end and page_end != page_start else f" p. {page_start}"
        citations.append(
            {
                "id": getattr(hit, "id", ""),
                "topic": _humanize(getattr(hit, "topic_hint", "") or "context"),
                "location": location.strip(),
                "score": round(float(getattr(hit, "score", 0.0)), 3),
                "snippet": snippet,
            }
        )

    # 6) Caveats.
    caveats = ExplanationSection("Caveats")
    seen_warnings: set[str] = set()
    for warning in list(getattr(solve_result, "warnings", []) or [])[:6]:
        if warning not in seen_warnings:
            caveats.lines.append(warning)
            seen_warnings.add(warning)
    if supported and not resolved:
        caveats.lines.append(
            "No numeric parameters were given, so answers are symbolic. Include values "
            "(e.g. g_m, r_o, R_L) in the question to get numbers."
        )
    if "frequency_response" in (getattr(prediction, "canonical_problem_type", "") or ""):
        caveats.lines.append(
            "Frequency-response cases use a mid-band approximation in this checkpoint; poles/zeros are not solved."
        )
    if caveats.lines:
        sections.append(caveats)

    # 7) Circuit diagram & established model (rendered as SVG by the UI/CLI).
    diag = diagrams if isinstance(diagrams, dict) else None
    if diag:
        dsec = ExplanationSection("Circuit diagram & equivalent model")
        kind = diag.get("model_kind", "small-signal")
        dsec.lines.append(
            f"See the **{diag.get('title', 'circuit')}** schematic and its **{kind} equivalent model** "
            "(rendered in the Circuit & Model view / exported SVGs)."
        )
        if diag.get("caption"):
            dsec.lines.append(diag["caption"])
        if diag.get("grounding"):
            dsec.lines.append(f"_Grounding: {diag['grounding']}_")
        sections.append(dsec)

    # Numeric override: when the question carried real numbers, present the
    # actual computed closed-form solution instead of the symbolic-only output.
    if numeric is not None:
        if asked.lines:
            asked.lines[0] = f"Interpreted as a **{_humanize(numeric.family)}** problem, solved from the values you gave."
        derivation.heading = "Worked solution"
        derivation.lines = list(numeric.steps)
        answers.heading = "Final answer"
        answers.lines = [
            f"**{a['label']} = {a['value']}**" + (f"  — {a['detail']}" if a.get("detail") else "")
            for a in numeric.answers
        ]
        final_answers = [
            {
                "target": a["label"],
                "numeric_value": a["value"],
                "symbolic_expression": a.get("detail", ""),
                "grounded_expression": None,
                "short_answer": f"{a['label']} = {a['value']}",
                "status": "numeric",
            }
            for a in numeric.answers
        ]
        approach.lines.insert(0, "Solved **numerically** from the values given in your question.")
        caveats.lines = [ln for ln in caveats.lines if "No numeric parameters" not in ln]
        for note in (numeric.assumptions or []):
            if note not in caveats.lines:
                caveats.lines.append(note)
        if caveats.lines and all(caveats is not s for s in sections):
            sections.append(caveats)

    # Headline = the computed result if available.
    if numeric is not None:
        headline = numeric.headline
    elif final_answers:
        headline = final_answers[0]["short_answer"]
    elif supported:
        headline = f"Symbolic {_humanize(spec.prototype_family)} solution (provide parameters for numbers)."
    else:
        headline = "Structured analysis with grounded context (closed-form not supported for this family yet)."

    return Explanation(
        question=question,
        headline=headline,
        family=getattr(spec, "prototype_family", "unknown"),
        support_status=getattr(spec, "support_status", "unsupported"),
        solve_status=getattr(solve_result, "solve_status", "unknown"),
        sections=sections,
        citations=citations,
        final_answers=final_answers,
        schematic_svg=(diag.get("schematic_svg") if diag else None),
        model_svg=(diag.get("model_svg") if diag else None),
        model_kind=(diag.get("model_kind") if diag else None),
        diagram_caption=(diag.get("caption") if diag else None),
        diagram_grounding=(diag.get("grounding") if diag else None),
    )


# --------------------------------------------------------------------------- #
# Optional LLM refiner (GPU-optional, provider-neutral)
# --------------------------------------------------------------------------- #

_REFINE_SYSTEM = (
    "You are a precise analog-electronics teaching assistant. Rewrite the provided structured "
    "solution into a clear, friendly, step-by-step explanation for an engineering student. "
    "Use ONLY the facts, equations, numbers, and sources given to you -- do NOT introduce new "
    "values, equations, or claims, and do NOT contradict the final answer. If something is "
    "symbolic or unknown, say so. Keep it concise and end with the final answer restated."
)


class LLMExplainer:
    """Refine a deterministic Explanation into fluent prose via any LLM client.

    The client only needs a ``generate(prompt, *, metadata=None) -> str`` method,
    which both the OpenAI-compatible and Hugging Face clients in this repo provide.
    Any failure falls back silently to the deterministic explanation.
    """

    def __init__(self, client: Any) -> None:
        self.client = client

    def refine(self, explanation: Explanation) -> Explanation:
        scaffold = explanation.to_markdown()
        prompt = (
            f"{_REFINE_SYSTEM}\n\n"
            f"Question:\n{explanation.question}\n\n"
            f"Structured solution to rewrite (ground truth -- do not add to it):\n{scaffold}\n\n"
            "Write the explanation now:"
        )
        try:
            narrative = self.client.generate(prompt, metadata={"id": "explanation_refine"})
        except Exception:
            return explanation  # graceful fallback to deterministic text
        if isinstance(narrative, str) and narrative.strip():
            explanation.llm_narrative = narrative.strip()
            explanation.used_llm = True
        return explanation


def make_llm_explainer_from_env(
    *,
    base_url: str | None = None,
    model: str | None = None,
    api_key_env: str = "CM_LLM_API_KEY",
) -> LLMExplainer | None:
    """Build an LLMExplainer from explicit args or CM_LLM_* env vars; else None.

    Returns None (deterministic-only) when no endpoint is configured, so the
    default experience needs no GPU and no external service.
    """

    base_url = base_url or os.environ.get("CM_LLM_BASE_URL")
    model = model or os.environ.get("CM_LLM_MODEL")
    if not base_url or not model:
        return None
    from src.parsing.llm_clients import OpenAICompatibleConfig, OpenAICompatibleLLMClient

    client = OpenAICompatibleLLMClient(
        OpenAICompatibleConfig(base_url=base_url, model=model, api_key_env=api_key_env, max_tokens=900)
    )
    return LLMExplainer(client)

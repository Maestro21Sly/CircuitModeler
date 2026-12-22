#!/usr/bin/env python3
"""CircuitModeler — Full-spectrum circuit analysis platform.

Parses free-text circuit questions, extracts netlists, runs SPICE-level
MNA simulation (DC operating point, AC sweep, transient), generates
Bode plots / waveforms / I-V curves, explains the device physics at
every level from freshman to PhD, and walks through every calculation.
"""

from __future__ import annotations

import os
import sys
import traceback
from functools import lru_cache
from html import escape
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.parsing.canonical_rule_based import (
    CanonicalLabelOntology, CanonicalRuleBasedParser, build_canonical_prior_maps,
)
from src.retrieval import SemanticChunkRetriever
from src.schema.canonical_targets import CanonicalBenchmarkEntry
from src.schema.targets import GoldBenchmarkEntry
from src.symbolic import EquationAssembler, SymbolicEquationSolver
from src.symbolic.builder import BenchmarkBundle, SUPPORTED_FAMILIES, SymbolicTemplateBuilder
from src.diagrams import get_diagrams
from src.explanation import build_explanation, make_llm_explainer_from_env
from src.solving import make_llm_solver_from_env, solve_numeric
from src.template_selection import label_for_canonical_topology, train_selector
from src.utils.benchmark_io import read_canonical_jsonl
from src.utils.io import read_jsonl
from src.pipeline import FullAnalysisPipeline

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

REVERSE_TEMPLATE_FAMILY_MAP = {
    "single_transistor_common_source": "common_source",
    "matched_differential_pair": "differential_pair",
    "single_transistor_follower": "follower",
    "two_stage_amplifier": "multistage_amplifier",
}
_NUMERIC_TOPOLOGY = {
    "mos_device_parameter_extraction": "generic_device_case",
    "single_transistor_common_source": "common_source",
    "single_transistor_common_emitter": "common_emitter",
}

# --------------------------------------------------------------------------- #
# CSS — Apple-grade dark-adaptive design system (expanded for new tabs)
# --------------------------------------------------------------------------- #
CUSTOM_CSS = """
:root {
  --cm-bg: #f5f5f7; --cm-bg-tint: rgba(0,113,227,0.05);
  --cm-panel: #ffffff; --cm-panel-2: #fbfbfd;
  --cm-ink: #1d1d1f; --cm-muted: #6e6e73; --cm-faint: #86868b;
  --cm-line: rgba(0,0,0,0.08); --cm-line-strong: rgba(0,0,0,0.12);
  --cm-accent: #0071e3; --cm-accent-press: #0077ed; --cm-accent-soft: rgba(0,113,227,0.10);
  --cm-green: #1d8a4e; --cm-green-soft: rgba(52,199,89,0.14);
  --cm-orange: #b25e09; --cm-orange-soft: rgba(255,159,10,0.16);
  --cm-red: #c0392b; --cm-red-soft: rgba(255,59,48,0.12);
  --cm-shadow: 0 1px 2px rgba(0,0,0,0.04),0 12px 32px rgba(0,0,0,0.06);
  --cm-shadow-tight: 0 1px 2px rgba(0,0,0,0.04),0 6px 18px rgba(0,0,0,0.05);
  --cm-radius: 18px; --cm-radius-lg: 24px;
  --cm-font: -apple-system,BlinkMacSystemFont,"SF Pro Display","SF Pro Text","Helvetica Neue",Helvetica,Arial,sans-serif;
  --cm-mono: "SF Mono",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
@media (prefers-color-scheme:dark) {
  :root {
    --cm-bg:#000; --cm-bg-tint:rgba(41,151,255,0.06);
    --cm-panel:#1d1d1f; --cm-panel-2:#161617;
    --cm-ink:#f5f5f7; --cm-muted:#a1a1a6; --cm-faint:#86868b;
    --cm-line:rgba(255,255,255,0.12); --cm-line-strong:rgba(255,255,255,0.18);
    --cm-accent:#2997ff; --cm-accent-press:#0a84ff; --cm-accent-soft:rgba(41,151,255,0.16);
    --cm-green:#5fd588; --cm-green-soft:rgba(48,209,88,0.16);
    --cm-orange:#ffb340; --cm-orange-soft:rgba(255,159,10,0.18);
    --cm-red:#ff6961; --cm-red-soft:rgba(255,69,58,0.16);
    --cm-shadow:0 1px 2px rgba(0,0,0,0.4),0 16px 40px rgba(0,0,0,0.55);
    --cm-shadow-tight:0 1px 2px rgba(0,0,0,0.4),0 8px 22px rgba(0,0,0,0.45);
  }
}
html,body,.gradio-container {
  font-family:var(--cm-font)!important; -webkit-font-smoothing:antialiased;
  color:var(--cm-ink); letter-spacing:-0.01em;
}
.gradio-container {
  background: radial-gradient(1200px 600px at 50% -8%,var(--cm-bg-tint),transparent 60%),var(--cm-bg)!important;
}
#cm-shell { max-width:1140px; margin:0 auto; padding:8px 4px 60px; }
#cm-shell .gap,#cm-shell .form { gap:16px; }
#cm-shell,#cm-shell label,#cm-shell legend,#cm-shell .prose,
#cm-shell .gradio-markdown,#cm-shell .gradio-html p,#cm-shell .gradio-html div {
  color:var(--cm-ink); font-family:var(--cm-font);
}
#cm-shell label,#cm-shell legend { font-weight:590!important; color:var(--cm-ink)!important; }
#cm-shell .block,#cm-shell .gr-box,#cm-shell .gr-panel,#cm-shell .gr-group,
#cm-shell .gradio-textbox,#cm-shell .gradio-json,#cm-shell .gradio-slider,
#cm-shell .gradio-examples,#cm-shell .form,#cm-shell .wrap {
  background:var(--cm-panel)!important; border:1px solid var(--cm-line)!important;
  border-radius:var(--cm-radius)!important; box-shadow:none;
}
#cm-shell .gradio-textbox,#cm-shell .gradio-json,#cm-shell .gradio-examples {
  box-shadow:var(--cm-shadow-tight);
}
#cm-shell textarea,#cm-shell input[type="text"],#cm-shell input[type="number"],#cm-shell select {
  color:var(--cm-ink)!important; background:var(--cm-panel-2)!important;
  border:1px solid var(--cm-line-strong)!important; border-radius:14px!important;
  font-family:var(--cm-font)!important; font-size:1rem!important; line-height:1.55!important;
  transition:border-color .18s ease,box-shadow .18s ease;
}
#cm-shell textarea:focus,#cm-shell input:focus {
  border-color:var(--cm-accent)!important; box-shadow:0 0 0 4px var(--cm-accent-soft)!important;
  background:var(--cm-panel)!important; outline:none!important;
}
#cm-shell textarea::placeholder,#cm-shell input::placeholder { color:var(--cm-faint)!important; }
#cm-shell button {
  font-family:var(--cm-font)!important; font-weight:590!important;
  border-radius:980px!important;
  transition:transform .12s ease,box-shadow .18s ease,background .18s ease;
}
#cm-shell button.primary,#cm-shell button.lg.primary {
  color:#fff!important; background:var(--cm-accent)!important; border:none!important;
  box-shadow:0 1px 2px rgba(0,0,0,0.12),0 6px 18px var(--cm-accent-soft);
}
#cm-shell button.primary:hover { background:var(--cm-accent-press)!important; transform:translateY(-1px); }
#cm-shell button.secondary,#cm-shell button.lg.secondary {
  color:var(--cm-ink)!important;
  background:color-mix(in srgb,var(--cm-ink) 6%,transparent)!important;
  border:1px solid var(--cm-line)!important;
}
#cm-shell .tabs,[role="tablist"] {
  background:color-mix(in srgb,var(--cm-ink) 5%,transparent)!important;
  border:1px solid var(--cm-line)!important; border-radius:16px!important; padding:4px!important;
}
#cm-shell button[role="tab"] {
  color:var(--cm-muted)!important; border:none!important; border-radius:12px!important; font-weight:560!important;
  transition:color .15s,background .15s,box-shadow .15s;
}
#cm-shell button[role="tab"]:hover { color:var(--cm-ink)!important; }
#cm-shell button[role="tab"][aria-selected="true"] {
  color:var(--cm-ink)!important; background:var(--cm-panel)!important;
  box-shadow:0 1px 3px rgba(0,0,0,0.10);
}
#cm-shell .gradio-json,#cm-shell pre,#cm-shell code {
  color:var(--cm-ink)!important; font-family:var(--cm-mono)!important;
}
.cm-hero {
  position:relative; overflow:hidden;
  background:linear-gradient(160deg,#15151a 0%,#1d1d1f 48%,#0b0b0d 100%);
  color:#f5f5f7; border:1px solid rgba(255,255,255,0.08); border-radius:28px;
  padding:48px 40px 40px; box-shadow:var(--cm-shadow); margin:12px 0 8px;
}
.cm-hero::before {
  content:""; position:absolute; inset:0;
  background:radial-gradient(700px 320px at 18% -10%,rgba(41,151,255,0.30),transparent 60%),
              radial-gradient(560px 280px at 92% 0%,rgba(48,209,88,0.16),transparent 55%);
  pointer-events:none;
}
.cm-eyebrow { position:relative; font-size:0.82rem; font-weight:600; letter-spacing:0.02em; color:#2997ff; margin:0 0 12px; }
.cm-hero h1 { position:relative; margin:0 0 14px; font-size:3.1rem; font-weight:640; letter-spacing:-0.035em; line-height:1.04; }
.cm-hero p { position:relative; margin:0; color:rgba(245,245,247,0.78); max-width:780px; font-size:1.12rem; line-height:1.5; }
.cm-metrics { position:relative; display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:12px; margin-top:30px; }
.cm-metric-card {
  background:rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.12);
  border-radius:18px; padding:16px 18px; backdrop-filter:saturate(160%) blur(14px);
  transition:transform .18s ease,background .18s ease;
}
.cm-metric-card:hover { transform:translateY(-3px); background:rgba(255,255,255,0.10); }
.cm-metric-label { font-size:0.74rem; text-transform:uppercase; letter-spacing:0.05em; color:rgba(245,245,247,0.6); font-weight:590; }
.cm-metric-value { font-size:1.7rem; font-weight:640; margin-top:6px; letter-spacing:-0.02em; color:#fff; }
.cm-summary {
  background:var(--cm-panel); border:1px solid var(--cm-line);
  border-radius:var(--cm-radius-lg); padding:24px 26px; box-shadow:var(--cm-shadow);
}
.cm-summary h3 { margin:0 0 14px; color:var(--cm-ink); font-size:1.3rem; font-weight:620; letter-spacing:-0.02em; }
.cm-pill-row { display:flex; flex-wrap:wrap; gap:8px; margin:12px 0 18px; }
.cm-pill { border-radius:980px; padding:7px 14px; font-size:0.86rem; font-weight:560; border:1px solid transparent; }
.cm-pill.primary { background:var(--cm-accent-soft); color:var(--cm-accent); border-color:color-mix(in srgb,var(--cm-accent) 22%,transparent); }
.cm-pill.teal { background:var(--cm-green-soft); color:var(--cm-green); border-color:color-mix(in srgb,var(--cm-green) 26%,transparent); }
.cm-pill.warn { background:var(--cm-orange-soft); color:var(--cm-orange); border-color:color-mix(in srgb,var(--cm-orange) 26%,transparent); }
.cm-pill.danger { background:var(--cm-red-soft); color:var(--cm-red); border-color:color-mix(in srgb,var(--cm-red) 24%,transparent); }
.cm-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px; }
.cm-card {
  background:var(--cm-panel-2); border:1px solid var(--cm-line); border-radius:var(--cm-radius);
  padding:18px 20px; transition:transform .15s ease,box-shadow .15s ease;
}
.cm-card:hover { transform:translateY(-2px); box-shadow:var(--cm-shadow-tight); }
.cm-card h4 { margin:0 0 10px; color:var(--cm-ink); font-size:1.02rem; font-weight:600; }
.cm-card p,.cm-card li { color:var(--cm-muted); line-height:1.6; font-size:0.95rem; }
.cm-card strong { color:var(--cm-ink); font-weight:600; }
.cm-hit {
  border:1px solid var(--cm-line); border-radius:var(--cm-radius); background:var(--cm-panel-2);
  padding:16px 18px; margin-bottom:12px; transition:transform .15s,box-shadow .15s;
}
.cm-hit:hover { transform:translateY(-2px); box-shadow:var(--cm-shadow-tight); }
.cm-hit-head { display:flex; justify-content:space-between; gap:12px; align-items:center; margin-bottom:6px; }
.cm-hit-topic { font-weight:600; color:var(--cm-ink); }
.cm-hit-score { color:var(--cm-accent); font-weight:620; }
.cm-hit-meta { color:var(--cm-faint); font-size:0.85rem; margin-bottom:8px; }
.cm-note { color:var(--cm-muted); font-size:0.95rem; line-height:1.55; }
.cm-footer { color:var(--cm-faint); font-size:0.9rem; margin-top:10px; }
.cm-explanation {
  background:var(--cm-panel)!important; border:1px solid var(--cm-line);
  border-radius:var(--cm-radius-lg); padding:26px 30px!important; box-shadow:var(--cm-shadow);
}
.cm-explanation h2 { font-size:1.6rem; font-weight:640; letter-spacing:-0.025em; margin:0 0 6px; }
.cm-explanation h3 { font-size:1.08rem; font-weight:600; margin:22px 0 8px; color:var(--cm-ink); }
.cm-explanation p { color:var(--cm-muted); line-height:1.65; }
.cm-explanation ul { margin:6px 0; padding-left:1.1rem; }
.cm-explanation li { color:var(--cm-muted); line-height:1.7; margin:4px 0; }
.cm-explanation strong { color:var(--cm-ink); font-weight:600; }
.cm-explanation code {
  font-family:var(--cm-mono)!important; font-size:0.86em;
  background:color-mix(in srgb,var(--cm-ink) 7%,transparent);
  padding:2px 7px; border-radius:7px; color:var(--cm-ink)!important;
}
.cm-explanation blockquote { border-left:3px solid var(--cm-accent); margin:8px 0; padding:2px 0 2px 14px; color:var(--cm-faint); font-size:0.9rem; }
.cm-explanation hr { border:none; border-top:1px solid var(--cm-line); margin:22px 0; }
.cm-diagram { background:var(--cm-panel); border:1px solid var(--cm-line); border-radius:14px; padding:14px 16px; margin-top:6px; overflow:hidden; }
.cm-diagram svg { display:block; width:100%; height:auto; }
.cm-ask { background:var(--cm-panel)!important; border:1px solid var(--cm-line)!important; border-radius:var(--cm-radius-lg)!important; box-shadow:var(--cm-shadow); padding:20px!important; margin-top:6px; }
.cm-answer { background:var(--cm-panel); border:1px solid var(--cm-line); border-radius:var(--cm-radius-lg); box-shadow:var(--cm-shadow); padding:26px 28px; margin:18px 0 6px; }
.cm-answer--empty { box-shadow:none; background:var(--cm-panel-2); }
.cm-answer-badge { display:inline-block; font-size:0.74rem; font-weight:590; text-transform:uppercase; color:var(--cm-accent); background:var(--cm-accent-soft); padding:4px 12px; border-radius:980px; margin-bottom:12px; }
.cm-answer-head { margin:0 0 14px; font-size:1.5rem; font-weight:640; letter-spacing:-0.025em; color:var(--cm-ink); }
.cm-answer-list { display:flex; flex-direction:column; gap:8px; }
.cm-answer-row { display:flex; justify-content:space-between; align-items:baseline; gap:16px; padding:10px 14px; background:var(--cm-panel-2); border:1px solid var(--cm-line); border-radius:12px; }
.cm-answer-k { color:var(--cm-muted); font-weight:560; }
.cm-answer-v { color:var(--cm-ink); font-family:var(--cm-mono); font-size:0.95rem; text-align:right; }
.cm-section-title { margin:30px 0 14px 2px; color:var(--cm-ink); font-size:1.32rem; font-weight:640; letter-spacing:-0.022em; }
.cm-sim-panel { background:var(--cm-panel); border:1px solid var(--cm-line); border-radius:var(--cm-radius-lg); padding:24px 26px; box-shadow:var(--cm-shadow); }
.cm-netlist { background:var(--cm-panel-2); border:1px solid var(--cm-line); border-radius:14px; padding:18px 20px; font-family:var(--cm-mono); font-size:0.88rem; color:var(--cm-ink); white-space:pre-wrap; overflow-x:auto; }
.cm-error-pill { background:var(--cm-red-soft); color:var(--cm-red); border:1px solid color-mix(in srgb,var(--cm-red) 24%,transparent); border-radius:980px; padding:4px 12px; font-size:0.82rem; font-weight:560; }
@keyframes cmRise { from{opacity:0;transform:translateY(8px)} to{opacity:1;transform:none} }
.cm-answer,.cm-diagram,.cm-explanation { animation:cmRise .45s cubic-bezier(.22,1,.36,1) both; }
.cm-card--empty { background:var(--cm-panel-2); box-shadow:none; }
@media (prefers-reduced-motion:reduce) { .cm-answer,.cm-diagram,.cm-explanation { animation:none; } }
@media (max-width:760px) { .cm-metrics,.cm-grid { grid-template-columns:1fr; } .cm-hero h1 { font-size:2.3rem; } .cm-hero { padding:34px 26px; } .cm-metrics { grid-template-columns:repeat(2,1fr); } }
"""

# --------------------------------------------------------------------------- #
# Resource loading
# --------------------------------------------------------------------------- #

def _build_parser(canonical_entries):
    problem_types = sorted({e.canonical_problem_type for e in canonical_entries if e.canonical_problem_type})
    topologies = sorted({e.canonical_topology_family for e in canonical_entries if e.canonical_topology_family})
    tasks = sorted({t for e in canonical_entries for t in e.canonical_tasks if t})
    subskills = sorted({s for e in canonical_entries for s in e.canonical_subskills if s})
    prior_maps = build_canonical_prior_maps(canonical_entries)
    return CanonicalRuleBasedParser(ontology=CanonicalLabelOntology(
        problem_types=problem_types, topologies=topologies, tasks=tasks, subskills=subskills,
        tasks_by_problem_type=prior_maps["tasks_by_problem_type"],
        tasks_by_topology=prior_maps["tasks_by_topology"],
        subskills_by_problem_type=prior_maps["subskills_by_problem_type"],
        subskills_by_topology=prior_maps["subskills_by_topology"],
    ))


@lru_cache(maxsize=1)
def load_resources() -> dict:
    canonical_entries = read_canonical_jsonl(ROOT / "data/benchmark/gold_questions_canonical.jsonl")
    parser = _build_parser(canonical_entries)
    retrieval_chunks = read_jsonl(ROOT / "data/retrieval/retrieval_chunks.jsonl")
    retriever = SemanticChunkRetriever(retrieval_chunks, model_name=EMBEDDING_MODEL)
    selector_rows = [
        {"text": retriever.augment_text(e.description, top_k=3), "label": label_for_canonical_topology(e.canonical_topology_family)}
        for e in canonical_entries
    ]
    selector = train_selector([r["text"] for r in selector_rows], [r["label"] for r in selector_rows])
    examples = [e.description for e in canonical_entries if e.canonical_topology_family in SUPPORTED_FAMILIES][:6]
    return {
        "parser": parser,
        "retriever": retriever,
        "selector": selector,
        "builder": SymbolicTemplateBuilder(),
        "assembler": EquationAssembler(),
        "solver": SymbolicEquationSolver(),
        "examples": examples,
        "pipeline": FullAnalysisPipeline(),
    }


# --------------------------------------------------------------------------- #
# HTML renderers
# --------------------------------------------------------------------------- #

def _pretty(label: str) -> str:
    return label.replace("_", " ").strip().title()


def _supports_override(prediction, learned_family: str) -> bool:
    return prediction.canonical_topology_family not in SUPPORTED_FAMILIES and learned_family in REVERSE_TEMPLATE_FAMILY_MAP


def _build_answer_html(fa_result, explanation, numeric) -> str:
    """Build the top answer card merging simulation and symbolic results."""
    headline = fa_result.headline or (explanation.headline if explanation else "Analysis complete")
    _topo_names = {
        "cs_amp": "Common-Source NMOS", "ce_amp": "Common-Emitter NPN",
        "cg_amp": "Common-Gate", "follower_mos": "Source Follower",
        "diff_pair": "Differential Pair", "rc_lp": "RC Low-Pass Filter",
        "rc_hp": "RC High-Pass Filter", "rl_lp": "RL Filter", "rlc_bp": "RLC Resonant",
        "op_inv": "Inverting Op-Amp", "op_noninv": "Non-Inverting Op-Amp",
        "divider": "Voltage Divider", "current_mirror": "Current Mirror",
        "cascode": "Cascode Amplifier", "cmos_inv": "CMOS Inverter",
        "thevenin": "Thévenin Equivalent",
    }
    badge_text = _topo_names.get(fa_result.topology, "") or (
        explanation.family.replace("_", " ").title() if explanation else "Circuit"
    )

    # Answer rows from simulation take priority; fall back to symbolic
    rows_html = ""
    if fa_result.answer_rows:
        rows_html = "".join(
            f"<div class='cm-answer-row'><span class='cm-answer-k'>{escape(r['label'])}</span>"
            f"<span class='cm-answer-v'>{escape(r['value'])}</span></div>"
            for r in fa_result.answer_rows[:12]
        )
    elif explanation and explanation.final_answers:
        for ans in explanation.final_answers[:8]:
            v = ans.get("numeric_value") or ans.get("grounded_expression") or ans.get("symbolic_expression") or ""
            rows_html += (
                f"<div class='cm-answer-row'><span class='cm-answer-k'>{escape(_pretty(ans.get('target', '')))}</span>"
                f"<span class='cm-answer-v'>{escape(v)}</span></div>"
            )
    if not rows_html:
        rows_html = "<p class='cm-note'>Add device values (gm, RD, C, L …) for numeric results.</p>"

    errors_html = ""
    if fa_result.errors:
        errors_html = "".join(f"<span class='cm-error-pill'>{escape(e)}</span> " for e in fa_result.errors[:3])
        errors_html = f"<div style='margin-top:12px'>{errors_html}</div>"

    return f"""
    <div class="cm-answer">
      <div class="cm-answer-badge">{escape(badge_text)}</div>
      <h3 class="cm-answer-head">{escape(headline)}</h3>
      <div class="cm-answer-list">{rows_html}</div>
      {errors_html}
    </div>
    """


def _build_circuit_html(fa_result, diagrams) -> str:
    """Build the circuit & model panel — schematic + simulation plots."""
    parts: list[str] = []

    # Schematic: prefer pre-built family diagram, fall back to netlist SVG
    schematic_svg = ""
    model_svg = ""
    if diagrams:
        schematic_svg = diagrams.get("schematic_svg", "")
        model_svg = diagrams.get("model_svg", "")

    if not schematic_svg and fa_result.schematic_svg:
        schematic_svg = fa_result.schematic_svg

    title = (diagrams.get("title", "Circuit") if diagrams else
             fa_result.topology.replace("_", " ").title())
    caption = diagrams.get("caption", "") if diagrams else ""

    if schematic_svg:
        schematic_block = f"<div class='cm-diagram'>{schematic_svg}</div>"
    else:
        schematic_block = "<div class='cm-card cm-card--empty'><p class='cm-note'>Schematic generated from netlist.</p></div>"

    if model_svg:
        model_block = f"<div class='cm-diagram'>{model_svg}</div>"
        parts.append(f"""
        <div class="cm-summary">
          <h3>{escape(title)}</h3>
          <p class="cm-note">{escape(caption)}</p>
          <div class="cm-grid">
            <div class="cm-card"><h4>Circuit schematic</h4>{schematic_block}</div>
            <div class="cm-card"><h4>Small-signal model</h4>{model_block}</div>
          </div>
        </div>
        """)
    else:
        parts.append(f"""
        <div class="cm-summary">
          <h3>{escape(title)}</h3>
          <p class="cm-note">{escape(caption)}</p>
          {schematic_block}
        </div>
        """)

    # Simulation plots
    if fa_result.simulation_html:
        parts.append(f"""
        <div class="cm-summary" style="margin-top:20px">
          <h3>SPICE-Level Simulation Results</h3>
          <div class="cm-sim-panel">{fa_result.simulation_html}</div>
        </div>
        """)

    return "\n".join(parts) if parts else "<div class='cm-card cm-card--empty'><p class='cm-note'>No circuit to display.</p></div>"


def _build_explanation_md(fa_result, explanation) -> str:
    """Combine symbolic explanation with physics markdown."""
    parts: list[str] = []
    if explanation:
        parts.append(explanation.to_markdown())
    if fa_result.physics_markdown:
        parts.append("\n---\n")
        parts.append("## Physics Deep Dive\n")
        parts.append(fa_result.physics_markdown)
    return "\n".join(parts).strip() if parts else "## Solution\n\nRun an analysis to see results here."


def _build_physics_html(fa_result) -> str:
    """Dedicated physics panel."""
    if fa_result.physics_html:
        return fa_result.physics_html
    return "<div class='cm-card cm-card--empty'><p class='cm-note'>Physics explanation will appear here after analysis.</p></div>"


def _build_netlist_html(fa_result) -> str:
    """SPICE netlist + operating point annotations."""
    spice = fa_result.netlist_spice or "* No netlist generated"
    # Annotate with OP data if available
    op_lines: list[str] = []
    if fa_result.bundle and fa_result.bundle.dc and fa_result.bundle.dc.operating_points:
        op_lines.append("* ─── Operating Point ───────────────────────")
        for dev, op in fa_result.bundle.dc.operating_points.items():
            op_lines.append(f"* {dev}: region={op.get('region','?')}, "
                            f"ID={_sci(op.get('ID', op.get('IC', 0)))}, "
                            f"gm={_sci(op.get('gm', 0))}, "
                            f"ro={_sci(op.get('ro', 0))} Ω")
        if fa_result.bundle.dc.node_voltages:
            op_lines.append("* ─── DC Node Voltages ──────────────────────")
            for node, v in sorted(fa_result.bundle.dc.node_voltages.items()):
                op_lines.append(f"* V({node}) = {v:.6g} V")

    annotated = spice + ("\n\n" + "\n".join(op_lines) if op_lines else "")

    return f"""
    <div class="cm-summary">
      <h3>Generated SPICE Netlist</h3>
      <p class="cm-note">Auto-extracted from your question. Paste into LTspice / ngspice / Xyce to run your own simulation.</p>
      <div class="cm-netlist">{escape(annotated)}</div>
    </div>
    """


def _build_hits_html(hits) -> str:
    if not hits:
        return "<p class='cm-note'>No retrieval hits.</p>"
    cards = []
    for hit in hits:
        preview = escape(" ".join(hit.text.split())[:420])
        cards.append(
            f"<div class='cm-hit'><div class='cm-hit-head'><div class='cm-hit-topic'>{escape(hit.topic_hint)}</div>"
            f"<div class='cm-hit-score'>score {hit.score:.3f}</div></div>"
            f"<div class='cm-hit-meta'>{escape(hit.source_file)} | pages {hit.page_start}–{hit.page_end}</div>"
            f"<div class='cm-note'>{preview}…</div></div>"
        )
    return "".join(cards)


def _sci(v: float) -> str:
    if v == 0:
        return "0"
    for scale, pre in ((1e-3, "m"), (1e-6, "μ"), (1e-9, "n"), (1e-12, "p"), (1.0, ""), (1e3, "k"), (1e6, "M")):
        if abs(v) >= scale:
            return f"{v/scale:.4g}{pre}"
    return f"{v:.4g}"


# --------------------------------------------------------------------------- #
# Placeholders
# --------------------------------------------------------------------------- #
_ANS_PLACEHOLDER = (
    "<div class='cm-answer cm-answer--empty'><h3 class='cm-answer-head'>Ask a circuit question</h3>"
    "<p class='cm-note'>Type a question below — CircuitModeler will simulate it, draw it, "
    "explain the physics, and walk you through every calculation.</p></div>"
)
_CIRCUIT_PLACEHOLDER = "<div class='cm-card cm-card--empty'><p class='cm-note'>The circuit schematic and simulation plots appear here.</p></div>"
_EXPLANATION_PLACEHOLDER = "## Solution\n\nYour step-by-step explanation and physics deep dive appear here."
_PHYSICS_PLACEHOLDER = "<div class='cm-card cm-card--empty'><p class='cm-note'>Device physics, approximation hierarchy, and derivations appear here.</p></div>"
_NETLIST_PLACEHOLDER = "<div class='cm-card cm-card--empty'><p class='cm-note'>The auto-generated SPICE netlist with operating-point annotations appears here.</p></div>"
_SOURCES_PLACEHOLDER = "<p class='cm-note'>Textbook excerpts appear here.</p>"


# --------------------------------------------------------------------------- #
# Main callback
# --------------------------------------------------------------------------- #

def analyze_question(question_text: str, physics_level: str = "Senior (EE)", top_k: int = 3):
    question_text = (question_text or "").strip()
    if not question_text:
        return (_ANS_PLACEHOLDER, _CIRCUIT_PLACEHOLDER, _EXPLANATION_PLACEHOLDER,
                _PHYSICS_PLACEHOLDER, _NETLIST_PLACEHOLDER, _SOURCES_PLACEHOLDER,
                {"message": "Ask a question to begin."})
    try:
        res = load_resources()
        pipeline: FullAnalysisPipeline = res["pipeline"]

        # ── A: Full simulation + physics pipeline ──
        fa_result = pipeline.run(question_text)

        # ── B: Existing symbolic pipeline (retrieval + routing + symbolic) ──
        gold_entry = GoldBenchmarkEntry(
            id="demo_input", source_problem_label="demo_input", reference_device_data_ids=[],
            problem_type="demo_problem", topology="demo_topology", description=question_text,
            tasks=[], solve_subparts_needed=[], clean_question_text=question_text,
            circuit_description="", analysis_type=["unknown"], requested_outputs=[],
            required_symbolic_elements=[], assumptions=[],
        )
        canonical_entry = CanonicalBenchmarkEntry(
            id="demo_input", source_problem_label="demo_input", reference_device_data_ids=[],
            description=question_text, original_problem_type="demo_problem",
            original_topology="demo_topology", original_tasks=[], original_subskills=[],
            canonical_problem_type="bias_analysis", canonical_topology_family="generic_device_case",
            canonical_tasks=[], canonical_subskills=[],
        )

        prediction = res["parser"].predict(canonical_entry)
        hits = res["retriever"].retrieve(question_text, top_k=top_k)
        augmented_text = res["retriever"].augment_text(question_text, top_k=top_k)

        sel_arts = res["selector"]
        pipeline_clf = sel_arts.pipeline
        clf = pipeline_clf.named_steps["clf"]
        probs = pipeline_clf.predict_proba([augmented_text])[0]
        routing_scores = sorted(
            [{"label": c, "probability": float(p)} for c, p in zip(clf.classes_, probs)],
            key=lambda x: x["probability"], reverse=True,
        )
        learned_family = routing_scores[0]["label"] if routing_scores else "unsupported"

        numeric = solve_numeric(question_text)
        if numeric is None:
            llm_solver = make_llm_solver_from_env()
            if llm_solver:
                numeric = llm_solver.solve(question_text, context_chunks=hits)

        symbolic_prediction = prediction
        if numeric and numeric.family in _NUMERIC_TOPOLOGY:
            symbolic_prediction = prediction.model_copy(update={"canonical_topology_family": _NUMERIC_TOPOLOGY[numeric.family]})
        elif _supports_override(prediction, learned_family):
            symbolic_prediction = prediction.model_copy(update={"canonical_topology_family": REVERSE_TEMPLATE_FAMILY_MAP[learned_family]})

        spec = res["builder"].build(BenchmarkBundle(gold=gold_entry, canonical=canonical_entry), symbolic_prediction)
        assembly = res["assembler"].assemble(spec, source_text=gold_entry.parser_text())
        solve_result = res["solver"].solve(assembly, known_parameters=gold_entry.known_parameters)

        diagrams = get_diagrams(numeric.family if numeric else spec.prototype_family)
        explanation = build_explanation(
            question=question_text, prediction=prediction, routing_scores=routing_scores,
            learned_family=learned_family, override_used=_supports_override(prediction, learned_family),
            hits=hits, spec=spec, assembly=assembly, solve_result=solve_result,
            diagrams=diagrams, numeric=numeric,
        )
        llm_explainer = make_llm_explainer_from_env()
        if llm_explainer:
            explanation = llm_explainer.refine(explanation)

        # ── Merge and build UI outputs ──
        answer_html = _build_answer_html(fa_result, explanation, numeric)
        circuit_html = _build_circuit_html(fa_result, diagrams)
        explanation_md = _build_explanation_md(fa_result, explanation)
        physics_html = _build_physics_html(fa_result)
        netlist_html = _build_netlist_html(fa_result)
        hits_html = _build_hits_html(hits)

        details = {
            "simulation": {
                "topology": fa_result.topology,
                "params_extracted": fa_result.params,
                "has_dc": fa_result.bundle.dc is not None if fa_result.bundle else False,
                "has_ac": fa_result.bundle.ac is not None if fa_result.bundle else False,
                "has_transient": fa_result.bundle.transient is not None if fa_result.bundle else False,
                "errors": fa_result.errors,
            },
            "symbolic": {
                "problem_type": prediction.canonical_problem_type,
                "topology_family": prediction.canonical_topology_family,
                "learned_family": learned_family,
                "support_status": spec.support_status,
                "routing_scores": routing_scores[:5],
            },
        }
        return (answer_html, circuit_html, explanation_md,
                physics_html, netlist_html, hits_html, details, fa_result)

    except Exception as exc:
        traceback.print_exc()
        msg = escape(str(exc) or "Unknown error")
        err_answer = f"<div class='cm-answer'><h3 class='cm-answer-head'>Analysis failed</h3><p class='cm-note'>{msg}</p></div>"
        return (err_answer, _CIRCUIT_PLACEHOLDER, f"**Error:** {exc}",
                _PHYSICS_PLACEHOLDER, _NETLIST_PLACEHOLDER, _SOURCES_PLACEHOLDER,
                {"error": str(exc), "traceback": traceback.format_exc()}, None)


def clear_outputs():
    return ("", _ANS_PLACEHOLDER, _CIRCUIT_PLACEHOLDER, _EXPLANATION_PLACEHOLDER,
            _PHYSICS_PLACEHOLDER, _NETLIST_PLACEHOLDER, _SOURCES_PLACEHOLDER,
            {"message": "Ask a question to begin."}, None)


# --------------------------------------------------------------------------- #
# SPICE direct input callback
# --------------------------------------------------------------------------- #

_SPICE_PLACEHOLDER = """* Paste a SPICE netlist here and click Simulate.
*
* Example — Common-source amplifier:
* .TITLE CS Amp (small-signal)
* VIN vin 0 DC 0 AC 1
* VVDD vdd 0 DC 3.3
* RD vdd vout 10k
* GMOS vout 0 vin 0 2m
* RO vout 0 100k
* .END"""


def generate_report(fa_result) -> str | None:
    """Bundle all analysis results into a self-contained HTML file; return path."""
    import tempfile
    from html import escape as _esc

    if fa_result is None or not getattr(fa_result, "success", False):
        return None

    bundle = fa_result.bundle
    sim_html = getattr(fa_result, "simulation_html", "")
    schematic_svg = getattr(fa_result, "schematic_svg", "")
    netlist_spice = getattr(fa_result, "netlist_spice", "")
    physics_md = getattr(fa_result, "physics_markdown", "")
    topo = getattr(fa_result, "topology", "unknown")
    params = getattr(fa_result, "params", {})

    # Answer table
    answer_rows = getattr(fa_result, "answer_rows", [])
    rows_html = "".join(
        f"<tr><td style='padding:5px 14px;color:#6e6e73'>{_esc(r['label'])}</td>"
        f"<td style='padding:5px 14px;font-family:monospace'>{_esc(r['value'])}</td></tr>"
        for r in answer_rows
    )

    # Pz summary
    pz_lines = ""
    if bundle and getattr(bundle, "pz", None):
        pz_lines = "<br>".join(_esc(l) for l in bundle.pz.summary_lines())

    # Distortion summary
    dist_lines = ""
    if bundle and getattr(bundle, "distortion", None):
        dist_lines = "<br>".join(_esc(l) for l in bundle.distortion.summary_lines())

    body = f"""
    <h2>{_esc(topo.replace('_',' ').title())} — Analysis Report</h2>
    <p style='color:#6e6e73'>Generated by CircuitModeler (MNA SPICE-level simulation)</p>
    <h3>Schematic</h3>
    <div style='max-width:600px;margin:0 auto'>{schematic_svg}</div>
    <h3>Key Results</h3>
    <table style='border-collapse:collapse;width:100%;max-width:600px'>
      <thead><tr><th style='text-align:left;padding:5px 14px;border-bottom:1px solid #ccc'>Quantity</th>
      <th style='padding:5px 14px;border-bottom:1px solid #ccc'>Value</th></tr></thead>
      <tbody>{rows_html}</tbody>
    </table>
    {"<h3>Pole-Zero Summary</h3><p style='font-family:monospace;font-size:0.9em'>" + pz_lines + "</p>" if pz_lines else ""}
    {"<h3>Distortion Metrics</h3><p style='font-family:monospace;font-size:0.9em'>" + dist_lines + "</p>" if dist_lines else ""}
    <h3>Simulation Plots</h3>
    {sim_html}
    <h3>SPICE Netlist</h3>
    <pre style='background:#f5f5f7;padding:16px;border-radius:8px;font-size:0.88em;overflow-x:auto'>{_esc(netlist_spice)}</pre>
    """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><title>CircuitModeler Report — {_esc(topo)}</title>
<style>
  body {{ font-family: -apple-system, Helvetica, Arial, sans-serif; max-width: 1100px;
         margin: 0 auto; padding: 32px 24px; color: #1d1d1f; background: #f5f5f7; }}
  h2 {{ font-size: 1.9rem; font-weight: 640; letter-spacing: -0.03em; }}
  h3 {{ font-size: 1.15rem; font-weight: 600; margin: 28px 0 10px; border-bottom: 1px solid #ddd; padding-bottom: 6px; }}
  table {{ margin: 0 0 20px; }}
  img {{ max-width: 100%; border-radius: 10px; margin: 12px 0; display: block; }}
</style>
</head>
<body>{body}</body>
</html>"""

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".html",
                                      prefix="circuitmodeler_report_", mode="w", encoding="utf-8")
    tmp.write(html)
    tmp.close()
    return tmp.name


def simulate_spice(netlist_text: str, output_node_text: str = "vout") -> tuple:
    """Simulate the documented flat SPICE subset with explicit diagnostics."""
    from src.simulation.netlist import (
        NetlistParseError,
        UnsupportedNetlistError,
        parse_spice,
    )
    from src.simulation.mna import MNASolver
    from src.simulation.noise import NoiseAnalyzer
    from src.simulation.plots import SimulationPlotter
    from src.simulation.results import SimulationBundle
    import numpy as np

    netlist_text = (netlist_text or "").strip()
    if not netlist_text or netlist_text.startswith("* Paste"):
        return ("<p class='cm-note'>Paste a SPICE netlist above and click Simulate.</p>",
                "<p class='cm-note'>Results appear here.</p>",
                {"status": "idle"})

    errors: list[str] = []
    try:
        nl = parse_spice(netlist_text)
        element_types = {element.element_type for element in nl.elements}
        has_tr = any(
            element.transient_spec
            for element in nl.elements
            if element.element_type in ('V', 'I')
        )
        if nl.has_nonlinear() and 'E' in element_types:
            raise UnsupportedNetlistError(
                "combined nonlinear-device and VCVS DC stamping is not implemented",
                code="unsupported_analysis_combination",
            )
        if has_tr:
            unsupported_transient = element_types & {'E', 'M', 'Q', 'D'}
            if unsupported_transient:
                raise UnsupportedNetlistError(
                    "transient analysis currently supports R, C, L, V, I, and G only; "
                    "unsupported transient elements: "
                    + ", ".join(sorted(unsupported_transient)),
                    code="unsupported_transient_element",
                )
        nodes = nl.node_names()
        out_node = output_node_text.strip() or "vout"
        if out_node not in nodes:
            # Auto-detect
            skip = {"vdd","vcc","vee","vss","vin","vinn","vinp","vsrc","vbias"}
            cands = [n for n in nodes if n.lower() not in skip]
            out_node = cands[-1] if cands else (nodes[-1] if nodes else "vout")

        solver = MNASolver(nl)
        bundle = SimulationBundle(netlist_spice=netlist_text, topology="spice_direct")

        # DC. The current core does not yet stamp an ideal inductor as a short, so do
        # not present its existing open-circuit approximation as a valid operating point.
        if 'L' in element_types:
            errors.append("DC skipped: ideal-inductor DC short stamping is not implemented")
        else:
            try:
                bundle.dc = solver.solve_dc()
            except Exception as e:
                errors.append(f"DC failed: {e}")

        # Guess input node
        in_node = "vin"
        for elem in nl.elements:
            if elem.element_type == 'V' and elem.ac_value:
                in_node = elem.nodes[0]
                break

        # AC
        if nl.has_ac_source() or nl.has_reactive():
            try:
                freqs = list(np.logspace(1, 10, 200))
                bundle.ac = solver.solve_ac(
                    freqs, input_node=in_node, output_node=out_node,
                    dc_result=bundle.dc,
                )
            except Exception as e:
                errors.append(f"AC failed: {e}")

        # Transient (if SIN/PULSE sources present)
        if has_tr:
            try:
                t_stop = 5e-3
                for elem in nl.elements:
                    if elem.transient_spec and "SIN" in elem.transient_spec.upper():
                        import re
                        m = re.search(r'SIN\s*\(\s*[\d.e+-]+\s+[\d.e+-]+\s+([\d.e+-]+)', elem.transient_spec.upper())
                        if m:
                            freq = float(m.group(1))
                            t_stop = 5.0 / freq if freq > 0 else t_stop
                bundle.transient = solver.solve_transient(t_stop, output_node=out_node)
            except Exception as e:
                errors.append(f"Transient failed: {e}")

        # Noise
        if bundle.ac is not None:
            try:
                bundle.noise = NoiseAnalyzer(nl).analyze(bundle.ac, rsrc=50.0)
            except Exception as e:
                errors.append(f"Noise failed: {e}")

        plotter = SimulationPlotter()
        sim_html = plotter.full_simulation_html(bundle)

        # Build quick answer table
        rows = []
        if bundle.dc:
            for n, v in sorted(bundle.dc.node_voltages.items()):
                if n != "0":
                    rows.append({"k": f"V({n})", "v": f"{v:.5g} V"})
        if bundle.ac:
            mb = bundle.ac.midband_gain_db()
            f3 = bundle.ac.f3db()
            pm = bundle.ac.phase_margin()
            gm_db = bundle.ac.gain_margin_db()
            rows.append({"k": "Midband Gain", "v": f"{mb:.2f} dB"})
            if f3:
                rows.append({"k": "−3 dB Freq", "v": f"{f3:.4g} Hz"})
            if pm is not None:
                rows.append({"k": "Phase Margin", "v": f"{pm:.1f}°"})
            if gm_db is not None:
                rows.append({"k": "Gain Margin", "v": f"{gm_db:.1f} dB"})
        if bundle.noise:
            rows.append({"k": "Noise Figure", "v": f"{bundle.noise.noise_figure_db:.2f} dB"})
            rows.append({"k": "Input Noise (1kHz)", "v": f"{bundle.noise.spot_noise_nv(1e3):.2g} nV/√Hz"})

        table_rows = "".join(f"<tr><td style='padding:3px 10px'>{r['k']}</td>"
                              f"<td style='text-align:right;padding:3px 10px;font-family:monospace'>{r['v']}</td></tr>"
                              for r in rows)
        table = (f"<table style='border-collapse:collapse;font-size:0.9rem;width:100%'>"
                 f"<thead><tr><th style='text-align:left;padding:4px 10px;border-bottom:1px solid #ccc'>Quantity</th>"
                 f"<th style='text-align:right;padding:4px 10px;border-bottom:1px solid #ccc'>Value</th></tr></thead>"
                 f"<tbody>{table_rows}</tbody></table>")

        answer = (f"<div class='cm-summary'><h3>SPICE Simulation Results</h3>"
                  f"<p class='cm-note'>Nodes: {', '.join(nodes)} | Output: {out_node}</p>"
                  f"{table}"
                  + (f"<p class='cm-note' style='color:#c0392b'>Warnings: {'; '.join(errors)}</p>" if errors else "")
                  + f"</div>")

        details = {
            "nodes": nodes, "output_node": out_node, "input_node": in_node,
            "has_dc": bundle.dc is not None, "has_ac": bundle.ac is not None,
            "has_transient": bundle.transient is not None,
            "has_noise": bundle.noise is not None,
            "errors": errors,
        }
        return (answer, sim_html, details)

    except (UnsupportedNetlistError, NetlistParseError) as exc:
        label = "Unsupported netlist" if isinstance(exc, UnsupportedNetlistError) else "Invalid netlist"
        details = exc.to_dict()
        return (
            f"<p class='cm-note' style='color:#c0392b'>{label}: {escape(str(exc))}</p>",
            "",
            details,
        )
    except Exception as exc:
        traceback.print_exc()
        return (f"<p class='cm-note' style='color:#c0392b'>Simulation error: {escape(str(exc))}</p>",
                "", {"error": str(exc)})


# --------------------------------------------------------------------------- #
# Gradio UI
# --------------------------------------------------------------------------- #

def build_demo() -> gr.Blocks:
    res = load_resources()
    examples = [[e] for e in res["examples"]]

    with gr.Blocks(title="CircuitModeler", elem_id="cm-shell") as demo:

        # ── Hero ──
        gr.HTML("""
        <section class="cm-hero">
          <p class="cm-eyebrow">Microelectronics · SPICE Simulation · PhD-Level Physics</p>
          <h1>CircuitModeler</h1>
          <p>Describe a supported microelectronics topology. Get template-grounded
             equations, educational MNA results, schematics, plots, and a physics
             walk-through with explicit diagnostics outside the supported scope.</p>
          <div class="cm-metrics">
            <div class="cm-metric-card"><div class="cm-metric-label">Symbolic templates</div><div class="cm-metric-value">11</div></div>
            <div class="cm-metric-card"><div class="cm-metric-label">Simulation</div><div class="cm-metric-value">MNA</div></div>
            <div class="cm-metric-card"><div class="cm-metric-label">Analyses</div><div class="cm-metric-value">16</div></div>
            <div class="cm-metric-card"><div class="cm-metric-label">Monte Carlo</div><div class="cm-metric-value">150×</div></div>
            <div class="cm-metric-card"><div class="cm-metric-label">Physics</div><div class="cm-metric-value">PhD</div></div>
            <div class="cm-metric-card"><div class="cm-metric-label">Temp Range</div><div class="cm-metric-value">−40…+125°C</div></div>
          </div>
        </section>
        """)

        # ── Ask box ──
        with gr.Group(elem_classes=["cm-ask"]):
            question = gr.Textbox(
                label="Describe your circuit or paste a problem",
                placeholder=(
                    "e.g.  A common-source NMOS amp with gm = 2 mA/V, RD = 10 kΩ, ro = 100 kΩ. Find gain, R_out, and bandwidth.\n"
                    "e.g.  RC low-pass filter, R = 1kΩ, C = 100nF. Find f_c and plot the Bode response.\n"
                    "e.g.  Differential pair with IBIAS = 2mA, RD = 5kΩ. Find differential gain and CMRR.\n"
                    "e.g.  RLC series resonant circuit R=100Ω, L=1mH, C=1μF. Find f₀, Q, and bandwidth."
                ),
                lines=4, max_lines=14, autofocus=True,
            )
            with gr.Row():
                physics_level = gr.Dropdown(
                    choices=["Freshman (Circuits 101)", "Sophomore (EE Core)", "Senior (EE)",
                             "Graduate (MS/PhD)", "Full Physics (Quantum + Semiconductor)"],
                    value="Graduate (MS/PhD)",
                    label="Physics depth",
                    scale=1,
                )
                analyze_btn = gr.Button("Simulate & Analyze", variant="primary", size="lg", scale=2)
                clear_btn = gr.Button("Clear", variant="secondary", size="lg", scale=1)
            with gr.Accordion("Try an example", open=False):
                gr.Examples(examples=examples, inputs=[question], label="")

        # ── Answer card ──
        answer_html = gr.HTML(_ANS_PLACEHOLDER)
        _fa_state = gr.State(value=None)  # stores last FullAnalysisResult for report download

        # ── Main tabbed output ──
        gr.HTML("<div class='cm-section-title'>Analysis Results</div>")
        with gr.Tabs():
            with gr.Tab("Circuit & Simulation"):
                circuit_html = gr.HTML(_CIRCUIT_PLACEHOLDER)

            with gr.Tab("Step-by-Step Solution"):
                explanation_md = gr.Markdown(
                    _EXPLANATION_PLACEHOLDER, elem_classes=["cm-explanation"]
                )

            with gr.Tab("Physics Deep Dive"):
                physics_html = gr.HTML(_PHYSICS_PLACEHOLDER)

            with gr.Tab("SPICE Netlist"):
                netlist_html = gr.HTML(_NETLIST_PLACEHOLDER)

            with gr.Tab("Sources & Details"):
                with gr.Accordion("Textbook retrieval", open=True):
                    hits_html = gr.HTML(_SOURCES_PLACEHOLDER)
                with gr.Accordion("Technical details (parse · routing · simulation)", open=False):
                    details_json = gr.JSON(value={"message": "Run an analysis first."}, show_label=False)
                gr.HTML("<div style='margin-top:16px'><b>Download full analysis report</b> — "
                        "self-contained HTML with all plots, netlists, and metrics:</div>")
                with gr.Row():
                    report_btn = gr.Button("Generate Report", variant="secondary", size="sm", scale=1)
                    report_file = gr.File(label="Report", scale=2, visible=True)

            with gr.Tab("⚡ SPICE Direct"):
                gr.HTML("""<div class='cm-summary'>
                  <h3>SPICE Netlist Simulator</h3>
                  <p class='cm-note'>Paste a flat netlist in CircuitModeler's documented SPICE subset.
                  Supported analyses depend on element type; unsupported directives, elements, and
                  analysis combinations return explicit diagnostics instead of being ignored.</p>
                </div>""")
                with gr.Row():
                    spice_input = gr.Textbox(
                        value=_SPICE_PLACEHOLDER,
                        label="SPICE Netlist",
                        lines=18,
                        scale=3,
                        elem_classes=["cm-mono-input"],
                    )
                    with gr.Column(scale=1):
                        spice_out_node = gr.Textbox(label="Output node", value="vout",
                                                    placeholder="e.g. vout, voutp, vmid")
                        spice_btn = gr.Button("Simulate Netlist", variant="primary", size="lg")
                        gr.HTML("""<div style='font-size:0.82rem;color:var(--cm-muted);margin-top:8px'>
                          <b>Supported elements:</b><br>
                          R, C, L — passive<br>
                          V, I — independent sources<br>
                          G — VCCS (transconductance)<br>
                          E — VCVS (op-amp model)<br>
                          M — simplified MOSFET DC + small-signal AC<br>
                          Q — simplified BJT DC + small-signal AC<br>
                          <i>M/Q/E transient and diode elements are not supported.</i><br><br>
                          <b>Source specs:</b><br>
                          V1 n+ n- DC 1 AC 1<br>
                          V1 n+ n- SIN(0 0.1 1k)<br>
                          V1 n+ n- PULSE(0 1 0 1n 1n 500n 1u)
                        </div>""")
                spice_answer = gr.HTML("<p class='cm-note'>Paste a netlist and click Simulate.</p>")
                spice_sim_html = gr.HTML("")
                spice_details = gr.JSON(value={}, show_label=False)

                spice_btn.click(
                    fn=simulate_spice,
                    inputs=[spice_input, spice_out_node],
                    outputs=[spice_answer, spice_sim_html, spice_details],
                    show_progress="minimal",
                )

        outputs = [answer_html, circuit_html, explanation_md,
                   physics_html, netlist_html, hits_html, details_json, _fa_state]

        analyze_btn.click(
            fn=analyze_question,
            inputs=[question, physics_level],
            outputs=outputs,
            show_progress="minimal",
        )
        question.submit(
            fn=analyze_question,
            inputs=[question, physics_level],
            outputs=outputs,
            show_progress="minimal",
        )
        clear_btn.click(fn=clear_outputs, inputs=None, outputs=[question] + outputs)

        report_btn.click(
            fn=generate_report,
            inputs=[_fa_state],
            outputs=[report_file],
            show_progress="minimal",
        )

    return demo


if __name__ == "__main__":
    root_path = os.environ.get("GRADIO_ROOT_PATH")
    build_demo().launch(
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True,
        css=CUSTOM_CSS,
        theme=gr.themes.Base(),
        root_path=root_path,
    )

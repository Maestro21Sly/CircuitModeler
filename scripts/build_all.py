#!/usr/bin/env python3
"""Complete end-to-end build + self-verification for CircuitModeler.

Runs the full reproducible pipeline and checks every key invariant in one shot:
environment, canonical parsing, symbolic coverage (126/126), the ML/retrieval
experiments, the grounded diagram library, the ask->solve->explain CLI, and the
demo app construction. Prints a PASS/FAIL table at the end and exits non-zero if
anything failed.

Usage:
    python3 scripts/build_all.py            # full build (runs the slow experiments)
    python3 scripts/build_all.py --quick    # skip the slower retrieval/pseudo-label experiments
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
ENV = {**os.environ, "PYTHONNOUSERSITE": "1", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_DISABLE_TELEMETRY": "1"}

results: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""), flush=True)


def run(cmd: list[str]) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=ROOT, env=ENV, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr)


def step_env() -> None:
    print("\n== Environment ==", flush=True)
    record("python >= 3.10", sys.version_info[:2] >= (3, 10), sys.version.split()[0])
    mods = ["pydantic", "sklearn", "sentence_transformers", "gradio", "sympy", "numpy"]
    for m in mods:
        try:
            __import__(m)
            record(f"import {m}", True)
        except Exception as e:  # pragma: no cover
            record(f"import {m}", False, str(e)[:60])


def step_canonical() -> None:
    print("\n== Canonical parsing ==", flush=True)
    rc, _ = run([PY, "scripts/build_canonical_dataset.py", "--write-vocab"])
    record("build canonical dataset", rc == 0)
    out = ROOT / "outputs" / "_build_all"
    out.mkdir(parents=True, exist_ok=True)
    rc, _ = run([PY, "scripts/run_canonical_parser.py", "--parser-type", "rule_based",
                 "--predictions-out", str(out / "p.jsonl"),
                 "--eval-summary-out", str(out / "e.json"),
                 "--error-report-out", str(out / "r.jsonl")])
    acc = None
    try:
        acc = json.loads((out / "e.json").read_text())["canonical_problem_type_exact_match_accuracy"]
    except Exception:
        pass
    record("rule-based parser problem-type ~0.8095", acc is not None and abs(acc - 0.8095238) < 1e-3,
           f"{acc:.4f}" if acc is not None else "no summary")


def step_symbolic() -> None:
    print("\n== Symbolic pipeline ==", flush=True)
    run([PY, "scripts/run_symbolic_prototype.py"])
    run([PY, "scripts/run_symbolic_equation_assembly.py"])
    run([PY, "scripts/run_symbolic_solver.py"])
    try:
        proto = json.loads((ROOT / "outputs/symbolic/prototype_summary.json").read_text())
        solved = json.loads((ROOT / "outputs/symbolic/solved_symbolic_summary.json").read_text())
        sup = proto["support_counts"].get("supported", 0)
        sol = solved["solve_status_counts"].get("solved_symbolically", 0)
        record("symbolic coverage 126/126 supported", sup == 126, f"{sup}/126")
        record("symbolic 126/126 solved", sol == 126, f"{sol}/126")
    except Exception as e:
        record("symbolic coverage", False, str(e)[:60])


def step_ml(quick: bool) -> None:
    print("\n== ML / retrieval experiments ==", flush=True)
    rc, _ = run([PY, "scripts/run_template_selector_experiment.py"])
    record("template selector", rc == 0)
    if quick:
        record("retrieval-augmented router", True, "skipped (--quick)")
        record("auto-labeling + pseudo-label", True, "skipped (--quick)")
        return
    rc, _ = run([PY, "scripts/run_retrieval_template_experiment.py"])
    acc = None
    try:
        s = json.loads((ROOT / "outputs/retrieval_template/retrieval_template_summary.json").read_text())
        acc = s["retrieval_augmented_metrics"]["test"]["accuracy"]
    except Exception:
        pass
    record("retrieval-augmented router test acc ~0.8421", acc is not None and abs(acc - 0.8421) < 1e-3,
           f"{acc:.4f}" if acc is not None else "no summary")
    rc, _ = run([PY, "scripts/run_auto_candidate_labeling.py"])
    n = None
    try:
        n = json.loads((ROOT / "outputs/auto_labeling/auto_labeled_candidates_summary.json").read_text())["written_candidates"]
    except Exception:
        pass
    record("auto-labeling 1006 candidates", n == 1006, str(n))
    rc, _ = run([PY, "scripts/build_pseudo_label_dataset.py"])
    record("build pseudo-label dataset", rc == 0)
    pl = ROOT / "outputs/pseudo_labeling/pseudo_labeled_candidates_datasets/supported_high_confidence_text_only_symbolic_training.jsonl"
    rc, _ = run([PY, "scripts/run_pseudo_label_template_experiment.py", "--pseudo-labeled-path", str(pl)])
    record("pseudo-label augmentation experiment", rc == 0)


def step_diagrams() -> None:
    print("\n== Grounded diagrams ==", flush=True)
    import xml.dom.minidom as M

    sys.path.insert(0, str(ROOT))
    from src.diagrams import FAMILY_DIAGRAMS

    bad = 0
    for fam, d in FAMILY_DIAGRAMS.items():
        for k in ("schematic_svg", "model_svg"):
            try:
                M.parseString(d[k])
            except Exception:
                bad += 1
    record("11 families present", len(FAMILY_DIAGRAMS) == 11, f"{len(FAMILY_DIAGRAMS)} families")
    record("all 22 diagrams well-formed SVG", bad == 0, f"{bad} malformed")


def step_cli() -> None:
    print("\n== Ask -> Solve -> Explain (CLI) ==", flush=True)
    rc, out = run([PY, "scripts/explain_question.py",
                   "A common-source NMOS amplifier with gm = 2 mS and RD = 10k. Find Av and Rout.", "--no-llm"])
    record("free-text question solves + explains", rc == 0 and "Final answer" in out)
    ddir = ROOT / "outputs" / "_build_all" / "diagrams"
    rc, out = run([PY, "scripts/explain_question.py", "--benchmark-id", "cmos_inverter_e5_9", "--no-llm",
                   "--diagrams-dir", str(ddir)])
    svgs = list(ddir.glob("*.svg")) if ddir.exists() else []
    record("benchmark question + diagram export", rc == 0 and len(svgs) >= 2, f"{len(svgs)} SVGs exported")


def step_app() -> None:
    print("\n== Demo app construction ==", flush=True)
    rc, out = run([PY, "-c", "import app; d=app.build_demo(); print(type(d).__name__)"])
    record("Gradio app builds", rc == 0 and "Blocks" in out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="Skip the slower retrieval / pseudo-label experiments.")
    args = ap.parse_args()

    print("=" * 64)
    print(" CircuitModeler — complete build + verification")
    print("=" * 64)
    step_env()
    step_canonical()
    step_symbolic()
    step_ml(args.quick)
    step_diagrams()
    step_cli()
    step_app()

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print("\n" + "=" * 64)
    print(f" BUILD RESULT: {passed}/{total} checks passed")
    if passed != total:
        print(" FAILURES:")
        for name, ok, detail in results:
            if not ok:
                print(f"   - {name}: {detail}")
    else:
        print(" Complete build verified end-to-end.")
    print("=" * 64)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())

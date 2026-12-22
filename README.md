# CircuitModeler

CircuitModeler takes a microelectronics question written in plain English, works out which type of circuit it describes, builds a symbolic model, and explains the solution step by step. Supported circuits also get numerical analysis with interactive plots.

I built it as a solo project. It began as my final project for CS 372 at Duke University. I have since expanded it with a numerical simulation engine and deeper circuit analysis.

## What it does

- **Reads the question** and identifies the problem type, circuit topology and tasks.
- **Chooses a circuit family** using a learned, retrieval-assisted router. There are 11 families, including common-source, common-emitter, differential pair, cascode, current mirror and CMOS inverter.
- **Builds symbolic equations** for small-signal and large-signal models.
- **Runs numerical analysis** with a custom Modified Nodal Analysis (MNA) engine, including DC, AC, transient, noise, pole-zero, S-parameter, distortion, temperature and Monte Carlo analysis.
- **Explains the result** with worked steps and matching circuit diagrams.

## How it works

    Question -> Parser -> Family router -> Symbolic model -> Explanation
                   |
                   +----> Circuit builder -> MNA analysis -> Plots and report

A language model is optional. Without one, CircuitModeler uses its rule-based, symbolic and numerical methods.

## Results

Parsers were compared on a 126-question benchmark. Problem type and topology are exact-match accuracy. Tasks and subskills are Jaccard similarity.

| Parser | Problem type | Topology | Tasks | Subskills |
|---|---|---|---|---|
| Rule-based | 0.810 | 0.762 | 0.399 | 0.607 |
| Qwen2.5 14B, few-shot | 0.619 | 0.849 | 0.399 | 0.368 |
| Qwen 7B, fine-tuned with LoRA | 0.802 | 0.841 | 0.414 | 0.499 |

The retrieval-assisted router reached 0.842 test accuracy and 0.816 macro F1. The rule-based parser remains the default because it is strongest on the detailed labels that the symbolic stage needs.

These scores measure parsing and routing, not whether final answers are correct. The original model runs are not included in this repository.

## Run it

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python app.py

Then open http://127.0.0.1:7860. The app listens on all network interfaces, so run it only on a network you trust.

To ask a question from the command line:

    python scripts/explain_question.py "A common-source NMOS amp with gm = 2 mS and RD = 10k. Find Av and Rout."

To run the tests:

    python -m pip install -r requirements-dev.txt
    python -m pytest tests -q

To use a language model, set `CM_LLM_BASE_URL`, `CM_LLM_MODEL` and `CM_LLM_API_KEY` to any OpenAI-compatible service. See [SETUP.md](SETUP.md).

## Data

The benchmark and retrieval data were derived from course and textbook material, so they are not included. Features that depend on them, such as benchmark questions and textbook citations, need that data to be supplied separately.

## Limitations

- Symbolic answers use a template for each circuit family. They are not a general circuit solver.
- The numerical engine is educational and has not been validated against SPICE.
- Nonlinear transient analysis and some standard SPICE elements are not supported.

## Project layout

| Path | Contents |
|---|---|
| `app.py` | Gradio web app |
| `src/` | Parsing, retrieval, symbolic, simulation and diagram code |
| `scripts/` | Command-line tools and experiments |
| `tests/` | Netlist and numerical checks |
| `docs/` | Technical report and label definitions |

## Credits

See [ATTRIBUTION.md](ATTRIBUTION.md) for sources, tools and references.

# Setup

## Install

    git clone https://github.com/Maestro21Sly/CircuitModeler.git
    cd CircuitModeler
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

## Run the app

    python app.py

Open http://127.0.0.1:7860. The app listens on all network interfaces, so run it only on a network you trust.

## Run the tests

    python -m pip install -r requirements-dev.txt
    python -m pytest tests -q

## Use a language model (optional)

CircuitModeler works without a language model. To add one, point it at any OpenAI-compatible service:

    export CM_LLM_BASE_URL=http://localhost:11434/v1
    export CM_LLM_MODEL=your-model-name
    export CM_LLM_API_KEY=your-key

To read circuit images, also set `CM_VLM_MODEL` to a model that accepts images. Keep keys in your shell or an ignored `.env.local` file, never in code.

## Data

Benchmark and retrieval data are not included because they were derived from course and textbook material. Features that need them expect the files under `data/`.

## Run experiments

With the benchmark data in place, create a run folder and evaluate the rule-based parser:

    RUN_DIR="$(python scripts/init_run_dir.py --label rule_based)"
    python scripts/run_canonical_parser.py --parser-type rule_based --run-dir "$RUN_DIR"
    python scripts/evaluate_canonical_parser.py --run-dir "$RUN_DIR"

To compare a local Hugging Face model, add `--parser-type llm --llm-provider huggingface --hf-model MODEL`.

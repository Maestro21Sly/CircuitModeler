# SETUP

## Purpose

This file describes how to reproduce the current CircuitModeler checkpoint locally or on a compute cluster.

**What is CircuitModeler?** This is an AI system that analyzes circuit design problems described in natural language, breaks them down into structured components (topology, components, connections), routes them to appropriate symbolic solvers, and generates working circuit solutions.

All commands below assume your working directory is:

```bash
/path/to/cs372_final_project/ML_final_project
```

Important:

- do not reuse a `.venv` copied from a different machine or operating system
- recreate the virtual environment separately on macOS and on the Linux cluster
- a cluster-created `.venv` will not run locally on macOS, and a local macOS `.venv` will not run on the cluster

## Project Structure Overview

Before diving into setup, here's how the project is organized:

- `scripts/`: Executable Python scripts for running experiments and processing data
- `src/`: Source code modules (parsing, symbolic solving, UI components)
- `data/`: Datasets, benchmarks, and extracted content
- `outputs/`: Results from experiments (frozen baselines, run directories, artifacts)
- `models/`: Downloaded or trained model checkpoints
- `requirements.txt`: Python package dependencies
- `app.py`: Main demo interface script

The system processes circuit problems through several stages:
1. **Parsing**: Convert natural language to structured circuit representation
2. **Routing**: Determine which solution approach to use (symbolic, numerical, etc.)
3. **Solving**: Generate mathematical solutions using appropriate methods
4. **Presentation**: Format results for human consumption

## Local Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Sanity-check the Python path:

```bash
python3 --version
which python3
```

## Local Demo Run

For a normal laptop run, I treat this as the default app-launch path:

```bash
cd /path/to/cs372_final_project/ML_final_project
source .venv/bin/activate
PYTHONNOUSERSITE=1 python app.py
```

Then open:

```text
http://127.0.0.1:7860
```

## Cluster Setup

Use the same project-root working directory and activate the virtual environment **inside the batch job** rather than only in an interactive shell.

Recommended job steps:

```bash
cd /path/to/cs372_final_project/ML_final_project
source .venv/bin/activate
python3 --version
pip install -r requirements.txt
```

If your cluster requires module loading, do that before activating the venv.

Example pattern:

```bash
module load python/3.x
cd /path/to/cs372_final_project/ML_final_project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Remote Server / Cluster Demo Run

When the app is running on a remote server or cluster, I start it there with:

```bash
cd /path/to/cs372_final_project/ML_final_project
source .venv/bin/activate
PYTHONNOUSERSITE=1 python app.py
```

Because the browser is on the local machine rather than the cluster, the clean way to access the Gradio UI is through SSH tunneling:

```bash
ssh -L 7861:REMOTE_HOST_RUNNING_APP:7860 user@login-host
```

Then I open this on my local machine:

```text
http://127.0.0.1:7861
```

Important:

- `0.0.0.0:7860` is the bind address, not the browser URL I should type directly
- for local laptop use, the correct browser URL is `http://127.0.0.1:7860`
- for remote cluster use, the correct browser URL is the tunneled local port, such as `http://127.0.0.1:7861`

## Recommended First Commands

**Understanding the Workflow:** These commands represent the core pipeline of CircuitModeler. Each step builds on the previous one, transforming natural language circuit problems into working symbolic solutions.

Run the frozen-label parser baseline:

```bash
python3 scripts/run_parser_experiment.py --parser-type rule_based --sample-size 100 --seed 13
```

**What this does:** Tests the rule-based parser (uses hand-written logic, not ML) on a sample of problems to establish a performance baseline.

Freeze the reference checkpoint:

```bash
python3 scripts/freeze_benchmark_assets.py
```

**What this does:** Saves the current benchmark dataset and model artifacts to prevent accidental changes during development.

Build the canonical dataset:

```bash
python3 scripts/build_canonical_dataset.py --write-vocab
```

**What this does:** Processes the raw circuit problems into structured training data with consistent vocabulary for topology types, components, and connections.

Run canonical parsing:

```bash
python3 scripts/run_canonical_parser.py --parser-type rule_based
```

**What this does:** Uses rule-based logic to parse circuit problems into structured representations (topology, components, tasks, subskills).

Generate the symbolic prototype artifacts:

```bash
python3 scripts/run_symbolic_prototype.py
```

**What this does:** Creates symbolic equation templates for different circuit families (e.g., RC circuits, op-amp circuits) that can be solved mathematically.

Assemble first-pass symbolic equations from those prototype specs:

```bash
python3 scripts/run_symbolic_equation_assembly.py
```

**What this does:** Combines the parsed circuit structure with symbolic templates to generate specific equations for each problem.

Run the first-pass symbolic solver packaging pass:

```bash
python3 scripts/run_symbolic_solver.py
```

**What this does:** Attempts to solve the generated symbolic equations and packages the results.

Run the learned template-selector experiment:

```bash
python3 scripts/run_template_selector_experiment.py
```

**What this does:** Trains a machine learning model to predict which symbolic template family a circuit problem belongs to.

Run the retrieval-augmented template-selection experiment:

```bash
python3 scripts/run_retrieval_template_experiment.py
```

**What this does:** Enhances template selection by retrieving similar examples from a knowledge base before making predictions.

This writes:

```text
outputs/retrieval_template/retrieval_template_summary.json
outputs/retrieval_template/retrieval_template_predictions.jsonl
outputs/retrieval_template/retrieval_template_examples.jsonl
```

Automatically pseudo-label the larger extracted candidate pool:

```bash
python3 scripts/run_auto_candidate_labeling.py
```

**What this does:** Uses the trained model to automatically label additional circuit problems that weren't manually annotated.

This writes:

```text
outputs/auto_labeling/auto_labeled_candidates.jsonl
outputs/auto_labeling/auto_labeled_candidates_summary.json
```

Build filtered pseudo-labeled training sets from those auto-labeled candidates:

```bash
python3 scripts/build_pseudo_label_dataset.py
```

**What this does:** Creates high-confidence training data from the auto-labeled examples for model improvement.

Evaluate pseudo-label augmentation on top of the gold benchmark:

```bash
python3 scripts/run_pseudo_label_template_experiment.py \
  --pseudo-labeled-path /path/to/supported_high_confidence_text_only_symbolic_training.jsonl
```

**What this does:** Tests whether adding the pseudo-labeled data improves model performance on the original hand-labeled test set.

Launch the demo UI:

```bash
python3 app.py
```

**What this does:** Starts a web interface where you can input circuit problems in natural language and see the system's analysis.

This starts the Gradio interface on port `7860` and exposes:

- **canonical structured parsing**: Converts natural language to structured circuit representation
- **retrieval-augmented symbolic-family routing**: Uses knowledge retrieval to improve template selection
- **retrieved textbook support**: Shows relevant textbook excerpts that inform the solution
- **symbolic prototype generation for supported families**: Creates mathematical equations for solvable circuit types

## Timestamped Run Directories

**Why timestamped directories?** Each experiment creates a unique folder with a timestamp, preventing accidental overwrites and making it easy to track when each result was generated.

Do not overwrite `outputs/frozen/` for routine experiments.

Instead, create a timestamped run directory under `outputs/runs/`:

```bash
python3 scripts/init_run_dir.py --label canonical_rule_based
```

This creates a folder like:

```text
outputs/runs/20260421T154500Z_canonical_rule_based/
```

and writes:

- `manifest.json`: Records experiment configuration and metadata
- `logs/`: Contains job output and error logs
- `artifacts/`: Stores model predictions, evaluation results, and other outputs

Recommended usage:

1. send scheduler stdout and stderr into `logs/`
2. write parser predictions and summaries into `artifacts/`
3. keep one run per unique experiment condition

## Suggested Output Naming

Inside each run directory, use names like:

```text
artifacts/predictions.jsonl
artifacts/eval_summary.json
artifacts/error_report.jsonl
logs/job.out
logs/job.err
```

## Current Dependency Notes

The current `requirements.txt` includes:

- `pdfplumber`: Extracts text and layout from PDF documents (used for processing textbook content)
- `PyMuPDF`: Alternative PDF processing library for better performance on some document types
- `pydantic`: Data validation and serialization (ensures structured data follows correct schemas)
- `scikit-learn`: Machine learning algorithms (used for template selection classifiers)
- `sentence-transformers`: Text embedding models (creates vector representations of text for similarity search)
- `gradio`: Web UI framework (powers the demo interface)

If you add open-source embedding or LLM inference in later phases, extend `requirements.txt` deliberately and record the change in the run manifest or experiment notes.

The symbolic solver can optionally use SymPy for simplification and numeric evaluation. If you want the strongest symbolic-solve behavior, install:

```bash
pip install sympy
```

**What is SymPy?** A Python library for symbolic mathematics that can simplify equations and solve them analytically.

For the new Phase 2 open-source parser path, the code now supports local Hugging Face causal-LM inference without changing the default rule-based flow. A typical cluster install looks like:

```bash
pip install torch transformers accelerate sentencepiece
```

**What these add:**
- `torch`: PyTorch deep learning framework (powers neural networks)
- `transformers`: Hugging Face library for pre-trained language models
- `accelerate`: Optimizes PyTorch code for different hardware (CPU/GPU/multi-GPU)
- `sentencepiece`: Text tokenization (breaks text into subwords for language models)

If your cluster image already provides GPU-enabled PyTorch, keep that version and only install the missing Hugging Face packages.

## Optional: Remote Model Backends (provider-agnostic)

The LLM parser and the VLM figure stage both treat *where the model runs* as a
runtime choice, not a hard-coded dependency. There are three interchangeable
backends, and the repository commits nothing provider-specific:

1. **`rule_based` (default).** No model, no GPU. This is what reproduces the
   headline benchmark numbers and is always the safe baseline.
2. **`huggingface` (local checkpoint).** Loads a checkpoint with `transformers`
   on a GPU node. Used for the recorded Qwen2.5 runs. Needs `pip install torch
   transformers accelerate sentencepiece` and the model files. This is the path
   for any GPU box — a school Slurm node, a cloud GPU VM, etc.
3. **`openai_compatible` (remote API).** Calls any server that speaks the OpenAI
   `/chat/completions` format over HTTP. No local GPU. The same flag works against
   a self-hosted vLLM/TGI/Ollama server, a hosted NIM endpoint, or an internal
   model gateway — only the URL, model name, and key change.

### Configuring a remote endpoint without hard-coding it

Secrets and endpoints live in an **untracked** `.env.local` (gitignored). The
committed `.env.example` documents the variable names only:

```bash
cp .env.example .env.local
# edit .env.local: set CM_LLM_BASE_URL, CM_LLM_MODEL, (optionally) CM_LLM_API_KEY
set -a; . ./.env.local; set +a   # export the vars into the shell
```

The API key is read from the environment variable named by `--llm-api-key-env`
(default `CM_LLM_API_KEY`); it is never passed on the command line or written to
a run manifest. Leave it unset for endpoints that need no auth (e.g. a local vLLM box).

### Canonical parser over a remote endpoint

```bash
RUN_DIR=$(python3 scripts/init_run_dir.py --label canonical_openai_compatible)
python3 scripts/run_canonical_parser.py \
  --parser-type llm \
  --llm-provider openai_compatible \
  --llm-base-url "$CM_LLM_BASE_URL" \
  --llm-model   "$CM_LLM_MODEL" \
  --run-dir "$RUN_DIR"
python3 scripts/evaluate_canonical_parser.py --run-dir "$RUN_DIR"
```

### VLM figure stage over a remote multimodal endpoint

```bash
python3 scripts/run_vlm_figure_experiment.py \
  --vlm-provider openai_compatible \
  --llm-base-url "$CM_LLM_BASE_URL" \
  --llm-model   "$CM_VLM_MODEL" \
  --first-n 5
```

### Portability note (returning to a school cluster / your own process)

Because the backend is selected by flags + env vars, moving environments is a
config change, not a code change:

- **School Slurm GPU node, local checkpoint:** `--llm-provider huggingface
  --hf-model /path/to/Qwen2.5-14B-Instruct` (unchanged from the recorded runs).
- **Your own inference server (vLLM/TGI/Ollama) anywhere:** `--llm-provider
  openai_compatible --llm-base-url http://your-host:8000/v1 --llm-model <name>`.
- **Back to the safe baseline with no infrastructure:** `--parser-type rule_based`.

Keep any organization-specific endpoint URL or key in `.env.local` only, so the
checked-in project stays vendor-neutral and reproducible by anyone.

## Phase 2 Cluster Flow

**What are the phases?**
- **Phase 1**: Initial rule-based parsing and symbolic solving
- **Phase 2**: Adding machine learning components (embeddings, retrieval, learned routing)
- **Phase 3**: Advanced LLM integration and fine-tuning

You do not need to reupload the entire workspace for parser-phase work. Reuploading the `ML_final_project/` subfolder is enough, and if you want to minimize transfers further, the key Phase 2 files are:

- `scripts/run_canonical_parser.py`
- `scripts/run_parser_experiment.py`
- `src/parsing/llm_clients.py`
- `src/parsing/canonical_rule_based.py`
- `README.md`
- `SETUP.md`

Rule-based canonical rerun:

```bash
cd /path/to/cs372_final_project/ML_final_project
source .venv/bin/activate
RUN_DIR=$(python3 scripts/init_run_dir.py --label canonical_rule_based_v2)
python3 scripts/run_canonical_parser.py --parser-type rule_based --run-dir "$RUN_DIR"
python3 scripts/evaluate_canonical_parser.py --run-dir "$RUN_DIR"
```

Open-source LLM canonical run:

```bash
cd /path/to/cs372_final_project/ML_final_project
source .venv/bin/activate
RUN_DIR=$(python3 scripts/init_run_dir.py --label canonical_hf_llm_zero_shot)
python3 scripts/run_canonical_parser.py \
  --parser-type llm \
  --llm-provider huggingface \
  --hf-model /path/to/your_model_or_cached_checkpoint \
  --prompt-style zero_shot \
  --hf-device-map auto \
  --hf-torch-dtype auto \
  --run-dir "$RUN_DIR"
python3 scripts/evaluate_canonical_parser.py --run-dir "$RUN_DIR"
```

Recommended first comparison for Phase 2:

1. rerun the improved canonical rule-based parser
2. run one zero-shot open-source LLM baseline
3. compare both `artifacts/eval_summary.json` files
4. inspect the new `artifacts/error_report.jsonl` for remaining confusion clusters

## Phase 3 Cluster Flow

Phase 3 should now use the dedicated Hugging Face experiment runner so each LLM run records its model and prompt settings directly in the run directory manifest.

Files to reupload for this phase:

- `scripts/run_canonical_hf_experiment.py`
- `scripts/run_canonical_parser.py`
- `scripts/init_run_dir.py`
- `src/parsing/llm_clients.py`

Recommended first Phase 3 run:

```bash
cd /path/to/cs372_final_project/ML_final_project
source .venv/bin/activate
pip install torch transformers accelerate sentencepiece

python3 scripts/run_canonical_hf_experiment.py \
  --hf-model /path/to/your_model_or_cached_checkpoint \
  --prompt-style zero_shot \
  --hf-device-map auto \
  --hf-torch-dtype auto
```

This creates a fresh timestamped directory under `outputs/runs/`, writes model metadata into `manifest.json` and `artifacts/run_config.json`, and runs the canonical parser into that run's `artifacts/` folder.

Suggested first benchmark sequence:

1. keep the best recent rule-based run as the heuristic baseline
2. run one zero-shot Hugging Face baseline
3. optionally run one few-shot Hugging Face baseline with the same model
4. compare all `artifacts/eval_summary.json` files before changing prompts or heuristics again

## Current Best Baselines

At the current checkpoint, the strongest configurations are:

1. canonical rule-based baseline
2. `Qwen2.5-14B-Instruct` canonical `few_shot` baseline on an A6000 node

The strongest open-source LLM full-benchmark run so far is:

- model: `Qwen2.5-14B-Instruct`
- prompt style: `few_shot`
- local files only: `true`
- device map: `auto`
- torch dtype: `auto`

Recommended reproduction command:

```bash
cd /path/to/cs372_final_project/ML_final_project
source .venv/bin/activate

python3 scripts/run_canonical_hf_experiment.py \
  --hf-model /path/to/Qwen2.5-14B-Instruct \
  --hf-local-files-only \
  --prompt-style few_shot \
  --hf-device-map auto \
  --hf-torch-dtype auto
```

Recommended next ML experiment for the symbolic stage:

```bash
cd /path/to/cs372_final_project/ML_final_project
source .venv/bin/activate
pip install -r requirements.txt
python3 scripts/run_template_selector_experiment.py
```

This adds an explicit learned model for symbolic template-family prediction using TF-IDF plus logistic regression and a reproducible train/validation/test split.

If you are using Jupyter OnDemand, request:

- partition: `compsci-gpu`
- extra Slurm args: `--gres=gpu:a6000:1`

**What is Jupyter OnDemand?** A web-based interface for requesting GPU computing resources on a cluster. Slurm is the job scheduler that manages these requests.

**What is an A6000?** A high-end NVIDIA GPU (graphics processing unit) used for accelerating machine learning computations.

and then verify inside the session:

```bash
hostname
nvidia-smi
source .venv/bin/activate
python3 -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda')"
```

**What this verification does:**
- `hostname`: Shows which cluster node you're running on
- `nvidia-smi`: Displays GPU status and memory usage
- The Python commands check if PyTorch can access the GPU

## Common Failure Modes

### `ModuleNotFoundError: No module named 'pydantic'`

Cause:
- the virtual environment was not activated in the current shell or batch job

Fix:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

### `pip install` tries to write into `/usr/local/...` or `/usr/lib/...`

Cause:
- a fresh terminal was opened and the project virtual environment was not reactivated

Fix:

```bash
cd /home/users/sna31/cs372/cs372_Final_P/cs372_final_project/ML_final_project
export PYTHONNOUSERSITE=1
source .venv_cluster/bin/activate
which python
which pip
```

Only continue if both paths point into `.venv_cluster`.

### Script cannot find `src`

Cause:
- running from the wrong working directory

Fix:
- run from `ML_final_project/`

### Outputs overwritten

Cause:
- writing directly into shared default locations repeatedly

Fix:
- create a fresh timestamped run directory per experiment

### Symbolic prototype script fails with missing package errors

Cause:
- the project virtual environment is not active, or `requirements.txt` has not been installed in the current environment

Fix:

```bash
source .venv/bin/activate
pip install -r requirements.txt
python3 scripts/run_symbolic_prototype.py
```

### Demo UI fails with missing `gradio` or embedding-model packages

Cause:
- the environment was created before the newer UI and retrieval dependencies were added

Fix:

```bash
source .venv/bin/activate
pip install -r requirements.txt
python3 app.py
```

## Reproducibility Checklist

Before uploading to the cluster, confirm:

1. `README.md`, `SETUP.md`, and `ATTRIBUTION.md` are present
2. `requirements.txt` installs cleanly
3. commands are written with `python3`
4. the intended working directory is `ML_final_project`
5. each experiment will write to a unique directory under `outputs/runs/`

# CircuitModeler Final Report

## Project Goal

The single goal of CircuitModeler is to turn natural-language microelectronics circuit-analysis questions into structured representations that are useful for downstream symbolic reasoning.

More concretely, I wanted to answer this project question:

> Can I build a reliable machine-learning-assisted pipeline that interprets transistor-level circuit questions well enough to support symbolic circuit-model construction, instead of only producing free-form text answers?

That goal shaped the entire project. I did not want to build a generic chatbot for electronics. I wanted a system that could:

- recognize what kind of circuit-analysis problem is being asked
- identify the likely circuit topology family
- recover structured tasks and subskills from the question
- route the question into an interpretable symbolic family
- produce a prototype symbolic artifact for supported cases

## Why This Problem Matters

Microelectronics questions are a good applied ML challenge because they are small enough to study carefully but structurally difficult enough that naive text generation is not a satisfying solution.

These questions mix:

- domain-specific circuit vocabulary
- topology recognition
- symbolic parameters and constraints
- analysis-type cues such as DC bias, small-signal gain, transfer curves, and frequency response
- implicit assumptions that human students and instructors often take for granted

A generic language model can sound plausible on this kind of problem while still missing the actual structure of the task. For educational use, that matters. If the system cannot reliably distinguish a differential pair from a common-source stage, or transfer-curve analysis from small-signal analysis, then the downstream reasoning is unstable even if the prose looks fluent.

That is why I framed the project as structured interpretation first and symbolic modeling second.

## Project Summary

CircuitModeler is an applied ML systems project with six major components:

1. a curated benchmark of microelectronics questions
2. a canonical ontology for problem type, topology, tasks, and subskills
3. multiple structured parsing baselines
4. a symbolic prototype builder and solver-oriented downstream stage
5. learned symbolic-family routing, including retrieval augmentation
6. a grader-facing Gradio demo UI

The strongest current version of the project supports:

- benchmark construction and normalization
- canonical structured parsing
- reproducible quantitative evaluation
- open-source LLM comparison
- symbolic prototype-family construction
- solver-backed outputs for supported symbolic families
- learned routing from text to symbolic-family labels
- retrieval-augmented learned routing
- a user-facing interface that exposes the current end-to-end stack

The project does **not** yet solve every circuit question end-to-end. I am intentionally not claiming that. The final system is best understood as a benchmarked structured front end plus a meaningful symbolic prototype layer, not as a universal finished circuit solver.

## Project Scope And Data

### Source Material

I built the benchmark from course and reference materials already present in the workspace, including:

- lecture PDFs
- homework and practice-problem PDFs
- textbook excerpts and notes
- additional reference materials

These documents were used for:

- PDF extraction
- question-candidate extraction
- benchmark curation
- canonical-label normalization
- retrieval corpus construction

### Benchmark

The core gold benchmark contains `126` curated microelectronics questions.

This benchmark is the backbone of the project because it enables:

- repeated evaluation
- comparison across parser types
- structured error analysis
- downstream symbolic-family experiments

The wider workspace also contains a much larger extracted candidate pool. In the pseudo-label expansion pipeline, I worked with `1006` automatically extracted candidate questions beyond the gold benchmark. That larger pool is useful for corpus analysis and training-data expansion, but the main benchmarked claims in this report are centered on the `126` curated gold rows.

### Why I Built A Curated Benchmark

This design choice was deliberate. I could have built a looser demonstration system that answered a few hand-picked examples, but that would not have supported rigorous applied ML evaluation. The benchmark gives me:

- controlled before/after comparisons
- error reports instead of anecdotes
- a way to compare rule-based and learned methods fairly
- a real basis for arguing that one design choice is better than another

That directly supports the course emphasis on evidence, evaluation, and meaningful technical tradeoffs.

## Problem Formulation

I formulated the front-end task as structured prediction rather than unconstrained response generation.

For each question, the system predicts a canonical record with four major fields:

- `canonical_problem_type`
- `canonical_topology_family`
- `canonical_tasks`
- `canonical_subskills`

This formulation matters because it turns a difficult educational reasoning problem into a measurable ML interface. Instead of asking only whether a final answer sounds good, I can ask:

- Did the system infer the right analysis regime?
- Did it identify the right topology family?
- Did it recover the requested operations?
- Did it preserve enough structure for symbolic reasoning later?

That structured representation is also the bridge into the symbolic stage.

## System Overview

The implemented system is a staged pipeline.

### 1. Benchmark Construction And Normalization

I extracted, cleaned, curated, and normalized the benchmark into a consistent schema. This stage is what makes the later evaluation possible.

### 2. Canonical Ontology

I mapped raw question language into a canonical label space for:

- problem type
- topology family
- requested tasks
- required subskills

This ontology is intentionally interpretable. It lets me inspect what the system thinks the question is asking, instead of only observing an opaque final response.

### 3. Canonical Parsers

I developed and evaluated two main parser families:

- a canonical rule-based parser
- an open-source LLM canonical parser

The rule-based parser is the strongest overall structured front end in the current repository. The open-source LLM parser is still important because it provides a modern learned comparison baseline and shows different strengths from the rule-based system.

Over the course of the project, I treated the LLM parser as its own line of experimentation. I ran zero-shot and few-shot baselines, added stricter output-format prompting, tested parser-side retrieval augmentation, added repair-oriented parsing to reduce malformed outputs, and then pushed further into supervised fine-tuning through a LoRA/SFT setup. That part of the project mattered because it showed me where learned methods were actually helping and where the structured heuristic path was still stronger.

### 4. Symbolic Prototype Layer

I built a symbolic prototype layer that maps supported canonical families into structured symbolic specifications and then into solver-oriented outputs. This is not a full physics-complete circuit engine yet, but it is a real downstream modeling stage rather than a placeholder.

### 5. Learned Symbolic-Family Routing

To make the project more clearly machine-learning-driven beyond the parser comparison, I trained a learned router that predicts the symbolic prototype family directly from text.

This gives the project a second supervised ML task:

- parser task: question text -> canonical structured representation
- routing task: question text -> symbolic prototype family

### 6. End-To-End Demo Interface

I wrapped the strongest current stack in a Gradio UI so that a grader can inspect:

- the structured parse
- retrieved support context
- symbolic-family routing
- the symbolic prototype / solved output for supported families

This matters for cohesion. It makes the project feel like one system instead of a pile of disconnected experiments.

## Design Decisions And Technical Tradeoffs

These were the most important design choices in this project.

### Structured Parsing Instead Of Free-Form Answering

I chose structured parsing because the actual bottleneck was not prose generation. The bottleneck was preserving circuit-analysis structure. A free-form answer can sound plausible while hiding classification mistakes. A structured parser makes those mistakes visible and measurable.

Tradeoff:

- benefit: interpretable intermediate representation, direct evaluation, downstream symbolic use
- cost: more annotation work, more ontology design, less immediate surface-level fluency

I think this was the right choice because the project goal is symbolic reasoning support, not generic tutoring chatter.

### Rule-Based Parser As Primary Front End

The rule-based parser ended up outperforming the best LLM baseline on the overall structured task, especially on subskills.

Tradeoff:

- benefit: strong precision on domain-structured labels, easier to debug, stable outputs
- cost: less flexible, harder to extend broadly, more manual engineering

I kept the rule-based parser as the current default because it is the strongest end-to-end front end for the actual benchmark goal, even though the LLM parser is stronger on topology recognition.

### Open-Source LLM Baseline Instead Of API Dependence

I used open-source local Hugging Face inference rather than making the final system depend on paid API calls.

Tradeoff:

- benefit: reproducibility, local control, cluster execution, no API dependency for the main benchmark
- cost: lower raw capability than frontier closed models, more environment management

That decision fits the project well because I wanted a reproducible student-built system rather than a thin wrapper over a single proprietary API.

### Retrieval-Augmented Lightweight Router Instead Of Heavier End-To-End Neural Symbolics

For the learned routing stage, I used a relatively lightweight classifier and then strengthened it with retrieval over textbook chunks.

Tradeoff:

- benefit: easy to evaluate, interpretable, surprisingly strong held-out performance
- cost: less expressive than a fully end-to-end neural symbolic reasoner

This turned out to be one of the most successful design choices in the project. Retrieval delivered a clear gain in held-out routing performance without requiring a much more fragile end-to-end architecture.

### Prototype Symbolic Coverage Instead Of Overclaiming Full Coverage

I chose to build a real but limited symbolic stage and report its coverage honestly, rather than overclaim full support.

Tradeoff:

- benefit: credible downstream component with measurable scope
- cost: incomplete family coverage and limited equation depth

I believe this is the right tradeoff for a final project. A partially supported but real symbolic stage is more valuable than a vague promise of universal symbolic solving.

## Evaluation Protocol

I evaluated the project in both quantitative and qualitative ways.

### Quantitative Evaluation

For canonical parsing, I used:

- exact-match accuracy for problem type
- exact-match accuracy for topology family
- Jaccard macro for canonical tasks
- Jaccard macro for canonical subskills

For symbolic-family routing, I used:

- accuracy
- macro F1
- confusion summaries

For the symbolic stage, I used:

- supported vs unsupported counts
- assembled vs unsupported counts
- solved vs unsupported counts
- warning counts for partial or imperfect symbolic outputs

### Train / Validation / Test Split

For the learned routing experiments, I used a documented stratified split:

- train ratio `0.7`
- validation ratio `0.15`
- test ratio `0.15`

That yielded:

- `88` training examples
- `19` validation examples
- `19` test examples

### Qualitative Evaluation

I also looked at:

- error reports for parser predictions
- confusion patterns across routing models
- representative failure examples
- the kinds of questions that remain unsupported symbolically

This was necessary because some project goals are not fully captured by a single scalar metric. For example, a parser can get the topology right while still missing the structural subskills needed for symbolic reasoning.

## Quantitative Results

### Main Results Table

| Component | Main quantitative result | Interpretation |
| --- | --- | --- |
| Frozen historical rule-based reference | problem type `0.5397`, topology `0.5476`, tasks `0.3609`, subskills `0.1160` | useful historical comparison point, but clearly weaker than the current canonical stack |
| Canonical rule-based parser | problem type `0.8095`, topology `0.7619`, tasks `0.3994`, subskills `0.6066` | strongest overall structured parser and best current front end |
| Open-source LLM parser (`Qwen2.5-14B-Instruct`, few-shot) | problem type `0.6190`, topology `0.8492`, tasks `0.3988`, subskills `0.3675`, success `126/126` | best open-source LLM baseline; strongest on topology, weaker on structural subskills |
| Symbolic prototype layer | supported `91/126`, unsupported `35/126` | meaningful downstream prototype with `72.2%` benchmark coverage |
| Symbolic solver refresh | solved `91/126`, unsupported `35/126`, warnings `45` | all currently supported families now produce solver-backed outputs |
| Learned template selector (TF-IDF + logistic regression) | val acc `0.8947`, val macro F1 `0.8798`, test acc `0.6842`, test macro F1 `0.5933` | valid learned routing baseline, but not strong enough to replace deterministic logic |
| Embedding selector (embedding + logistic regression) | test acc `0.7368`, test macro F1 `0.7086` | better than the plain text-only baseline, but still weaker than retrieval-augmented routing |
| Retrieval-augmented template selector | val acc `0.8947`, val macro F1 `0.8700`, test acc `0.8421`, test macro F1 `0.8159` | strongest learned routing result in the repository |

### Canonical Rule-Based Baseline

Best canonical rule-based results:

- problem-type exact-match accuracy: `0.8095`
- topology exact-match accuracy: `0.7619`
- task Jaccard macro: `0.3994`
- subskill Jaccard macro: `0.6066`

Interpretation:

- this is the strongest overall parser in the repository
- it is especially strong on the fine-grained structural labels the symbolic stage needs
- it is the most trustworthy current front end for the project goal

### Open-Source LLM Baseline

Best open-source LLM configuration:

- model: `Qwen2.5-14B-Instruct`
- prompt style: `few_shot`
- backend: local Hugging Face inference
- hardware: A6000 GPU node on the cluster

Results on the full benchmark:

- problem-type exact-match accuracy: `0.6190`
- topology exact-match accuracy: `0.8492`
- task Jaccard macro: `0.3988`
- subskill Jaccard macro: `0.3675`
- success count: `126 / 126`
- fallback count: `0 / 126`

Interpretation:

- this is a real benchmarked baseline, not a hand-picked demo
- it beats the rule-based system on topology recognition
- it roughly matches the rule-based system on task-level Jaccard
- it is much weaker on subskills, which is why it does not become the default front end

That few-shot 14B run is the main open-source LLM baseline I would present first, but it was not the end of the LLM story. Earlier zero-shot runs were clearly weaker, which confirmed that the canonical ontology task benefits from explicit examples and output shaping. I then tested stricter `schema_strict` prompting because a meaningful part of the failure mode was output formatting and schema drift rather than pure semantic misunderstanding. That was useful for making the parser stack more reliable, but it did not close the deeper quality gap on subskills.

I also ran parser-side retrieval augmentation. That variant slightly improved problem-type and topology accuracy to `0.6349` and `0.8651`, which showed that extra textbook context can help the model orient itself. However, it reduced task and subskill quality to `0.3476` and `0.2844`. Retrieval helped the model look better anchored at the high level, but it did not make the structured label recovery more faithful overall. Because of that tradeoff, I treated parser-side retrieval as an informative experiment rather than the preferred parser baseline.

The strongest sign that LLM improvement could be real rather than cosmetic came from the supervised Qwen 7B LoRA/SFT path. I built deterministic train/validation/test SFT splits from the canonical benchmark and ran a tracked LoRA experiment on the cluster. The first successful training run finished with finite losses (`train_loss: 0.2428`, `eval_loss: 0.1475`) over `89` train and `18` validation examples. After tightening strict vocabulary validation, the clean full-benchmark evaluation reached problem type `0.8016`, topology `0.8413`, task Jaccard `0.4141`, and subskill Jaccard `0.4989`, with `125 / 126` LLM successes and `1` fallback.

That SFT result changed my interpretation of the learned side of the project. It showed that fine-tuning and parameter-efficient adaptation were genuinely useful for this domain and not just a box to check. At the same time, it still did not fully replace the rule-based parser. The rule-based parser remained stronger on the structural subskills that most directly support symbolic reasoning. So my final conclusion is not "LLMs failed" and it is not "fine-tuning solved everything." It is that the LLM work was productive, especially for topology and for proving a reproducible learned path, but the safest current end-to-end system is still hybrid in spirit.

### Symbolic Prototype Coverage

Current symbolic prototype summary:

- benchmark entries: `126`
- symbolic specs produced: `126`
- supported cases: `91`
- unsupported cases: `35`

Supported-family counts:

- `single_transistor_common_source`: `20`
- `matched_differential_pair`: `18`
- `two_stage_amplifier`: `17`
- `single_transistor_follower`: `14`
- `current_mirror_bias_or_load`: `14`
- `single_transistor_common_emitter`: `8`

Latest symbolic solver refresh:

- solved symbolically: `91`
- unsupported: `35`
- results with warnings: `45`

Interpretation:

- the symbolic stage is substantial enough to matter
- it now covers six real circuit families
- all currently supported families reach solver-backed outputs
- the main symbolic limitation is now family coverage and depth, not whether the supported path exists at all

### Learned Routing Results

#### Plain text-only routing baseline

Configuration:

- model: TF-IDF + logistic regression
- task: symbolic prototype-family classification

Results:

- train accuracy: `1.0000`
- train macro F1: `1.0000`
- validation accuracy: `0.8947`
- validation macro F1: `0.8798`
- test accuracy: `0.6842`
- test macro F1: `0.5933`

Interpretation:

- this is a valid supervised ML baseline
- the perfect train score shows how easy it is to overfit on the small benchmark
- the held-out test result is useful but not strong enough to trust on its own

#### Embedding-based routing variant

Configuration:

- embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- classifier head: logistic regression

Results:

- test accuracy: `0.7368`
- test macro F1: `0.7086`

Interpretation:

- sentence embeddings already help relative to the weakest text-only baseline
- but this still does not beat the retrieval-augmented setup

#### Retrieval-augmented routing

Configuration:

- embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- retrieval corpus size: `3150` textbook chunks
- retrieval depth: `top_k = 3`
- downstream classifier: TF-IDF + logistic regression

Results:

- validation accuracy: `0.8947`
- validation macro F1: `0.8700`
- test accuracy: `0.8421`
- test macro F1: `0.8159`
- test accuracy delta over the non-retrieval baseline: `+0.1579`
- test macro F1 delta over the non-retrieval baseline: `+0.2225`

Interpretation:

- this is the strongest learned downstream result in the repository
- the retrieved textbook context materially improves held-out generalization
- the gain is large enough to count as real evidence of impact, not noise

### Pseudo-Label Expansion

The pseudo-label pipeline asks whether the larger extracted question pool can help the routing model.

Automatic expansion summary:

- extracted candidate pool: `1006`
- high-confidence auto-labeled rows: `449`
- supported high-confidence rows: `137`
- supported high-confidence text-only rows: `69`

In the comparison run I kept for the final analysis:

- gold-only test accuracy: `0.6842`
- gold-plus-pseudo test accuracy: `0.7368`
- gold-only test macro F1: `0.5933`
- gold-plus-pseudo test macro F1: `0.7033`
- gold-only retrieval test accuracy: `0.8421`
- gold-plus-pseudo retrieval test accuracy: `0.8421`
- gold-only retrieval test macro F1: `0.8159`
- gold-plus-pseudo retrieval test macro F1: `0.8159`

Interpretation:

- pseudo-labels help the weaker plain routing model
- pseudo-labels do **not** improve the strongest retrieval-augmented routing setup
- the pseudo-label pipeline is therefore useful as an expansion and analysis tool, but not part of the final best-performing learned recipe

## Qualitative System Behavior

The Gradio demo is useful because it exposes the internal stages instead of hiding them.

For a supported question, a grader can inspect:

- the parsed problem type and topology
- the retrieved textbook context
- the learned symbolic-family routing decision
- the prototype symbolic spec
- the solver-backed output for supported families

That qualitative visibility matters because it turns the project from "a model that outputs numbers" into "a system whose internal decisions can be audited."

## Expanded Error Analysis

The handout asks not only for failure cases, but for analysis of **why** the model fails and **what kinds of inputs** are difficult. This section is meant to address that directly.

### Why Error Analysis Matters Here

This project has multiple linked stages. An error early in the stack can propagate:

- a problem-type mistake can distort task inference
- a topology mistake can break routing
- a missing subskill can make a symbolic stage look less capable than it really is
- a routing mistake can send a question to the wrong symbolic family even if the parser was partially correct

That means accuracy alone is not enough. I need to understand where the mistakes happen and what kind of mistakes they are.

This also matters for interpreting the LLM experiments fairly. Some LLM variants really did improve headline metrics, especially for topology recognition, but a lot of the downstream usefulness depends on whether the model recovers the less glamorous structural labels. If it misses the node-mapping or input/output-identification subskills, the symbolic stage loses important information even when the high-level class label looks reasonable.

### Error Pattern 1: Analysis-Type Boundaries Are Genuinely Hard

One recurring challenge is that many microelectronics questions blend:

- DC bias reasoning
- operating-region checks
- small-signal modeling
- gain or resistance derivation
- transfer-curve reasoning

This is difficult because textbook problems often do not isolate a single clean objective. Instead, they chain multiple objectives together.

Representative examples:

- `nmos_cs_e8_8`: the LLM baseline predicted `bias_analysis` instead of `small_signal_analysis` even though the topology was correct. That is a good example of a system recognizing the stage but underestimating the role of the small-signal model.
- `nmos_cs_current_source_e8_12`: one parser run treated the problem as `transfer_curve_analysis` instead of `small_signal_analysis`, which reflects how mixed phrases like "determine region" and "find gain" can blur category boundaries.
- `cmos_inverter_e5_9`: this family mixes transfer-curve, switching-point, noise-margin, and small-signal requests. The models often get the broad inverter framing right but still over- or under-predict specific tasks.

Why this happens:

- the questions often contain both DC and incremental cues
- some problems imply a small-signal model without explicitly saying "small-signal"
- some transfer-curve problems also ask for transconductance or gain-like quantities

What this means:

- problem-type prediction is not just a keyword-matching task
- a better future system may need either multi-label analysis typing or a more compositional task representation

This was one reason the SFT result was encouraging but not decisive. Fine-tuning helped the model behave more like the benchmark schema expected, but the remaining misses were still concentrated in these mixed-objective questions where the parser had to preserve several layers of intent at once.

### Error Pattern 2: Structural Subskills Are Harder Than Topology Labels

Another clear pattern across the LLM runs is that broad topology recognition is easier than recovering the exact structural subskills that the symbolic stage needs.

Representative behavior:

- the best 14B few-shot parser reached topology accuracy `0.8492`, which is better than the rule-based parser on that field
- the same run only reached subskill Jaccard `0.3675`, far below the rule-based parser's `0.6066`
- even the stronger Qwen 7B LoRA/SFT result improved subskills only to `0.4989`, which is much better than the unfine-tuned LLM baseline but still not enough to fully close the gap

Why this happens:

- topology families are often cued by a few strong lexical or structural hints
- subskills require the parser to preserve the hidden work plan of the question, such as identifying load paths, mapping terminals to nodes, or distinguishing device-physics reasoning from small-signal reasoning
- those structural labels are less common in natural text and more like an expert annotation layer imposed on top of the question

What this means:

- an LLM can look strong if evaluation focuses only on the most visible field
- for this project, that would have been misleading because the symbolic stage depends heavily on the finer structural labels
- this is the main reason I still treat the rule-based parser as the primary front end even after the stronger SFT result

### Error Pattern 2: Topology Recognition Is Easier Than Subskill Recovery

This is the clearest difference between the rule-based parser and the LLM parser.

The LLM baseline is strong on topology:

- topology exact match: `0.8492`

But it is much weaker on subskills:

- subskill Jaccard macro: `0.3675`

That gap matters. It means the model often knows what the circuit broadly is, but not what detailed reasoning steps are needed.

Representative examples:

- `nmos_cs_current_source_e8_12`: topology was correct, but the LLM missed subskills such as `identify_input_output_nodes`, `identify_load_path`, `identify_operating_region_constraints`, `map_device_terminals_to_nodes`, and `solve_device_equations`.
- `mos_feedback_cs_11_4`: topology and problem type were correct, but the LLM still underpredicted structural subskills and added more generic ones such as `derive_small_signal_parameters` and `reduce_resistive_network`.
- `logic_chain_bjt_mos_15_10`: the LLM got the broad transfer-curve framing but misrouted topology from `multistage_amplifier` to `follower`, and the subskill overlap dropped sharply.

Why this happens:

- topology names are often signaled directly by strong lexical cues
- subskills are more implicit and procedural
- the LLM tends to compress detailed structural reasoning into a smaller set of generic actions

What this means:

- the LLM is useful as a comparison baseline
- but by itself it is not yet strong enough to drive the symbolic stage reliably

### Error Pattern 3: Generic Device Problems Are Especially Ambiguous

Questions involving device parameters, transconductance, threshold behavior, or operating-region constraints are often harder than textbook-style topology questions.

Representative example:

- `mos_param_10_1`: in one rule-based artifact, the system misclassified a `generic_device_case` as `current_mirror`. In the LLM artifact, the topology stayed correct but the problem type shifted toward `device_physics`, with missing behavior-comparison and operating-region tasks.

Why this happens:

- device-analysis questions share vocabulary with multiple families
- they may mention current, bias, and transistor equations without giving a distinctive topology
- they are structurally less anchored than a clear "differential pair" or "common-source amplifier" statement

What this means:

- the hardest examples are not always the visually or topologically complex ones
- some of the hardest examples are the ones that sit between device physics and circuit analysis

### Error Pattern 4: Rule-Based Parsers Overgenerate When Question Scope Is Mixed

The rule-based parser is strong overall, but its failure mode is often **overgeneration** rather than omission.

Representative example:

- `mos_feedback_cs_11_4`: the parser kept the right problem type and topology, but added extra tasks such as `derive_voltage_gain`, `find_bias_resistor`, `find_bias_voltage`, and `find_output_resistance`.
- `cmos_inverter_e5_9`: the parser added `determine_operating_region` and `find_bias_voltage` while missing some intended transfer-curve-specific tasks.

Why this happens:

- the rule-based parser is intentionally recall-oriented on structured cues
- once several keywords fire together, it may infer a broader task set than the gold record intended
- this is especially common in questions that combine operating-point, equivalent-model, and performance-analysis requests

What this means:

- the rule-based parser is strong enough to be the main system baseline
- but future improvements should focus on reducing extra tasks and improving scope control

### Error Pattern 5: Unsupported Families Are The Hardest Routing Cases

The routing experiments show a predictable problem: "unsupported" is not one coherent semantic family. It is a catch-all bucket for many topology families the current symbolic stage does not yet cover.

That makes unsupported rows difficult for a classifier:

- some unsupported questions are close to supported amplifier families
- some are logic or inverter cases
- some are figure-dependent or otherwise structurally incomplete

In the plain routing baseline, the test confusion includes cases where:

- `single_transistor_follower` was predicted as `two_stage_amplifier`
- `matched_differential_pair` was predicted as `single_transistor_follower`
- unsupported examples were pulled into `two_stage_amplifier` or `matched_differential_pair`

Why this happens:

- the unsupported class is heterogeneous
- lexical surface cues can make an unsupported problem look similar to a supported family
- the benchmark is small enough that rare-family boundary learning is brittle

What retrieval changes:

- retrieval does not make all routing errors disappear
- but it improves enough of these boundary cases to raise test accuracy from `0.6842` to `0.8421`

That is one of the clearest pieces of evidence that external domain context helps with this problem.

### Error Pattern 6: Retrieval Helps Most With Generalization, Not Memorization

One reason the retrieval result is interesting is that the validation accuracy stayed the same while the test accuracy improved substantially.

Without retrieval:

- validation accuracy `0.8947`
- test accuracy `0.6842`

With retrieval:

- validation accuracy `0.8947`
- test accuracy `0.8421`

My interpretation is that retrieval is not just helping the model memorize the training split. It is helping the learned router anchor ambiguous questions to explanatory context when the held-out phrasing is different.

That is exactly the kind of behavior I wanted from retrieval in this project.

### Error Pattern 7: Symbolic Success Is Limited More By Coverage Than By Solver Existence

The symbolic results changed the project story in an important way.

Earlier in the project, the main question was: can I prove that the symbolic path exists at all?

After the solver refresh, the state is more specific:

- `91` supported rows assemble
- `91` supported rows solve symbolically
- `35` rows remain unsupported

So the dominant symbolic limitation is no longer "the solver does not work." It is:

- unsupported family coverage
- warning-heavy results on some solved rows
- limited depth of first-pass equations and assumptions

That is a better limitation to have because it means the supported path is real, but the family library is incomplete.

## What The Error Analysis Suggests About Next Steps

The error analysis suggests four concrete directions:

1. improve analysis-type disambiguation for mixed DC + small-signal + transfer-curve questions
2. strengthen subskill prediction, especially for node mapping, load-path reasoning, and operating-region constraints
3. split or refine the unsupported routing bucket so it is not one broad heterogeneous class
4. expand symbolic-family coverage before trying to build a more ambitious end-to-end solver

These next steps follow directly from the observed failures rather than from speculation.

## What Counts As The Strongest Current System

The strongest current submission-ready stack is:

1. canonical rule-based parser as the main structured front end
2. retrieval-augmented learned symbolic-family routing
3. symbolic prototype generation and solver-backed output for supported families
4. Gradio demo for inspection

That combination is the most coherent answer to the central project question.

## Limitations

### 1. The benchmark is still small

`126` gold questions is enough for meaningful evaluation, but still small for a fully learned structured reasoning system.

### 2. The symbolic stage does not cover the full benchmark

`35 / 126` rows remain unsupported because they fall outside the currently implemented symbolic families.

### 3. The best LLM baseline is not the best overall parser

The LLM is strongest on topology recognition, but weaker than the rule-based parser on the full structured objective.

### 4. Figure-heavy understanding remains exploratory

The VLM track is promising, but it is not part of the strongest final submission path because it is not yet stable enough to improve the main parser stack consistently.

### 5. The demo is a checkpoint interface, not a production platform

The Gradio app is a functional project demo, but not a production deployment with full system hardening.

## Future Work

If I continued this project beyond the course, the highest-value next steps would be:

- expand the symbolic family library to reduce the unsupported bucket
- improve subskill recovery, especially for structural reasoning cues
- test hybrid parser strategies that combine rule-based precision with LLM flexibility
- refine the unsupported routing label into a more structured taxonomy
- push the VLM track only if it improves benchmarked structured performance rather than just adding novelty
- deepen the symbolic stage from prototype-level equations into richer circuit intermediate representations

## Conclusion

CircuitModeler succeeds as an applied ML final project because it is a coherent system with a single clear objective: structured interpretation of microelectronics circuit questions for downstream symbolic modeling.

The strongest evidence is not any one number by itself. It is the combination of:

- a curated original benchmark
- a clear canonical ontology
- multiple compared parsing approaches
- explicit quantitative evaluation
- meaningful qualitative error analysis
- retrieval with measurable impact
- a real symbolic downstream component
- a demo UI that ties the system together

The project is not complete as a universal circuit solver, and I do not claim that it is. But it is clearly more than a collection of disconnected experiments. It shows a defensible progression from problem to approach to solution to evaluation, and it demonstrates that structured ML methods can meaningfully support symbolic circuit-model reasoning in a difficult domain.

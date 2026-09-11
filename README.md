# CircuitModeler

An applied machine-learning and circuit-analysis prototype by Sylvester Johannes Arizie, developed from a Duke University course project.

CircuitModeler explores how natural-language microelectronics questions can be converted into structured circuit descriptions and routed into interpretable symbolic models. The local prototype combines rule-based parsing, learned classification, semantic retrieval, and a Gradio interface.

## Current status

**Prototype in development; this public repository currently contains the project overview only.** Source code, evaluation assets, and a hosted demo have not yet been published here. There are no installation or run commands for this repository yet.

## What I built

- A benchmark and evaluation workflow for 126 curated microelectronics questions.
- A normalized representation of circuit problem types, topology families, tasks, and subskills.
- Rule-based and open-source language-model parsing experiments.
- Learned symbolic-family selection with retrieval-augmented comparisons.
- Prototype symbolic modeling and supported linear circuit-analysis modules.
- A Gradio interface for inspecting structured outputs, analysis results, and plots.

The work focuses on making model outputs inspectable and evaluating each stage separately. Correctly selecting a circuit family does not establish that a generated circuit solution is correct.

## Limits and next steps

The prototype supports a constrained set of circuit families and analyses. General circuit extraction, broader simulator coverage, independent answer-level validation, and production hosting remain in progress.

The public release will need a self-contained source package, reproducible examples, dependency instructions, and an evaluation set that can be redistributed. Local course materials, textbook excerpts, and private machine configuration are not part of this repository.

## Connect

[GitHub profile](https://github.com/Maestro21Sly) · [LinkedIn](https://www.linkedin.com/in/sylvesterarizie/) · [Email](mailto:sylvesterjohannes.arizie@duke.edu)

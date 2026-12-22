# Canonical Ontology Proposal

This document proposes the **next layer above the frozen benchmark** for CircuitModeler.

Status:

- the benchmark remains frozen
- no benchmark rows are modified by this proposal
- this is a review checkpoint, not a final implementation contract

The goal of this ontology is to create a compact, reusable label space that:

1. preserves the important distinctions in the frozen benchmark
2. reduces unnecessary long-tail label sparsity
3. remains useful for the later transition to circuit structure extraction
4. remains useful for the later transition to symbolic small-signal model generation

## Design Principles

The canonical ontology should:

- be smaller than the frozen benchmark label space
- keep labels semantically stable across many problem variants
- avoid labels that are too tied to one exact homework wording
- avoid collapsing genuinely different reasoning modes into one bucket
- make it easier for an LLM to predict structured outputs reliably

The canonical ontology should **not**:

- reproduce every fine-grained frozen task literally
- try to encode every numeric output as a separate task
- overfit to one topology phrasing or one textbook wording

## Canonical Problem Types

These are the proposed high-level problem families.

### 1. `bias_analysis`

Use when the problem is primarily about:

- quiescent currents
- quiescent voltages
- selecting resistor values
- selecting bias voltages
- setting operating points

Examples:

- choose `R_D`
- choose `V_BIAS`
- find `I_D` at the operating point
- center an output voltage

### 2. `small_signal_analysis`

Use when the problem is primarily about:

- small-signal models
- gain
- input resistance
- output resistance
- incremental parameters
- differential/common-mode linear analysis

Examples:

- derive voltage gain
- compute `R_in`
- compute `R_out`
- compute `g_m`

### 3. `transfer_curve_analysis`

Use when the problem is primarily about:

- transfer characteristics
- switching points
- logic thresholds
- noise margins
- region changes across an input sweep

Examples:

- find `V_M`
- derive `V_IL` / `V_IH`
- compute noise margins
- sketch or reason about `V_out(V_in)`

### 4. `current_mirror_analysis`

Use when the problem is primarily about:

- current mirrors
- compliance
- mirrored currents
- mirror sizing
- reference-current reasoning

Examples:

- determine output current
- choose reference current
- determine mirror output resistance

### 5. `device_physics`

Use when the problem is primarily about:

- MOS capacitor electrostatics
- charge/capacitance relations
- flat-band and threshold concepts
- device parameter derivations not tied to a full amplifier topology

Examples:

- compute `C_ox`
- determine depletion charge
- determine flat-band voltage

### 6. `frequency_response_analysis`

Use when the problem is primarily about:

- poles
- bandwidth
- transition frequency
- Miller effect
- capacitance-driven frequency behavior

Examples:

- find `w_3dB`
- compare transition frequencies
- identify the dominant pole

## Canonical Topology Families

These are the proposed reusable topology families.

### 1. `common_source`

Includes:

- common-source with resistive load
- common-source with current-source load
- common-source with feedback resistor
- common-source with source resistor variants

### 2. `common_emitter`

Includes:

- common-emitter with resistive load
- common-emitter with active load
- common-emitter with feedback variants

### 3. `follower`

Includes:

- emitter follower
- source follower
- common-collector stages
- Darlington follower-style output stages

### 4. `differential_pair`

Includes:

- BJT differential pairs
- MOS differential pairs
- active-load differential amplifiers
- single-ended and differential-output variants

### 5. `current_mirror`

Includes:

- simple mirrors
- cascoded mirrors
- multi-output mirrors
- reference-transistor current-source structures

### 6. `inverter_or_logic_gate`

Includes:

- CMOS inverter
- NMOS inverter with pull-up/load
- logic-threshold and transfer-curve circuits

### 7. `multistage_amplifier`

Includes:

- two-stage amplifiers
- cascaded CE/CS chains
- differential-plus-output-stage systems

### 8. `common_gate_or_base`

Includes:

- common-gate stages
- common-base stages

### 9. `mos_capacitor`

Includes:

- MOS capacitor electrostatics cases

### 10. `cascode`

Includes:

- cascode amplifier stages
- cascode current-source structures when the emphasis is cascode behavior rather than mirror behavior

### 11. `generic_device_case`

Fallback family for:

- single-device parameter problems
- cases where no better topology family applies

## Canonical Tasks

These are the proposed compact task labels. A problem may have multiple tasks.

### Core DC / bias tasks

- `find_quiescent_current`
- `find_bias_voltage`
- `find_bias_resistor`
- `determine_operating_region`
- `identify_node_voltages`
- `compute_power_dissipation`

### Core small-signal tasks

- `construct_small_signal_model`
- `derive_voltage_gain`
- `find_input_resistance`
- `find_output_resistance`
- `compute_transconductance`

### Differential / two-port tasks

- `find_differential_gain`
- `find_common_mode_gain`
- `compute_cmrr`
- `perform_half_circuit_analysis`

### Logic / transfer tasks

- `analyze_transfer_curve`
- `compute_noise_margins`

### Device / sizing tasks

- `size_device_parameters`
- `compare_device_behavior`

### Frequency tasks

- `analyze_frequency_response`

### Mirror-specific task

- `analyze_current_mirror`

## Canonical Subskills

These are the proposed compact reasoning-skill labels.

### DC / operating-point reasoning

- `apply_dc_bias_equations`
- `solve_device_equations`
- `identify_operating_region_constraints`

### Small-signal reasoning

- `derive_small_signal_parameters`
- `build_small_signal_equivalent`
- `relate_gain_to_transconductance_and_load`

### Structure-aware reasoning

- `identify_input_output_nodes`
- `map_device_terminals_to_nodes`
- `identify_load_path`
- `reduce_resistive_network`

### Differential / mirror reasoning

- `apply_half_circuit_symmetry`
- `trace_tail_source_behavior`
- `apply_current_mirror_constraints`

### Logic / device physics / frequency reasoning

- `analyze_logic_threshold_conditions`
- `differentiate_charge_capacitance_relation`
- `derive_time_constant_or_bandwidth`

## Important Boundary Decisions

These are the key judgment calls in the ontology.

### `bias_analysis` vs `small_signal_analysis`

Rule:

- if the main request is choosing bias values, operating points, resistor values, or DC currents/voltages, use `bias_analysis`
- if the main request is gain / `R_in` / `R_out` / small-signal modeling, use `small_signal_analysis`
- mixed problems may still be anchored to the dominant first-stage question and use tasks to express the rest

### `current_mirror_analysis` vs `bias_analysis`

Rule:

- use `current_mirror_analysis` when the mirror itself is the main object of reasoning
- use `bias_analysis` when a mirror is present only as part of a larger biasing setup

### `cascode` vs `current_mirror`

Rule:

- if the central concept is cascode gain/output-resistance behavior, use `cascode`
- if the central concept is mirrored-current behavior, use `current_mirror`

### `generic_device_case`

Rule:

- use this only when the problem is fundamentally a single-device or uncategorized device-parameter problem
- it should stay a small fallback bucket, not the default bucket

## Why This Ontology Is A Reasonable Next Step

This label set is compact enough to support:

- better LLM parsing than the fully fine-grained frozen labels
- cleaner evaluation
- easier transition to structure extraction

And it is still expressive enough to preserve distinctions that matter for later symbolic modeling:

- DC bias vs small-signal vs transfer behavior
- amplifier family vs logic family vs mirror family
- topology family cues that affect structure extraction




## Disregard 
## Proposed Review Questions for Future Development through conversations with ECE Dept. 

Before implementing any adapter or parser for this ontology, these are the questions to settle:

1. Are the six canonical problem types the right top-level families?
2. Is `generic_device_case` acceptable as a fallback, or should single-device MOS problems get their own family?
3. Should `cascode` remain separate from `current_mirror`?
4. Are the canonical tasks at the right granularity, or do you want even fewer?
5. Are the canonical subskills useful enough for later symbolic-model generation, or too abstract?

## Recommended Next Checkpoint (For main Project)

If this proposal looks right, the next step should be:

1. approve the ontology
2. derive a canonical view from the frozen benchmark
3. inspect a sample of mapped rows manually

Only after that should the canonical parser be built.

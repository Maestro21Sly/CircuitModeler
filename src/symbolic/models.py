"""Pydantic models for symbolic circuit-model prototypes."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class SymbolicNode(BaseModel):
    """Named circuit node used in a symbolic template."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str
    role: str
    description: str


class SymbolicElement(BaseModel):
    """Symbolic device or passive element in a template."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str
    kind: str
    nodes: list[str] = Field(default_factory=list)
    symbolic_parameters: list[str] = Field(default_factory=list)
    description: str


class CircuitIRNode(BaseModel):
    """Reusable circuit-graph node for downstream structure-aware reasoning."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str
    role: str
    description: str


class CircuitIRDevice(BaseModel):
    """Reusable circuit-graph device or equivalent element."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str
    kind: str
    connected_nodes: list[str] = Field(default_factory=list)
    symbolic_parameters: list[str] = Field(default_factory=list)
    description: str


class CircuitIRConnection(BaseModel):
    """Hyperedge-style connection between a device/equivalent and one node."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    device_name: str
    node_name: str
    connection_role: str


class CircuitIR(BaseModel):
    """Broad circuit intermediate representation derived from a prototype spec."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    family: str
    abstraction_level: str
    nodes: list[CircuitIRNode] = Field(default_factory=list)
    devices: list[CircuitIRDevice] = Field(default_factory=list)
    connections: list[CircuitIRConnection] = Field(default_factory=list)
    observables: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class EquationTarget(BaseModel):
    """Desired symbolic quantity or relation for a problem family."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    label: str
    kind: str
    depends_on: list[str] = Field(default_factory=list)
    expression_template: str


class BoundSymbolicParameter(BaseModel):
    """Concrete or symbolic parameter bound for one assembled circuit instance."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str
    expression: str
    value_kind: str
    source: str
    present: bool = True
    notes: list[str] = Field(default_factory=list)


class ReducedEquivalent(BaseModel):
    """Reduced equivalent produced before target equations are assembled."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    label: str
    expression: str
    source_parameters: list[str] = Field(default_factory=list)
    description: str


class AssembledEquation(BaseModel):
    """One assembled symbolic relation aimed at a target output."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    label: str
    expression: str
    depends_on: list[str] = Field(default_factory=list)
    derivation_kind: str
    description: str
    is_final_target: bool = False


class EquationAssemblyResult(BaseModel):
    """Structured output of the equation-assembly layer for one problem instance."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    spec_id: str
    prototype_family: str
    support_status: str
    assembly_status: str
    assembly_mode: str
    source_text_excerpt: str | None = None
    target_outputs: list[str] = Field(default_factory=list)
    active_elements: list[str] = Field(default_factory=list)
    inactive_elements: list[str] = Field(default_factory=list)
    bound_parameters: list[BoundSymbolicParameter] = Field(default_factory=list)
    reduced_equivalents: list[ReducedEquivalent] = Field(default_factory=list)
    equations: list[AssembledEquation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class SolvedTarget(BaseModel):
    """Final symbolic answer candidate selected by the solver layer."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    label: str
    expression: str
    simplified_expression: str | None = None
    simplification_status: str = "not_attempted"
    substituted_expression: str | None = None
    numeric_value: str | None = None
    substitution_status: str = "not_attempted"
    source_equation_labels: list[str] = Field(default_factory=list)
    solve_status: str
    description: str


class ScenarioSolveResult(BaseModel):
    """Scenario-specific symbolic solve result for benchmark rows with multiple cases."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    scenario_label: str
    resolved_parameter_values: dict[str, str] = Field(default_factory=dict)
    final_targets: list[SolvedTarget] = Field(default_factory=list)
    answer_objects: list["AnswerObject"] = Field(default_factory=list)
    answer_lines: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class AnswerObject(BaseModel):
    """Compact answer artifact for downstream UI/report rendering."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    target_label: str
    short_answer: str
    symbolic_expression: str
    grounded_expression: str | None = None
    numeric_value: str | None = None
    status: str
    notes: list[str] = Field(default_factory=list)


class SymbolicSolveResult(BaseModel):
    """Solver-oriented symbolic result for one assembled benchmark instance."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    spec_id: str
    prototype_family: str
    support_status: str
    solve_status: str
    solve_mode: str
    known_parameter_values: dict[str, str] = Field(default_factory=dict)
    resolved_parameter_values: dict[str, str] = Field(default_factory=dict)
    final_targets: list[SolvedTarget] = Field(default_factory=list)
    scenario_outputs: list[ScenarioSolveResult] = Field(default_factory=list)
    answer_objects: list[AnswerObject] = Field(default_factory=list)
    supporting_reductions: list[ReducedEquivalent] = Field(default_factory=list)
    used_equations: list[AssembledEquation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    answer_lines: list[str] = Field(default_factory=list)


class SymbolicProblemSpec(BaseModel):
    """Prototype symbolic representation derived from one benchmark problem."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str
    source_problem_label: str
    prototype_family: str
    support_status: str
    support_reason: str | None = None
    canonical_problem_type: str
    canonical_topology_family: str
    canonical_tasks: list[str] = Field(default_factory=list)
    canonical_subskills: list[str] = Field(default_factory=list)
    original_topology: str
    analysis_types: list[str] = Field(default_factory=list)
    requested_outputs: list[str] = Field(default_factory=list)
    required_symbolic_elements: list[str] = Field(default_factory=list)
    nodes: list[SymbolicNode] = Field(default_factory=list)
    elements: list[SymbolicElement] = Field(default_factory=list)
    circuit_ir: CircuitIR | None = None
    equation_targets: list[EquationTarget] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

"""Deterministic symbolic-template builder for narrow CircuitModeler prototypes."""

from __future__ import annotations

from dataclasses import dataclass

from src.parsing.canonical_rule_based import (
    CanonicalLabelOntology,
    CanonicalRuleBasedParser,
    build_canonical_prior_maps,
)
from src.schema.canonical_targets import CanonicalBenchmarkEntry, CanonicalPredictionTarget
from src.schema.targets import GoldBenchmarkEntry

from .models import (
    CircuitIR,
    CircuitIRConnection,
    CircuitIRDevice,
    CircuitIRNode,
    EquationTarget,
    SymbolicElement,
    SymbolicNode,
    SymbolicProblemSpec,
)


SUPPORTED_FAMILIES = {
    "common_source",
    "common_emitter",
    "current_mirror",
    "differential_pair",
    "follower",
    "multistage_amplifier",
    "common_gate_or_base",
    "cascode",
    "inverter_or_logic_gate",
    "mos_capacitor",
    "generic_device_case",
}


@dataclass(frozen=True)
class BenchmarkBundle:
    """Gold and canonical rows aligned by shared benchmark id."""

    gold: GoldBenchmarkEntry
    canonical: CanonicalBenchmarkEntry


class SymbolicTemplateBuilder:
    """Build symbolic problem specifications from canonical benchmark predictions."""

    def build(
        self,
        bundle: BenchmarkBundle,
        prediction: CanonicalPredictionTarget,
    ) -> SymbolicProblemSpec:
        family = prediction.canonical_topology_family
        if family not in SUPPORTED_FAMILIES:
            return self._unsupported_spec(bundle, prediction, f"Prototype family '{family}' is not supported yet.")

        if family == "common_source":
            return self._build_common_source(bundle, prediction)
        if family == "common_emitter":
            return self._build_common_emitter(bundle, prediction)
        if family == "current_mirror":
            return self._build_current_mirror(bundle, prediction)
        if family == "differential_pair":
            return self._build_differential_pair(bundle, prediction)
        if family == "follower":
            return self._build_follower(bundle, prediction)
        if family == "multistage_amplifier":
            return self._build_multistage_amplifier(bundle, prediction)
        if family == "common_gate_or_base":
            return self._build_common_gate(bundle, prediction)
        if family == "cascode":
            return self._build_cascode(bundle, prediction)
        if family == "inverter_or_logic_gate":
            return self._build_inverter(bundle, prediction)
        if family == "mos_capacitor":
            return self._build_mos_capacitor(bundle, prediction)
        if family == "generic_device_case":
            return self._build_generic_device(bundle, prediction)
        return self._unsupported_spec(bundle, prediction, "No template rule matched.")

    def _base_spec(
        self,
        bundle: BenchmarkBundle,
        prediction: CanonicalPredictionTarget,
        *,
        prototype_family: str,
    ) -> SymbolicProblemSpec:
        return SymbolicProblemSpec(
            id=bundle.gold.id,
            source_problem_label=bundle.gold.source_problem_label,
            prototype_family=prototype_family,
            support_status="supported",
            canonical_problem_type=prediction.canonical_problem_type,
            canonical_topology_family=prediction.canonical_topology_family,
            canonical_tasks=prediction.canonical_tasks,
            canonical_subskills=prediction.canonical_subskills,
            original_topology=bundle.gold.topology,
            analysis_types=bundle.gold.analysis_type,
            requested_outputs=bundle.gold.requested_outputs,
            required_symbolic_elements=bundle.gold.required_symbolic_elements,
            assumptions=bundle.gold.assumptions,
        )

    def _finalize_spec(self, spec: SymbolicProblemSpec) -> SymbolicProblemSpec:
        spec.circuit_ir = self._build_circuit_ir(spec)
        return spec

    def _build_circuit_ir(self, spec: SymbolicProblemSpec) -> CircuitIR:
        nodes = [
            CircuitIRNode(
                name=node.name,
                role=node.role,
                description=node.description,
            )
            for node in spec.nodes
        ]
        devices = [
            CircuitIRDevice(
                name=element.name,
                kind=element.kind,
                connected_nodes=list(element.nodes),
                symbolic_parameters=list(element.symbolic_parameters),
                description=element.description,
            )
            for element in spec.elements
        ]
        connections: list[CircuitIRConnection] = []
        for element in spec.elements:
            for index, node_name in enumerate(element.nodes):
                connections.append(
                    CircuitIRConnection(
                        device_name=element.name,
                        node_name=node_name,
                        connection_role=f"terminal_{index}",
                    )
                )
        return CircuitIR(
            family=spec.prototype_family,
            abstraction_level="family_template_graph",
            nodes=nodes,
            devices=devices,
            connections=connections,
            observables=list(spec.requested_outputs),
            assumptions=list(spec.assumptions),
            notes=[
                "This circuit IR is derived deterministically from the supported family template.",
                "It captures reusable nodes, devices, and connections for downstream structure-aware reasoning.",
            ],
        )

    def _unsupported_spec(
        self,
        bundle: BenchmarkBundle,
        prediction: CanonicalPredictionTarget,
        reason: str,
    ) -> SymbolicProblemSpec:
        spec = self._base_spec(bundle, prediction, prototype_family="unsupported")
        spec.support_status = "unsupported"
        spec.support_reason = reason
        spec.notes.append("Use this row only as future template-expansion input.")
        return self._finalize_spec(spec)

    def _build_common_source(
        self,
        bundle: BenchmarkBundle,
        prediction: CanonicalPredictionTarget,
    ) -> SymbolicProblemSpec:
        spec = self._base_spec(bundle, prediction, prototype_family="single_transistor_common_source")
        spec.nodes = [
            SymbolicNode(name="vin", role="input", description="Small-signal input source node."),
            SymbolicNode(name="vg", role="gate", description="MOS gate bias/signal node."),
            SymbolicNode(name="vd", role="output", description="Drain/output node."),
            SymbolicNode(name="vs", role="source", description="Source reference node."),
            SymbolicNode(name="ac_ground", role="reference", description="AC-grounded supply node."),
            SymbolicNode(name="vdd", role="supply", description="DC supply node treated as AC ground in the small-signal view."),
        ]
        spec.elements = [
            SymbolicElement(
                name="M1_small_signal",
                kind="mos_transistor_small_signal",
                nodes=["vg", "vd", "vs"],
                symbolic_parameters=["g_m", "r_o"],
                description="Main transistor small-signal model with transconductance and output resistance.",
            ),
            SymbolicElement(
                name="R_load",
                kind="resistive_load",
                nodes=["vd", "ac_ground"],
                symbolic_parameters=["R_D_or_equivalent_load"],
                description="Drain-side load seen by the output node.",
            ),
            SymbolicElement(
                name="Bias_network",
                kind="gate_bias_network",
                nodes=["vg", "ac_ground"],
                symbolic_parameters=["R_G_equivalent"],
                description="Equivalent gate-bias network after reducing divider or bias resistors.",
            ),
            SymbolicElement(
                name="Source_degeneration",
                kind="source_degeneration_element",
                nodes=["vs", "ac_ground"],
                symbolic_parameters=["R_S_or_source_impedance"],
                description="Optional source resistance or current-source small-signal impedance.",
            ),
            SymbolicElement(
                name="R_source_drive",
                kind="source_resistance",
                nodes=["vin", "vg"],
                symbolic_parameters=["R_sig"],
                description="Input/source resistance if present in the statement.",
            ),
        ]
        spec.equation_targets = [
            EquationTarget(
                label="input_resistance",
                kind="port_quantity",
                depends_on=["vin", "vg", "R_sig"],
                expression_template="R_in := resistance seen looking into gate/input port.",
            ),
            EquationTarget(
                label="output_resistance",
                kind="port_quantity",
                depends_on=["vd", "g_m", "r_o", "R_D_or_equivalent_load"],
                expression_template="R_out := resistance seen at drain with input source set to zero.",
            ),
            EquationTarget(
                label="midband_bias_to_small_signal_mapping",
                kind="intermediate_relation",
                depends_on=["I_D", "g_m", "r_o", "R_G_equivalent", "R_S_or_source_impedance"],
                expression_template="Map the DC operating point into small-signal parameters and simplify the bias network into its AC equivalent.",
            ),
            EquationTarget(
                label="voltage_gain",
                kind="transfer_quantity",
                depends_on=["g_m", "r_o", "R_D_or_equivalent_load", "R_S_or_source_impedance"],
                expression_template="A_v := v_out / v_in or v_out / v_sig from the common-source small-signal model.",
            ),
            EquationTarget(
                label="effective_transconductance_with_degeneration",
                kind="derived_metric",
                depends_on=["g_m", "R_S_or_source_impedance"],
                expression_template="g_m_eff := effective transconductance after any source degeneration or current-source impedance is incorporated.",
            ),
        ]
        spec.notes.extend(
            [
                "This prototype assumes a single dominant common-source device with one output node.",
                "Bias equations should be solved first when the task set includes find_bias_voltage or determine_operating_region.",
                "When source degeneration is present, gain and output resistance should be expressed both before and after equivalent-resistance reduction if the problem asks for interpretation.",
                "Coupling or bypass capacitors are treated as mid-band shorts unless the task list explicitly includes frequency-response analysis.",
            ]
        )
        return self._finalize_spec(spec)

    def _build_common_emitter(
        self,
        bundle: BenchmarkBundle,
        prediction: CanonicalPredictionTarget,
    ) -> SymbolicProblemSpec:
        spec = self._base_spec(bundle, prediction, prototype_family="single_transistor_common_emitter")
        spec.nodes = [
            SymbolicNode(name="vin", role="input", description="External signal source node."),
            SymbolicNode(name="vb", role="base", description="BJT base input/bias node."),
            SymbolicNode(name="vc", role="output", description="Collector/output node."),
            SymbolicNode(name="ve", role="emitter", description="Emitter node including any degeneration resistor."),
            SymbolicNode(name="ac_ground", role="reference", description="AC-grounded reference node."),
            SymbolicNode(name="vcc", role="supply", description="Collector supply node treated as AC ground in the small-signal view."),
        ]
        spec.elements = [
            SymbolicElement(
                name="Q1_hybrid_pi",
                kind="bjt_hybrid_pi_small_signal",
                nodes=["vb", "vc", "ve"],
                symbolic_parameters=["g_m", "r_pi", "r_o"],
                description="Single-transistor common-emitter hybrid-pi model.",
            ),
            SymbolicElement(
                name="Collector_load",
                kind="collector_load",
                nodes=["vc", "ac_ground"],
                symbolic_parameters=["R_C_or_equivalent_load"],
                description="Collector-side load seen by the output node.",
            ),
            SymbolicElement(
                name="Emitter_degeneration",
                kind="emitter_degeneration_element",
                nodes=["ve", "ac_ground"],
                symbolic_parameters=["R_E_or_small_signal_emitter_impedance"],
                description="Emitter resistor or emitter-side small-signal impedance, including bypassed or unbypassed cases.",
            ),
            SymbolicElement(
                name="Base_bias_network",
                kind="base_bias_network",
                nodes=["vb", "ac_ground"],
                symbolic_parameters=["R_B_equivalent"],
                description="Equivalent Thevenin/Norton bias network at the base after AC reduction.",
            ),
            SymbolicElement(
                name="Signal_source",
                kind="source_drive",
                nodes=["vin", "vb"],
                symbolic_parameters=["R_sig"],
                description="Input source resistance and coupling path into the base node.",
            ),
        ]
        spec.equation_targets = [
            EquationTarget(
                label="input_resistance",
                kind="port_quantity",
                depends_on=["r_pi", "R_B_equivalent", "R_E_or_small_signal_emitter_impedance"],
                expression_template="R_in := resistance seen at the input/base side after including reflected emitter degeneration.",
            ),
            EquationTarget(
                label="output_resistance",
                kind="port_quantity",
                depends_on=["r_o", "R_C_or_equivalent_load"],
                expression_template="R_out := resistance seen at the collector with the input source set to zero.",
            ),
            EquationTarget(
                label="midband_voltage_gain",
                kind="transfer_quantity",
                depends_on=["g_m", "r_pi", "r_o", "R_C_or_equivalent_load", "R_E_or_small_signal_emitter_impedance"],
                expression_template="A_v := mid-band collector voltage gain including collector loading and optional emitter degeneration.",
            ),
            EquationTarget(
                label="bias_to_small_signal_parameter_map",
                kind="intermediate_relation",
                depends_on=["I_C", "g_m", "r_pi", "r_o"],
                expression_template="Map the DC collector current and bias point into hybrid-pi small-signal parameters before solving the gain network.",
            ),
            EquationTarget(
                label="low_frequency_pole_or_miller_effect",
                kind="derived_metric",
                depends_on=["R_sig", "R_B_equivalent", "R_C_or_equivalent_load"],
                expression_template="If coupling, bypass, or transistor capacitances are included, derive the dominant pole or Miller-modified time constant.",
            ),
        ]
        spec.notes.extend(
            [
                "This prototype covers single-transistor BJT common-emitter stages, including divider bias, collector-to-base feedback bias, and emitter degeneration variants.",
                "If the emitter resistor is bypassed, use the bypassed mid-band approximation first and then branch into frequency-response analysis if capacitors are part of the task.",
                "If the problem asks for open-circuit gain, treat the external load as removed while retaining intrinsic collector loading.",
            ]
        )
        return self._finalize_spec(spec)

    def _build_differential_pair(
        self,
        bundle: BenchmarkBundle,
        prediction: CanonicalPredictionTarget,
    ) -> SymbolicProblemSpec:
        spec = self._base_spec(bundle, prediction, prototype_family="matched_differential_pair")
        spec.nodes = [
            SymbolicNode(name="v1", role="input", description="First input/base or gate node."),
            SymbolicNode(name="v2", role="input", description="Second input/base or gate node."),
            SymbolicNode(name="vo1", role="output", description="First collector/drain output node."),
            SymbolicNode(name="vo2", role="output", description="Second collector/drain output node."),
            SymbolicNode(name="vtail", role="tail", description="Shared source/emitter tail node."),
            SymbolicNode(name="ac_ground", role="reference", description="AC-grounded supply node."),
            SymbolicNode(name="vcm", role="common_mode_reference", description="Conceptual common-mode excitation node for common-mode decomposition."),
        ]
        spec.elements = [
            SymbolicElement(
                name="Q_or_M_left",
                kind="differential_device_small_signal",
                nodes=["v1", "vo1", "vtail"],
                symbolic_parameters=["g_m1", "r_o1"],
                description="Left branch small-signal device.",
            ),
            SymbolicElement(
                name="Q_or_M_right",
                kind="differential_device_small_signal",
                nodes=["v2", "vo2", "vtail"],
                symbolic_parameters=["g_m2", "r_o2"],
                description="Right branch small-signal device.",
            ),
            SymbolicElement(
                name="Tail_source",
                kind="tail_current_source_small_signal",
                nodes=["vtail", "ac_ground"],
                symbolic_parameters=["r_tail"],
                description="Finite or ideal tail current source seen in common-mode analysis.",
            ),
            SymbolicElement(
                name="Load_network",
                kind="collector_or_drain_loads",
                nodes=["vo1", "vo2", "ac_ground"],
                symbolic_parameters=["R_C_or_active_load"],
                description="Output-side load network for both branches.",
            ),
            SymbolicElement(
                name="Half_circuit_mapper",
                kind="symmetry_constraint",
                nodes=["v1", "v2", "vo1", "vo2", "vtail"],
                symbolic_parameters=["even_mode_constraint", "odd_mode_constraint"],
                description="Constraint object indicating how the full pair decomposes into differential and common-mode half circuits.",
            ),
        ]
        spec.equation_targets = [
            EquationTarget(
                label="differential_gain",
                kind="transfer_quantity",
                depends_on=["g_m1", "g_m2", "r_o1", "r_o2", "R_C_or_active_load"],
                expression_template="A_dm := differential-mode gain from half-circuit or equivalent differential model.",
            ),
            EquationTarget(
                label="common_mode_gain",
                kind="transfer_quantity",
                depends_on=["r_tail", "R_C_or_active_load"],
                expression_template="A_cm := common-mode gain including finite tail-source resistance.",
            ),
            EquationTarget(
                label="cmrr",
                kind="derived_metric",
                depends_on=["A_dm", "A_cm"],
                expression_template="CMRR := |A_dm / A_cm|.",
            ),
            EquationTarget(
                label="half_circuit_boundary_conditions",
                kind="intermediate_relation",
                depends_on=["even_mode_constraint", "odd_mode_constraint", "r_tail"],
                expression_template="Write the half-circuit boundary conditions for differential and common-mode excitation before solving gains.",
            ),
        ]
        spec.notes.extend(
            [
                "This prototype assumes a matched differential pair unless the problem text explicitly indicates mismatch.",
                "When perform_half_circuit_analysis is present, differential and common-mode half-circuit decomposition is the default reasoning path.",
                "If active loads or mirrors are present, fold them into the effective branch load before simplifying the half circuit.",
            ]
        )
        return self._finalize_spec(spec)

    def _build_current_mirror(
        self,
        bundle: BenchmarkBundle,
        prediction: CanonicalPredictionTarget,
    ) -> SymbolicProblemSpec:
        spec = self._base_spec(bundle, prediction, prototype_family="current_mirror_bias_or_load")
        spec.nodes = [
            SymbolicNode(name="vref", role="reference", description="Reference branch node set by the diode-connected device and bias resistor."),
            SymbolicNode(name="vout", role="output", description="Output branch collector/drain node delivering the mirrored current."),
            SymbolicNode(name="vbias", role="shared_bias", description="Common base/gate bias node tying mirror devices together."),
            SymbolicNode(name="ac_ground", role="reference", description="AC-grounded supply/reference node."),
            SymbolicNode(name="vsupply", role="supply", description="Positive or negative supply node used to generate the mirror reference."),
        ]
        spec.elements = [
            SymbolicElement(
                name="Reference_device",
                kind="diode_connected_reference_device",
                nodes=["vref", "vbias", "ac_ground"],
                symbolic_parameters=["g_m_ref", "r_o_ref", "area_or_WL_ref"],
                description="Diode-connected transistor establishing the reference current and shared bias voltage.",
            ),
            SymbolicElement(
                name="Output_device",
                kind="mirror_output_device",
                nodes=["vout", "vbias", "ac_ground"],
                symbolic_parameters=["g_m_out", "r_o_out", "area_or_WL_out"],
                description="Output transistor receiving the mirrored bias and delivering the mirrored current to the load.",
            ),
            SymbolicElement(
                name="Reference_resistor",
                kind="reference_bias_resistor",
                nodes=["vsupply", "vref"],
                symbolic_parameters=["R_ref"],
                description="Bias resistor or equivalent network that sets the reference branch current.",
            ),
            SymbolicElement(
                name="Load_network",
                kind="mirror_load",
                nodes=["vout", "vsupply", "ac_ground"],
                symbolic_parameters=["R_load_or_output_compliance_network"],
                description="Load attached to the mirrored output branch or the stage being biased by the mirror.",
            ),
        ]
        spec.equation_targets = [
            EquationTarget(
                label="reference_current",
                kind="port_quantity",
                depends_on=["R_ref", "vsupply", "vref"],
                expression_template="I_ref := current set by the bias resistor and the diode-connected reference branch.",
            ),
            EquationTarget(
                label="mirrored_output_current",
                kind="transfer_quantity",
                depends_on=["I_ref", "area_or_WL_ref", "area_or_WL_out"],
                expression_template="I_out := mirrored output current derived from the reference current and device-size ratio.",
            ),
            EquationTarget(
                label="output_compliance_condition",
                kind="derived_metric",
                depends_on=["vout", "r_o_out", "R_load_or_output_compliance_network"],
                expression_template="Determine the output-voltage range for which the mirror remains in its intended operating region.",
            ),
            EquationTarget(
                label="small_signal_output_resistance",
                kind="port_quantity",
                depends_on=["r_o_ref", "r_o_out"],
                expression_template="R_out := small-signal resistance seen looking into the mirrored output branch.",
            ),
            EquationTarget(
                label="mirror_ratio_constraint",
                kind="intermediate_relation",
                depends_on=["area_or_WL_ref", "area_or_WL_out", "g_m_ref", "g_m_out"],
                expression_template="Relate reference and output branch currents through device-ratio constraints before solving the rest of the stage.",
            ),
        ]
        spec.notes.extend(
            [
                "This prototype covers both stand-alone current-source design problems and mirrors embedded inside larger amplifier stages.",
                "If the mirror acts as an active load, solve the mirror bias first and then substitute its small-signal resistance into the surrounding gain stage.",
                "When Early effect or channel-length modulation is neglected, the mirror-ratio relation should still be stated separately from the output-compliance condition.",
            ]
        )
        return self._finalize_spec(spec)

    def _build_follower(
        self,
        bundle: BenchmarkBundle,
        prediction: CanonicalPredictionTarget,
    ) -> SymbolicProblemSpec:
        spec = self._base_spec(bundle, prediction, prototype_family="single_transistor_follower")
        spec.nodes = [
            SymbolicNode(name="vin", role="input", description="Input/base or gate node."),
            SymbolicNode(name="vout", role="output", description="Emitter/source follower output."),
            SymbolicNode(name="vbias", role="bias", description="Bias network node reduced into the input side equivalent."),
            SymbolicNode(name="ac_ground", role="reference", description="AC-grounded supply node."),
        ]
        spec.elements = [
            SymbolicElement(
                name="Follower_device",
                kind="follower_small_signal_device",
                nodes=["vin", "vout", "ac_ground"],
                symbolic_parameters=["g_m", "r_o"],
                description="Emitter/source follower active device.",
            ),
            SymbolicElement(
                name="Follower_load",
                kind="load_element",
                nodes=["vout", "ac_ground"],
                symbolic_parameters=["R_load"],
                description="Output-side load seen by the follower.",
            ),
            SymbolicElement(
                name="Bias_network",
                kind="input_bias_network",
                nodes=["vin", "vbias", "ac_ground"],
                symbolic_parameters=["R_bias_equivalent", "R_sig"],
                description="Equivalent input-side bias and source network driving the follower.",
            ),
        ]
        spec.equation_targets = [
            EquationTarget(
                label="voltage_gain",
                kind="transfer_quantity",
                depends_on=["g_m", "r_o", "R_load"],
                expression_template="A_v := follower voltage gain from input to output node.",
            ),
            EquationTarget(
                label="input_resistance",
                kind="port_quantity",
                depends_on=["g_m", "R_load", "R_bias_equivalent"],
                expression_template="R_in := resistance seen looking into the follower input including reflected output loading.",
            ),
            EquationTarget(
                label="output_resistance",
                kind="port_quantity",
                depends_on=["g_m", "r_o", "R_load"],
                expression_template="R_out := small-signal output resistance seen at the follower output node with the input source set to zero.",
            ),
            EquationTarget(
                label="frequency_or_time_constant",
                kind="derived_metric",
                depends_on=["R_load", "R_bias_equivalent"],
                expression_template="Optional low-frequency or bandwidth relation if capacitors or poles are part of the problem.",
            ),
        ]
        spec.notes.extend(
            [
                "Follower problems often need gain close to unity plus input/output resistance reasoning.",
                "If the statement mixes BJT and MOS follower language, keep the same topological template and swap the small-signal device equations only.",
            ]
        )
        return self._finalize_spec(spec)

    def _build_multistage_amplifier(
        self,
        bundle: BenchmarkBundle,
        prediction: CanonicalPredictionTarget,
    ) -> SymbolicProblemSpec:
        spec = self._base_spec(bundle, prediction, prototype_family="two_stage_amplifier")
        spec.nodes = [
            SymbolicNode(name="vin", role="input", description="External input node."),
            SymbolicNode(name="vx", role="interstage", description="First-stage output / second-stage input."),
            SymbolicNode(name="vout", role="output", description="Final output node."),
            SymbolicNode(name="ac_ground", role="reference", description="AC-grounded supply node."),
            SymbolicNode(name="vbias", role="bias", description="Shared conceptual bias network node for stage-level AC reductions."),
        ]
        spec.elements = [
            SymbolicElement(
                name="Stage1",
                kind="gain_stage_small_signal",
                nodes=["vin", "vx", "ac_ground"],
                symbolic_parameters=["g_m1", "r_o1", "R_load1"],
                description="First gain stage, including its local load.",
            ),
            SymbolicElement(
                name="Stage2",
                kind="gain_stage_small_signal",
                nodes=["vx", "vout", "ac_ground"],
                symbolic_parameters=["g_m2", "r_o2", "R_load2"],
                description="Second gain stage, including output-side loading.",
            ),
            SymbolicElement(
                name="Interstage_coupling",
                kind="interstage_network",
                nodes=["vx", "ac_ground"],
                symbolic_parameters=["R_interstage", "C_interstage_optional"],
                description="Equivalent interstage loading and coupling element between stages.",
            ),
            SymbolicElement(
                name="Bias_network",
                kind="multistage_bias_network",
                nodes=["vbias", "ac_ground"],
                symbolic_parameters=["R_bias_stage1", "R_bias_stage2"],
                description="Reduced small-signal bias network seen by the cascaded stages.",
            ),
        ]
        spec.equation_targets = [
            EquationTarget(
                label="interstage_loading",
                kind="intermediate_relation",
                depends_on=["Stage1", "Stage2"],
                expression_template="Determine how second-stage input loads the first-stage output node.",
            ),
            EquationTarget(
                label="input_resistance",
                kind="port_quantity",
                depends_on=["Stage1"],
                expression_template="R_in := resistance seen at the first-stage input.",
            ),
            EquationTarget(
                label="output_resistance",
                kind="port_quantity",
                depends_on=["Stage2"],
                expression_template="R_out := resistance seen at the final output node.",
            ),
            EquationTarget(
                label="overall_voltage_gain",
                kind="transfer_quantity",
                depends_on=["g_m1", "r_o1", "R_load1", "g_m2", "r_o2", "R_load2", "R_interstage"],
                expression_template="A_v_total := product or loaded composition of stage gains with interstage loading.",
            ),
            EquationTarget(
                label="stage_gain_factorization",
                kind="intermediate_relation",
                depends_on=["g_m1", "r_o1", "R_load1", "g_m2", "r_o2", "R_load2"],
                expression_template="Factor the overall gain into stage-level gains before combining them with the interstage loading relation.",
            ),
        ]
        spec.notes.extend(
            [
                "This prototype focuses on two-stage cascaded amplifier problems.",
                "Intrinsic stage gain and loaded overall gain should both be reported when the wording distinguishes internal and external loading.",
                "If one stage is a buffer/output stage, keep the two-stage topology but treat the second stage with follower-like output resistance reasoning.",
            ]
        )
        return self._finalize_spec(spec)


    def _build_common_gate(
        self,
        bundle: BenchmarkBundle,
        prediction: CanonicalPredictionTarget,
    ) -> SymbolicProblemSpec:
        spec = self._base_spec(bundle, prediction, prototype_family="single_transistor_common_gate")
        spec.nodes = [
            SymbolicNode(name="vin", role="input", description="Small-signal input applied at the source/emitter node."),
            SymbolicNode(name="vs", role="source", description="Source/emitter input node (driven port for a common-gate/base stage)."),
            SymbolicNode(name="vout", role="output", description="Drain/collector output node."),
            SymbolicNode(name="vg_ac_ground", role="reference", description="Gate/base held at a fixed DC bias and AC-grounded."),
            SymbolicNode(name="ac_ground", role="reference", description="AC-grounded supply node."),
        ]
        spec.elements = [
            SymbolicElement(
                name="M1_small_signal",
                kind="mos_or_bjt_transistor_small_signal",
                nodes=["vg_ac_ground", "vout", "vs"],
                symbolic_parameters=["g_m", "r_o"],
                description="Common-gate/base device small-signal model with gate/base AC-grounded.",
            ),
            SymbolicElement(
                name="R_load",
                kind="resistive_load",
                nodes=["vout", "ac_ground"],
                symbolic_parameters=["R_D_or_equivalent_load", "R_L_optional"],
                description="Drain/collector-side load at the output node.",
            ),
            SymbolicElement(
                name="R_source_drive",
                kind="source_resistance",
                nodes=["vin", "vs"],
                symbolic_parameters=["R_sig"],
                description="Source-side drive resistance into the input (source/emitter) port.",
            ),
        ]
        spec.equation_targets = [
            EquationTarget(
                label="midband_bias_to_small_signal_mapping",
                kind="intermediate_relation",
                depends_on=["I_D", "g_m", "r_o"],
                expression_template="Map the DC operating point into small-signal g_m and r_o for the common-gate/base device.",
            ),
            EquationTarget(
                label="input_resistance",
                kind="port_quantity",
                depends_on=["g_m", "r_o", "R_D_or_equivalent_load"],
                expression_template="R_in := resistance looking into the source/emitter port of a common-gate/base stage.",
            ),
            EquationTarget(
                label="output_resistance",
                kind="port_quantity",
                depends_on=["g_m", "r_o", "R_sig", "R_D_or_equivalent_load"],
                expression_template="R_out := resistance at the drain/collector with the input driven through R_sig.",
            ),
            EquationTarget(
                label="voltage_gain",
                kind="transfer_quantity",
                depends_on=["g_m", "r_o", "R_D_or_equivalent_load"],
                expression_template="A_v := non-inverting common-gate/base gain from source input to drain/collector output.",
            ),
        ]
        spec.notes.extend(
            [
                "Common-gate (MOS) and common-base (BJT) share one template: input at the source/emitter, output at the drain/collector, control terminal AC-grounded.",
                "The signature feature is a low input resistance (~1/g_m) and a non-inverting voltage gain.",
            ]
        )
        return self._finalize_spec(spec)

    def _build_cascode(
        self,
        bundle: BenchmarkBundle,
        prediction: CanonicalPredictionTarget,
    ) -> SymbolicProblemSpec:
        spec = self._base_spec(bundle, prediction, prototype_family="cascode_amplifier")
        spec.nodes = [
            SymbolicNode(name="vin", role="input", description="Small-signal input at the bottom (common-source/emitter) device."),
            SymbolicNode(name="vmid", role="internal", description="Cascode node between the input device and the cascode device."),
            SymbolicNode(name="vout", role="output", description="High-impedance cascode output node."),
            SymbolicNode(name="ac_ground", role="reference", description="AC-grounded supply / bias node."),
        ]
        spec.elements = [
            SymbolicElement(
                name="M1_input_small_signal",
                kind="mos_or_bjt_transistor_small_signal",
                nodes=["vin", "vmid", "ac_ground"],
                symbolic_parameters=["g_m1", "r_o1"],
                description="Bottom common-source/emitter input transistor.",
            ),
            SymbolicElement(
                name="M2_cascode_small_signal",
                kind="mos_or_bjt_transistor_small_signal",
                nodes=["vg2_ac_ground", "vout", "vmid"],
                symbolic_parameters=["g_m2", "r_o2"],
                description="Top cascode (common-gate/base) transistor that boosts output resistance.",
            ),
            SymbolicElement(
                name="R_load",
                kind="resistive_load",
                nodes=["vout", "ac_ground"],
                symbolic_parameters=["R_D_or_equivalent_load", "R_L_optional"],
                description="Output-node load or active-load equivalent.",
            ),
            SymbolicElement(
                name="Bias_network",
                kind="gate_bias_network",
                nodes=["vin", "ac_ground"],
                symbolic_parameters=["R_G_equivalent"],
                description="Equivalent input-side bias network for the bottom device.",
            ),
        ]
        spec.equation_targets = [
            EquationTarget(
                label="midband_bias_to_small_signal_mapping",
                kind="intermediate_relation",
                depends_on=["I_D", "g_m1", "r_o1", "g_m2", "r_o2"],
                expression_template="Map the shared bias current into small-signal parameters for both cascode devices.",
            ),
            EquationTarget(
                label="input_resistance",
                kind="port_quantity",
                depends_on=["R_G_equivalent"],
                expression_template="R_in := input resistance set by the bottom-device bias network.",
            ),
            EquationTarget(
                label="output_resistance",
                kind="port_quantity",
                depends_on=["g_m2", "r_o1", "r_o2", "R_D_or_equivalent_load"],
                expression_template="R_out := cascode-boosted output resistance at the output node.",
            ),
            EquationTarget(
                label="voltage_gain",
                kind="transfer_quantity",
                depends_on=["g_m1", "g_m2", "r_o1", "r_o2", "R_D_or_equivalent_load"],
                expression_template="A_v := - g_m1 * (cascode output resistance in parallel with the load).",
            ),
        ]
        spec.notes.extend(
            [
                "Cascode = common-source/emitter input device stacked under a common-gate/base device.",
                "The cascode device multiplies the input device's output resistance by roughly g_m2*r_o2, giving a high intrinsic gain.",
            ]
        )
        return self._finalize_spec(spec)


    def _build_inverter(
        self,
        bundle: BenchmarkBundle,
        prediction: CanonicalPredictionTarget,
    ) -> SymbolicProblemSpec:
        spec = self._base_spec(bundle, prediction, prototype_family="cmos_inverter")
        spec.nodes = [
            SymbolicNode(name="vin", role="input", description="Inverter input (both gates)."),
            SymbolicNode(name="vout", role="output", description="Inverter output node."),
            SymbolicNode(name="vdd", role="supply", description="Positive supply rail."),
            SymbolicNode(name="gnd", role="reference", description="Ground rail."),
        ]
        spec.elements = [
            SymbolicElement(
                name="M_pulldown",
                kind="nmos_large_signal",
                nodes=["vin", "vout", "gnd"],
                symbolic_parameters=["k_n", "V_TN"],
                description="Pull-down NMOS driver (k_n = K_N * (W/L)_n).",
            ),
            SymbolicElement(
                name="M_pullup",
                kind="pmos_or_load_large_signal",
                nodes=["vin", "vout", "vdd"],
                symbolic_parameters=["k_p", "V_TP"],
                description="Pull-up PMOS (CMOS) or load device (NMOS-load inverter), k_p = K_P * (W/L)_p.",
            ),
            SymbolicElement(
                name="C_load",
                kind="load_capacitor",
                nodes=["vout", "gnd"],
                symbolic_parameters=["C_L"],
                description="Output load capacitance (sets dynamic behavior; not part of the DC transfer).",
            ),
        ]
        spec.equation_targets = [
            EquationTarget(
                label="operating_regions_at_switching_point",
                kind="operating_region",
                depends_on=["V_M", "V_TN", "V_TP", "V_DD"],
                expression_template="At V_M both transistors are in saturation; state the region conditions.",
            ),
            EquationTarget(
                label="switching_point_V_M",
                kind="bias_quantity",
                depends_on=["k_n", "k_p", "V_TN", "V_TP", "V_DD"],
                expression_template="V_M from equating saturation drain currents of the two devices.",
            ),
            EquationTarget(
                label="device_sizing_condition",
                kind="ratio_constraint",
                depends_on=["k_n", "k_p"],
                expression_template="Sizing/ratio condition to place V_M (symmetric design needs k_n = k_p).",
            ),
            EquationTarget(
                label="small_signal_gain_at_V_M",
                kind="transfer_quantity",
                depends_on=["g_mn", "g_mp", "r_on", "r_op"],
                expression_template="A_v at V_M with both devices saturated.",
            ),
            EquationTarget(
                label="logic_levels",
                kind="derived_metric",
                depends_on=["V_DD"],
                expression_template="Full-swing CMOS logic levels V_OH and V_OL.",
            ),
            EquationTarget(
                label="noise_margins",
                kind="derived_metric",
                depends_on=["V_OH", "V_OL", "V_IH", "V_IL"],
                expression_template="Noise margins from the VTC unity-gain points and logic levels.",
            ),
        ]
        spec.notes.extend(
            [
                "Inverter analysis is large-signal: the DC transfer characteristic and switching point come first, then the small-signal gain is evaluated at V_M.",
                "CMOS pull-up gives rail-to-rail logic levels; an NMOS-load (ratioed) inverter sets V_OL by the device ratio instead.",
            ]
        )
        return self._finalize_spec(spec)

    def _build_mos_capacitor(
        self,
        bundle: BenchmarkBundle,
        prediction: CanonicalPredictionTarget,
    ) -> SymbolicProblemSpec:
        spec = self._base_spec(bundle, prediction, prototype_family="mos_capacitor")
        spec.nodes = [
            SymbolicNode(name="gate", role="gate", description="Gate electrode."),
            SymbolicNode(name="body", role="body", description="Semiconductor body/substrate."),
            SymbolicNode(name="oxide", role="dielectric", description="Gate oxide layer."),
        ]
        spec.elements = [
            SymbolicElement(
                name="gate_oxide",
                kind="oxide_capacitor",
                nodes=["gate", "oxide"],
                symbolic_parameters=["epsilon_ox", "t_ox"],
                description="Gate oxide of thickness t_ox and permittivity epsilon_ox.",
            ),
            SymbolicElement(
                name="semiconductor_body",
                kind="doped_semiconductor",
                nodes=["body"],
                symbolic_parameters=["N_doping", "n_i", "epsilon_si"],
                description="Doped silicon body with carrier concentration and intrinsic concentration n_i.",
            ),
        ]
        spec.equation_targets = [
            EquationTarget(
                label="oxide_capacitance",
                kind="bias_quantity",
                depends_on=["epsilon_ox", "t_ox"],
                expression_template="C_ox := epsilon_ox / t_ox per unit area.",
            ),
            EquationTarget(
                label="bulk_potential",
                kind="bias_quantity",
                depends_on=["N_doping", "n_i"],
                expression_template="phi_F := (kT/q) * ln(N/n_i).",
            ),
            EquationTarget(
                label="flat_band_voltage",
                kind="bias_quantity",
                depends_on=["phi_ms", "Q_f", "C_ox"],
                expression_template="V_FB := phi_ms - Q_f / C_ox.",
            ),
            EquationTarget(
                label="depletion_charge_and_width",
                kind="bias_quantity",
                depends_on=["epsilon_si", "N_doping", "phi_F"],
                expression_template="Maximum depletion width and depletion charge at threshold.",
            ),
            EquationTarget(
                label="threshold_voltage",
                kind="bias_quantity",
                depends_on=["V_FB", "phi_F", "Q_dep_max", "C_ox"],
                expression_template="V_T := V_FB + 2*phi_F + Q_dep_max / C_ox.",
            ),
            EquationTarget(
                label="inversion_sheet_charge",
                kind="derived_metric",
                depends_on=["C_ox", "V_GS", "V_T"],
                expression_template="Q_inv := C_ox * (V_GS - V_T) above threshold.",
            ),
        ]
        spec.notes.extend(
            [
                "MOS-capacitor analysis is device electrostatics, not amplifier analysis: oxide capacitance, band bending, threshold, depletion, and inversion charge.",
                "Body effect (nonzero V_SB) shifts the threshold via the body-effect term.",
            ]
        )
        return self._finalize_spec(spec)

    def _build_generic_device(
        self,
        bundle: BenchmarkBundle,
        prediction: CanonicalPredictionTarget,
    ) -> SymbolicProblemSpec:
        spec = self._base_spec(bundle, prediction, prototype_family="mos_device_parameter_extraction")
        spec.nodes = [
            SymbolicNode(name="gate", role="gate", description="MOS gate terminal."),
            SymbolicNode(name="drain", role="output", description="Drain terminal."),
            SymbolicNode(name="source", role="reference", description="Source terminal."),
        ]
        spec.elements = [
            SymbolicElement(
                name="M_device",
                kind="mos_transistor",
                nodes=["gate", "drain", "source"],
                symbolic_parameters=["mu_e", "epsilon_ox", "t_ox", "W_over_L", "V_OV", "I_D"],
                description="MOS device whose process and bias parameters are being extracted or sized.",
            ),
        ]
        spec.equation_targets = [
            EquationTarget(
                label="oxide_capacitance",
                kind="bias_quantity",
                depends_on=["epsilon_ox", "t_ox"],
                expression_template="C_ox := epsilon_ox / t_ox.",
            ),
            EquationTarget(
                label="process_transconductance_K",
                kind="bias_quantity",
                depends_on=["mu_e", "C_ox", "W_over_L"],
                expression_template="K := mu_e * C_ox * (W/L).",
            ),
            EquationTarget(
                label="bias_drain_current",
                kind="bias_quantity",
                depends_on=["K", "V_OV"],
                expression_template="I_D := (K/2) * V_OV^2 in saturation.",
            ),
            EquationTarget(
                label="transconductance_g_m",
                kind="derived_metric",
                depends_on=["K", "I_D", "V_OV"],
                expression_template="g_m := K * V_OV = sqrt(2 * K * I_D).",
            ),
            EquationTarget(
                label="device_width_sizing",
                kind="derived_metric",
                depends_on=["target_g_m", "K", "L"],
                expression_template="Solve the (W/L) / W needed to hit a target g_m or I_D.",
            ),
        ]
        spec.notes.extend(
            [
                "This generic device-case template handles MOS parameter-extraction and sizing problems (process K, width, g_m, bias point).",
                "It emits the standard square-law saturation relations; rows that are really stage-analysis problems should be re-routed once parsing improves.",
            ]
        )
        return self._finalize_spec(spec)


def build_symbolic_specs(
    gold_entries: list[GoldBenchmarkEntry],
    canonical_entries: list[CanonicalBenchmarkEntry],
) -> list[SymbolicProblemSpec]:
    """Generate symbolic prototype specs using the canonical rule-based parser."""
    canonical_by_id = {entry.id: entry for entry in canonical_entries}
    problem_types = sorted({entry.canonical_problem_type for entry in canonical_entries if entry.canonical_problem_type})
    topologies = sorted({entry.canonical_topology_family for entry in canonical_entries if entry.canonical_topology_family})
    tasks = sorted({task for entry in canonical_entries for task in entry.canonical_tasks if task})
    subskills = sorted({item for entry in canonical_entries for item in entry.canonical_subskills if item})
    prior_maps = build_canonical_prior_maps(canonical_entries)
    parser = CanonicalRuleBasedParser(
        ontology=CanonicalLabelOntology(
            problem_types=problem_types,
            topologies=topologies,
            tasks=tasks,
            subskills=subskills,
            tasks_by_problem_type=prior_maps["tasks_by_problem_type"],
            tasks_by_topology=prior_maps["tasks_by_topology"],
            subskills_by_problem_type=prior_maps["subskills_by_problem_type"],
            subskills_by_topology=prior_maps["subskills_by_topology"],
        )
    )
    builder = SymbolicTemplateBuilder()
    specs: list[SymbolicProblemSpec] = []
    for gold_entry in gold_entries:
        canonical_entry = canonical_by_id.get(gold_entry.id)
        if canonical_entry is None:
            continue
        prediction = parser.predict(canonical_entry)
        specs.append(builder.build(BenchmarkBundle(gold=gold_entry, canonical=canonical_entry), prediction))
    return specs

"""Equation assembly layer for symbolic CircuitModeler prototypes."""

from __future__ import annotations

import re
from collections.abc import Callable

from .models import (
    AssembledEquation,
    BoundSymbolicParameter,
    EquationAssemblyResult,
    ReducedEquivalent,
    SymbolicElement,
    SymbolicProblemSpec,
)


class EquationAssembler:
    """Turn symbolic prototype specs into solver-oriented symbolic equation bundles."""

    def assemble(self, spec: SymbolicProblemSpec, *, source_text: str | None = None) -> EquationAssemblyResult:
        excerpt = None
        if source_text:
            excerpt = source_text.strip().replace("\n", " ")[:240]

        if spec.support_status != "supported":
            return EquationAssemblyResult(
                spec_id=spec.id,
                prototype_family=spec.prototype_family,
                support_status=spec.support_status,
                assembly_status="unsupported",
                assembly_mode="none",
                source_text_excerpt=excerpt,
                target_outputs=[target.label for target in spec.equation_targets],
                warnings=[spec.support_reason or "Symbolic prototype family is not supported."],
                notes=["Equation assembly is skipped for unsupported prototype families."],
            )

        dispatcher: dict[str, Callable[[SymbolicProblemSpec, str], EquationAssemblyResult]] = {
            "single_transistor_common_source": self._assemble_common_source,
            "single_transistor_common_emitter": self._assemble_common_emitter,
            "single_transistor_follower": self._assemble_follower,
            "matched_differential_pair": self._assemble_differential_pair,
            "two_stage_amplifier": self._assemble_two_stage_amplifier,
            "current_mirror_bias_or_load": self._assemble_current_mirror,
            "single_transistor_common_gate": self._assemble_common_gate,
            "cascode_amplifier": self._assemble_cascode,
            "cmos_inverter": self._assemble_inverter,
            "mos_capacitor": self._assemble_mos_capacitor,
            "mos_device_parameter_extraction": self._assemble_generic_extraction,
        }
        builder = dispatcher.get(spec.prototype_family)
        if builder is None:
            return EquationAssemblyResult(
                spec_id=spec.id,
                prototype_family=spec.prototype_family,
                support_status=spec.support_status,
                assembly_status="not_implemented",
                assembly_mode="unmapped_family",
                source_text_excerpt=excerpt,
                target_outputs=[target.label for target in spec.equation_targets],
                warnings=[f"No equation assembler is mapped for family '{spec.prototype_family}'."],
            )
        return builder(spec, source_text or "")

    def _assemble_common_source(self, spec: SymbolicProblemSpec, source_text: str) -> EquationAssemblyResult:
        flags = self._common_stage_flags(source_text, spec)
        params = self._bind_parameters(spec)
        selected_targets = self._selected_target_labels(spec)
        is_frequency_problem = self._is_frequency_problem(spec)
        r_load_expr = self._parallel_expr("R_D_or_equivalent_load", "R_L_optional" if flags["external_load"] else None)
        r_source_expr = "R_S_or_source_impedance" if flags["degeneration"] else "0"
        reduced: list[ReducedEquivalent] = [
            ReducedEquivalent(
                label="R_load_eq",
                expression=r_load_expr,
                source_parameters=["R_D_or_equivalent_load"] + (["R_L_optional"] if flags["external_load"] else []),
                description="Drain/output loading after combining the intrinsic drain resistor and any external load.",
            ),
            ReducedEquivalent(
                label="R_gate_bias_eq",
                expression="R_G_equivalent",
                source_parameters=["R_G_equivalent"],
                description="Equivalent small-signal gate-bias resistance after any divider reduction.",
            ),
            ReducedEquivalent(
                label="R_source_eq",
                expression=r_source_expr,
                source_parameters=["R_S_or_source_impedance"] if flags["degeneration"] else [],
                description="Source-side degeneration or current-source small-signal impedance seen by the common-source device.",
            ),
        ]
        gm_eff = "g_m" if not flags["degeneration"] else "g_m / (1 + g_m * R_source_eq)"
        all_equations = [
            AssembledEquation(
                label="load_reduction",
                expression=f"R_load_eq := {r_load_expr}",
                depends_on=["R_D_or_equivalent_load"] + (["R_L_optional"] if flags["external_load"] else []),
                derivation_kind="reduction",
                description="Reduce all drain-side loading into one equivalent resistance at the output node.",
            ),
            AssembledEquation(
                label="gate_bias_reduction",
                expression="R_gate_bias_eq := R_G_equivalent",
                depends_on=["R_G_equivalent"],
                derivation_kind="reduction",
                description="Use the reduced gate-bias equivalent seen by the MOS gate in the mid-band model.",
            ),
            AssembledEquation(
                label="source_reduction",
                expression=f"R_source_eq := {r_source_expr}",
                depends_on=["R_S_or_source_impedance"] if flags["degeneration"] else [],
                derivation_kind="reduction",
                description="Reduce the source-side degeneration or current-source impedance into one effective term.",
            ),
            AssembledEquation(
                label="midband_bias_to_small_signal_mapping",
                expression="g_m := dI_D/dV_GS at the operating point, r_o := 1 / (lambda * I_D) or the given small-signal output resistance",
                depends_on=["I_D", "g_m", "r_o"],
                derivation_kind="parameter_mapping",
                description="Map the DC operating point into the MOS small-signal parameters before AC reduction.",
            ),
            AssembledEquation(
                label="effective_transconductance_with_degeneration",
                expression=f"g_m_eff := {gm_eff}",
                depends_on=["g_m", "R_source_eq"],
                derivation_kind="reduction",
                description="Effective transconductance after folding in source degeneration when present.",
            ),
            AssembledEquation(
                label="input_resistance",
                expression="R_in := R_gate_bias_eq",
                depends_on=["R_gate_bias_eq"],
                derivation_kind="port_quantity",
                description="Gate current is approximately zero in the mid-band MOS model, so the input sees the bias network.",
            ),
            AssembledEquation(
                label="output_resistance",
                expression="R_out := R_load_eq || r_o",
                depends_on=["R_load_eq", "r_o"],
                derivation_kind="port_quantity",
                description="Small-signal output resistance at the drain with the input source set to zero.",
            ),
            AssembledEquation(
                label="voltage_gain",
                expression="A_v := - g_m_eff * (R_load_eq || r_o)",
                depends_on=["g_m_eff", "R_load_eq", "r_o"],
                derivation_kind="transfer_quantity",
                description="Mid-band common-source gain after reduction into effective load and optional source degeneration.",
            ),
        ]
        equations = self._filter_equations(all_equations, selected_targets)
        warnings = self._target_gap_warnings(
            spec,
            equations,
            frequency_warning=(
                "Capacitors were detected and frequency-response outputs were requested, but this pass keeps a mid-band approximation and does not yet solve poles or zeros."
                if flags["capacitive"] and is_frequency_problem
                else None
            ),
            bias_warning=None,
        )
        return self._result(
            spec,
            source_text,
            assembly_mode="single_stage_frequency_limited" if is_frequency_problem else ("single_stage_bias_to_midband" if self._is_bias_problem(spec) else "single_stage_midband"),
            params=params,
            reduced=reduced,
            equations=equations,
            warnings=warnings,
            active_elements=self._active_elements(spec, flags, family="common_source"),
            notes=[
                "Equation assembly is role-based: the raw problem may contain multiple explicit resistors, but the solver first reduces them into load, bias, and source-side equivalents.",
                "Common-source equations are now emitted in textbook order: reductions first, parameter mapping second, target equations last.",
            ],
        )

    def _assemble_common_emitter(self, spec: SymbolicProblemSpec, source_text: str) -> EquationAssemblyResult:
        flags = self._common_stage_flags(source_text, spec)
        params = self._bind_parameters(spec)
        selected_targets = self._selected_target_labels(spec)
        is_frequency_problem = self._is_frequency_problem(spec)
        r_collector_expr = self._parallel_expr("R_C_or_equivalent_load", "R_L_optional" if flags["external_load"] else None)
        r_emitter_expr = "R_E_or_small_signal_emitter_impedance" if flags["degeneration"] else "0"
        reduced = [
            ReducedEquivalent(
                label="R_collector_eq",
                expression=r_collector_expr,
                source_parameters=["R_C_or_equivalent_load"] + (["R_L_optional"] if flags["external_load"] else []),
                description="Equivalent collector loading after combining collector resistor and any external load.",
            ),
            ReducedEquivalent(
                label="R_base_bias_eq",
                expression="R_B_equivalent",
                source_parameters=["R_B_equivalent"],
                description="Equivalent Thevenin resistance seen at the BJT base node.",
            ),
            ReducedEquivalent(
                label="R_emitter_eq",
                expression=r_emitter_expr,
                source_parameters=["R_E_or_small_signal_emitter_impedance"] if flags["degeneration"] else [],
                description="Emitter-side degeneration impedance seen by the transistor in the small-signal model.",
            ),
        ]
        reflected_emitter = "(beta_plus_1) * R_emitter_eq" if flags["degeneration"] else "0"
        all_equations = [
            AssembledEquation(
                label="collector_reduction",
                expression=f"R_collector_eq := {r_collector_expr}",
                depends_on=["R_C_or_equivalent_load"] + (["R_L_optional"] if flags["external_load"] else []),
                derivation_kind="reduction",
                description="Reduce collector-side loading into one equivalent term.",
            ),
            AssembledEquation(
                label="base_bias_reduction",
                expression="R_base_bias_eq := R_B_equivalent",
                depends_on=["R_B_equivalent"],
                derivation_kind="reduction",
                description="Use the Thevenin-equivalent base resistance in the input small-signal model.",
            ),
            AssembledEquation(
                label="emitter_reduction",
                expression=f"R_emitter_eq := {r_emitter_expr}",
                depends_on=["R_E_or_small_signal_emitter_impedance"] if flags["degeneration"] else [],
                derivation_kind="reduction",
                description="Reduce the emitter-side degeneration network into one effective small-signal impedance.",
            ),
            AssembledEquation(
                label="bias_to_small_signal_parameter_map",
                expression="g_m := I_C / V_T, r_pi := beta / g_m, r_o := V_A / I_C or the given small-signal output resistance",
                depends_on=["I_C", "g_m", "r_pi", "r_o"],
                derivation_kind="parameter_mapping",
                description="Map DC collector current into hybrid-pi parameters before assembling the AC network.",
            ),
            AssembledEquation(
                label="input_resistance",
                expression=f"R_in := R_base_bias_eq || (r_pi + {reflected_emitter})",
                depends_on=["R_base_bias_eq", "r_pi", "R_emitter_eq"],
                derivation_kind="port_quantity",
                description="Base-side input resistance after reflecting emitter degeneration into the base.",
            ),
            AssembledEquation(
                label="output_resistance",
                expression="R_out := R_collector_eq || r_o",
                depends_on=["R_collector_eq", "r_o"],
                derivation_kind="port_quantity",
                description="Collector-side output resistance with the input source set to zero.",
            ),
            AssembledEquation(
                label="midband_voltage_gain",
                expression="A_v := - g_m * (R_collector_eq || r_o) / (1 + g_m * R_emitter_eq)",
                depends_on=["g_m", "R_collector_eq", "r_o", "R_emitter_eq"],
                derivation_kind="transfer_quantity",
                description="Common-emitter mid-band gain with optional emitter degeneration retained in the denominator.",
            ),
        ]
        equations = self._filter_equations(all_equations, selected_targets)
        warnings = self._target_gap_warnings(
            spec,
            equations,
            frequency_warning=(
                "Frequency-response outputs were requested, but this pass still leaves capacitor-driven pole calculations as follow-on work."
                if flags["capacitive"] and is_frequency_problem
                else None
            ),
            bias_warning=None,
        )
        return self._result(
            spec,
            source_text,
            assembly_mode="single_stage_frequency_limited" if is_frequency_problem else ("single_stage_bias_to_midband" if self._is_bias_problem(spec) else "single_stage_midband"),
            params=params,
            reduced=reduced,
            equations=equations,
            warnings=warnings,
            active_elements=self._active_elements(spec, flags, family="common_emitter"),
            notes=[
                "Collector, base-bias, and emitter-side resistor counts may vary in the raw problem. The engine first reduces them into role-level equivalents before assembling gain and resistance equations.",
                "Common-emitter equations are emitted in reduction -> parameter map -> target-output order to match standard textbook derivations.",
            ],
        )

    def _assemble_follower(self, spec: SymbolicProblemSpec, source_text: str) -> EquationAssemblyResult:
        flags = self._follower_flags(source_text, spec)
        params = self._bind_parameters(spec)
        selected_targets = self._selected_target_labels(spec)
        is_frequency_problem = self._is_frequency_problem(spec)
        r_load_expr = self._parallel_expr("R_load", "R_external_optional" if flags["external_load"] else None)
        reduced = [
            ReducedEquivalent(
                label="R_out_load_eq",
                expression=r_load_expr,
                source_parameters=["R_load"] + (["R_external_optional"] if flags["external_load"] else []),
                description="Net output loading seen by the follower output node.",
            ),
            ReducedEquivalent(
                label="R_input_bias_eq",
                expression="R_bias_equivalent || R_sig",
                source_parameters=["R_bias_equivalent", "R_sig"],
                description="Equivalent input-side drive and bias network.",
            ),
        ]
        all_equations = [
            AssembledEquation(
                label="output_load_reduction",
                expression=f"R_out_load_eq := {r_load_expr}",
                depends_on=["R_load"] + (["R_external_optional"] if flags["external_load"] else []),
                derivation_kind="reduction",
                description="Reduce all output-side loading of the follower into one equivalent term.",
            ),
            AssembledEquation(
                label="input_network_reduction",
                expression="R_input_bias_eq := R_bias_equivalent || R_sig",
                depends_on=["R_bias_equivalent", "R_sig"],
                derivation_kind="reduction",
                description="Reduce the input drive and bias network into one equivalent resistance.",
            ),
            AssembledEquation(
                label="voltage_gain",
                expression="A_v := (g_m * R_out_load_eq) / (1 + g_m * R_out_load_eq)",
                depends_on=["g_m", "R_out_load_eq"],
                derivation_kind="transfer_quantity",
                description="Follower gain approaches unity when the device transconductance times load is large.",
            ),
            AssembledEquation(
                label="input_resistance",
                expression="R_in := R_input_bias_eq || (r_pi_or_gate_open + reflected_output_loading)",
                depends_on=["R_input_bias_eq", "R_out_load_eq"],
                derivation_kind="port_quantity",
                description="Input resistance combines the drive network with the reflected output loading of the follower.",
            ),
            AssembledEquation(
                label="output_resistance",
                expression="R_out := (1 / g_m) || r_o || R_out_load_eq",
                depends_on=["g_m", "r_o", "R_out_load_eq"],
                derivation_kind="port_quantity",
                description="Follower output resistance is reduced by local current feedback at the output node.",
            ),
        ]
        equations = self._filter_equations(all_equations, selected_targets)
        warnings = self._target_gap_warnings(
            spec,
            equations,
            frequency_warning=(
                "Frequency-response outputs were requested, but the current follower assembler still records only the mid-band relation."
                if flags["capacitive"] and is_frequency_problem
                else None
            ),
            bias_warning=None,
        )
        return self._result(
            spec,
            source_text,
            assembly_mode="single_stage_buffer_frequency_limited" if is_frequency_problem else "single_stage_buffer",
            params=params,
            reduced=reduced,
            equations=equations,
            warnings=warnings,
            active_elements=self._active_elements(spec, flags, family="follower"),
            notes=[
                "The follower assembler keeps one topology template and swaps only the small-signal device equations when the statement is BJT- versus MOS-flavored.",
                "Follower equations are now emitted in the same solver-ready order as the amplifier families: reductions first, target equations second.",
            ],
        )

    def _assemble_differential_pair(self, spec: SymbolicProblemSpec, source_text: str) -> EquationAssemblyResult:
        params = self._bind_parameters(spec)
        selected_targets = self._selected_target_labels(spec)
        reduced = [
            ReducedEquivalent(
                label="g_m_diff",
                expression="(g_m1 + g_m2) / 2",
                source_parameters=["g_m1", "g_m2"],
                description="Matched-pair effective transconductance used in symmetric differential-mode equations.",
            ),
            ReducedEquivalent(
                label="R_branch_load_eq",
                expression="R_C_or_active_load",
                source_parameters=["R_C_or_active_load"],
                description="Effective branch load after collapsing passive or active branch loads.",
            ),
        ]
        equations = [
            AssembledEquation(
                label="half_circuit_boundary_conditions",
                expression="Differential mode: vtail = 0 by symmetry; common mode: solve with finite r_tail and matched branch excitation.",
                depends_on=["even_mode_constraint", "odd_mode_constraint", "r_tail"],
                derivation_kind="mode_decomposition",
                description="State the half-circuit conditions before deriving differential or common-mode responses.",
            ),
            AssembledEquation(
                label="differential_gain",
                expression="A_dm := - g_m_diff * (R_branch_load_eq || r_o1 || r_o2)",
                depends_on=["g_m_diff", "R_branch_load_eq", "r_o1", "r_o2"],
                derivation_kind="transfer_quantity",
                description="First-order differential gain from the matched half-circuit model.",
            ),
            AssembledEquation(
                label="common_mode_gain",
                expression="A_cm := - R_branch_load_eq / (2 * r_tail + source_or_emitter_feedback_term)",
                depends_on=["R_branch_load_eq", "r_tail"],
                derivation_kind="transfer_quantity",
                description="First-order common-mode gain showing the role of finite tail resistance.",
            ),
            AssembledEquation(
                label="cmrr",
                expression="CMRR := |A_dm / A_cm|",
                depends_on=["A_dm", "A_cm"],
                derivation_kind="derived_metric",
                description="Common-mode rejection ratio after differential and common-mode gains are assembled.",
            ),
        ]
        equations = self._filter_equations(equations, selected_targets)
        return self._result(
            spec,
            source_text,
            assembly_mode="half_circuit",
            params=params,
            reduced=reduced,
            equations=equations,
            warnings=self._target_gap_warnings(
                spec,
                equations,
                generic_warnings=["This first pass assumes a matched pair and first-order half-circuit reduction."],
            ),
            active_elements=[element.name for element in spec.elements],
            notes=["Differential-pair assembly is already target-driven: only the requested gain and CMRR relations need to be carried downstream."],
        )

    def _assemble_two_stage_amplifier(self, spec: SymbolicProblemSpec, source_text: str) -> EquationAssemblyResult:
        params = self._bind_parameters(spec)
        selected_targets = self._selected_target_labels(spec)
        reduced = [
            ReducedEquivalent(
                label="A_v1",
                expression="- g_m1 * (R_load1 || r_o1)",
                source_parameters=["g_m1", "R_load1", "r_o1"],
                description="First-stage unloaded or locally loaded small-signal gain.",
            ),
            ReducedEquivalent(
                label="A_v2",
                expression="- g_m2 * (R_load2 || r_o2)",
                source_parameters=["g_m2", "R_load2", "r_o2"],
                description="Second-stage unloaded or locally loaded small-signal gain.",
            ),
            ReducedEquivalent(
                label="R_interstage_eq",
                expression="R_interstage || R_in_stage2",
                source_parameters=["R_interstage"],
                description="Equivalent loading seen by the first-stage output because of the interstage network and second-stage input.",
            ),
        ]
        equations = [
            AssembledEquation(
                label="interstage_loading",
                expression="A_v1_loaded := A_v1 * loading_factor(R_interstage_eq)",
                depends_on=["A_v1", "R_interstage_eq"],
                derivation_kind="stage_composition",
                description="Load the first stage by the interstage network and second-stage input before combining stage gains.",
            ),
            AssembledEquation(
                label="stage_gain_factorization",
                expression="A_v_total := A_v1_loaded * A_v2",
                depends_on=["A_v1_loaded", "A_v2"],
                derivation_kind="stage_composition",
                description="Factor overall gain into stage-level contributions instead of deriving one monolithic expression immediately.",
            ),
            AssembledEquation(
                label="overall_voltage_gain",
                expression="A_v_total := A_v1_loaded * A_v2",
                depends_on=["A_v1_loaded", "A_v2"],
                derivation_kind="transfer_quantity",
                description="Overall two-stage voltage gain after first-stage loading and second-stage gain are combined.",
            ),
            AssembledEquation(
                label="input_resistance",
                expression="R_in := R_in_stage1",
                depends_on=["R_in_stage1"],
                derivation_kind="port_quantity",
                description="First-stage input resistance dominates the amplifier input port.",
            ),
            AssembledEquation(
                label="output_resistance",
                expression="R_out := R_load2 || r_o2",
                depends_on=["R_load2", "r_o2"],
                derivation_kind="port_quantity",
                description="Final-stage output resistance at the overall amplifier output node.",
            ),
        ]
        equations = self._filter_equations(equations, selected_targets)
        return self._result(
            spec,
            source_text,
            assembly_mode="stage_composition",
            params=params,
            reduced=reduced,
            equations=equations,
            warnings=self._target_gap_warnings(
                spec,
                equations,
                generic_warnings=["This first pass assumes the two-stage problem can be decomposed cleanly into stage gains plus interstage loading."],
            ),
            active_elements=[element.name for element in spec.elements],
            notes=["Two-stage assembly should stay compositional. That will make later solver and explanation layers much easier to debug."],
        )

    def _assemble_current_mirror(self, spec: SymbolicProblemSpec, source_text: str) -> EquationAssemblyResult:
        params = self._bind_parameters(spec)
        selected_targets = self._selected_target_labels(spec)
        reduced = [
            ReducedEquivalent(
                label="mirror_ratio",
                expression="area_or_WL_out / area_or_WL_ref",
                source_parameters=["area_or_WL_out", "area_or_WL_ref"],
                description="Nominal current-mirror ratio from device sizing.",
            ),
            ReducedEquivalent(
                label="R_output_branch_eq",
                expression="R_load_or_output_compliance_network || r_o_out",
                source_parameters=["R_load_or_output_compliance_network", "r_o_out"],
                description="Effective small-signal loading seen at the output branch.",
            ),
        ]
        equations = [
            AssembledEquation(
                label="reference_current",
                expression="I_ref := (V_supply_effective - V_ref_branch_drop) / R_ref",
                depends_on=["R_ref", "vsupply", "vref"],
                derivation_kind="bias_quantity",
                description="Reference current set by the bias resistor and diode-connected branch.",
            ),
            AssembledEquation(
                label="mirror_ratio_constraint",
                expression="mirror_ratio := area_or_WL_out / area_or_WL_ref",
                depends_on=["area_or_WL_out", "area_or_WL_ref"],
                derivation_kind="ratio_constraint",
                description="Nominal mirror ratio that links the output branch current to the reference branch current.",
            ),
            AssembledEquation(
                label="mirrored_output_current",
                expression="I_out := mirror_ratio * I_ref",
                depends_on=["mirror_ratio", "I_ref"],
                derivation_kind="transfer_quantity",
                description="Mirror output current derived from the reference current and device-size ratio.",
            ),
            AssembledEquation(
                label="small_signal_output_resistance",
                expression="R_out := r_o_ref || r_o_out || R_load_or_output_compliance_network",
                depends_on=["r_o_ref", "r_o_out", "R_load_or_output_compliance_network"],
                derivation_kind="port_quantity",
                description="First-order output resistance of the current mirror output branch.",
            ),
            AssembledEquation(
                label="output_compliance_condition",
                expression="Maintain output transistor in intended region: v_out must satisfy the device overdrive or V_CE headroom constraint.",
                depends_on=["vout", "R_output_branch_eq"],
                derivation_kind="operating_region",
                description="Compliance condition for the mirror acting as a bias source or active load.",
            ),
        ]
        equations = self._filter_equations(equations, selected_targets)
        return self._result(
            spec,
            source_text,
            assembly_mode="mirror_bias_and_small_signal",
            params=params,
            reduced=reduced,
            equations=equations,
            warnings=self._target_gap_warnings(
                spec,
                equations,
                generic_warnings=["This first pass assumes a simple reference branch plus one mirrored output branch."],
            ),
            active_elements=[element.name for element in spec.elements],
            notes=["When the mirror is embedded as an active load, this assembly output should be substituted into the surrounding stage rather than solved in isolation."],
        )

    def _assemble_common_gate(self, spec: SymbolicProblemSpec, source_text: str) -> EquationAssemblyResult:
        flags = self._common_stage_flags(source_text, spec)
        params = self._bind_parameters(spec)
        selected_targets = self._selected_target_labels(spec)
        r_load_expr = self._parallel_expr("R_D_or_equivalent_load", "R_L_optional" if flags["external_load"] else None)
        reduced = [
            ReducedEquivalent(
                label="R_load_eq",
                expression=r_load_expr,
                source_parameters=["R_D_or_equivalent_load"] + (["R_L_optional"] if flags["external_load"] else []),
                description="Drain/collector-side loading at the common-gate/base output node.",
            ),
            ReducedEquivalent(
                label="R_source_drive_eq",
                expression="R_sig",
                source_parameters=["R_sig"],
                description="Resistance presented to the source/emitter input port.",
            ),
        ]
        all_equations = [
            AssembledEquation(
                label="load_reduction",
                expression=f"R_load_eq := {r_load_expr}",
                depends_on=["R_D_or_equivalent_load"] + (["R_L_optional"] if flags["external_load"] else []),
                derivation_kind="reduction",
                description="Reduce all output-side loading into one equivalent resistance.",
            ),
            AssembledEquation(
                label="source_reduction",
                expression="R_source_drive_eq := R_sig",
                depends_on=["R_sig"],
                derivation_kind="reduction",
                description="Resistance seen looking back into the source/emitter drive.",
            ),
            AssembledEquation(
                label="midband_bias_to_small_signal_mapping",
                expression="g_m := dI_D/dV_GS (or I_C/V_T), r_o := 1 / (lambda * I_D) or V_A / I_C",
                depends_on=["I_D", "g_m", "r_o"],
                derivation_kind="parameter_mapping",
                description="Map the DC operating point into small-signal parameters for the common-gate/base device.",
            ),
            AssembledEquation(
                label="input_resistance",
                expression="R_in := (r_o + R_load_eq) / (1 + g_m * r_o)",
                depends_on=["g_m", "r_o", "R_load_eq"],
                derivation_kind="port_quantity",
                description="Input resistance looking into the source/emitter; reduces to ~1/g_m when r_o is large and the load is small.",
            ),
            AssembledEquation(
                label="output_resistance",
                expression="R_out := (r_o + R_source_drive_eq + g_m * r_o * R_source_drive_eq) || R_load_eq",
                depends_on=["g_m", "r_o", "R_source_drive_eq", "R_load_eq"],
                derivation_kind="port_quantity",
                description="Output resistance is boosted by the source-degeneration-like term r_o*(1 + g_m*R_source), then loaded.",
            ),
            AssembledEquation(
                label="voltage_gain",
                expression="A_v := + g_m * (R_load_eq || r_o)",
                depends_on=["g_m", "R_load_eq", "r_o"],
                derivation_kind="transfer_quantity",
                description="Common-gate/base gain is non-inverting (positive) with magnitude g_m*(load || r_o).",
            ),
        ]
        equations = self._filter_equations(all_equations, selected_targets)
        warnings = self._target_gap_warnings(spec, equations, bias_warning=None)
        return self._result(
            spec,
            source_text,
            assembly_mode="single_stage_bias_to_midband" if self._is_bias_problem(spec) else "single_stage_midband",
            params=params,
            reduced=reduced,
            equations=equations,
            warnings=warnings,
            active_elements=[element.name for element in spec.elements],
            notes=[
                "One template covers common-gate (MOS) and common-base (BJT): input at source/emitter, output at drain/collector, control terminal AC-grounded.",
                "Reductions first, parameter mapping second, target outputs last, matching the other single-stage families.",
            ],
        )

    def _assemble_cascode(self, spec: SymbolicProblemSpec, source_text: str) -> EquationAssemblyResult:
        flags = self._common_stage_flags(source_text, spec)
        params = self._bind_parameters(spec)
        selected_targets = self._selected_target_labels(spec)
        r_load_expr = self._parallel_expr("R_D_or_equivalent_load", "R_L_optional" if flags["external_load"] else None)
        reduced = [
            ReducedEquivalent(
                label="R_load_eq",
                expression=r_load_expr,
                source_parameters=["R_D_or_equivalent_load"] + (["R_L_optional"] if flags["external_load"] else []),
                description="Output-node loading for the cascode stage.",
            ),
            ReducedEquivalent(
                label="R_cascode_out",
                expression="r_o1 + r_o2 + g_m2 * r_o2 * r_o1",
                source_parameters=["g_m2", "r_o1", "r_o2"],
                description="Cascode-boosted output resistance looking into the output node before loading.",
            ),
        ]
        all_equations = [
            AssembledEquation(
                label="load_reduction",
                expression=f"R_load_eq := {r_load_expr}",
                depends_on=["R_D_or_equivalent_load"] + (["R_L_optional"] if flags["external_load"] else []),
                derivation_kind="reduction",
                description="Reduce output-side loading into one equivalent resistance.",
            ),
            AssembledEquation(
                label="cascode_resistance_reduction",
                expression="R_cascode_out := r_o1 + r_o2 + g_m2 * r_o2 * r_o1",
                depends_on=["g_m2", "r_o1", "r_o2"],
                derivation_kind="reduction",
                description="The cascode device multiplies the bottom device's output resistance by ~g_m2*r_o2.",
            ),
            AssembledEquation(
                label="midband_bias_to_small_signal_mapping",
                expression="g_m1, r_o1 (input device) and g_m2, r_o2 (cascode device) from the shared bias current",
                depends_on=["I_D", "g_m1", "r_o1", "g_m2", "r_o2"],
                derivation_kind="parameter_mapping",
                description="Map the shared bias current into small-signal parameters for both stacked devices.",
            ),
            AssembledEquation(
                label="input_resistance",
                expression="R_in := R_G_equivalent",
                depends_on=["R_G_equivalent"],
                derivation_kind="port_quantity",
                description="Input resistance is set by the bottom-device bias network (gate current ~0 for MOS).",
            ),
            AssembledEquation(
                label="output_resistance",
                expression="R_out := R_cascode_out || R_load_eq",
                depends_on=["R_cascode_out", "R_load_eq"],
                derivation_kind="port_quantity",
                description="High cascode output resistance in parallel with any external load.",
            ),
            AssembledEquation(
                label="voltage_gain",
                expression="A_v := - g_m1 * (R_cascode_out || R_load_eq)",
                depends_on=["g_m1", "R_cascode_out", "R_load_eq"],
                derivation_kind="transfer_quantity",
                description="Inverting gain set by the bottom transconductance times the high cascode output resistance.",
            ),
        ]
        equations = self._filter_equations(all_equations, selected_targets)
        warnings = self._target_gap_warnings(spec, equations, bias_warning=None)
        return self._result(
            spec,
            source_text,
            assembly_mode="cascode_midband",
            params=params,
            reduced=reduced,
            equations=equations,
            warnings=warnings,
            active_elements=[element.name for element in spec.elements],
            notes=[
                "Cascode assembly composes a bottom common-source/emitter device with a top common-gate/base device.",
                "The signature result is a high output resistance (~g_m2*r_o2*r_o1) and correspondingly high intrinsic gain.",
            ],
        )

    def _assemble_inverter(self, spec: SymbolicProblemSpec, source_text: str) -> EquationAssemblyResult:
        params = self._bind_parameters(spec)
        selected_targets = self._selected_target_labels(spec)
        reduced = [
            ReducedEquivalent(
                label="k_n",
                expression="K_N * W_over_L_n",
                source_parameters=["K_N", "W_over_L_n"],
                description="Pull-down device transconductance parameter.",
            ),
            ReducedEquivalent(
                label="k_p",
                expression="K_P * W_over_L_p",
                source_parameters=["K_P", "W_over_L_p"],
                description="Pull-up device transconductance parameter.",
            ),
            ReducedEquivalent(
                label="beta_ratio",
                expression="sqrt(k_p / k_n)",
                source_parameters=["k_p", "k_n"],
                description="Square-root current-factor ratio that sets where V_M lands.",
            ),
        ]
        all_equations = [
            AssembledEquation(
                label="operating_regions_at_switching_point",
                expression="At V_M both devices are saturated: NMOS needs V_M - V_TN > 0 and V_out > V_M - V_TN; PMOS needs (V_DD - V_M) - |V_TP| > 0 and (V_DD - V_out) > (V_DD - V_M) - |V_TP|.",
                depends_on=["V_M", "V_TN", "V_TP", "V_DD"],
                derivation_kind="operating_region",
                description="Region check that justifies equating the two saturation drain currents at V_M.",
            ),
            AssembledEquation(
                label="switching_point_V_M",
                expression="V_M := (V_TN + beta_ratio * (V_DD - |V_TP|)) / (1 + beta_ratio)",
                depends_on=["beta_ratio", "V_TN", "V_TP", "V_DD"],
                derivation_kind="bias_quantity",
                description="Switching point from equating NMOS and PMOS saturation currents (vin = vout = V_M).",
            ),
            AssembledEquation(
                label="device_sizing_condition",
                expression="symmetric_V_M_requires := k_n == k_p, i.e. K_N * W_over_L_n == K_P * W_over_L_p; for V_M = V_DD/2 size (W/L)_p / (W/L)_n = mu_n / mu_p",
                depends_on=["k_n", "k_p"],
                derivation_kind="ratio_constraint",
                description="Sizing condition that centers the transfer characteristic (or places V_M at a target).",
            ),
            AssembledEquation(
                label="small_signal_gain_at_V_M",
                expression="A_v := - (g_mn + g_mp) * (r_on || r_op)",
                depends_on=["g_mn", "g_mp", "r_on", "r_op"],
                derivation_kind="transfer_quantity",
                description="Both devices contribute transconductance at V_M; the output sees the two output resistances in parallel.",
            ),
            AssembledEquation(
                label="logic_levels",
                expression="V_OH := V_DD, V_OL := 0",
                depends_on=["V_DD"],
                derivation_kind="derived_metric",
                description="Full-swing CMOS logic levels (a ratioed NMOS-load inverter instead sets V_OL by the device ratio).",
            ),
            AssembledEquation(
                label="noise_margins",
                expression="NM_H := V_OH - V_IH, NM_L := V_IL - V_OL  (V_IH, V_IL are the unity-gain points of the VTC)",
                depends_on=["V_OH", "V_OL"],
                derivation_kind="derived_metric",
                description="Noise margins from the logic levels and the unity-gain transfer-curve points.",
            ),
        ]
        equations = self._filter_equations(all_equations, selected_targets)
        return self._result(
            spec,
            source_text,
            assembly_mode="large_signal_transfer_and_switching_point",
            params=params,
            reduced=reduced,
            equations=equations,
            warnings=self._target_gap_warnings(
                spec,
                equations,
                generic_warnings=["Large-signal inverter pass solves the DC switching point, regions, gain at V_M, and logic levels; full VTC curves and dynamic (C_L) delay are not symbolically traced."],
            ),
            active_elements=[element.name for element in spec.elements],
            notes=[
                "Inverter assembly is large-signal first: V_M and operating regions, then the small-signal gain evaluated at V_M.",
                "CMOS gives rail-to-rail logic levels; a ratioed/NMOS-load inverter changes V_OL and the sizing condition.",
            ],
        )

    def _assemble_mos_capacitor(self, spec: SymbolicProblemSpec, source_text: str) -> EquationAssemblyResult:
        params = self._bind_parameters(spec)
        selected_targets = self._selected_target_labels(spec)
        reduced = [
            ReducedEquivalent(
                label="C_ox",
                expression="epsilon_ox / t_ox",
                source_parameters=["epsilon_ox", "t_ox"],
                description="Oxide capacitance per unit area.",
            ),
            ReducedEquivalent(
                label="phi_F",
                expression="V_therm * log(N_doping / n_i)",
                source_parameters=["N_doping", "n_i"],
                description="Bulk (Fermi) potential; V_therm = kT/q ~ 0.0259 V at room temperature.",
            ),
            ReducedEquivalent(
                label="Q_dep_max",
                expression="sqrt(2 * q_charge * epsilon_si * N_doping * (2 * phi_F))",
                source_parameters=["epsilon_si", "N_doping", "phi_F"],
                description="Maximum depletion charge per unit area at the onset of strong inversion.",
            ),
        ]
        all_equations = [
            AssembledEquation(
                label="oxide_capacitance",
                expression="C_ox := epsilon_ox / t_ox",
                depends_on=["epsilon_ox", "t_ox"],
                derivation_kind="bias_quantity",
                description="Parallel-plate oxide capacitance per unit area.",
            ),
            AssembledEquation(
                label="bulk_potential",
                expression="phi_F := V_therm * log(N_doping / n_i)",
                depends_on=["N_doping", "n_i"],
                derivation_kind="bias_quantity",
                description="Separation of the Fermi level from intrinsic, setting the band bending at inversion.",
            ),
            AssembledEquation(
                label="flat_band_voltage",
                expression="V_FB := phi_ms - Q_f / C_ox",
                depends_on=["phi_ms", "Q_f", "C_ox"],
                derivation_kind="bias_quantity",
                description="Flat-band voltage from the metal-semiconductor work-function difference and fixed oxide charge.",
            ),
            AssembledEquation(
                label="depletion_charge_and_width",
                expression="W_dep_max := sqrt(2 * epsilon_si * (2 * phi_F) / (q_charge * N_doping)), Q_dep_max := sqrt(2 * q_charge * epsilon_si * N_doping * (2 * phi_F))",
                depends_on=["epsilon_si", "N_doping", "phi_F"],
                derivation_kind="bias_quantity",
                description="Maximum depletion width and charge at threshold.",
            ),
            AssembledEquation(
                label="threshold_voltage",
                expression="V_T := V_FB + 2 * phi_F + Q_dep_max / C_ox",
                depends_on=["V_FB", "phi_F", "Q_dep_max", "C_ox"],
                derivation_kind="bias_quantity",
                description="Threshold voltage from flat-band, surface potential, and depletion charge over oxide capacitance.",
            ),
            AssembledEquation(
                label="inversion_sheet_charge",
                expression="Q_inv := C_ox * (V_GS - V_T)",
                depends_on=["C_ox", "V_GS", "V_T"],
                derivation_kind="derived_metric",
                description="Inversion-layer sheet charge density above threshold.",
            ),
        ]
        equations = self._filter_equations(all_equations, selected_targets)
        return self._result(
            spec,
            source_text,
            assembly_mode="device_electrostatics",
            params=params,
            reduced=reduced,
            equations=equations,
            warnings=self._target_gap_warnings(
                spec,
                equations,
                generic_warnings=["Device-electrostatics pass emits the standard MOS-capacitor relations; body-effect and sheet-resistance sub-parts may need the specific doping/mobility numbers substituted."],
            ),
            active_elements=[element.name for element in spec.elements],
            notes=[
                "MOS-capacitor analysis is electrostatics: oxide capacitance, bulk potential, flat-band, depletion, threshold, and inversion charge.",
                "Add the body-effect term gamma*(sqrt(2*phi_F + V_SB) - sqrt(2*phi_F)) when V_SB is nonzero.",
            ],
        )

    def _assemble_generic_extraction(self, spec: SymbolicProblemSpec, source_text: str) -> EquationAssemblyResult:
        params = self._bind_parameters(spec)
        selected_targets = self._selected_target_labels(spec)
        reduced = [
            ReducedEquivalent(
                label="C_ox",
                expression="epsilon_ox / t_ox",
                source_parameters=["epsilon_ox", "t_ox"],
                description="Oxide capacitance per unit area.",
            ),
            ReducedEquivalent(
                label="K",
                expression="mu_e * C_ox * W_over_L",
                source_parameters=["mu_e", "C_ox", "W_over_L"],
                description="Process/device transconductance parameter.",
            ),
        ]
        all_equations = [
            AssembledEquation(
                label="oxide_capacitance",
                expression="C_ox := epsilon_ox / t_ox",
                depends_on=["epsilon_ox", "t_ox"],
                derivation_kind="bias_quantity",
                description="Oxide capacitance per unit area from permittivity and thickness.",
            ),
            AssembledEquation(
                label="process_transconductance_K",
                expression="K := mu_e * C_ox * W_over_L",
                depends_on=["mu_e", "C_ox", "W_over_L"],
                derivation_kind="bias_quantity",
                description="Device transconductance parameter combining mobility, oxide capacitance, and aspect ratio.",
            ),
            AssembledEquation(
                label="bias_drain_current",
                expression="I_D := (K / 2) * V_OV**2",
                depends_on=["K", "V_OV"],
                derivation_kind="bias_quantity",
                description="Saturation drain current from the square-law model.",
            ),
            AssembledEquation(
                label="transconductance_g_m",
                expression="g_m := K * V_OV",
                depends_on=["K", "V_OV"],
                derivation_kind="derived_metric",
                description="Small-signal transconductance at the bias point (= sqrt(2*K*I_D)).",
            ),
            AssembledEquation(
                label="device_width_sizing",
                expression="W := W_over_L * L, with W_over_L chosen so that K * V_OV (or sqrt(2*K*I_D)) meets target_g_m",
                depends_on=["target_g_m", "K", "L"],
                derivation_kind="derived_metric",
                description="Size the device width to hit a target transconductance or drain current.",
            ),
        ]
        equations = self._filter_equations(all_equations, selected_targets)
        return self._result(
            spec,
            source_text,
            assembly_mode="parameter_extraction_and_sizing",
            params=params,
            reduced=reduced,
            equations=equations,
            warnings=self._target_gap_warnings(
                spec,
                equations,
                generic_warnings=["Generic device-case pass emits square-law parameter-extraction relations; rows that are really stage-analysis problems will be re-routed once parsing improves."],
            ),
            active_elements=[element.name for element in spec.elements],
            notes=["Square-law MOS parameter-extraction and sizing relations for generic device-analysis rows."],
        )

    def _bind_parameters(self, spec: SymbolicProblemSpec) -> list[BoundSymbolicParameter]:
        ordered_names: list[str] = []
        for element in spec.elements:
            for parameter in element.symbolic_parameters:
                if parameter not in ordered_names:
                    ordered_names.append(parameter)
        return [
            BoundSymbolicParameter(
                name=name,
                expression=name,
                value_kind="symbolic",
                source="prototype_template",
            )
            for name in ordered_names
        ]

    def _common_stage_flags(self, source_text: str, spec: SymbolicProblemSpec) -> dict[str, bool]:
        text = self._context_text(source_text, spec)
        return {
            "degeneration": self._has_any(text, ["source degeneration", "source resistor", "emitter degeneration", "emitter resistor", "degeneration", "unbypassed", "degeneration resistor"]),
            "external_load": self._has_any(text, ["load resistor", "external load", "load resistance", "loaded by"]),
            "capacitive": self._has_any(text, ["capacitor", "bypass", "coupling", "pole", "frequency response", "bandwidth", "miller"]),
        }

    def _follower_flags(self, source_text: str, spec: SymbolicProblemSpec) -> dict[str, bool]:
        text = self._context_text(source_text, spec)
        return {
            "external_load": self._has_any(text, ["load resistor", "external load", "load resistance", "loaded by"]),
            "capacitive": self._has_any(text, ["capacitor", "pole", "frequency response", "bandwidth"]),
        }

    def _context_text(self, source_text: str, spec: SymbolicProblemSpec) -> str:
        return " ".join(
            part
            for part in [
                source_text.lower(),
                " ".join(spec.assumptions).lower(),
                " ".join(spec.required_symbolic_elements).lower(),
                " ".join(spec.requested_outputs).lower(),
                " ".join(spec.analysis_types).lower(),
            ]
            if part
        )

    @staticmethod
    def _has_any(text: str, phrases: list[str]) -> bool:
        return any(phrase in text for phrase in phrases)

    def _active_elements(self, spec: SymbolicProblemSpec, flags: dict[str, bool], *, family: str) -> list[str]:
        active: list[str] = []
        for element in spec.elements:
            if family in {"common_source", "common_emitter"} and "degeneration" in element.kind and not flags.get("degeneration", False):
                continue
            active.append(element.name)
        return active

    @staticmethod
    def _parallel_expr(left: str, right: str | None) -> str:
        if not right:
            return left
        return f"({left} || {right})"

    def _selected_target_labels(self, spec: SymbolicProblemSpec) -> set[str]:
        requested = " ".join(spec.requested_outputs).lower()
        analysis = " ".join(spec.analysis_types).lower()
        canonical_tasks = set(spec.canonical_tasks)
        family = spec.prototype_family
        selected: set[str] = set()
        if not requested and not analysis:
            return {equation_target.label for equation_target in spec.equation_targets}
        available_labels = {equation_target.label for equation_target in spec.equation_targets}
        gain_requested = any(
            keyword in requested
            for keyword in [
                "gain",
                "overall_gain",
                "intrinsic_gain",
                "low_frequency_voltage_gain",
                "voltage ratio",
                "a_dm",
                "a_cm",
            ]
        ) or "small_signal" in analysis or bool(
            canonical_tasks.intersection(
                {
                    "derive_voltage_gain",
                    "find_differential_gain",
                    "find_common_mode_gain",
                    "compute_cmrr",
                }
            )
        )
        if gain_requested:
            gain_map = {
                "single_transistor_common_source": {"voltage_gain"},
                "single_transistor_common_emitter": {"midband_voltage_gain"},
                "single_transistor_follower": {"voltage_gain"},
                "matched_differential_pair": {"differential_gain"},
                "two_stage_amplifier": {"overall_voltage_gain", "stage_gain_factorization", "interstage_loading"},
                "single_transistor_common_gate": {"voltage_gain"},
                "cascode_amplifier": {"voltage_gain"},
            }
            selected.update(gain_map.get(family, set()))
        if any(keyword in requested for keyword in ["input resistance", "input impedance", "rin", "r_in"]):
            selected.update(available_labels.intersection({"input_resistance"}))
        if "find_input_resistance" in canonical_tasks:
            selected.update(available_labels.intersection({"input_resistance"}))
        if any(keyword in requested for keyword in ["output resistance", "output impedance", "rout", "r_out"]):
            selected.update(available_labels.intersection({"output_resistance", "small_signal_output_resistance"}))
        if "find_output_resistance" in canonical_tasks:
            selected.update(available_labels.intersection({"output_resistance", "small_signal_output_resistance"}))
        if any(keyword in requested for keyword in ["cmrr"]):
            selected.update({"cmrr", "differential_gain", "common_mode_gain"})
        if "compute_cmrr" in canonical_tasks:
            selected.update({"cmrr", "differential_gain", "common_mode_gain"})
        if any(keyword in requested for keyword in ["a_cm", "common-mode gain", "common_mode_gain"]):
            selected.add("common_mode_gain")
        if "find_common_mode_gain" in canonical_tasks:
            selected.add("common_mode_gain")
        if any(keyword in requested for keyword in ["a_dm", "differential gain", "differential_gain"]):
            selected.add("differential_gain")
        if "find_differential_gain" in canonical_tasks:
            selected.add("differential_gain")
        if "perform_half_circuit_analysis" in canonical_tasks:
            selected.update(available_labels.intersection({"half_circuit_boundary_conditions", "differential_gain", "common_mode_gain"}))
        if any(keyword in requested for keyword in ["current", "bias"]) or "bias" in analysis:
            bias_map = {
                "single_transistor_common_source": {"midband_bias_to_small_signal_mapping"},
                "single_transistor_common_emitter": {"bias_to_small_signal_parameter_map"},
                "single_transistor_follower": set(),
                "matched_differential_pair": {"half_circuit_boundary_conditions"},
                "two_stage_amplifier": {"stage_gain_factorization", "interstage_loading"},
                "current_mirror_bias_or_load": {"reference_current", "mirrored_output_current", "mirror_ratio_constraint"},
            }
            selected.update(bias_map.get(family, set()))
        if "analyze_current_mirror" in canonical_tasks:
            selected.update(
                available_labels.intersection(
                    {
                        "reference_current",
                        "mirrored_output_current",
                        "mirror_ratio_constraint",
                        "output_compliance_condition",
                        "small_signal_output_resistance",
                    }
                )
            )
        if any(keyword in requested for keyword in ["i_out", "output current", "mirror current", "mirrored current"]):
            selected.update(available_labels.intersection({"mirrored_output_current"}))
        if any(keyword in requested for keyword in ["i_ref", "reference current"]):
            selected.update(available_labels.intersection({"reference_current"}))
        if any(keyword in requested for keyword in ["mirror ratio", "ratio constraint"]):
            selected.update(available_labels.intersection({"mirror_ratio_constraint"}))
        if any(keyword in requested for keyword in ["compliance"]):
            selected.update(available_labels.intersection({"output_compliance_condition"}))
        if "frequency_response" in analysis or any(keyword in requested for keyword in ["bandwidth", "pole", "frequency"]):
            selected.update(available_labels.intersection({"frequency_or_time_constant", "low_frequency_pole_or_miller_effect"}))
        if not selected:
            return {equation_target.label for equation_target in spec.equation_targets}
        return selected

    def _filter_equations(self, equations: list[AssembledEquation], selected_labels: set[str]) -> list[AssembledEquation]:
        always_keep = {
            "load_reduction",
            "gate_bias_reduction",
            "source_reduction",
            "collector_reduction",
            "base_bias_reduction",
            "emitter_reduction",
            "output_load_reduction",
            "input_network_reduction",
            "midband_bias_to_small_signal_mapping",
            "bias_to_small_signal_parameter_map",
            "effective_transconductance_with_degeneration",
            "cascode_resistance_reduction",
        }
        filtered = [equation for equation in equations if equation.label in selected_labels or equation.label in always_keep]
        if not filtered:
            return self._mark_final_targets(self._order_equations(equations), selected_labels)
        return self._mark_final_targets(self._order_equations(filtered), selected_labels)

    def _order_equations(self, equations: list[AssembledEquation]) -> list[AssembledEquation]:
        priority = {
            "reduction": 0,
            "parameter_mapping": 1,
            "mode_decomposition": 2,
            "stage_composition": 3,
            "bias_quantity": 4,
            "ratio_constraint": 5,
            "port_quantity": 6,
            "transfer_quantity": 7,
            "derived_metric": 8,
            "operating_region": 9,
        }
        return sorted(equations, key=lambda equation: (priority.get(equation.derivation_kind, 99), equation.label))

    def _mark_final_targets(self, equations: list[AssembledEquation], selected_labels: set[str]) -> list[AssembledEquation]:
        marked: list[AssembledEquation] = []
        for equation in equations:
            marked.append(
                equation.model_copy(
                    update={
                        "is_final_target": equation.label in selected_labels
                        and equation.derivation_kind
                        in {
                            "mode_decomposition",
                            "stage_composition",
                            "port_quantity",
                            "transfer_quantity",
                            "derived_metric",
                            "operating_region",
                            "bias_quantity",
                            "ratio_constraint",
                        }
                    }
                )
            )
        return marked

    def _target_gap_warnings(
        self,
        spec: SymbolicProblemSpec,
        equations: list[AssembledEquation],
        *,
        frequency_warning: str | None = None,
        bias_warning: str | None = None,
        generic_warnings: list[str] | None = None,
    ) -> list[str]:
        warnings: list[str] = []
        assembled_labels = {equation.label for equation in equations}
        selected_targets = self._selected_target_labels(spec)
        explicit_requested = bool(spec.requested_outputs)
        missing_targets = sorted(target for target in selected_targets if target not in assembled_labels)
        for target in missing_targets:
            if explicit_requested:
                warnings.append(f"Requested target '{target}' is not yet assembled for family '{spec.prototype_family}'.")
        if frequency_warning and any(target in selected_targets for target in {"frequency_or_time_constant", "low_frequency_pole_or_miller_effect"}):
            warnings.append(frequency_warning)
        if bias_warning and any(target in selected_targets for target in {"reference_current", "mirror_ratio_constraint", "bias_to_small_signal_parameter_map", "midband_bias_to_small_signal_mapping"}):
            warnings.append(bias_warning)
        if generic_warnings and explicit_requested and missing_targets:
            warnings.extend(generic_warnings)
        return warnings

    def _is_frequency_problem(self, spec: SymbolicProblemSpec) -> bool:
        analysis = " ".join(spec.analysis_types).lower()
        requested = " ".join(spec.requested_outputs).lower()
        return "frequency_response" in analysis or any(token in requested for token in ["bandwidth", "pole", "frequency"])

    def _is_bias_problem(self, spec: SymbolicProblemSpec) -> bool:
        analysis = " ".join(spec.analysis_types).lower()
        requested = " ".join(spec.requested_outputs).lower()
        return "bias" in analysis or any(token in requested for token in ["bias", "operating point", "collector current", "drain current"])

    def _result(
        self,
        spec: SymbolicProblemSpec,
        source_text: str,
        *,
        assembly_mode: str,
        params: list[BoundSymbolicParameter],
        reduced: list[ReducedEquivalent],
        equations: list[AssembledEquation],
        warnings: list[str],
        active_elements: list[str],
        notes: list[str],
    ) -> EquationAssemblyResult:
        active_set = set(active_elements)
        inactive = [element.name for element in spec.elements if element.name not in active_set]
        return EquationAssemblyResult(
            spec_id=spec.id,
            prototype_family=spec.prototype_family,
            support_status=spec.support_status,
            assembly_status="assembled",
            assembly_mode=assembly_mode,
            source_text_excerpt=source_text.strip().replace("\n", " ")[:240] if source_text else None,
            target_outputs=[target.label for target in spec.equation_targets],
            active_elements=active_elements,
            inactive_elements=inactive,
            bound_parameters=params,
            reduced_equivalents=reduced,
            equations=equations,
            warnings=warnings,
            notes=notes,
        )

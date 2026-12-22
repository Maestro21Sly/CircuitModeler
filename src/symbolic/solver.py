"""First-pass symbolic solver for assembled CircuitModeler equations."""

from __future__ import annotations

import json
import re
from collections.abc import Callable

try:
    import sympy as sp # type: ignore
except ImportError:  # pragma: no cover - optional dependency in some environments
    sp = None

from .models import AnswerObject, AssembledEquation, EquationAssemblyResult, ScenarioSolveResult, SolvedTarget, SymbolicSolveResult


class SymbolicEquationSolver:
    """Select and package final symbolic answer expressions from assembled equations."""

    def solve(self, assembly: EquationAssemblyResult, known_parameters: dict[str, str] | None = None) -> SymbolicSolveResult:
        known_parameters = known_parameters or {}
        resolved_parameters = self._resolve_parameters_for_family(assembly.prototype_family, known_parameters)
        if assembly.support_status != "supported":
            return SymbolicSolveResult(
                spec_id=assembly.spec_id,
                prototype_family=assembly.prototype_family,
                support_status=assembly.support_status,
                solve_status="unsupported",
                solve_mode="none",
                known_parameter_values=known_parameters,
                resolved_parameter_values=resolved_parameters,
                warnings=list(assembly.warnings),
                notes=["Solver layer skipped because the prototype family is unsupported."],
            )
        dispatcher: dict[str, Callable[[EquationAssemblyResult], SymbolicSolveResult]] = {
            "single_transistor_common_source": self._solve_supported_family,
            "single_transistor_common_emitter": self._solve_supported_family,
            "single_transistor_follower": self._solve_supported_family,
            "matched_differential_pair": self._solve_supported_family,
            "two_stage_amplifier": self._solve_supported_family,
            "current_mirror_bias_or_load": self._solve_supported_family,
            "single_transistor_common_gate": self._solve_supported_family,
            "cascode_amplifier": self._solve_supported_family,
            "cmos_inverter": self._solve_supported_family,
            "mos_capacitor": self._solve_supported_family,
            "mos_device_parameter_extraction": self._solve_supported_family,
        } # type: ignore
        solver = dispatcher.get(assembly.prototype_family)
        if solver is None:
            return SymbolicSolveResult(
                spec_id=assembly.spec_id,
                prototype_family=assembly.prototype_family,
                support_status=assembly.support_status,
                solve_status="not_implemented",
                solve_mode="family_not_yet_solved",
                known_parameter_values=known_parameters,
                resolved_parameter_values=resolved_parameters,
                warnings=list(assembly.warnings),
                notes=["Equation assembly exists for this family, but solver packaging is not implemented yet."],
            )
        return solver(assembly, known_parameters, resolved_parameters) # type: ignore

    def _solve_supported_family(
        self,
        assembly: EquationAssemblyResult,
        known_parameters: dict[str, str],
        resolved_parameters: dict[str, str],
    ) -> SymbolicSolveResult:
        final_equations = [equation for equation in assembly.equations if equation.is_final_target]
        expansion_map = self._build_expansion_map(assembly)
        final_targets = self._build_targets_for_parameters(final_equations, expansion_map, resolved_parameters)
        scenario_outputs: list[ScenarioSolveResult] = []
        for label, scenario_parameters in self._extract_scenarios(known_parameters, assembly.prototype_family):
            scenario_resolved = self._resolve_parameters_for_family(assembly.prototype_family, scenario_parameters)
            scenario_targets = self._build_targets_for_parameters(final_equations, expansion_map, scenario_resolved)
            scenario_outputs.append(
                ScenarioSolveResult(
                    scenario_label=label,
                    resolved_parameter_values=scenario_resolved,
                    final_targets=scenario_targets,
                    answer_objects=self._build_answer_objects(scenario_targets),
                    answer_lines=self._render_answer_lines(scenario_targets),
                    notes=["Scenario-specific solve result derived from benchmark multi-case givens."],
                )
            )
        warnings = list(assembly.warnings)
        if not final_targets:
            warnings.append("No final target equations were marked for this assembled result.")
            solve_status = "missing_final_targets"
        else:
            solve_status = "solved_symbolically"
        return SymbolicSolveResult(
            spec_id=assembly.spec_id,
            prototype_family=assembly.prototype_family,
            support_status=assembly.support_status,
            solve_status=solve_status,
            solve_mode=self._solve_mode_for_family(assembly.prototype_family),
            known_parameter_values=known_parameters,
            resolved_parameter_values=resolved_parameters,
            final_targets=final_targets,
            scenario_outputs=scenario_outputs,
            answer_objects=self._build_answer_objects(final_targets),
            supporting_reductions=list(assembly.reduced_equivalents),
            used_equations=list(assembly.equations),
            warnings=warnings,
            notes=[
                "This solver pass packages family-specific final symbolic answer candidates after inlining reduced equivalents and intermediate symbolic relations.",
                "When SymPy is available, simplified expressions are recorded alongside the raw symbolic expressions.",
                "Partial numeric substitution is attempted from benchmark known_parameters after family-aware alias resolution and a few safe derived-parameter rules.",
            ],
            answer_lines=self._render_answer_lines(final_targets),
        )

    def _build_targets_for_parameters(
        self,
        final_equations: list[AssembledEquation],
        expansion_map: dict[str, str],
        resolved_parameters: dict[str, str],
    ) -> list[SolvedTarget]:
        final_targets: list[SolvedTarget] = []
        for equation in final_equations:
            normalized_expression = self._normalize_assignment(equation.expression)
            expanded_expression = self._expand_expression(normalized_expression, expansion_map)
            simplified_expression, simplification_status = self._attempt_simplification(expanded_expression)
            substituted_expression, numeric_value, substitution_status = self._substitute_known_parameters(
                expanded_expression,
                resolved_parameters,
            )
            final_targets.append(
                SolvedTarget(
                    label=equation.label,
                    expression=normalized_expression,
                    simplified_expression=simplified_expression,
                    simplification_status=simplification_status,
                    substituted_expression=substituted_expression,
                    numeric_value=numeric_value,
                    substitution_status=substitution_status,
                    source_equation_labels=[equation.label],
                    solve_status="symbolic_closed_form",
                    description=equation.description,
                )
            )
        return final_targets

    @staticmethod
    def _normalize_assignment(expression: str) -> str:
        if ":=" in expression:
            return expression.split(":=", 1)[1].strip()
        return expression.strip()

    @staticmethod
    def _solve_mode_for_family(prototype_family: str) -> str:
        solve_modes = {
            "single_transistor_common_source": "single_stage_final_target_selection",
            "single_transistor_common_emitter": "single_stage_final_target_selection",
            "single_transistor_follower": "single_stage_final_target_selection",
            "matched_differential_pair": "differential_pair_final_target_selection",
            "two_stage_amplifier": "multistage_final_target_selection",
            "current_mirror_bias_or_load": "current_mirror_final_target_selection",
            "single_transistor_common_gate": "single_stage_final_target_selection",
            "cascode_amplifier": "cascode_final_target_selection",
            "cmos_inverter": "large_signal_switching_point_selection",
            "mos_capacitor": "device_electrostatics_selection",
            "mos_device_parameter_extraction": "parameter_extraction_selection",
        }
        return solve_modes.get(prototype_family, "final_target_selection")

    @staticmethod
    def _attempt_simplification(expression: str) -> tuple[str | None, str]:
        if sp is None:
            return None, "sympy_unavailable"
        try:
            normalized = SymbolicEquationSolver._normalize_for_sympy(expression)
            return str(sp.simplify(sp.sympify(normalized))), "simplified"
        except Exception:
            return None, "simplification_failed"

    @classmethod
    def _substitute_known_parameters(
        cls,
        expression: str,
        known_parameters: dict[str, str],
    ) -> tuple[str | None, str | None, str]:
        substitutions: dict[str, str] = {}
        for name, raw_value in known_parameters.items():
            parsed = cls._value_to_substitution_expr(raw_value)
            if parsed is None:
                continue
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", expression):
                substitutions[name] = parsed
        if not substitutions:
            return None, None, "no_matching_known_parameters"

        substituted = expression
        for name, parsed in substitutions.items():
            substituted = re.sub(
                rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])",
                f"({parsed})",
                substituted,
            )
        simplified_substituted, simplification_status = cls._attempt_simplification(substituted)
        candidate = simplified_substituted or substituted
        numeric_value = None
        if sp is not None:
            try:
                normalized = cls._normalize_for_sympy(candidate)
                sympy_expr = sp.sympify(normalized)
                if not sympy_expr.free_symbols:
                    numeric_value = str(sp.N(sympy_expr))
            except Exception:
                numeric_value = None
        if numeric_value is not None:
            return candidate, numeric_value, "resolved_numeric_value"
        if simplification_status == "simplified":
            return candidate, None, "partial_numeric_substitution"
        return substituted, None, "substitution_applied_not_simplified"

    @classmethod
    def _value_to_substitution_expr(cls, raw_value: str) -> str | None:
        literal = cls._parse_numeric_literal(raw_value)
        if literal is not None:
            return literal
        numeric_expr = cls._parse_numeric_expression(raw_value)
        if numeric_expr is not None:
            return numeric_expr
        text = (raw_value or "").strip()
        if not text or not cls._looks_expression_like(text):
            return None
        normalized = cls._normalize_for_sympy(text)
        if sp is not None:
            try:
                sp.sympify(normalized)
            except Exception:
                return None
        return text

    @staticmethod
    def _looks_expression_like(text: str) -> bool:
        lowered = text.lower()
        if any(token in lowered for token in [" at the operating point", "given ", "small-signal", "operating point,", " or the "]):
            return False
        return bool(re.fullmatch(r"[A-Za-z0-9_+\-*/().,\s|^]+", text))

    @classmethod
    def _build_expansion_map(cls, assembly: EquationAssemblyResult) -> dict[str, str]:
        expansion_map: dict[str, str] = {}
        for reduced in assembly.reduced_equivalents:
            expansion_map[reduced.label] = reduced.expression
        for equation in assembly.equations:
            lhs = cls._assignment_lhs(equation.expression)
            rhs = cls._normalize_assignment(equation.expression)
            if lhs and cls._is_expandable_equation(equation):
                expansion_map[lhs] = rhs
        return expansion_map

    @staticmethod
    def _is_expandable_equation(equation: AssembledEquation) -> bool:
        return equation.derivation_kind in {
            "reduction",
            "stage_composition",
            "bias_quantity",
            "ratio_constraint",
            "port_quantity",
            "transfer_quantity",
            "derived_metric",
            "operating_region",
        }

    @classmethod
    def _expand_expression(cls, expression: str, expansion_map: dict[str, str], depth: int = 0) -> str:
        if depth >= 8:
            return expression
        expanded = expression
        replaced_any = False
        for symbol, replacement in expansion_map.items():
            if symbol == expression:
                continue
            pattern = rf"(?<![A-Za-z0-9_]){re.escape(symbol)}(?![A-Za-z0-9_])"
            if re.search(pattern, expanded):
                expanded = re.sub(pattern, f"({replacement})", expanded)
                replaced_any = True
        if not replaced_any:
            return expanded
        return cls._expand_expression(expanded, expansion_map, depth + 1)

    @staticmethod
    def _assignment_lhs(expression: str) -> str | None:
        if ":=" not in expression:
            return None
        lhs = expression.split(":=", 1)[0].strip()
        return lhs or None

    @classmethod
    def _resolve_parameters_for_family(cls, prototype_family: str, known_parameters: dict[str, str]) -> dict[str, str]:
        resolved = dict(known_parameters)
        alias_map = cls._family_alias_map(prototype_family)
        for source_name, target_names in alias_map.items():
            raw_value = known_parameters.get(source_name)
            if raw_value is None:
                continue
            if not isinstance(target_names, tuple):
                target_names = (target_names,)
            for target_name in target_names:
                resolved.setdefault(target_name, raw_value)

        gain_case = known_parameters.get("gain_case")
        if prototype_family == "two_stage_amplifier" and gain_case:
            parsed_case = cls._parse_structured_value(gain_case)
            if isinstance(parsed_case, dict):
                if "R_S" in parsed_case:
                    resolved.setdefault("R_sig", parsed_case["R_S"])
                    resolved.setdefault("R_in_stage1", parsed_case["R_S"])
                if "R_L" in parsed_case:
                    resolved.setdefault("R_L_optional", parsed_case["R_L"])
                    resolved.setdefault("R_load2", parsed_case["R_L"])

        cls._add_safe_derived_parameters(prototype_family, resolved)
        return resolved

    @classmethod
    def _extract_scenarios(
        cls,
        known_parameters: dict[str, str],
        prototype_family: str,
    ) -> list[tuple[str, dict[str, str]]]:
        scenarios: list[tuple[str, dict[str, str]]] = []

        parsed_cases = cls._parse_structured_value(known_parameters.get("cases", ""))
        if isinstance(parsed_cases, list):
            for index, case in enumerate(parsed_cases, start=1):
                if isinstance(case, dict):
                    scenario = dict(known_parameters)
                    scenario.update({str(k): str(v) for k, v in case.items()})
                    scenarios.append((f"case_{index}", scenario))

        parsed_gain_case = cls._parse_structured_value(known_parameters.get("gain_case", ""))
        if isinstance(parsed_gain_case, dict):
            scenario = dict(known_parameters)
            scenario.update({str(k): str(v) for k, v in parsed_gain_case.items()})
            scenarios.append(("gain_case", scenario))

        parsed_bias_cases = cls._parse_structured_value(known_parameters.get("I_BIAS_cases", ""))
        if isinstance(parsed_bias_cases, list):
            for index, bias_value in enumerate(parsed_bias_cases, start=1):
                scenario = dict(known_parameters)
                scenario["I_BIAS"] = str(bias_value)
                if prototype_family == "matched_differential_pair" and "r_ob" in scenario:
                    scenario["r_o1"] = scenario["r_ob"].replace("I_BIAS", str(bias_value))
                    scenario["r_o2"] = scenario["r_ob"].replace("I_BIAS", str(bias_value))
                scenarios.append((f"I_BIAS_case_{index}", scenario))

        deduped: list[tuple[str, dict[str, str]]] = []
        seen: set[str] = set()
        for label, scenario in scenarios:
            key = json.dumps(scenario, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            deduped.append((label, scenario))
        return deduped

    @staticmethod
    def _family_alias_map(prototype_family: str) -> dict[str, str | tuple[str, ...]]:
        alias_maps: dict[str, dict[str, str | tuple[str, ...]]] = {
            "single_transistor_common_source": {
                "target_I_D": ("I_D", "drain_current"),
                "lambda_n": ("lambda", "lambda_n"),
                "load_resistor": ("R_L_optional", "R_load"),
                "gate_series_resistor": ("R_sig",),
                "target_v_OUT": ("v_out",),
                "V_Tn": ("V_T", "V_Tn"),
                "mu_n_Cox": ("mu_n_Cox",),
                "W_over_L": ("W_over_L",),
            },
            "single_transistor_common_emitter": {
                "beta": ("beta",),
                "V_A": ("V_A",),
                "I_C": ("I_C",),
                "collector_current": ("I_C",),
                "R_C": ("R_C_or_equivalent_load",),
                "R_E": ("R_E_or_small_signal_emitter_impedance",),
                "R_S": ("R_sig",),
            },
            "single_transistor_follower": {
                "tail_current_source": ("I_C", "I_bias"),
                "r_oc": ("r_o",),
                "R_S": ("R_sig",),
                "R_L": ("R_load", "R_external_optional"),
            },
            "matched_differential_pair": {
                "r_ob": ("r_o1", "r_o2"),
                "I_BIAS": ("I_BIAS",),
            },
            "two_stage_amplifier": {
                "beta": ("beta",),
                "V_A": ("V_A",),
                "I_SUP1": ("I_C1",),
                "I_SUP2": ("I_C2",),
                "r_oc1": ("r_o1",),
                "r_oc2": ("r_o2",),
                "R_S": ("R_sig", "R_in_stage1"),
                "R_L": ("R_load2", "R_L_optional"),
            },
            "current_mirror_bias_or_load": {
                "I_REF": ("I_ref",),
                "R_ref": ("R_ref",),
                "V_supply": ("V_supply_effective",),
            },
            "single_transistor_common_gate": {
                "target_I_D": ("I_D", "drain_current"),
                "lambda_n": ("lambda", "lambda_n"),
                "load_resistor": ("R_L_optional", "R_load"),
                "source_series_resistor": ("R_sig",),
                "V_Tn": ("V_T", "V_Tn"),
                "mu_n_Cox": ("mu_n_Cox",),
                "W_over_L": ("W_over_L",),
            },
            "cascode_amplifier": {
                "load_resistor": ("R_L_optional", "R_D_or_equivalent_load"),
                "I_SUP": ("I_D",),
            },
            "cmos_inverter": {
                "V_TN": ("V_TN",),
                "V_TP": ("V_TP",),
                "V_DD": ("V_DD",),
                "K_N": ("K_N",),
                "K_P": ("K_P",),
                "W_over_L_n": ("W_over_L_n",),
                "W_over_L_p": ("W_over_L_p",),
            },
            "mos_capacitor": {
                "t_o": ("t_ox",),
                "epsilon_o": ("epsilon_ox",),
                "N_A": ("N_doping",),
                "N_D": ("N_doping",),
            },
            "mos_device_parameter_extraction": {
                "t_o": ("t_ox",),
                "epsilon_o": ("epsilon_ox",),
                "L": ("L",),
                "mu_e": ("mu_e",),
                "V_OV": ("V_OV",),
                "I_D": ("I_D",),
                "target_g_m": ("target_g_m",),
            },
        }
        return alias_maps.get(prototype_family, {})

    @classmethod
    def _add_safe_derived_parameters(cls, prototype_family: str, resolved: dict[str, str]) -> None:
        if prototype_family in {"single_transistor_common_source", "single_transistor_common_gate"}:
            lambda_value = resolved.get("lambda")
            drain_current = resolved.get("I_D")
            lambda_expr = cls._parse_numeric_literal(lambda_value) if lambda_value else None
            if lambda_expr in {"(0)", "((0)*(1))"}:
                resolved.setdefault("r_o", "oo")
            elif lambda_value and drain_current:
                lambda_expr = cls._parse_numeric_literal(lambda_value)
                current_expr = cls._parse_numeric_literal(drain_current)
                if lambda_expr and current_expr:
                    resolved.setdefault("r_o", f"(1 / (({lambda_expr}) * ({current_expr})))")
            mu_n_cox = resolved.get("mu_n_Cox")
            w_over_l = resolved.get("W_over_L")
            current_expr = cls._parse_numeric_literal(drain_current) if drain_current else None
            if mu_n_cox and w_over_l and current_expr:
                mu_expr = cls._parse_numeric_literal(mu_n_cox)
                ratio_expr = cls._parse_numeric_expression(w_over_l)
                if mu_expr and ratio_expr:
                    resolved.setdefault("g_m", f"sqrt(2 * ({mu_expr}) * ({ratio_expr}) * ({current_expr}))")
                    resolved.setdefault("g_m_eff", resolved["g_m"])
            if "R_L_optional" in resolved:
                resolved.setdefault("R_load_eq", f"(R_D_or_equivalent_load || {resolved['R_L_optional']})")
        if prototype_family == "single_transistor_common_emitter":
            v_a = resolved.get("V_A")
            collector_current = resolved.get("I_C")
            if v_a and collector_current:
                v_a_expr = cls._parse_numeric_literal(v_a)
                i_c_expr = cls._parse_numeric_literal(collector_current)
                if v_a_expr and i_c_expr:
                    resolved.setdefault("r_o", f"(({v_a_expr}) / ({i_c_expr}))")
            if "R_C_or_equivalent_load" in resolved:
                resolved.setdefault("R_collector_eq", resolved["R_C_or_equivalent_load"])
        if prototype_family == "single_transistor_follower":
            collector_current = resolved.get("I_C") or resolved.get("I_bias")
            vt_value = resolved.get("V_T", "25 mV")
            if collector_current:
                i_c_expr = cls._parse_numeric_literal(collector_current) or cls._parse_numeric_expression(collector_current)
                vt_expr = cls._parse_numeric_literal(vt_value)
                if i_c_expr and vt_expr:
                    resolved.setdefault("g_m", f"(({i_c_expr}) / ({vt_expr}))")
            load_value = resolved.get("R_external_optional") or resolved.get("R_load")
            if load_value:
                resolved.setdefault("R_out_load_eq", load_value)
            if "R_sig" in resolved:
                resolved.setdefault("R_input_bias_eq", f"(R_bias_equivalent || {resolved['R_sig']})")
        if prototype_family == "matched_differential_pair":
            bias_value = resolved.get("I_BIAS")
            if bias_value:
                bias_expr = cls._parse_numeric_literal(bias_value) or cls._parse_numeric_expression(bias_value)
                if bias_expr:
                    resolved.setdefault("g_m1", f"(({bias_expr}) / 2 / (25e-3))")
                    resolved.setdefault("g_m2", f"(({bias_expr}) / 2 / (25e-3))")
                    resolved.setdefault("g_m_diff", f"(({bias_expr}) / 2 / (25e-3))")
            for ro_name in ("r_o1", "r_o2"):
                ro_value = resolved.get(ro_name)
                parsed_ro = cls._parse_numeric_expression(ro_value) if ro_value else None
                if parsed_ro:
                    resolved[ro_name] = parsed_ro
        if prototype_family == "two_stage_amplifier":
            v_a = resolved.get("V_A")
            for current_name, ro_name in [("I_C1", "r_o1"), ("I_C2", "r_o2")]:
                current_value = resolved.get(current_name)
                if v_a and current_value and ro_name not in resolved:
                    v_a_expr = cls._parse_numeric_literal(v_a)
                    current_expr = cls._parse_numeric_literal(current_value) or cls._parse_numeric_expression(current_value)
                    if v_a_expr and current_expr:
                        resolved[ro_name] = f"(({v_a_expr}) / ({current_expr}))"
            vt_expr = cls._parse_numeric_literal(resolved.get("V_T", "25 mV"))
            i_c1_expr = cls._parse_numeric_literal(resolved.get("I_C1", "")) or cls._parse_numeric_expression(resolved.get("I_C1", ""))
            i_c2_expr = cls._parse_numeric_literal(resolved.get("I_C2", "")) or cls._parse_numeric_expression(resolved.get("I_C2", ""))
            if vt_expr and i_c1_expr:
                resolved.setdefault("g_m1", f"(({i_c1_expr}) / ({vt_expr}))")
            if vt_expr and i_c2_expr:
                resolved.setdefault("g_m2", f"(({i_c2_expr}) / ({vt_expr}))")
            if "R_load2" in resolved:
                resolved.setdefault("A_v2", f"(- g_m2 * ({resolved['R_load2']} || r_o2))")

    @staticmethod
    def _parse_structured_value(raw_value: str) -> dict | list | None:
        try:
            parsed = json.loads(raw_value)
        except Exception:
            return None
        if isinstance(parsed, (dict, list)):
            return parsed
        return None

    @staticmethod
    def _parse_numeric_literal(raw_value: str) -> str | None:
        text = raw_value.strip().replace("μ", "u")
        if text.lower() in {"infinity", "inf", "+infinity", "+inf"}:
            return "oo"
        match = re.match(
            r"^\s*([+-]?(?:\d+(?:\.\d+)?(?:e[+-]?\d+)?|\d+(?:\.\d+)?\s*/\s*\d+(?:\.\d+)?))\s*([pnumkKMGT]?)(?:[A-Za-z_/\-\^\*\(\)\[\]\.\u03a9]*)?.*$",
            text,
        )
        if not match:
            return None
        number_part = match.group(1).replace(" ", "")
        prefix = match.group(2)
        prefix_scale = {
            "p": "1e-12",
            "n": "1e-9",
            "u": "1e-6",
            "m": "1e-3",
            "k": "1e3",
            "K": "1e3",
            "M": "1e6",
            "G": "1e9",
            "T": "1e12",
            "": "1",
        }.get(prefix, "1")
        if prefix_scale == "1":
            return f"({number_part})"
        return f"(({number_part})*({prefix_scale}))"

    @classmethod
    def _parse_numeric_expression(cls, raw_value: str) -> str | None:
        if not raw_value:
            return None
        text = raw_value.strip()
        if "/" not in text:
            return cls._parse_numeric_literal(text)
        numerator, denominator = [part.strip() for part in text.split("/", 1)]
        numerator_expr = cls._parse_numeric_literal(numerator)
        denominator_expr = cls._parse_numeric_literal(denominator)
        if numerator_expr and denominator_expr:
            return f"(({numerator_expr}) / ({denominator_expr}))"
        return None

    @classmethod
    def _normalize_for_sympy(cls, expression: str) -> str:
        normalized = expression
        normalized = cls._rewrite_absolute_value(normalized)
        normalized = cls._rewrite_parallel_operators(normalized)
        return normalized

    @staticmethod
    def _rewrite_absolute_value(expression: str) -> str:
        return re.sub(r"\|([^|]+)\|", r"Abs(\1)", expression)

    @classmethod
    def _rewrite_parallel_operators(cls, expression: str) -> str:
        rebuilt: list[str] = []
        i = 0
        while i < len(expression):
            char = expression[i]
            if char == "(":
                depth = 1
                j = i + 1
                while j < len(expression) and depth > 0:
                    if expression[j] == "(":
                        depth += 1
                    elif expression[j] == ")":
                        depth -= 1
                    j += 1
                inner = expression[i + 1 : j - 1]
                rebuilt.append(f"({cls._rewrite_parallel_operators(inner)})")
                i = j
                continue
            rebuilt.append(char)
            i += 1
        processed = "".join(rebuilt)
        parts = cls._split_top_level_parallel(processed)
        if len(parts) <= 1:
            return processed
        reciprocal_terms = " + ".join(f"(1/({part.strip()}))" for part in parts)
        return f"(1/({reciprocal_terms}))"

    @staticmethod
    def _split_top_level_parallel(expression: str) -> list[str]:
        parts: list[str] = []
        depth = 0
        current: list[str] = []
        i = 0
        while i < len(expression):
            if expression[i] == "(":
                depth += 1
                current.append(expression[i])
                i += 1
                continue
            if expression[i] == ")":
                depth -= 1
                current.append(expression[i])
                i += 1
                continue
            if depth == 0 and expression[i : i + 2] == "||":
                parts.append("".join(current).strip())
                current = []
                i += 2
                continue
            current.append(expression[i])
            i += 1
        if current:
            parts.append("".join(current).strip())
        return [part for part in parts if part]

    @staticmethod
    def _render_answer_lines(final_targets: list[SolvedTarget]) -> list[str]:
        answer_lines: list[str] = []
        for target in final_targets:
            if target.numeric_value is not None:
                answer_lines.append(f"{target.label}: {target.expression} -> {target.numeric_value}")
            elif target.substituted_expression is not None:
                answer_lines.append(f"{target.label}: {target.expression} | substituted: {target.substituted_expression}")
            elif target.simplified_expression is not None:
                answer_lines.append(f"{target.label}: {target.expression} | simplified: {target.simplified_expression}")
            else:
                answer_lines.append(f"{target.label}: {target.expression}")
        return answer_lines

    @staticmethod
    def _build_answer_objects(final_targets: list[SolvedTarget]) -> list[AnswerObject]:
        answer_objects: list[AnswerObject] = []
        for target in final_targets:
            grounded_expression = target.substituted_expression or target.simplified_expression
            if target.numeric_value is not None:
                short_answer = f"{target.label} = {target.numeric_value}"
                status = "numeric"
            elif grounded_expression is not None:
                short_answer = f"{target.label}: {grounded_expression}"
                status = "grounded_symbolic"
            else:
                short_answer = f"{target.label}: {target.expression}"
                status = "symbolic"
            notes: list[str] = []
            if target.substitution_status not in {"not_attempted", "no_matching_known_parameters"}:
                notes.append(f"substitution_status={target.substitution_status}")
            if target.simplification_status not in {"not_attempted", "simplification_failed"}:
                notes.append(f"simplification_status={target.simplification_status}")
            answer_objects.append(
                AnswerObject(
                    target_label=target.label,
                    short_answer=short_answer,
                    symbolic_expression=target.expression,
                    grounded_expression=grounded_expression,
                    numeric_value=target.numeric_value,
                    status=status,
                    notes=notes,
                )
            )
        return answer_objects

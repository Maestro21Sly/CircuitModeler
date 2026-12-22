"""Circuit netlist data structures and SPICE-text parser."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field


_UNIT_SCALE = {
    'T': 1e12, 'G': 1e9, 'MEG': 1e6, 'K': 1e3,
    'M': 1e-3, 'U': 1e-6, 'MU': 1e-6,
    'N': 1e-9, 'P': 1e-12, 'F': 1e-15,
}

_NUMBER_RE = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
_VALUE_RE = re.compile(rf'^({_NUMBER_RE})\s*([a-zA-Z/]*)$')
_UNSCALED_UNITS = {'', 'V', 'A', 'H', 'S', 'HZ', 'W', 'OHM', 'A/V', 'V/A'}
_UNIT_TAILS = {'', 'V', 'A', 'F', 'H', 'S', 'HZ', 'W', 'OHM', 'A/V', 'V/A'}


class NetlistParseError(ValueError):
    """A malformed netlist with source location and a machine-readable diagnostic."""

    category = "invalid"

    def __init__(
        self,
        message: str,
        *,
        line_number: int | None = None,
        line: str | None = None,
        code: str = "invalid_netlist",
    ) -> None:
        self.message = message
        self.line_number = line_number
        self.line = line
        self.code = code
        prefix = f"line {line_number}: " if line_number is not None else ""
        suffix = f" [{line}]" if line else ""
        super().__init__(f"{prefix}{message}{suffix}")

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.category,
            "code": self.code,
            "message": self.message,
            "line_number": self.line_number,
            "line": self.line,
        }


class UnsupportedNetlistError(NetlistParseError):
    """The input is valid SPICE-like syntax outside this educational solver's scope."""

    category = "unsupported"

    def __init__(
        self,
        message: str,
        *,
        line_number: int | None = None,
        line: str | None = None,
        code: str = "unsupported_construct",
    ) -> None:
        super().__init__(
            message, line_number=line_number, line=line, code=code
        )


def parse_value(s: str) -> float:
    """Parse SPICE value string: '10k', '2.2n', '1.5MEG', '100u', '1e-3', '2 mA/V', '10 kΩ'."""
    if not isinstance(s, str) or not s.strip():
        raise ValueError("value is empty")
    s = s.strip().replace('μ', 'U').replace('Ω', 'OHM')
    s = re.sub(r'(?i)ohms?', 'OHM', s)
    try:
        value = float(s)
        if not math.isfinite(value):
            raise ValueError(f"Value must be finite: {s!r}")
        return value
    except ValueError:
        pass
    # Full-match deliberately: accepting a numeric prefix from ``10kgarbage`` turns a
    # malformed value into plausible physics, which is worse than a visible error.
    m = _VALUE_RE.fullmatch(s)
    if not m:
        raise ValueError(f"Cannot parse: {s!r}")
    num = float(m.group(1))
    if not math.isfinite(num):
        raise ValueError(f"Value must be finite: {s!r}")
    suffix = m.group(2).upper().strip()
    if suffix in _UNSCALED_UNITS:
        return num
    # Try longest prefix match (mA/V -> m prefix -> 1e-3), but only with a
    # recognized engineering-unit tail. Unknown suffixes are never discarded.
    for key in sorted(_UNIT_SCALE, key=len, reverse=True):
        if suffix.startswith(key):
            tail = suffix[len(key):]
            if tail in _UNIT_TAILS:
                return num * _UNIT_SCALE[key]
    raise ValueError(f"Unsupported or malformed unit suffix in {s!r}")


@dataclass
class NetlistElement:
    name: str
    element_type: str        # R C L V I G E M Q D OPAMP
    nodes: list[str]         # primary nodes (n+ n- for 2-terminal, d g s b for MOSFET)
    value: float | None = None
    model: str | None = None
    params: dict = field(default_factory=dict)
    ac_value: float | None = None
    phase: float = 0.0
    dc_value: float | None = None
    transient_spec: str | None = None
    ctrl_nodes: list[str] = field(default_factory=list)  # controlling nodes for G, E
    description: str = ""


@dataclass
class CircuitModel:
    name: str
    model_type: str          # NMOS PMOS NPN PNP D
    params: dict = field(default_factory=dict)

    def get(self, key: str, default: float = 0.0) -> float:
        return float(self.params.get(key, default))


@dataclass
class Netlist:
    title: str = "Circuit"
    elements: list[NetlistElement] = field(default_factory=list)
    models: dict[str, CircuitModel] = field(default_factory=dict)
    ground_node: str = "0"
    topology: str = "unknown"
    analysis_hint: str = "auto"  # dc | ac | transient | auto

    def node_names(self) -> list[str]:
        seen: set[str] = set()
        for e in self.elements:
            for n in e.nodes + e.ctrl_nodes:
                if n != self.ground_node:
                    seen.add(n)
        return sorted(seen)

    def voltage_sources(self) -> list[NetlistElement]:
        return [e for e in self.elements if e.element_type in ('V', 'E', 'H')]

    def has_ac_source(self) -> bool:
        return any(e.ac_value is not None for e in self.elements)

    def has_reactive(self) -> bool:
        return any(e.element_type in ('C', 'L') for e in self.elements)

    def has_nonlinear(self) -> bool:
        return any(e.element_type in ('M', 'Q', 'D') for e in self.elements)

    def to_spice(self) -> str:
        lines = [f"* {self.title}", ""]
        for e in self.elements:
            ns = " ".join(e.nodes)
            et = e.element_type
            if et in ('R', 'C', 'L'):
                lines.append(f"{e.name} {ns} {e.value}")
            elif et in ('V', 'I'):
                parts: list[str] = []
                dc = e.dc_value if e.dc_value is not None else (e.value if e.ac_value is None else 0.0)
                if dc is not None:
                    parts.append(f"DC {dc:.6g}")
                if e.ac_value is not None:
                    parts.append(f"AC {e.ac_value:.6g}" + (f" {e.phase:.4g}" if e.phase else ""))
                if e.transient_spec:
                    parts.append(e.transient_spec)
                lines.append(f"{e.name} {ns} {' '.join(parts) or '0'}")
            elif et == 'G':
                ctrl = " ".join(e.ctrl_nodes)
                lines.append(f"{e.name} {ns} {ctrl} {e.value:.6g}")
            elif et == 'E':
                ctrl = " ".join(e.ctrl_nodes)
                lines.append(f"{e.name} {ns} {ctrl} {e.value:.6g}")
            elif et == 'M':
                mdl = e.model or "NMOS"
                pstr = " ".join(f"{k}={v}" for k, v in e.params.items())
                lines.append(f"{e.name} {ns} {mdl} {pstr}")
            elif et == 'Q':
                mdl = e.model or "NPN"
                lines.append(f"{e.name} {ns} {mdl}")
            elif et == 'D':
                mdl = e.model or "D"
                lines.append(f"{e.name} {ns} {mdl}")
        lines.append("")
        for mdl in self.models.values():
            pstr = " ".join(f"{k}={v}" for k, v in mdl.params.items())
            lines.append(f".MODEL {mdl.name} {mdl.model_type} ({pstr})")
        lines.append(".END")
        return "\n".join(lines)


_MODEL_PARAM_ALIASES = {'VTO': 'VT0'}
_MODEL_PARAMS = {
    'NMOS': {'VT0', 'VT', 'VTH', 'KP', 'K', 'MU', 'W', 'L', 'LAMBDA'},
    'PMOS': {'VT0', 'VT', 'VTH', 'KP', 'K', 'MU', 'W', 'L', 'LAMBDA'},
    'NPN': {'BF', 'BETA', 'IS', 'VAF', 'VA'},
    'PNP': {'BF', 'BETA', 'IS', 'VAF', 'VA'},
}
_UNSUPPORTED_SOURCE_FUNCTIONS = ('PWL', 'EXP', 'SFFM', 'AM', 'TRRANDOM')


def _line_value(token: str, line_number: int, line: str, field_name: str) -> float:
    try:
        return parse_value(token)
    except ValueError as exc:
        raise NetlistParseError(
            f"invalid {field_name}: {exc}",
            line_number=line_number,
            line=line,
            code="invalid_value",
        ) from exc


def _expect_tokens(
    tokens: list[str], expected: int, line_number: int, line: str, syntax: str
) -> None:
    if len(tokens) != expected:
        raise NetlistParseError(
            f"expected {syntax}; got {len(tokens)} fields",
            line_number=line_number,
            line=line,
            code="malformed_element",
        )


def _parse_model(line: str, line_number: int) -> CircuitModel:
    parts = line.split(maxsplit=3)
    if len(parts) < 3:
        raise NetlistParseError(
            "expected .MODEL <name> <NMOS|PMOS|NPN|PNP> [(key=value ...)]",
            line_number=line_number,
            line=line,
            code="malformed_model",
        )
    name = parts[1].upper()
    model_type = parts[2].upper()
    if model_type not in _MODEL_PARAMS:
        raise UnsupportedNetlistError(
            f"model type {model_type!r} is not implemented; supported models are "
            "NMOS, PMOS, NPN, and PNP",
            line_number=line_number,
            line=line,
            code="unsupported_model",
        )

    rest = parts[3] if len(parts) == 4 else ""
    params: dict[str, float] = {}
    assignment = re.compile(r'(\w+)\s*=\s*([^\s()]+)')
    for match in assignment.finditer(rest):
        raw_key = match.group(1).upper()
        key = _MODEL_PARAM_ALIASES.get(raw_key, raw_key)
        if key not in _MODEL_PARAMS[model_type]:
            raise UnsupportedNetlistError(
                f"model parameter {raw_key!r} is not consumed by the {model_type} solver",
                line_number=line_number,
                line=line,
                code="unsupported_model_parameter",
            )
        params[key] = _line_value(
            match.group(2), line_number, line, f"model parameter {raw_key}"
        )

    residue = assignment.sub('', rest).replace('(', '').replace(')', '').strip()
    if residue:
        raise NetlistParseError(
            f"could not parse model parameter text {residue!r}",
            line_number=line_number,
            line=line,
            code="malformed_model",
        )
    return CircuitModel(name, model_type, params)


def _transient_spec(spec: str, line_number: int, line: str) -> str:
    match = re.fullmatch(r'(?is)\s*(SIN|PULSE)\s*\((.*)\)\s*', spec)
    if not match:
        raise NetlistParseError(
            "transient source must be SIN(offset amplitude frequency) or "
            "PULSE(v1 v2 delay rise fall width period)",
            line_number=line_number,
            line=line,
            code="malformed_transient_source",
        )
    kind = match.group(1).upper()
    args = match.group(2).replace(',', ' ').split()
    expected = 3 if kind == 'SIN' else 7
    if len(args) != expected:
        raise NetlistParseError(
            f"{kind} requires exactly {expected} numeric arguments; got {len(args)}",
            line_number=line_number,
            line=line,
            code="malformed_transient_source",
        )
    for index, arg in enumerate(args, start=1):
        _line_value(arg, line_number, line, f"{kind} argument {index}")
    return f"{kind}({' '.join(args)})"


def _parse_source(
    name: str, element_type: str, tokens: list[str], line_number: int, line: str
) -> NetlistElement:
    if len(tokens) < 4:
        raise NetlistParseError(
            f"expected {element_type}<name> n+ n- <value|DC|AC|SIN|PULSE>",
            line_number=line_number,
            line=line,
            code="malformed_source",
        )
    element = NetlistElement(name, element_type, [tokens[1], tokens[2]])
    source_tokens = tokens[3:]
    index = 0
    while index < len(source_tokens):
        token = source_tokens[index]
        upper = token.upper()
        if upper == 'DC':
            if element.dc_value is not None or index + 1 >= len(source_tokens):
                raise NetlistParseError(
                    "DC source spec requires exactly one value",
                    line_number=line_number,
                    line=line,
                    code="malformed_source",
                )
            element.dc_value = _line_value(
                source_tokens[index + 1], line_number, line, "DC source value"
            )
            index += 2
            continue
        if upper == 'AC':
            if element.ac_value is not None or index + 1 >= len(source_tokens):
                raise NetlistParseError(
                    "AC source spec requires a magnitude and optional numeric phase",
                    line_number=line_number,
                    line=line,
                    code="malformed_source",
                )
            element.ac_value = _line_value(
                source_tokens[index + 1], line_number, line, "AC source magnitude"
            )
            index += 2
            if index < len(source_tokens) and re.match(r'^[+-.\d]', source_tokens[index]):
                element.phase = _line_value(
                    source_tokens[index], line_number, line, "AC source phase"
                )
                index += 1
            continue
        if upper.startswith(('SIN', 'PULSE')):
            if element_type == 'I':
                raise UnsupportedNetlistError(
                    "time-varying independent current sources are not implemented",
                    line_number=line_number,
                    line=line,
                    code="unsupported_transient_current_source",
                )
            if element.transient_spec is not None:
                raise NetlistParseError(
                    "only one transient source function is allowed per source",
                    line_number=line_number,
                    line=line,
                    code="malformed_source",
                )
            element.transient_spec = _transient_spec(
                " ".join(source_tokens[index:]), line_number, line
            )
            index = len(source_tokens)
            continue
        if upper.startswith(_UNSUPPORTED_SOURCE_FUNCTIONS):
            raise UnsupportedNetlistError(
                f"source function {upper.split('(')[0]!r} is not implemented; use SIN or PULSE",
                line_number=line_number,
                line=line,
                code="unsupported_source_function",
            )
        if element.value is not None:
            raise NetlistParseError(
                f"unexpected extra source token {token!r}",
                line_number=line_number,
                line=line,
                code="malformed_source",
            )
        element.value = _line_value(token, line_number, line, "source value")
        index += 1

    if (
        element.value is None
        and element.dc_value is None
        and element.ac_value is None
        and element.transient_spec is None
    ):
        raise NetlistParseError(
            "source has no usable value",
            line_number=line_number,
            line=line,
            code="malformed_source",
        )
    if element.dc_value is None and element.value is not None:
        element.dc_value = element.value
    return element


def parse_spice(text: str) -> Netlist:
    """Parse the explicitly supported flat SPICE subset.

    This parser is deliberately strict. A misspelled or unsupported line raises a
    located diagnostic instead of disappearing and changing the simulated circuit.
    Supported elements are R, C, L, V, I, G, E, M, and Q. The numerical limitations of
    individual analysis modes remain documented separately.
    """
    if not isinstance(text, str) or not text.strip():
        raise NetlistParseError("netlist is empty", code="empty_netlist")

    netlist = Netlist()
    element_names: set[str] = set()
    ended = False

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith('*'):
            if line_number == 1 and line[1:].strip():
                netlist.title = line[1:].strip()
            continue
        if ended:
            raise NetlistParseError(
                "content appears after .END",
                line_number=line_number,
                line=line,
                code="content_after_end",
            )
        if line.startswith('+'):
            raise UnsupportedNetlistError(
                "continuation lines are not implemented; keep each element on one line",
                line_number=line_number,
                line=line,
                code="unsupported_continuation",
            )

        upper = line.upper()
        directive = upper.split(maxsplit=1)[0]
        if directive == '.TITLE':
            title = line[len('.TITLE'):].strip()
            if not title:
                raise NetlistParseError(
                    ".TITLE requires text", line_number=line_number, line=line,
                    code="malformed_title",
                )
            netlist.title = title
            continue
        if directive == '.MODEL':
            model = _parse_model(line, line_number)
            if model.name in netlist.models:
                raise NetlistParseError(
                    f"duplicate model name {model.name!r}",
                    line_number=line_number,
                    line=line,
                    code="duplicate_model",
                )
            netlist.models[model.name] = model
            continue
        if directive == '.OP':
            if len(line.split()) != 1:
                raise NetlistParseError(
                    ".OP takes no arguments in this parser",
                    line_number=line_number,
                    line=line,
                    code="malformed_directive",
                )
            netlist.analysis_hint = 'dc'
            continue
        if directive == '.END':
            if len(line.split()) != 1:
                raise NetlistParseError(
                    ".END takes no arguments", line_number=line_number, line=line,
                    code="malformed_directive",
                )
            ended = True
            continue
        if line.startswith('.'):
            raise UnsupportedNetlistError(
                f"directive {directive!r} is not executed by CircuitModeler; use the UI "
                "analysis controls and a flat netlist",
                line_number=line_number,
                line=line,
                code="unsupported_directive",
            )

        tokens = line.split()
        name = tokens[0].upper()
        if not name[0].isalpha():
            raise NetlistParseError(
                "element name must begin with its alphabetic SPICE type",
                line_number=line_number,
                line=line,
                code="malformed_element_name",
            )
        if name in element_names:
            raise NetlistParseError(
                f"duplicate element name {name!r}",
                line_number=line_number,
                line=line,
                code="duplicate_element",
            )
        element_type = name[0]

        if element_type in ('R', 'C', 'L'):
            _expect_tokens(
                tokens, 4, line_number, line,
                f"{element_type}<name> node+ node- positive_value",
            )
            value = _line_value(tokens[3], line_number, line, f"{element_type} value")
            if value <= 0:
                raise NetlistParseError(
                    f"{element_type} value must be positive",
                    line_number=line_number,
                    line=line,
                    code="nonpositive_passive",
                )
            element = NetlistElement(name, element_type, [tokens[1], tokens[2]], value=value)
        elif element_type in ('V', 'I'):
            element = _parse_source(name, element_type, tokens, line_number, line)
        elif element_type in ('G', 'E'):
            _expect_tokens(
                tokens, 6, line_number, line,
                f"{element_type}<name> out+ out- ctrl+ ctrl- value",
            )
            value = _line_value(tokens[5], line_number, line, f"{element_type} value")
            element = NetlistElement(
                name, element_type, [tokens[1], tokens[2]],
                ctrl_nodes=[tokens[3], tokens[4]], value=value,
            )
        elif element_type == 'M':
            if len(tokens) < 6:
                raise NetlistParseError(
                    "expected M<name> drain gate source bulk model [W=value L=value]",
                    line_number=line_number,
                    line=line,
                    code="malformed_mosfet",
                )
            params: dict[str, float] = {}
            for token in tokens[6:]:
                match = re.fullmatch(r'(\w+)=(.+)', token)
                if not match:
                    raise NetlistParseError(
                        f"malformed MOSFET instance parameter {token!r}",
                        line_number=line_number,
                        line=line,
                        code="malformed_instance_parameter",
                    )
                key = match.group(1).upper()
                if key not in {'W', 'L'}:
                    raise UnsupportedNetlistError(
                        f"MOSFET instance parameter {key!r} is not consumed by the solver",
                        line_number=line_number,
                        line=line,
                        code="unsupported_instance_parameter",
                    )
                value = _line_value(
                    match.group(2), line_number, line, f"MOSFET {key}"
                )
                if value <= 0:
                    raise NetlistParseError(
                        f"MOSFET {key} must be positive",
                        line_number=line_number,
                        line=line,
                        code="nonpositive_instance_parameter",
                    )
                params[key] = value
            element = NetlistElement(
                name, 'M', [tokens[1], tokens[2], tokens[3], tokens[4]],
                model=tokens[5].upper(), params=params,
            )
        elif element_type == 'Q':
            _expect_tokens(tokens, 5, line_number, line, "Q<name> collector base emitter model")
            element = NetlistElement(
                name, 'Q', [tokens[1], tokens[2], tokens[3]], model=tokens[4].upper()
            )
        elif element_type == 'D':
            raise UnsupportedNetlistError(
                "diode elements are not stamped by the current MNA solver",
                line_number=line_number,
                line=line,
                code="unsupported_element",
            )
        else:
            raise UnsupportedNetlistError(
                f"element type {element_type!r} is not implemented; supported types are "
                "R, C, L, V, I, G, E, M, and Q",
                line_number=line_number,
                line=line,
                code="unsupported_element",
            )

        netlist.elements.append(element)
        element_names.add(name)

    if not netlist.elements:
        raise NetlistParseError(
            "netlist contains no circuit elements", code="empty_circuit"
        )
    all_nodes = {
        node for element in netlist.elements
        for node in element.nodes + element.ctrl_nodes
    }
    if netlist.ground_node not in all_nodes:
        raise NetlistParseError(
            "netlist must reference ground node '0'",
            code="missing_ground",
        )
    return netlist

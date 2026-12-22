"""SVG primitives for clean, factual circuit and small-signal model diagrams.

Everything draws with ``stroke="currentColor"`` so the line art inherits the
surrounding text color and adapts to light/dark mode automatically. Signal-
carrying / controlled-source elements use the app accent variable (with a hex
fallback so standalone exported SVGs still look right).

Coordinate convention: SVG y grows downward. Transistor helpers return a single
group string and expose their terminal coordinates via the companion
``*_terminals`` helpers so callers can wire to exact points.
"""

from __future__ import annotations

from html import escape

ACCENT = "var(--cm-accent,#0071e3)"
MUTED = "var(--cm-muted,#6e6e73)"


def canvas(width: int, height: int, body: str, *, title: str, desc: str = "") -> str:
    """Wrap a diagram body in a responsive, theme-adaptive SVG."""
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'preserveAspectRatio="xMidYMid meet" role="img" '
        f'aria-label="{escape(title)}" xmlns="http://www.w3.org/2000/svg" '
        f'style="max-width:100%;height:auto;color:var(--cm-ink,#1d1d1f);font-family:'
        f'-apple-system,BlinkMacSystemFont,\'SF Pro Text\',\'Helvetica Neue\',Arial,sans-serif">'
        f"<title>{escape(title)}</title><desc>{escape(desc or title)}</desc>"
        f'<g fill="none" stroke="currentColor" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round">{body}</g></svg>'
    )


def wire(*points: tuple[float, float], accent: bool = False) -> str:
    """Orthogonal/poly wire through points."""
    pts = " ".join(f"{x},{y}" for x, y in points)
    color = ACCENT if accent else "currentColor"
    return f'<polyline points="{pts}" stroke="{color}" />'


def dot(x: float, y: float, *, accent: bool = False) -> str:
    color = ACCENT if accent else "currentColor"
    return f'<circle cx="{x}" cy="{y}" r="3.4" fill="{color}" stroke="none" />'


def label(x: float, y: float, text: str, *, anchor: str = "middle", accent: bool = False, size: int = 14, italic: bool = False) -> str:
    color = ACCENT if accent else "currentColor"
    style = "italic" if italic else "normal"
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" stroke="none" '
        f'font-size="{size}" font-style="{style}" '
        f'dominant-baseline="middle">{escape(text)}</text>'
    )


def rail(x1: float, x2: float, y: float, text: str) -> str:
    """Horizontal supply rail with a label at the left."""
    return wire((x1, y), (x2, y)) + label(x1 - 8, y, text, anchor="end", size=13)


def ground(x: float, y: float) -> str:
    """Ground symbol; the connecting lead enters at (x, y-14)."""
    return (
        wire((x, y - 14), (x, y))
        + f'<line x1="{x-12}" y1="{y}" x2="{x+12}" y2="{y}" stroke="currentColor"/>'
        + f'<line x1="{x-7}" y1="{y+5}" x2="{x+7}" y2="{y+5}" stroke="currentColor"/>'
        + f'<line x1="{x-3}" y1="{y+10}" x2="{x+3}" y2="{y+10}" stroke="currentColor"/>'
    )


def resistor(x: float, y: float, length: float, text: str, *, vertical: bool = True, label_side: str = "right") -> str:
    """IEC box resistor centered on its run. (x,y) is the top (vertical) or left (horizontal) lead start."""
    bw, bl = 16, 34  # box width (across), box length (along run)
    if vertical:
        lead = (length - bl) / 2
        body = (
            wire((x, y), (x, y + lead))
            + f'<rect x="{x-bw/2}" y="{y+lead}" width="{bw}" height="{bl}" rx="3" stroke="currentColor"/>'
            + wire((x, y + lead + bl), (x, y + length))
        )
        if label_side == "right":
            body += label(x + bw / 2 + 8, y + length / 2, text, anchor="start", size=13)
        else:
            body += label(x - bw / 2 - 8, y + length / 2, text, anchor="end", size=13)
        return body
    lead = (length - bl) / 2
    body = (
        wire((x, y), (x + lead, y))
        + f'<rect x="{x+lead}" y="{y-bw/2}" width="{bl}" height="{bw}" rx="3" stroke="currentColor"/>'
        + wire((x + lead + bl, y), (x + length, y))
    )
    body += label(x + length / 2, y - bw / 2 - 8, text, anchor="middle", size=13)
    return body


def capacitor(x: float, y: float, length: float, text: str, *, vertical: bool = True) -> str:
    gap = 7
    if vertical:
        mid = y + length / 2
        return (
            wire((x, y), (x, mid - gap / 2))
            + f'<line x1="{x-13}" y1="{mid-gap/2}" x2="{x+13}" y2="{mid-gap/2}" stroke="currentColor"/>'
            + f'<line x1="{x-13}" y1="{mid+gap/2}" x2="{x+13}" y2="{mid+gap/2}" stroke="currentColor"/>'
            + wire((x, mid + gap / 2), (x, y + length))
            + label(x + 18, mid, text, anchor="start", size=13)
        )
    mid = x + length / 2
    return (
        wire((x, y), (mid - gap / 2, y))
        + f'<line x1="{mid-gap/2}" y1="{y-13}" x2="{mid-gap/2}" y2="{y+13}" stroke="currentColor"/>'
        + f'<line x1="{mid+gap/2}" y1="{y-13}" x2="{mid+gap/2}" y2="{y+13}" stroke="currentColor"/>'
        + wire((mid + gap / 2, y), (x + length, y))
        + label(mid, y - 18, text, anchor="middle", size=13)
    )


def _diamond(cx: float, cy: float, r: float = 20) -> str:
    return (
        f'<path d="M {cx} {cy-r} L {cx+r} {cy} L {cx} {cy+r} L {cx-r} {cy} Z" '
        f'stroke="{ACCENT}" />'
    )


def _circle_src(cx: float, cy: float, r: float = 20, *, accent: bool = True) -> str:
    color = ACCENT if accent else "currentColor"
    return f'<circle cx="{cx}" cy="{cy}" r="{r}" stroke="{color}" />'


def current_source(x: float, y: float, length: float, text: str, *, up: bool = True, accent: bool = False) -> str:
    """Independent current source on a vertical run from (x,y) to (x,y+length)."""
    cy = y + length / 2
    r = 18
    color = ACCENT if accent else "currentColor"
    arrow_dir = -1 if up else 1
    body = (
        wire((x, y), (x, cy - r))
        + _circle_src(x, cy, r, accent=accent)
        + f'<line x1="{x}" y1="{cy+8*arrow_dir}" x2="{x}" y2="{cy-9*arrow_dir}" stroke="{color}"/>'
        + f'<path d="M {x-5} {cy-9*arrow_dir+6*arrow_dir} L {x} {cy-9*arrow_dir} L {x+5} {cy-9*arrow_dir+6*arrow_dir}" stroke="{color}"/>'
        + wire((x, cy + r), (x, y + length))
        + label(x + r + 8, cy, text, anchor="start", size=13, accent=accent)
    )
    return body


def vccs(x: float, y: float, length: float, text: str, *, current_down: bool = True) -> str:
    """Voltage-controlled current source (diamond) on a vertical run — e.g. g_m*v.

    current_down=True draws the arrow pointing down (conventional drain->source
    direction for an n-type device delivering g_m*v_gs from output node to ref).
    """
    cy = y + length / 2
    r = 20
    d = 1 if current_down else -1
    body = (
        wire((x, y), (x, cy - r))
        + _diamond(x, cy, r)
        + f'<line x1="{x}" y1="{cy-9*d}" x2="{x}" y2="{cy+8*d}" stroke="{ACCENT}"/>'
        + f'<path d="M {x-5} {cy+8*d-6*d} L {x} {cy+8*d} L {x+5} {cy+8*d-6*d}" stroke="{ACCENT}"/>'
        + wire((x, cy + r), (x, y + length))
        + label(x + r + 8, cy, text, anchor="start", size=13, accent=True)
    )
    return body


def nmos(cx: float, cy: float, text: str = "", *, flip: bool = False) -> str:
    """Enhancement NMOS. Terminals: gate left, drain top, source bottom.

    Returns the symbol group. Use nmos_terminals() for exact terminal coords.
    """
    gx = cx - 40
    body = (
        wire((gx, cy), (cx - 22, cy))                       # gate lead
        + f'<line x1="{cx-22}" y1="{cy-15}" x2="{cx-22}" y2="{cy+15}" stroke="currentColor"/>'  # gate plate
        + f'<line x1="{cx-14}" y1="{cy-17}" x2="{cx-14}" y2="{cy+17}" stroke="currentColor"/>'  # channel
        + wire((cx - 14, cy - 15), (cx, cy - 15), (cx, cy - 34))   # drain
        + wire((cx - 14, cy + 15), (cx, cy + 15), (cx, cy + 34))   # source
        + wire((cx - 14, cy), (cx, cy))                            # body tie to source side
        # NMOS body arrow points toward the channel (into the device)
        + f'<path d="M {cx-12} {cy-5} L {cx-14} {cy} L {cx-12} {cy+5}" stroke="currentColor"/>'
    )
    if text:
        body += label(cx + 12, cy, text, anchor="start", size=14)
    return body


def nmos_terminals(cx: float, cy: float) -> dict[str, tuple[float, float]]:
    return {"gate": (cx - 40, cy), "drain": (cx, cy - 34), "source": (cx, cy + 34)}


def pmos(cx: float, cy: float, text: str = "") -> str:
    """Enhancement PMOS. Terminals: gate left, source top, drain bottom.

    Drawn with a gate bubble and the source arrow pointing outward (toward source).
    """
    gx = cx - 46
    body = (
        wire((gx, cy), (cx - 28, cy))                       # gate lead
        + f'<circle cx="{cx-25}" cy="{cy}" r="3.2" stroke="currentColor"/>'  # inversion bubble
        + f'<line x1="{cx-22}" y1="{cy-15}" x2="{cx-22}" y2="{cy+15}" stroke="currentColor"/>'  # gate plate
        + f'<line x1="{cx-14}" y1="{cy-17}" x2="{cx-14}" y2="{cy+17}" stroke="currentColor"/>'  # channel
        + wire((cx - 14, cy - 15), (cx, cy - 15), (cx, cy - 34))   # source (top, to VDD)
        + wire((cx - 14, cy + 15), (cx, cy + 15), (cx, cy + 34))   # drain (bottom)
        + wire((cx - 14, cy), (cx, cy))
        # PMOS body arrow points outward (from channel toward source terminal)
        + f'<path d="M {cx-16} {cy-5} L {cx-14} {cy} L {cx-16} {cy+5}" stroke="currentColor"/>'
    )
    if text:
        body += label(cx + 12, cy, text, anchor="start", size=14)
    return body


def pmos_terminals(cx: float, cy: float) -> dict[str, tuple[float, float]]:
    return {"gate": (cx - 46, cy), "source": (cx, cy - 34), "drain": (cx, cy + 34)}


def npn(cx: float, cy: float, text: str = "") -> str:
    """NPN BJT. Terminals: base left, collector top, emitter bottom (emitter arrow out)."""
    bx = cx - 38
    body = (
        wire((bx, cy), (cx - 16, cy))                                  # base lead
        + f'<line x1="{cx-16}" y1="{cy-18}" x2="{cx-16}" y2="{cy+18}" stroke="currentColor"/>'  # base bar
        + wire((cx - 16, cy - 7), (cx + 2, cy - 22), (cx + 2, cy - 36))  # collector
        + wire((cx - 16, cy + 7), (cx + 2, cy + 22), (cx + 2, cy + 36))  # emitter
        # emitter arrow (NPN: pointing outward / away from base, down-right)
        + f'<path d="M {cx-3} {cy+14} L {cx+2} {cy+22} L {cx-7} {cy+20}" fill="currentColor" stroke="currentColor"/>'
    )
    if text:
        body += label(cx + 12, cy, text, anchor="start", size=14)
    return body


def npn_terminals(cx: float, cy: float) -> dict[str, tuple[float, float]]:
    return {"base": (cx - 38, cy), "collector": (cx + 2, cy - 36), "emitter": (cx + 2, cy + 36)}


def resistor_to_ground(x: float, y_top: float, length: float, text: str, *, label_side: str = "right") -> str:
    return resistor(x, y_top, length, text, vertical=True, label_side=label_side) + ground(x, y_top + length + 14)

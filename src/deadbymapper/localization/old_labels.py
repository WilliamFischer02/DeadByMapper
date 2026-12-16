"""Reading the ``pins`` of old placement labels (before keyframes, M16).

The Routes page once let the player move single generator / exit-gate stops of a placed route (``Pin``: the stop
that began at trial second ``t`` was at (x, y) on the map). The route solver (``route_solve``) took over the drawing;
what stays is reading those labels: a pin still counts as a keyframe on its stop (``layout_learning.TrialData``), and
a pin whose stop is gone (the trial was analysed again) says nothing. Pure, no I/O.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

PIN_KINDS = ("generator", "exit_gate")  # the stops a pin could move
PIN_MATCH_S = 2.0  # a pin belongs to the stop of its kind that begins within this time of it
MAX_PINS = 64


@dataclass(frozen=True, slots=True)
class Pin:
    """The player's word: the stop that began at trial second ``t`` was at (x, y) on the map."""

    t: float
    what: str
    x: float
    y: float

    def to_json(self) -> dict[str, Any]:
        return {"t": round(self.t, 2), "what": self.what, "x": round(self.x, 2), "y": round(self.y, 2)}


def pins_from(items: Any) -> tuple[Pin, ...]:
    """Pins from a label file or the page; anything that is not one is dropped. One per moment, the last wins."""
    out: dict[float, Pin] = {}
    for raw in items if isinstance(items, (list, tuple)) else []:
        it = raw.to_json() if isinstance(raw, Pin) else raw
        if not isinstance(it, dict):
            continue
        try:
            p = Pin(float(it["t"]), str(it.get("what", "generator")), float(it["x"]), float(it["y"]))
        except (KeyError, TypeError, ValueError):
            continue
        if p.what in PIN_KINDS and all(math.isfinite(v) for v in (p.t, p.x, p.y)) and p.t >= 0.0:
            out.pop(round(p.t, 2), None)
            out[round(p.t, 2)] = p
    return tuple(list(out.values())[-MAX_PINS:])


def pins_used(pins: Sequence[Pin], stops: Sequence[tuple[float, str]]) -> tuple[Pin, ...]:
    """The pins that still belong to a stop (``stops``: (start second, kind)): the nearest stop of the pin's kind
    within PIN_MATCH_S; of two pins on one stop the later in ``pins`` wins. The rule ``route_bend.Bend.used`` had."""
    moments = [(float(t), str(w)) for t, w in stops if w in PIN_KINDS]
    at: dict[int, Pin] = {}
    for p in pins:
        near = [(abs(t - p.t), k) for k, (t, w) in enumerate(moments) if w == p.what]
        if near and min(near)[0] <= PIN_MATCH_S:
            at[min(near)[1]] = p
    return tuple(at.values())

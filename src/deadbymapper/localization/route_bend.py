"""A route whose generators were moved one by one (Routes page): the path between them follows.

The player's placement (offset, turn, size) puts the WHOLE dead-reckoned route on the map. On top of it the
player can move single stops to where they really were. Each moved stop is a ``Pin`` in MAP metres; every
generator / exit-gate stop of the route is a knot. A knot without a pin stays where the placement puts it, so
moving one generator changes only the path to the stop before it and the path to the stop after it.

Between two knots the recorded path is turned and stretched to connect them - the same thing the dead
reckoning got wrong - and what a turn and a stretch within reason cannot explain is spread along the way:

    map(p, l) = q0 + S (B(p) - B(p0)) + u e        u = (l - l0) / (l1 - l0)

B = the placement, l = path length, S = turn + stretch (``LEG_SCALE`` range), e = what is left. Before the first and
after the last knot there is nothing to connect to: the path keeps its shape and goes with its knot.

``legs`` are plain numbers: the QML side only APPLIES them (one line of arithmetic per point), the geometry lives
here. Pure functions, no I/O.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]

KNOT_KINDS = ("generator", "exit_gate")  # stops that can be moved on their own
PIN_MATCH_S = 2.0  # a pin belongs to the stop of its kind that begins within this time of it
SAME_STOP_M = 1.5  # stops with less path than this between them are one visit (the player never left)
LEG_SCALE = (0.5, 2.0)  # the stretch of one leg; the rest is spread along it
# A leg that ends near where it began has no direction to compare: below the first distance (m) it is not
# turned or stretched at all, from the second on fully - in between it fades, so a drag never makes it jump.
LEG_DIRECTION_M = (2.0, 6.0)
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
        if p.what in KNOT_KINDS and all(math.isfinite(v) for v in (p.t, p.x, p.y)) and p.t >= 0.0:
            out.pop(round(p.t, 2), None)
            out[round(p.t, 2)] = p
    return tuple(list(out.values())[-MAX_PINS:])


@dataclass(frozen=True, slots=True)
class Knot:
    t: float
    l: float  # noqa: E741 - path length to it (m)
    rx: float  # route frame
    ry: float
    qx: float  # map
    qy: float
    pinned: bool
    moved_m: float = 0.0  # how far the player moved it from where the placement put it


@dataclass(frozen=True, slots=True)
class Leg:
    """map x = a x - b y + tx + u ex, map y = b x + a y + ty + u ey for route points with l0 <= l <= l1."""

    l0: float
    l1: float
    a: float
    b: float
    tx: float
    ty: float
    ex: float = 0.0
    ey: float = 0.0
    turn: float = 0.0  # degrees clockwise this leg is turned MORE than the placement
    stretch: float = 1.0  # its size relative to the placement's
    changed: bool = False

    def to_json(self) -> dict[str, Any]:
        return {
            "l0": self.l0, "l1": self.l1, "a": self.a, "b": self.b, "tx": self.tx, "ty": self.ty,
            "ex": self.ex, "ey": self.ey, "turn": round(self.turn, 2), "changed": self.changed,
        }  # fmt: skip


def _ramp(v: float, lo: float, hi: float) -> float:
    return min(max((v - lo) / (hi - lo), 0.0), 1.0)


def stop_groups(lengths: Sequence[float]) -> list[int]:
    """Stops (path lengths, in order) with less than a step between one and the next are one place: the group
    number of each. The one rule for the bend and for the page, which moves such stops together."""
    out: list[int] = []
    for k, v in enumerate(lengths):
        out.append(0 if k == 0 else out[-1] + (v - lengths[k - 1] >= SAME_STOP_M))
    return out


class Bend:
    """The map position of every point of one placed route. ``stops``: (t, what) of the route's stops."""

    def __init__(
        self,
        t: F64,
        x: F64,
        y: F64,
        length: F64,
        stops: Iterable[tuple[float, str]],
        placement: tuple[float, float, float, float],
        pins: Sequence[Pin] = (),
    ) -> None:
        self._t = np.asarray(t, dtype=np.float64)
        self._l = np.asarray(length, dtype=np.float64)
        x0, y0, psi, scale = placement
        r = math.radians(psi)
        self._a, self._b = scale * math.cos(r), scale * math.sin(r)
        self._x0, self._y0 = float(x0), float(y0)
        self._x, self._y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        self.used: tuple[Pin, ...] = ()
        self.knots = self._make_knots(sorted((float(a), str(b)) for a, b in stops), pins)
        self.legs = self._make_legs()
        self._l0 = np.array([g.l0 for g in self.legs])

    # ---- building
    def _base(self, x: float, y: float) -> tuple[float, float]:
        return self._a * x - self._b * y + self._x0, self._b * x + self._a * y + self._y0

    def l_at(self, t: float) -> float:
        return float(np.interp(t, self._t, self._l)) if len(self._t) else 0.0

    def _make_knots(self, stops: list[tuple[float, str]], pins: Sequence[Pin]) -> list[Knot]:
        if not len(self._t):
            return []
        moments = [(t, what) for t, what in stops if what in KNOT_KINDS]
        at: dict[int, Pin] = {}  # the last pin of a stop wins
        for p in pins:
            near = [(abs(t - p.t), k) for k, (t, what) in enumerate(moments) if what == p.what]
            if near and min(near)[0] <= PIN_MATCH_S:
                at[min(near)[1]] = p  # no such stop any more (the trial was analysed again): the pin says nothing
        self.used = tuple(at.values())
        of = stop_groups([self.l_at(t) for t, _w in moments])
        groups = [[k for k, g in enumerate(of) if g == n] for n in range(of[-1] + 1)] if of else []
        order = {id(p): n for n, p in enumerate(pins)}
        out = []
        for g in groups:
            mine = sorted((at[k] for k in g if k in at), key=lambda p: order[id(p)])
            t = moments[g[0]][0]
            rx, ry = float(np.interp(t, self._t, self._x)), float(np.interp(t, self._t, self._y))
            bx, by = self._base(rx, ry)
            qx, qy = (mine[-1].x, mine[-1].y) if mine else (bx, by)
            out.append(Knot(t, self.l_at(t), rx, ry, qx, qy, bool(mine), math.hypot(qx - bx, qy - by)))
        return out

    def _moved(self, k: Knot, l0: float, l1: float) -> Leg:
        bx, by = self._base(k.rx, k.ry)
        dx, dy = k.qx - bx, k.qy - by
        return Leg(l0, l1, self._a, self._b, self._x0 + dx, self._y0 + dy, changed=k.pinned)

    def _make_legs(self) -> list[Leg]:
        end = float(self._l[-1]) if len(self._l) else 0.0
        if not any(k.pinned for k in self.knots):
            return [Leg(0.0, end, self._a, self._b, self._x0, self._y0)]
        ks = self.knots
        legs = [self._moved(ks[0], 0.0, ks[0].l)]
        legs += [self._between(p, q) for p, q in pairwise(ks)]
        legs.append(self._moved(ks[-1], ks[-1].l, end))
        return legs

    def _between(self, p: Knot, q: Knot) -> Leg:
        (px, py), (nx, ny) = self._base(p.rx, p.ry), self._base(q.rx, q.ry)
        vx, vy, wx, wy = nx - px, ny - py, q.qx - p.qx, q.qy - p.qy
        dv, dw = math.hypot(vx, vy), math.hypot(wx, wy)
        turn, stretch = 0.0, 1.0
        if dv > 1e-9 and dw > 1e-9:
            f = _ramp(min(dv, dw), *LEG_DIRECTION_M)
            turn = f * math.atan2(vx * wy - vy * wx, vx * wx + vy * wy)
            stretch = min(max((dw / dv) ** f, LEG_SCALE[0]), LEG_SCALE[1])
        c, s = stretch * math.cos(turn), stretch * math.sin(turn)
        a, b = c * self._a - s * self._b, s * self._a + c * self._b
        tx, ty = p.qx - (a * p.rx - b * p.ry), p.qy - (b * p.rx + a * p.ry)
        ex, ey = q.qx - (a * q.rx - b * q.ry + tx), q.qy - (b * q.rx + a * q.ry + ty)
        return Leg(p.l, q.l, a, b, tx, ty, ex, ey, math.degrees(turn), stretch, p.pinned or q.pinned)

    # ---- using
    def leg_at(self, l: float) -> Leg:  # noqa: E741
        return self.legs[int(np.clip(np.searchsorted(self._l0, l, side="right") - 1, 0, len(self.legs) - 1))]

    def point(self, x: float, y: float, l: float) -> tuple[float, float]:  # noqa: E741
        """Map position of the route point (x, y) at path length ``l``."""
        return apply_leg(self.leg_at(l), x, y, l)

    def at(self, t: float) -> tuple[float, float]:
        """Map position at trial second ``t``."""
        if not len(self._t):
            return self._x0, self._y0
        return self.point(float(np.interp(t, self._t, self._x)), float(np.interp(t, self._t, self._y)), self.l_at(t))

    def points(self, xy: F64, length: F64) -> F64:
        """``point`` for many: (N, 2) route points with their path lengths -> (N, 2) map points."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        ln = np.asarray(length, dtype=np.float64)
        k = np.clip(np.searchsorted(self._l0, ln, side="right") - 1, 0, len(self.legs) - 1)
        c = np.array([[g.a, g.b, g.tx, g.ty, g.ex, g.ey, g.l0, g.l1] for g in self.legs])[k]
        u = np.clip((ln - c[:, 6]) / np.maximum(c[:, 7] - c[:, 6], 1e-9), 0.0, 1.0)
        return np.stack(
            [
                c[:, 0] * xy[:, 0] - c[:, 1] * xy[:, 1] + c[:, 2] + u * c[:, 4],
                c[:, 1] * xy[:, 0] + c[:, 0] * xy[:, 1] + c[:, 3] + u * c[:, 5],
            ],
            axis=1,
        )

    def pinned_near(self, t: float) -> tuple[bool, float]:
        """(is the stop at ``t`` one the player moved, path length (m) from it to the nearest moved stop or inf)."""
        l = self.l_at(t)  # noqa: E741
        d = min((abs(k.l - l) for k in self.knots if k.pinned), default=math.inf)
        return d < SAME_STOP_M, d


def apply_leg(g: Leg, x: float, y: float, l: float) -> tuple[float, float]:  # noqa: E741
    u = min(max((l - g.l0) / max(g.l1 - g.l0, 1e-9), 0.0), 1.0)
    return g.a * x - g.b * y + g.tx + u * g.ex, g.b * x + g.a * y + g.ty + u * g.ey

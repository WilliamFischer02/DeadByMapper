"""A route on its map and what the player said about it - THE CONTRACT of M16 (lead).

Four lanes meet here: the solver (``solve``), the object grouping (``group_objects``), the automatic placement
(``propose``) and the Routes page, which only draws what these return. Pure data and functions, no I/O.

**Why a new model.** ``route_bend`` gives every stretch between two stops its own turn and stretch, computed from its
two end points. On the owner's first pinned trial (2026-12-15_221311) the generator after two carries was 70 m off and
the gate 97 m off, because the heading is LOST in a carry; to connect them the bend turned one whole stretch by 174 deg
and the next by 143 deg - including the part walked before the carry, which had been right. So:

* A route is a list of PIECES. A carry / hook ends a piece: how the next one lies to it is unknown, except that the
  killer cannot have walked farther than ``Gap.limit_m``. Pieces are turned and moved on their own.
* Inside a piece the recorded shape is nearly right. It may give way smoothly, by what dead reckoning really gets wrong
  (a slow heading drift, a few per cent of length), never by a kink, a tear or a mirror.
* An ANCHOR is the player's word: "at trial second t I was HERE". Generators, gates, corners, any moment (a keyframe).
* Anchors that cannot all be true are REPORTED (``Issue``), never forced by folding the route.

Frames: route and map metres, +x right, +y down; angles in degrees clockwise; times in trial seconds.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]

ANCHOR_KINDS = ("generator", "exit_gate", "corner", "point")  # "corner": stood in a corner; "point": any moment
# Who says so: "player" (moved, locked or confirmed by them), "hold" (the page keeps the route where it is drawn),
# "draft" (a new keyframe nobody has moved or confirmed: it lies where the PROGRAM drew the route), "auto" (a guess).
ANCHOR_SOURCES = ("player", "hold", "draft", "auto")
BREAK_STATUSES = ("carried", "hooked")  # the feet are not the player's: the PLACE is lost across them
# The heading is mostly kept: the game's camera follows ALL mouse counts, also those made while hooked (19 cases with
# >= 20 deg counted on the hook: 11 right within 10 deg with all counts, 0 without them;
# docs/research/2026-12-16/carry.md). Heavy-tailed: use it with a robust loss, the player's keyframes overrule it.
KEPT_HEADING_SIGMA_DEG = 14.0
CARRIED_MPS = 3.68  # data/game/movement.json carried_by_killer_mps
MAX_GENERATORS = 7  # generators in a 1v4 trial
MAX_GATES = 2  # exit gates in a trial
MAX_ANCHORS = 128


# ------------------------------------------------------------------------------------------------- what goes in
@dataclass(frozen=True, slots=True)
class Gap:
    """From the first moment of a carry / hook to the player's first own step after it."""

    t0: float
    t1: float
    why: str  # "carry" | "hook"
    limit_m: float  # farthest the killer can have taken the player (hard: the fastest documented carry)
    soft_limit_m: float | None = None  # 95 % of the measured carries end within this; None = not known
    heading_sigma: float | None = None  # how well the counted heading survives (deg, heavy-tailed); None = free
    move: tuple[float, float] | None = None  # where the killer took the player, read from the picture (route frame, m)
    move_sigma: float = 0.0  # its sigma per axis (m); only with ``move``


@dataclass(frozen=True, slots=True)
class RouteInput:
    """One trial's dead-reckoned route (route frame) and what happened on it."""

    t: F64  # (N,) seconds, increasing
    x: F64
    y: F64
    length: F64  # (N,) metres walked so far
    gaps: tuple[Gap, ...] = ()
    stops: tuple[tuple[float, float, str], ...] = ()  # (t0, t1, "generator" | "exit_gate" | ...)
    # (N,) SIGNED cumulative counted camera heading (deg, route frame; counts made while hooked dropped). A wrong turn
    # rate is an error of k x this; None = not known (a solver then bends by distance).
    yaw: F64 | None = None
    counter: tuple[tuple[float, int], ...] = ()  # HUD generator counter readings (t, remaining): what is done, and when
    marks: tuple[tuple[float, str], ...] = ()  # the player's own F9 / F10 presses (t, "generator" | "exit_gate")
    # from when the route MAY run on past the outer wall (exit_tail.exit_open_t); NOT a moment at the gate or the wall
    exit_t: float | None = None
    escaped: bool = False  # the own status said "escaped": the route's end is at a gate or the hatch

    @property
    def pieces(self) -> list[tuple[int, int]]:
        """Sample ranges [i0, i1) walked by the player, between the gaps. Never empty for a route with samples."""
        out, at = [], 0
        for g in self.gaps:
            i0, i1 = (int(np.searchsorted(self.t, v, side=s)) for v, s in ((g.t0, "right"), (g.t1, "left")))
            if i0 > at:
                out.append((at, i0))
            at = max(at, i1)
        if at < len(self.t):
            out.append((at, len(self.t)))
        return out


def gaps_from(statuses: Sequence[tuple[float, str]], end_t: float) -> list[Gap]:
    """Own-status changes -> gaps: each run of carried / hooked is one gap. Its limits count only the seconds in which
    the killer can walk (``carry_motion.walkable_s``: not the lift after a down, not the hook animation)."""
    from .carry_motion import limit_m, soft_limit_m

    out: list[Gap] = []
    st = sorted((float(t), str(s)) for t, s in statuses)
    k = 0
    while k < len(st):
        if st[k][1] not in BREAK_STATUSES:
            k += 1
            continue
        t0, t1, hard, soft, why = st[k][0], st[k][0], 0.0, 0.0, "hook"
        while k < len(st) and st[k][1] in BREAK_STATUSES:
            t1 = st[k + 1][0] if k + 1 < len(st) else end_t
            if st[k][1] == "carried":
                on_hook = k + 1 < len(st) and st[k + 1][1] == "hooked"
                after_down = k == 0 or st[k - 1][1] == "downed"
                secs = max(0.0, t1 - st[k][0])
                hard += limit_m(secs, ended_on_hook=on_hook, after_down=after_down)
                soft += soft_limit_m(secs, ended_on_hook=on_hook, after_down=after_down)
                why = "carry"
            k += 1
        out.append(Gap(t0, max(t0, t1), why, hard, soft, KEPT_HEADING_SIGMA_DEG))
    return out


# -------------------------------------------------------------------------------------------- what the player says
@dataclass(frozen=True, slots=True)
class Anchor:
    t: float
    kind: str
    x: float  # map metres
    y: float
    sigma_m: float = 2.0  # how exactly it is meant; the page offers "exact" / "about here"
    heading: float | None = None  # camera heading on the map at that moment, if the player gave one
    source: str = "player"  # one of ANCHOR_SOURCES; only "player" is ever learned from
    locked: bool = False  # the page does not move it by accident; the solver treats it like any other
    wall: str = (
        ""  # the PLAYER's word only: "outer" (the map's outer wall) | "inner" (inside the level) | "" (not said)
    )
    snapped: bool = False  # the page put it onto the published outline: says nothing about where the real wall is
    blind: bool = False  # placed with the program's route hidden: only these may score the program (outlook.md 4.2)

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "t": round(self.t, 2), "kind": self.kind, "x": round(self.x, 2), "y": round(self.y, 2),
            "sigma_m": round(self.sigma_m, 2), "source": self.source,
        }  # fmt: skip
        if self.heading is not None:
            d["heading"] = round(self.heading % 360.0, 1)
        if self.locked:
            d["locked"] = True
        if self.wall:
            d["wall"] = self.wall
        if self.snapped:
            d["snapped"] = True
        if self.blind:
            d["blind"] = True
        return d


def anchors_from(items: Any) -> tuple[Anchor, ...]:
    """Anchors from a label file or the page (old ``pins`` too: ``what`` for ``kind``). What is not one is dropped;
    one per moment, the last wins."""
    out: dict[float, Anchor] = {}
    for raw in items if isinstance(items, (list, tuple)) else []:
        it = raw.to_json() if isinstance(raw, Anchor) else raw
        if not isinstance(it, dict):
            continue
        try:
            h = it.get("heading")
            a = Anchor(
                float(it["t"]),
                str(it.get("kind") or it.get("what") or "point"),
                float(it["x"]),
                float(it["y"]),
                min(max(float(it.get("sigma_m", 2.0)), 0.25), 25.0),
                None if h is None else float(h),
                src if (src := str(it.get("source", "player"))) in ANCHOR_SOURCES else "auto",
                it.get("locked") is True,
                it["wall"] if it.get("wall") in ("outer", "inner") else "",
                it.get("snapped") is True,
                it.get("blind") is True,
            )
        except (KeyError, TypeError, ValueError):
            continue
        ok = all(math.isfinite(v) for v in (a.t, a.x, a.y, a.sigma_m, a.heading or 0.0))
        if ok and a.t >= 0.0 and a.kind in ANCHOR_KINDS:
            out.pop(round(a.t, 2), None)
            out[round(a.t, 2)] = a
    return tuple(list(out.values())[-MAX_ANCHORS:])


@dataclass(frozen=True, slots=True)
class RouteEdit:
    """Everything the player set for one route. This is what the page edits, undoes and saves."""

    x0: float = 0.0
    y0: float = 0.0
    psi: float = 0.0
    scale: float = 1.0
    anchors: tuple[Anchor, ...] = ()
    joins: tuple[tuple[float, ...], ...] = ()  # stop times the player said are ONE object
    splits: tuple[float, ...] = ()  # stop times the player said are NOT the object they were merged into


# ------------------------------------------------------------------------------------------------- what comes out
@dataclass(frozen=True, slots=True)
class ObjectGroup:
    """One generator / gate and every visit to it, whatever side it was worked on from."""

    kind: str
    visits: tuple[float, ...]  # in order: t0 of its stops and t of the player's marks (RouteInput.marks) at it
    sure: float = 1.0  # how sure the merge is (1 for a single visit)
    why: str = ""  # one plain sentence for the page


@dataclass(frozen=True, slots=True)
class Link:
    """A gap on the map: drawn dashed, never as walked path."""

    t0: float
    t1: float
    ax: float
    ay: float
    bx: float
    by: float
    why: str
    limit_m: float
    ok: bool  # within what the killer can have walked


@dataclass(frozen=True, slots=True)
class Issue:
    """Something that cannot be right, for the page to say and to point at. The route is NOT folded to hide it."""

    t: float
    # "anchor_conflict" | "gap_too_long" | "gate_off_wall" | "third_gate" | "outside" | "too_many_gens" |
    # "rigid_fallback" (route_solve: the piece could not bend to its keyframes and is shown placed as a whole)
    kind: str
    text: str  # one plain sentence


@dataclass(frozen=True)
class Solved:
    x: F64  # (N,) map metres per input sample (inside a gap: the straight link)
    y: F64
    turn: F64  # (N,) degrees clockwise from the recorded heading to the map heading
    strain: F64  # (N,) 0 = the recorded shape, 1 = as far as dead reckoning can be wrong, above = suspicious
    links: tuple[Link, ...] = ()
    objects: tuple[ObjectGroup, ...] = ()
    issues: tuple[Issue, ...] = ()
    residual_m: dict[float, float] = field(default_factory=dict)  # anchor time -> how far the route misses it
    # what this trial's turn rate and length had to be corrected by: "turn", "turn_sigma", "length", "length_sigma"
    scales: dict[str, float] = field(default_factory=dict)
    # the solver's own state, for ``solve_route(..., warm=)`` (a drag starts from the last solution); opaque
    warm: dict[str, Any] | None = field(default=None, repr=False, compare=False)

    def at(self, t: float, times: F64) -> tuple[float, float]:
        return float(np.interp(t, times, self.x)), float(np.interp(t, times, self.y))


@dataclass(frozen=True, slots=True)
class Proposal:
    """One automatic placement, best first. Shown, never learned from until the player saves it."""

    edit: RouteEdit  # its anchors have source "auto"
    share: float  # share of the evidence among ALL placements tried (0..1): the honest confidence
    reasons: tuple[str, ...] = ()  # plain sentences: "5 of 6 generators on known places", "the gate is at the wall"


@dataclass(frozen=True, slots=True)
class Question:
    """The one moment whose place would help most ("where were you here?"). Optional for the player, always."""

    t: float
    why: str  # one plain sentence for the page
    spread_m: float  # how far apart the remaining placements are at that moment


# --------------------------------------------------------------------- entry points (reference versions until merged)
def group_objects(inp: RouteInput, edit: RouteEdit | None = None) -> tuple[ObjectGroup, ...]:
    """The trial's generators and gates, every visit in one: ``localization/route_objects.group`` (lane ``tether``) -
    the live pane's rule replayed over the whole trial (stops, ``inp.marks``, ``inp.counter``), then the player's joins
    and splits. A group with ``sure`` below ``route_objects.APPLY_SURE`` is a proposal."""
    from .route_objects import group

    return group(inp, edit)


def _rigid(p: F64, q: F64, w: F64, psi: float, scale: float) -> tuple[float, float, float]:
    """Turn (deg) and shift that bring ``p`` (scaled) onto ``q``; with one point the turn stays ``psi``."""
    mp, mq = (w[:, None] * p).sum(0) / w.sum(), (w[:, None] * q).sum(0) / w.sum()
    a, b = p - mp, q - mq
    c, s = float((w * (a * b).sum(1)).sum()), float((w * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])).sum())
    if math.hypot(c, s) > 1e-6 and float(np.abs(a).max()) > 2.0:
        psi = math.degrees(math.atan2(s, c))
    r = math.radians(psi)
    co, si = scale * math.cos(r), scale * math.sin(r)
    return psi, float(mq[0] - (co * mp[0] - si * mp[1])), float(mq[1] - (si * mp[0] + co * mp[1]))


def solve(inp: RouteInput, edit: RouteEdit, outline: F64 | None = None, warm: Solved | None = None) -> Solved:
    """The route on the map under the player's edit: rigid fit per piece, then the elastic step that gives way the way
    dead reckoning errs (``localization/route_solve.py``; docs/LOCALIZATION.md "Route solver"). ``warm``: the last
    result (during a drag, pass the previous ``Solved``): what did not change is reused, the result is bit-identical
    to a cold solve - latency only, never a different answer."""
    from .route_solve import solve_route

    return solve_route(inp, edit, outline, warm=warm)


def solve_rigid(inp: RouteInput, edit: RouteEdit, outline: F64 | None = None) -> Solved:
    """The first REFERENCE (kept for the bench): every piece is moved and turned as a RIGID whole onto its own anchors;
    a piece with none keeps the turn of the piece before it and starts where that one ended."""
    n = len(inp.t)
    x, y, turn = np.zeros(n), np.zeros(n), np.zeros(n)
    psi, tx, ty = edit.psi, edit.x0, edit.y0
    end: tuple[float, float] | None = None
    links: list[Link] = []
    issues: list[Issue] = []
    miss: dict[float, float] = {}
    for k, (i0, i1) in enumerate(inp.pieces):
        mine = [a for a in edit.anchors if inp.t[i0] <= a.t <= inp.t[i1 - 1]]
        if mine:
            p = np.array([(np.interp(a.t, inp.t, inp.x), np.interp(a.t, inp.t, inp.y)) for a in mine])
            q = np.array([(a.x, a.y) for a in mine])
            psi, tx, ty = _rigid(p, q, np.array([1.0 / a.sigma_m**2 for a in mine]), psi, edit.scale)
        elif end is not None:
            r = math.radians(psi)
            co, si = edit.scale * math.cos(r), edit.scale * math.sin(r)
            tx, ty = end[0] - (co * inp.x[i0] - si * inp.y[i0]), end[1] - (si * inp.x[i0] + co * inp.y[i0])
        r = math.radians(psi)
        co, si = edit.scale * math.cos(r), edit.scale * math.sin(r)
        x[i0:i1], y[i0:i1] = co * inp.x[i0:i1] - si * inp.y[i0:i1] + tx, si * inp.x[i0:i1] + co * inp.y[i0:i1] + ty
        turn[i0:i1] = psi % 360.0
        for a in mine:
            miss[a.t] = math.hypot(
                float(np.interp(a.t, inp.t[i0:i1], x[i0:i1])) - a.x, float(np.interp(a.t, inp.t[i0:i1], y[i0:i1])) - a.y
            )
            if miss[a.t] > 3.0 * a.sigma_m:
                issues.append(Issue(a.t, "anchor_conflict", f"The route misses this point by {miss[a.t]:.0f} m."))
        if end is not None:
            g = inp.gaps[min(k - 1, len(inp.gaps) - 1)]
            ax, ay, bx, by = *end, float(x[i0]), float(y[i0])
            ok = math.hypot(bx - ax, by - ay) <= g.limit_m + 3.0
            links.append(Link(g.t0, g.t1, ax, ay, bx, by, g.why, g.limit_m, ok))
            j0 = inp.pieces[k - 1][1]
            x[j0:i0], y[j0:i0] = np.linspace(ax, bx, i0 - j0 + 2)[1:-1], np.linspace(ay, by, i0 - j0 + 2)[1:-1]
            turn[j0:i0] = turn[j0 - 1]
            if not ok:
                issues.append(Issue(g.t1, "gap_too_long", "The killer cannot have carried you this far."))
        end = float(x[i1 - 1]), float(y[i1 - 1])
    return Solved(x, y, turn, np.zeros(n), tuple(links), group_objects(inp, edit), tuple(issues), miss)

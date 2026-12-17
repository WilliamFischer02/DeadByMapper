"""The route on its map, given what the player said about it (M16 lane ``solver``; entry ``route_edit.solve``).

A route is a list of PIECES that part at carries and hooks (``RouteInput.pieces``). Each piece is placed in two steps:

1. **Rigid**: a weighted Procrustes fit of the piece onto its anchors (turn, size, place). One anchor only moves the
   piece; two fix its turn and size. Priors keep it honest: the player's whole-route turn counts like anchors spread
   over ``RIGID_PRIOR_SIGMAS`` of their own sigma (anchors that lie almost on one spot cannot spin the piece), and the
   size has the trial's length scale as its prior (``LENGTH_SCALE_SIGMA``: a free size would swallow a wrong anchor).
   A piece without anchors keeps the placement's turn and starts where the piece before it ended (a gap moves the
   player, it says nothing about the turn: the heading is lost).
2. **Elastic**: the piece then gives way the way dead reckoning really errs - the heading as a random walk (by
   counted turn, time or distance: ``HEADING_LAW``), the length as a random walk along the path, and, when the counted
   heading is known (``RouteInput.yaw``), a per-trial TURN SCALE k (heading error = k x counted turn) - so that it
   follows the anchors, the tethers of revisited objects and the link to the piece before it. Least squares with the
   random walks as the prior, solved in its DUAL form: every heading / length increment is an unknown, yet the system
   to solve is only as large as the measurements (2 per anchor), because the increments that explain a set of point
   measurements are a closed form of them (prefix sums along the path). Gauss-Newton on the exact (rotating) model;
   anchors are robust (Huber): one wrong anchor bends the route a bounded amount and stays visible as a miss.

The heading and the length are integrated, never set point by point: a placed route cannot tear, kink or mirror (the
length factor is an exponential), and a fold would need the heading to turn by 180 deg within a few metres, which the
random walk prices out. Pieces are solved in TIME ORDER and an earlier piece never sees a later one: nothing before a
gap turns or moves because of something after it. A gap passes on the position of the next link and the trial's
scales (turn, length) as priors - never a turn.

``strain`` per sample: how far the route had to give, in units of what dead reckoning plausibly errs (1 = the limit,
``STRAIN_Z`` sigmas). Inside a gap: the link's length over what the killer can have walked.

Pure numpy, no I/O. Costs: ``tools/bench_route_solve.py``; constants and why: docs/LOCALIZATION.md "Route solver".
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from . import route_objects as ro
from .route_edit import Anchor, Gap, Issue, Link, ObjectGroup, RouteEdit, RouteInput, Solved, gaps_from

if TYPE_CHECKING:
    from .layout_learning import TrialData
    from .track import Route

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]

# ---- the error model of dead reckoning (docs/LOCALIZATION.md "Heading audit", "Round 8", "Route solver")
# Heading: causeless wander like a random walk. The heading audit measured 10-25 deg lost within a minute between visits
# of one place (carry-free): (15 deg)^2 per minute = 4 deg^2/s (leg_review.HEADING_WALK_DEG2_PER_S, same number). The
# same budget per metre (1.5 m/s on average, docs "Heading audit": 1.4-1.6 m/s) and per counted degree (about 2 200 deg
# counted per minute: leg_review evidence of 2026-12-15_221311, 3 400-5 450 deg per 1-2 min stretch): the other laws.
HEADING_WALK_DEG2_PER_S = 4.0
HEADING_WALK_DEG2_PER_M = 2.7
HEADING_WALK_DEG2_PER_DEG = 0.1
HEADING_LAWS = ("turn", "time", "distance")
HEADING_LAW = "time"  # with the counted heading known; without it: "distance" (the lead's rule). Bench decides.
# A per-trial turn-rate error: the learned rate is good to ~7.4 % (CLAUDE.md, mouse_yaw v5 on the recorded trials).
TURN_SCALE_SIGMA = 0.074
# ... and in rare JUMPS (heading audit: 10-25 deg within a minute, about 150 deg once; Realism: N(0, 15 deg) every
# 40 s). A Gaussian walk spreads any bend thinly over the whole piece, so jumps are a change-point test: a jump at a
# step is a rank-1 widening of the system, accepted when its marginal-likelihood gain beats the prior odds of a jump
# at that step (JUMP_EVERY_S). At most one per JUMP_EVERY_S of the piece. JUMP_EVERY_S = 0: off.
JUMP_EVERY_S = 0.0
JUMP_SIGMA_DEG = 20.0
# Length: speed is known per gait, but haste / hindered, obstacles the keys push against and vault lunges are not
# (Realism speed bursts 1.5x for 3 s, obstacles 0.6-1.5 s): ASSUMPTION about 10 % over 50 m, (0.1)^2 / 50 m.
LENGTH_WALK_PER_M = 2.0e-4
# The trial's walking-speed scale: right within ~5 % on the simulator (leg_review bench, median sigma 0.046 log), but
# real routes were 16-24 % long (outlook.md 4.3, Toba 25 %): EVERY piece's size prior is that wide, centred at the
# placement's size - never at what the pieces before found (round 2: a size handed on moved all later pieces with one
# edit, 19.4 m on Coal Tower 2026-12-15_221311). ``Solved.scales`` reports the pieces' sizes combined, for the page.
LENGTH_SCALE_SIGMA = 0.15
PIECE_SCALE_SPREAD = 0.05  # the rigid START only: how far a piece's size may stray from its prior in the first fit
# The turn of the first piece: the player's own placement (turned by hand on the Routes page) votes on the WHOLE
# piece's turn - a robust measurement of its CHORD (start to the node farthest from it) at the placement's direction,
# sigma chord x tan(20 deg), Huber CHORD_HUBER - not on its start heading: a prior on the start heading bent the
# stretch before the first keyframe (2.97 m on the Coal Tower copy) and, over a long walk, turned the far parts of a
# piece away from two exact keyframes (lead's check: p90 17 m where the rigid answer is exact). Two keyframes close
# together (one generator's two visits, 1 m apart) cannot spin the piece (a 1 m move of one: 3.5 m; Cauchy 20: 7.8 m).
FIRST_TURN_SIGMA_DEG = 20.0
CHORD_HUBER = 2.0
# With keyframes the chord is centred on them, CHORD_MIN_M long (straight, on the record): from the piece's free start
# a vote that argued with two close keyframes bent the free stretch before them (hard case: released by a pin, 1.5 m);
# 10 m long it held nothing but the loop between them (a 1 m drag of one visit: 25 m). 60 m: 0.49 / 3.6 m.
CHORD_LOCAL = True
CHORD_MIN_M = 60.0
# The vote fades while the player's keyframes learn to tell the turn: two of them TURN_KEYS_M[0] apart (on the map AND
# along the route) -> full vote, TURN_KEYS_M[1] apart -> none (smoothstep between: a drag never jumps at a threshold).
TURN_KEYS_M = (1.5, 4.0)
# After a gap the heading is lost (heading audit: carries turn the camera by 139-165 deg): flat. 90 deg left two
# keyframes of a lost piece 6-7 m off (the prior still resisting a turn of 150 deg); 1000 deg is flat, they fit exactly.
LOST_TURN_SIGMA_DEG = 1000.0
LOST_ROBUST = False
# The counted heading mostly survives a carry when every count is integrated (carry lane: Gap.heading_sigma = 14 deg,
# heavy-tailed). KEPT_HEADING_ON would give the piece a ROBUST prior at the turn the piece before ended with (Cauchy, by
# IRLS on the prior variance). OFF: it fails the ship rule (the world where the assumption is false loses 2.1 m of
# median with one stop) and locality (an edit in one piece turned the next one by 6.5-6.8 m through it).
KEPT_HEADING_ON = False
LOST_FOLLOWS = False  # a lost piece's (flat) prior centred at 0, not at the end turn before: it hands nothing on
# The carry link pulls a piece only while its keyframes cannot tell its turn (``_turn_fade``: none, one, or two close
# together): a piece the player placed by two keyframes that tell its turn is only CHECKED against the link (Link.ok,
# ``gap_too_long``) - the hard limit dragged such a piece 32.6 m (sim seed 9) and broke locality. Counting keyframes
# instead (two or more: no pull) let a pin 1 s beside the only keyframe drop the link and spin the piece 220 m.
# Anchor.source (contract, M16): "player" (the player's word), "hold" (the page keeps the route where it is drawn),
# "draft" (a new keyframe nobody moved yet), "auto" (a guess). Holds and drafts hold the drawn place like a firm point
# but give way to the player's keyframes: Huber at YIELD_HUBER sigma, never named in an anchor_conflict, and if a
# player's keyframe is still missed by more than CONFLICT_Z sigmas the piece is solved again without them.
LINK_TURN_ONLY = True  # beside keyframes the link only turns the piece (off: the 2-D hinge; same accuracy, bends)
GIVES_WAY = ("hold", "draft")
YIELD_HUBER = 1.0
MOVE_HUBER = 1.5  # the carry vector read from the picture (Gap.move): robust, it was wrong once in six
# Every prior of a piece (turn, size, turn scale) is centred where the placement / the pieces before put it, NEVER at
# a fit of the piece's own anchors (round 2: a rigid-fit-centred prior moved a piece by 18-28 m when keyframes were put
# on its own drawn points; a cost that depends on the data is not a cost). The rigid fit is only where GN starts.
TRANSLATE_SIGMA_M = 1000.0  # a piece's place is free: anchors and links decide it (centred at the placement, too)
# ---- rigid fit
RIGID_PRIOR_SIGMAS = 0.5  # the placement's own turn counts like anchors spread over this many of their sigmas
RIGID_SCALE = (0.6, 1.6)  # what a rigid fit may make of a piece's size (relative to the trial's length scale)
RIGID_HUBER_M = 5.0  # anchors further than this from the rigid fit count less in it (drift is for the elastic step)
# ---- measurements
ANCHOR_HUBER = 3.0  # an anchor missed by more than this many sigmas pulls no harder (one wrong anchor: bounded bend)
LINK_SIGMA_M = 2.0  # a link longer than the killer can have walked pulls with this sigma (one-sided)
LINK_TOL_M = 3.0  # ... and is reported beyond this many metres over the limit (or 2 sigmas of how far its ends drift)
LINK_HUBER = 2.0  # robust too: a link the piece's own anchors contradict bends it a bounded amount and is reported
# Visits of one object (route_objects.group): pulled together with the side they were worked from as sigma
# (route_objects.SIDE_SIGMA_M / GATE_SIDE_SIGMA_M, i.e. sigma_m(0)) widened by 1 / sqrt(sure) - NOT sigma_m(walked):
# its drift term is what the elastic step's walk already is, it would count twice. Robust: a grouping can be wrong. A
# group below route_objects.APPLY_SURE is a question for the player and pulls nothing.
TETHER_HUBER = 2.0
# ---- numerics
SOLVE_HZ = 2.0  # the elastic step runs on the route thinned to this rate (anchor moments are kept exactly)
RIGID_FALLBACK_TEXT = "This piece could not bend to its keyframes; it is shown placed as a whole."
GN_ITERS = 20  # the active hinge measures only along the link (a 2-D target on its circle iterated slowly)
GN_MAX_TURN_STEP = 0.5  # rad: the largest turn one Gauss-Newton step may make anywhere in a piece (damping)
FALLBACK_ON_MISS = True
GN_BACKTRACK = 6  # halvings of a step that does not lower the full cost, before Gauss-Newton stops
GN_TOL_M = 0.01  # Gauss-Newton stops when no node of the piece moved more than this (not only the measured points)
# ---- reports
STRAIN_Z = 3.0  # strain 1 = this many sigmas of the error model
STRAIN_WINDOW_S = 20.0  # heading strain: the bend within this window against the heading walk over it
STRAIN_FLOOR_DEG = 5.0  # ... plus this in quadrature (a window with no counted turn still turns a little)
CONFLICT_Z = 3.0  # an anchor missed by more than this many sigmas (and CONFLICT_MIN_M) is reported
CONFLICT_MIN_M = 1.5
# ---- latency: the pieces are solved in time order and never look ahead, so while one keyframe is dragged every piece
# before its piece is the same as in the last solve. ``solve_route(..., warm=<the last Solved>)`` reuses the state
# after each piece of that solve and goes on from the first piece whose inputs changed; a later piece whose own inputs
# are unchanged (keyframes, tethers, prior, the link where it pulls) reuses its elastic solution; the object grouping
# is reused while the record and the player's joins / splits are the same. Bit-identical to a cold solve
# (tests/test_route_stability.py). The state travels in ``Solved.warm``; nothing is kept in the module.

_DEG = math.pi / 180.0
_BIG = 1e12


def _tuning() -> tuple[tuple[str, Any], ...]:
    """Every constant of this module as it is now: a bench that sets one must not get pieces solved under another."""
    return tuple((k, v) for k, v in globals().items() if k.isupper() and isinstance(v, (bool, int, float, str, tuple)))


# ================================================================================================= small helpers
def _perp(v: F64) -> F64:
    """J v (+90 deg in the map frame, clockwise on screen) for (..., 2) vectors."""
    return np.stack([-v[..., 1], v[..., 0]], axis=-1)


@dataclass
class _Meas:
    """One measurement: sum_c w_c * pos(point_c) = z (2-D), weight 1 / sigma^2 per axis."""

    pts: list[tuple[int, float]]  # (point index, coefficient)
    z: F64
    sigma: float
    huber: float  # in sigmas; 0 = none
    hinge: float = 0.0  # > 0: one-sided - only the part of the vector beyond this length counts
    # a TURN-ONLY hinge about these points (index, weight): only the part across the radius from their centre counts,
    # beyond what the hinge leaves - what turning the piece about them can mend (never pulled by bending it)
    pivot: tuple[tuple[int, float], ...] | None = None


@dataclass
class _Piece:
    i0: int
    i1: int
    nodes: I64  # full-sample indices of the thinned route (first = i0, last = i1 - 1)
    base: F64  # (G, 2) base map positions at the nodes
    dt: F64  # (G - 1,) seconds per step
    ds: F64  # (G - 1,) base metres per step
    yaw: F64 | None  # (G,) counted heading at the nodes, radians from the piece start (None: unknown)
    turned: F64 | None  # (G - 1,) counted degrees turned within each step (absolute)
    samples: F64 | None = None  # (i1 - i0, 2) base map positions of every sample (a keyframe between two nodes)


@dataclass
class _Trial:
    """What the pieces so far say about the trial (passed forward, never back): log length scale and turn scale."""

    log_s: float = 0.0
    var_s: float = LENGTH_SCALE_SIGMA**2
    k: float = 0.0
    var_k: float = TURN_SCALE_SIGMA**2
    k_seen: bool = False
    s_seen: bool = False


@dataclass
class _Sol:
    theta0: float
    s0: float
    dd: F64  # (G - 1,) heading increments (rad), applied from step k on
    dl: F64  # (G - 1,) log-length increments
    c: F64  # (2,) start position
    k: float = 0.0  # turn scale (as drawn)
    k_var: float = field(default=TURN_SCALE_SIGMA**2)  # ... its posterior variance (what the piece passes on)
    th_var: float = 0.0  # posterior variance of the piece's own turn (rad^2)
    ls: float = 0.0  # posterior log size of the piece (relative to the placement's size)
    ls_var: float = field(default=LENGTH_SCALE_SIGMA**2)
    fallback: bool = False  # the elastic result failed a guard: this is the rigid fit (an Issue says so)
    cost: float = 0.0  # the objective at the result (comparing two starts of one piece)


@dataclass(frozen=True)
class _Prior:
    """What a piece is told BEFORE its own evidence (never derived from its anchors: the cost a piece minimises is
    then a fixed function, and keyframes put on the drawn route leave it where it is). ``th``: its turn (rad,
    relative to the placement), ``robust``: heavy-tailed (the kept heading across a carry), ``ls``: its log size."""

    th: float
    th_var: float
    robust: bool
    ls: float
    ls_var: float


class _Prefix:
    """Prefix sums of w_k, w_k m_k, w_k m_k m_k^T over nodes k <= n, for the few n that are asked (``at``): one pass
    over the route (``reduceat`` between the asked nodes), for two weightings at once."""

    def __init__(self, w: F64, v: F64, m: F64, at: I64) -> None:
        cols = np.stack([np.ones(len(m)), m[:, 0], m[:, 1], m[:, 0] ** 2, m[:, 0] * m[:, 1], m[:, 1] ** 2], axis=1)
        both = np.concatenate([w[:, None] * cols, v[:, None] * cols, np.zeros((len(m), 0))], axis=1)
        both = np.vstack([both, np.zeros((1, 12))])  # reduceat may not index past the end
        self.at = np.unique(at)
        starts = np.concatenate([[0], self.at + 1])  # segment i = (at[i-1], at[i]]; the last one (beyond) is dropped
        seg = np.add.reduceat(both, starts, axis=0)[: len(self.at)]
        self.cum = np.cumsum(seg, axis=0)

    def pair(self, n: I64, mp: F64, mq: F64, which: int) -> F64:
        """sum_{k <= n} w_k (mp - m_k)(mq - m_k)^T for arrays of pairs: n (P,), mp, mq (P, 2) -> (P, 2, 2)."""
        c = self.cum[np.searchsorted(self.at, n), 6 * which : 6 * which + 6]
        s0, s1 = c[:, 0], c[:, 1:3]
        s2 = np.stack([np.stack([c[:, 3], c[:, 4]], -1), np.stack([c[:, 4], c[:, 5]], -1)], -2)
        return (
            s0[:, None, None] * (mp[:, :, None] * mq[:, None, :])
            - mp[:, :, None] * s1[:, None, :]
            - s1[:, :, None] * mq[:, None, :]
            + s2
        )


# ================================================================================================= building the input
def route_input_from(
    td: TrialData,
    dpc: float | None = None,
    route: Route | None = None,
    marks: Sequence[tuple[float, str]] = (),
) -> RouteInput:
    """THE one place that makes a ``RouteInput`` from a stored trial (``layout_learning.TrialData``): the route at
    ``dpc`` (default: the turn rate its alignment used), with the player's F9 / F10 ``marks`` (they live in the session
    events: the caller has them); everything else through ``route_input_arrays`` (shared with the page's playback).

    The x / y come from ``track.integrate``, which drops the hooked counts only when
    ``camera_owner.DROP_CLAMPED_OFFLINE`` is on (off today): the two can differ only inside a hook, and a hook is always
    inside a gap, where the solver draws the link and never reads the heading (tests/test_route_solve.py pins that
    yaw and x / y agree on every walked sample)."""
    d = float(td.aligned_dpc if dpc is None else dpc)
    r = route if route is not None else td.route(d)
    t = np.asarray(r.t_s, np.float64)
    raw = np.asarray(td.samples.yaw, np.float64)
    stops = [
        (float(s.get("t0_s", 0.0)), float(s.get("t1_s", s.get("t0_s", 0.0))), str(s.get("what", ""))) for s in td.stops
    ]
    return route_input_arrays(
        t, np.asarray(r.x, np.float64), np.asarray(r.y, np.float64), np.asarray(r.length, np.float64),
        statuses=td.statuses, stops=stops, heading_t=t if len(raw) == len(t) else None,
        heading_deg=raw * d if len(raw) == len(t) else None, counter=getattr(td, "counter", ()) or (), marks=marks,
        cues=getattr(td, "cues", ()) or (),
    )  # fmt: skip


def counted_heading(heading_t: F64, heading_deg: F64, statuses: Sequence[tuple[float, str]], at: F64) -> F64:
    """The SIGNED cumulative counted heading (deg) at the times ``at``: the camera heading unwrapped, with the turns
    counted while the camera was clamped (hooked) dropped - ``camera_owner.camera_counts`` with ``track.hooked_series``,
    the live rule. THE one place that does it (the placer and the page)."""
    from .camera_owner import camera_counts
    from .track import hooked_series

    ht = np.asarray(heading_t, np.float64)
    h = np.unwrap(np.asarray(heading_deg, np.float64), period=360.0)
    held = camera_counts(h, hooked_series(ht, list(statuses)))
    return np.interp(np.asarray(at, np.float64), ht, held)


def route_input_arrays(
    t: F64,
    x: F64,
    y: F64,
    length: F64,
    *,
    statuses: Sequence[tuple[float, str]],
    stops: Sequence[tuple[float, float, str]],
    heading_t: F64 | None = None,
    heading_deg: F64 | None = None,
    counter: Sequence[tuple[float, int]] = (),
    marks: Sequence[tuple[float, str]] = (),
    cues: Sequence[tuple[float, str]] = (),
    end_t: float | None = None,
) -> RouteInput:
    """A ``RouteInput`` from plain arrays (route frame, metres; the samples may be a thinned drawn line): the gaps from
    the own statuses (``gaps_from``), the generator / gate stops (t0, t1, what), the counted heading (``heading_*``:
    camera heading in degrees at its own times, cumulative or wrapped), the HUD counter, the F9 / F10 marks, from when
    the route may run past the outer wall (``exit_tail.exit_open_t`` over exit-gate stops, exit marks and ``cues``) and
    whether the own status said "escaped"."""
    from . import exit_tail

    t = np.asarray(t, np.float64)
    end = float(end_t) if end_t is not None else (float(t[-1]) if len(t) else 0.0)
    st = sorted((float(a), str(b)) for a, b in statuses)
    gaps = tuple(gaps_from(st, end))
    kept = tuple((float(a), float(b), str(w)) for a, b, w in stops if str(w) in ("generator", "exit_gate"))
    yaw = None
    if heading_t is not None and heading_deg is not None and len(heading_t) >= 2 and len(t):
        hd = np.asarray(heading_deg, np.float64)
        if len(hd) == len(heading_t) and np.isfinite(hd).all():
            yaw = counted_heading(np.asarray(heading_t, np.float64), hd, st, t)
    cnt = tuple((float(c[0]), int(c[1])) for c in counter)
    mk = tuple((float(m[0]), str(m[1])) for m in marks if str(m[1]) in ("generator", "exit_gate"))
    exit_t = None
    if exit_tail.EXIT_TAIL_ON:
        moments = [(a, "stop_exit_gate") for a, _b, w in kept if w == "exit_gate"]
        moments += [(m, "mark_exit_gate") for m, w in mk if w == "exit_gate"]
        moments += [(float(c), str(k)) for c, k in cues if str(k) in exit_tail.EXIT_TICK_KINDS]
        died = any(s == "dead" for _a, s in st)
        exit_t = exit_tail.exit_open_t(moments, cnt, died=died, complete=True)
    escaped = any(s == "escaped" for _a, s in st)
    return RouteInput(t, np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(length, np.float64), gaps,
                      kept, yaw, cnt, mk, exit_t, escaped)  # fmt: skip


# ================================================================================================= the solver
def solve_route(
    inp: RouteInput, edit: RouteEdit, outline: F64 | None = None, *, law: str | None = None, warm: Solved | None = None
) -> Solved:
    """The whole route on the map: ``route_edit.solve`` with the full model (module docstring). ``law``: how the heading
    may wander (``HEADING_LAWS``); default ``HEADING_LAW`` when ``inp.yaw`` is known, else "distance". ``warm``: the
    last result for the same input (a drag): the pieces before the first changed one are taken from it unchanged."""
    n = len(inp.t)
    t = np.asarray(inp.t, np.float64)
    rx, ry = np.asarray(inp.x, np.float64), np.asarray(inp.y, np.float64)
    yaw = None if inp.yaw is None or len(inp.yaw) != n else np.radians(np.asarray(inp.yaw, np.float64))
    if yaw is not None and not np.isfinite(yaw).all():
        yaw = None
    law = law or (HEADING_LAW if yaw is not None else "distance")
    if law not in HEADING_LAWS or (law == "turn" and yaw is None):
        law = "distance"
    from . import route_edit as _re  # the tether lane replaces group_objects there

    old = warm.warm if warm is not None else None
    finger: tuple[Any, ...] = ()
    if n:
        finger = (n, float(t[0]), float(t[-1]), float(rx.sum()), float(ry.sum()), tuple(inp.pieces), tuple(inp.gaps),
                  float(np.sum(inp.length)), None if inp.yaw is None else float(np.nansum(inp.yaw)))  # fmt: skip
    okey = (finger, tuple(inp.stops), tuple(inp.counter), tuple(inp.marks), edit.splits, edit.joins)
    if old is not None and old.get("okey") == okey:  # the grouping depends on the record and the player's word only
        objects, closed = old["objects"], old["closed"]
    else:
        objects = _re.group_objects(inp, edit) if n else ()
        closed = ro.closures(inp, objects) if n else []  # two visits of one object inside one piece
    if n == 0:
        z = np.zeros(0)
        return Solved(z, z.copy(), z.copy(), z.copy(), (), objects, (), {}, {})
    r = math.radians(edit.psi)
    a, b = edit.scale * math.cos(r), edit.scale * math.sin(r)
    bx, by = a * rx - b * ry + edit.x0, b * rx + a * ry + edit.y0  # the rigid placement (the base)
    x, y = bx.copy(), by.copy()
    turn = np.full(n, edit.psi % 360.0)
    strain = np.zeros(n)
    links: list[Link] = []
    issues: list[Issue] = []
    miss: dict[float, float] = {}
    pieces = inp.pieces
    anchors = sorted((a_ for a_ in edit.anchors if math.isfinite(a_.t)),
                     key=lambda v: (v.t, v.x, v.y, v.sigma_m, v.kind))  # fmt: skip
    solved_pos: dict[float, tuple[float, float]] = {}  # visit time -> solved map position (earlier pieces)
    # What a piece hands on is where it ended and its end heading (MEANS only; the variances of the priors after it
    # are fixed), never its size or turn scale: each piece's size and turn scale have the placement as their prior.
    # A keyframe put on the drawn route leaves the piece's MAP where it is, so it changes nothing after it either
    # (idempotence; posterior variances handed on: 7.5 m, round 2); a single edit never resizes or re-turns the pieces
    # after it through a "trial scale" (sizes handed on: 19.4 m on Coal Tower 2026-12-15_221311, round 2).
    end: tuple[float, float] | None = None
    end_dlt = 0.0  # the heading correction the piece before ended with (rad; without the turn scale's share)
    end_var = 0.0  # how far its end may be off (m^2 per axis): only for the link's report
    found: list[tuple[float, float, float, float]] = []  # (log size, var, turn scale, var) per piece with evidence
    mines = [[a_ for a_ in anchors if t[i0] <= a_.t <= t[i1 - 1]] for i0, i1 in pieces]
    key0 = (finger, law, edit.x0, edit.y0, edit.psi, edit.scale, tuple(objects), tuple(closed), ro.APPLY_SURE,
            yaw is not None, _tuning())  # fmt: skip
    snaps: list[tuple[Any, ...]] = []
    if old is not None and old.get("key0") == key0:
        for k_, (mk_, sn_) in enumerate(zip(old["mines"], old["snaps"], strict=True)):
            if k_ >= len(mines) or mk_ != mines[k_]:
                break
            snaps.append(sn_)
    start = len(snaps)
    # A later piece whose own inputs did not change (its keyframes, tethers, prior, and the link only where it pulls)
    # takes its elastic solution from the last solve as well: the same inputs give the same numbers, bit for bit.
    memo_old: dict[int, tuple[Any, _Sol]] = old.get("memo", {}) if old is not None and old.get("key0") == key0 else {}
    memo: dict[int, tuple[Any, _Sol]] = {k_: memo_old[k_] for k_ in range(start) if k_ in memo_old}
    if snaps:
        for sn_ in snaps:  # every piece's own stretch, in order
            r0, r1 = sn_[0], sn_[1]
            x[r0:r1], y[r0:r1], turn[r0:r1], strain[r0:r1] = sn_[2:6]
        (links_, issues_, miss_, solved_, found_, end, end_dlt, end_var) = snaps[-1][6]
        links, issues, miss = list(links_), list(issues_), dict(miss_)
        solved_pos, found = dict(solved_), list(found_)
    for k in range(start, len(pieces)):
        i0, i1 = pieces[k]
        t_lo, t_hi = float(t[i0]), float(t[i1 - 1])
        mine = mines[k]
        gap = _gap_before(inp.gaps, t, pieces, k)
        tied = [v for g in objects if g.sure >= ro.APPLY_SURE for v in g.visits if t_lo <= v <= t_hi]
        keep = tied  # tied visits: any moment, stop or not (keyframes lie between nodes: ``_offsets``)
        pc = _make_piece(t, bx, by, inp.length, edit.scale, i0, i1, keep, inp.stops, yaw)
        follow = None  # no anchors: start where the piece before ended, as far from it as the recorded route says
        move: F64 | None = None  # the carry vector on the map (Gap.move, read from the picture), if any
        cr, sr = math.cos(end_dlt), math.sin(end_dlt)
        if end is not None:
            j_end = pieces[k - 1][1] - 1
            off = pc.base[0] - (bx[j_end], by[j_end])
            if gap is not None and gap.move is not None:
                mx, my = gap.move
                off = np.array([a * mx - b * my, b * mx + a * my])
                move = np.array([cr * off[0] - sr * off[1], sr * off[0] + cr * off[1]])
            follow = np.array(end) + np.array([cr * off[0] - sr * off[1], sr * off[0] + cr * off[1]])
        size_var = LENGTH_SCALE_SIGMA**2
        held, turn_only = _held(mine)
        fade = _turn_fade(pc, t, held)  # 1: the player's keyframes tell this piece's turn alone
        if k == 0:  # the player's own placement: a vote on the chord (``_solve_piece``), not on the start heading
            prior = _Prior(0.0, (LOST_TURN_SIGMA_DEG * _DEG) ** 2, False, 0.0, size_var)
        elif KEPT_HEADING_ON and gap is not None and gap.heading_sigma is not None:  # the heading survived the gap
            prior = _Prior(end_dlt, (gap.heading_sigma * _DEG) ** 2, True, 0.0, size_var)
        else:  # lost: flat (centred at 0 unless LOST_FOLLOWS)
            mu = end_dlt if LOST_FOLLOWS else 0.0
            prior = _Prior(mu, (LOST_TURN_SIGMA_DEG * _DEG) ** 2, LOST_ROBUST, 0.0, size_var)
        trial = _Trial(log_s=prior.ls, var_s=size_var, s_seen=True)
        tethers = _tethers(objects, closed, solved_pos, t_lo, t_hi)
        pulls = end is not None and gap is not None and fade < 1.0  # (follow: only without keyframes)
        mkey = (tuple(mine), tuple(tethers), (prior.th, prior.th_var, prior.robust, prior.ls, prior.ls_var),
                (end, None if move is None else tuple(move)) if pulls else None,
                None if mine or follow is None else tuple(follow))  # fmt: skip
        if k in memo_old and memo_old[k][0] == mkey:
            sol = memo_old[k][1]
        else:
            sol = _solve_piece(pc, t, rx, ry, a, b, held, turn_only, tethers, end, gap, prior, law, move, follow, k,
                               trial)  # fmt: skip
        memo[k] = (mkey, sol)
        if sol.ls_var < size_var * 0.999 or (pc.yaw is not None and sol.k_var < TURN_SCALE_SIGMA**2 * 0.999):
            found.append((sol.ls, sol.ls_var, sol.k, sol.k_var))
        x[i0:i1], y[i0:i1], dlt, ell = _render(pc, rx, ry, a, b, sol)
        turn[i0:i1] = (edit.psi + np.degrees(dlt)) % 360.0
        strain[i0:i1] = _strain(pc, t[i0:i1], dlt, ell, prior, sol, law)
        worst: tuple[bool, float, Anchor, float] | None = None  # the player's own keyframes first, then proposals
        for an in mine:
            d = math.hypot(float(np.interp(an.t, t[i0:i1], x[i0:i1])) - an.x,
                           float(np.interp(an.t, t[i0:i1], y[i0:i1])) - an.y)  # fmt: skip
            miss[an.t] = d
            zz = d / max(an.sigma_m, 1e-6)
            if zz > CONFLICT_Z and d > CONFLICT_MIN_M and an.source not in GIVES_WAY:  # a hold / draft just yields
                rank = (an.source != "auto", zz)
                if worst is None or rank > (worst[0], worst[1]):
                    worst = (rank[0], zz, an, d)
        if worst is not None:
            issues.append(_conflict_issue(worst[2], worst[3], len(mine)))
        if sol.fallback:
            issues.append(Issue(t_lo, "rigid_fallback", RIGID_FALLBACK_TEXT))
        for g in objects:  # where the visits of this piece ended up (for tethers of later pieces)
            for v in g.visits:
                if t_lo <= v <= t_hi:
                    solved_pos[v] = (float(np.interp(v, t[i0:i1], x[i0:i1])), float(np.interp(v, t[i0:i1], y[i0:i1])))
        if end is not None and gap is not None:
            ax_, ay_ = end
            bx_, by_ = float(x[i0]), float(y[i0])
            d = math.hypot(bx_ - ax_, by_ - ay_)
            tol = max(LINK_TOL_M, 2.0 * math.sqrt(end_var))  # contradicted only beyond what the ends can drift
            ok = d <= gap.limit_m + tol
            links.append(Link(gap.t0, gap.t1, ax_, ay_, bx_, by_, gap.why, gap.limit_m, ok))
            j0 = pieces[k - 1][1]
            if i0 > j0:
                u = np.arange(1, i0 - j0 + 1) / (i0 - j0 + 1)
                x[j0:i0], y[j0:i0] = ax_ + u * (bx_ - ax_), ay_ + u * (by_ - ay_)
                turn[j0:i0] = turn[j0 - 1]
                strain[j0:i0] = d / max(gap.limit_m + tol, 1e-6)
            if not ok:
                text = f"The killer cannot have carried you this far: {d:.0f} m, at most {gap.limit_m:.0f} m."
                issues.append(Issue(gap.t1, "gap_too_long", text))
        end = (float(x[i1 - 1]), float(y[i1 - 1]))
        end_var = _end_var(pc, t, sol, held, law)
        end_dlt = float(dlt[-1]) - (sol.k * float(pc.yaw[-1]) if pc.yaw is not None else 0.0)  # k x yaw goes on
        r0 = pieces[k - 1][1] if k > 0 else 0
        after = (tuple(links), tuple(issues), dict(miss), dict(solved_pos), tuple(found), end, end_dlt, end_var)
        snaps.append((r0, i1, x[r0:i1].copy(), y[r0:i1].copy(), turn[r0:i1].copy(), strain[r0:i1].copy(), after))
    state = {"key0": key0, "mines": mines[: len(snaps)], "snaps": snaps, "memo": memo, "okey": okey,
             "objects": objects, "closed": closed}  # fmt: skip
    for an in anchors:  # anchors inside a gap: measured against the drawn link
        if an.t not in miss and t[0] <= an.t <= t[-1]:
            miss[an.t] = math.hypot(float(np.interp(an.t, t, x)) - an.x, float(np.interp(an.t, t, y)) - an.y)
    scales: dict[str, float] = {}  # the pieces with evidence, combined (information-weighted)
    if found:
        f = np.array(found)
        if yaw is not None and (f[:, 3] < TURN_SCALE_SIGMA**2 * 0.999).any():
            wk = 1.0 / f[:, 3]
            scales.update(turn=round(float((wk * f[:, 2]).sum() / wk.sum()), 4),
                          turn_sigma=round(math.sqrt(1.0 / wk.sum()), 4))  # fmt: skip
        if (f[:, 1] < LENGTH_SCALE_SIGMA**2 * 0.999).any():
            ws = 1.0 / f[:, 1]
            scales.update(length=round(edit.scale * math.exp(float((ws * f[:, 0]).sum() / ws.sum())), 4),
                          length_sigma=round(math.sqrt(1.0 / ws.sum()), 4))  # fmt: skip
    issues += ro.issues(objects)  # what counting decided (a third gate, an eighth generator)
    bad = ~(np.isfinite(x) & np.isfinite(y))
    if bad.any():  # never points at the map's corner (learning would read stops there): placed as a whole, and said
        cs, sn = edit.scale * math.cos(math.radians(edit.psi)), edit.scale * math.sin(math.radians(edit.psi))
        x = np.where(bad, np.nan_to_num(cs * inp.x - sn * inp.y + edit.x0), x)
        y = np.where(bad, np.nan_to_num(sn * inp.x + cs * inp.y + edit.y0), y)
        issues.append(Issue(float(t[int(np.argmax(bad))]), "rigid_fallback", RIGID_FALLBACK_TEXT))
    return Solved(x, y, turn, np.nan_to_num(strain), tuple(links), objects, tuple(issues),
                  miss, scales, state)  # fmt: skip


def _solve_piece(
    pc: _Piece, t: F64, rx: F64, ry: F64, a: float, b: float, held: list[Anchor], turn_only: list[Anchor],
    tethers: list[_Tether], end: tuple[float, float] | None, gap: Gap | None, prior: _Prior, law: str,
    move: F64 | None, follow: F64 | None, k: int, trial: _Trial,
) -> _Sol:  # fmt: skip
    """One piece: rigid starts, elastic step - and once more without the page's holds / drafts if the player's own
    keyframes are still missed by more than CONFLICT_Z sigmas with them (they give way, they never outvote)."""
    sol = None
    for hd in (held, [a_ for a_ in held if a_.source not in GIVES_WAY]):
        if sol is not None and len(hd) == len(held):
            break  # no hold / draft to give way
        fade = _turn_fade(pc, t, hd)
        chord = _placement_chord(pc, t, fade, hd) if k == 0 else None
        theta0, s0, c0 = _rigid_init(pc, t, hd, trial, follow, prior.th)  # where Gauss-Newton starts ...
        alt = _rigid_init(pc, t, hd, trial, follow, prior.th, fit_size=False) if len(hd) > 1 else None
        tk = turn_only if len(hd) == 1 else []
        sol = _elastic(pc, t, theta0, s0, c0, hd, tethers, end, gap, prior, law, (0.0, TURN_SCALE_SIGMA**2), move,
                       None if hd else follow, tk, chord, alt, fade)  # fmt: skip
        others = []  # keyframes too close to tell the turn: also start from a turn they do not set ...
        if len(hd) > 1 and fade < 1.0:
            others.append(_ref_start(pc, t, hd, trial, prior.th))
        brg = _bearing(hd, end, gap, move) if fade < 1.0 else None
        if brg is not None:  # ... and turned so the piece's start lies toward the link (the far side of the circle)
            p_k = _base_at(pc, t, [a_.t for a_ in hd]) - pc.base[0]
            mp = (np.array(brg[0])[:, None] * p_k).sum(0)
            ref_b = math.atan2(brg[2][1], brg[2][0]) - math.atan2(-mp[1], -mp[0])
            others.append(_rigid_init(pc, t, hd, trial, follow, ref_b) if len(hd) == 1 else
                          _ref_start(pc, t, hd, trial, ref_b))  # fmt: skip
        for st in others:  # the cheaper end wins (equal: the first, so a tie never flips)
            other = _elastic(pc, t, *st, hd, tethers, end, gap, prior, law, (0.0, TURN_SCALE_SIGMA**2), move, None, tk,
                             chord, None, fade)  # fmt: skip
            if other.cost < sol.cost - 1e-6 * max(1.0, abs(sol.cost)) and not (other.fallback and not sol.fallback):
                sol = other
        own = [a_ for a_ in held if a_.source == "player"]
        if not own or len(own) == len(hd):
            break
        xs, ys, _d, _e = _render(pc, rx, ry, a, b, sol)
        tt = t[pc.i0 : pc.i1]
        far = [math.hypot(float(np.interp(a_.t, tt, xs)) - a_.x, float(np.interp(a_.t, tt, ys)) - a_.y)
               > max(CONFLICT_Z * a_.sigma_m, CONFLICT_MIN_M) for a_ in own]  # fmt: skip
        if not any(far):
            break
    assert sol is not None
    return sol


def _bearing(
    held: list[Anchor], prev_end: tuple[float, float] | None, gap: Gap | None, move: F64 | None
) -> tuple[list[float], tuple[float, float], F64] | None:
    """Where the link lies from a piece's keyframes (a START only, for a piece whose keyframes cannot tell its turn):
    (their weights, the unit vector across the line from their centre to the end before (+ the carry vector), along)."""
    if not held or prev_end is None or gap is None:
        return None
    w = 1.0 / np.array([max(a_.sigma_m, 0.25) for a_ in held]) ** 2
    w = w / w.sum()
    centre = (w[:, None] * np.array([(a_.x, a_.y) for a_ in held])).sum(0)
    target = np.array(prev_end, np.float64) + (move if move is not None else 0.0)
    u = target - centre
    n = float(np.hypot(*u))
    if n < 1e-6:
        return None
    u = u / n
    return [float(x) for x in w], (float(-u[1]), float(u[0])), u


def _ref_start(pc: _Piece, t: F64, held: list[Anchor], trial: _Trial, ref: float) -> tuple[float, float, F64]:
    """A rigid start that takes NO turn from the keyframes: the turn ``ref``, the trial's size, the keyframes' weighted
    centre on its place (two keyframes 1 m apart gave a Procrustes turn 44 deg off and a minimum 177 m away)."""
    s_prior = math.exp(trial.log_s)
    p = _base_at(pc, t, [a_.t for a_ in held]) - pc.base[0]
    q = np.array([(a_.x, a_.y) for a_ in held])
    w = 1.0 / np.array([max(a_.sigma_m, 0.25) for a_ in held]) ** 2
    mp, mq = (w[:, None] * p).sum(0) / w.sum(), (w[:, None] * q).sum(0) / w.sum()
    co, si = s_prior * math.cos(ref), s_prior * math.sin(ref)
    return ref, s_prior, mq - np.array([co * mp[0] - si * mp[1], si * mp[0] + co * mp[1]])


def _turn_fade(pc: _Piece, t: F64, held: list[Anchor]) -> float:
    """How far the player's own keyframes tell the piece's turn by themselves: 0 (not at all) .. 1 (alone), by the
    largest distance between two of them, on the map AND along the recorded route (smoothstep over TURN_KEYS_M). It
    fades out the placement's vote on piece 0 and the carry link's pull on a later piece (no jump at a threshold)."""
    player = [a_ for a_ in held if a_.source != "auto"]
    if len(player) < 2 or len(pc.base) < 2:
        return 0.0
    q = np.array([(a_.x, a_.y) for a_ in player])
    b = _base_at(pc, t, [a_.t for a_ in player])
    dq = np.hypot(q[:, None, 0] - q[None, :, 0], q[:, None, 1] - q[None, :, 1])
    db = np.hypot(b[:, None, 0] - b[None, :, 0], b[:, None, 1] - b[None, :, 1])
    lo, hi = TURN_KEYS_M
    w = min(max((float(np.minimum(dq, db).max()) - lo) / (hi - lo), 0.0), 1.0)
    return w * w * (3.0 - 2.0 * w)


def _placement_chord(
    pc: _Piece, t: F64, fade: float, held: list[Anchor] | None = None
) -> tuple[float, float, F64, float] | None:
    """The placement's vote on piece 0's turn: (t from, t to, chord vector as placed, sigma), or None once the
    player's keyframes tell the turn alone (``fade`` 1). Without keyframes the chord runs from the start to the node
    farthest from it; with keyframes it is centred on their weighted time, its ends widened node by node until they
    are CHORD_MIN_M apart on the record (or the piece ends): a chord from the free start let a vote that argues with
    two close keyframes bend the free stretch before them (0.3 deg over 111 s on the hard case; a pin: 1.5 m)."""
    if len(pc.base) < 2 or fade >= 1.0:
        return None
    if held and CHORD_LOCAL:
        w = 1.0 / np.array([max(a_.sigma_m, 0.25) for a_ in held]) ** 2
        tk = float((w * np.array([a_.t for a_ in held])).sum() / w.sum())
        tn = t[pc.nodes]
        lo = hi = int(np.clip(np.searchsorted(tn, tk), 0, len(tn) - 1))
        while float(np.hypot(*(pc.base[hi] - pc.base[lo]))) < CHORD_MIN_M and (lo > 0 or hi < len(tn) - 1):
            lo, hi = max(lo - 1, 0), min(hi + 1, len(tn) - 1)
        first, far = lo, hi
    else:
        first, far = 0, int(np.argmax(np.hypot(*(pc.base - pc.base[0]).T)))
    vec = pc.base[far] - pc.base[first]
    length = float(np.hypot(*vec))
    if far == first or length < 1.0:
        return None
    sig = length * math.tan(FIRST_TURN_SIGMA_DEG * _DEG) / math.sqrt(1.0 - fade)
    return float(t[pc.nodes[first]]), float(t[pc.nodes[far]]), vec.astype(np.float64), sig


def _held(mine: list[Anchor]) -> tuple[list[Anchor], list[Anchor]]:
    """The keyframes a piece is held by (the player's, and the page's holds / drafts: they lie on the drawn route), and
    the proposals (source "auto") that may only turn it. With two or more firm keyframes the proposals count nothing;
    with one they only say where they lie FROM it (its turn and size, all of them together like one keyframe); without
    one they are all the piece has. Measured on the merged
    code: 30 wrong proposals (sigma 4) held a 300 m piece 150 m off against three exact keyframes, strain 0.6, no
    Issue (coordinator, M16 round 2)."""
    player = [a_ for a_ in mine if a_.source != "auto"]  # "player", "hold", "draft"
    if not player:
        return mine, []
    if len(player) >= 2:
        return player, []
    return player, [a_ for a_ in mine if a_.source == "auto"]


def _conflict_issue(an: Anchor, d: float, count: int) -> Issue:
    if count <= 1:
        return Issue(an.t, "anchor_conflict", f"The route cannot reach this point: it misses it by {d:.0f} m.")
    return Issue(an.t, "anchor_conflict", f"This point does not fit the others: the route misses it by {d:.0f} m.")


def _gap_before(gaps: Sequence[Gap], t: F64, pieces: list[tuple[int, int]], k: int) -> Gap | None:
    """The gap(s) between piece k-1 and piece k as one (limits and moves added up, heading sigmas in quadrature; a
    field one of them does not know is not known for the whole)."""
    if k == 0:
        return None
    t_end, t_start = float(t[pieces[k - 1][1] - 1]), float(t[pieces[k][0]])
    mine = [g for g in gaps if g.t1 >= t_end - 1e-9 and g.t0 <= t_start + 1e-9]
    if not mine:
        return Gap(t_end, t_start, "carry", 0.0)
    if len(mine) == 1:
        return mine[0]
    why = "carry" if any(g.why == "carry" for g in mine) else mine[0].why
    softs = [g.soft_limit_m for g in mine]
    hs = [g.heading_sigma for g in mine]
    mv = [g.move for g in mine]
    return Gap(
        min(g.t0 for g in mine), max(g.t1 for g in mine), why, float(sum(g.limit_m for g in mine)),
        float(sum(v for v in softs if v is not None)) if all(v is not None for v in softs) else None,
        math.sqrt(sum(v * v for v in hs if v is not None)) if all(v is not None for v in hs) else None,
        (sum(v[0] for v in mv if v is not None), sum(v[1] for v in mv if v is not None))
        if all(v is not None for v in mv) else None,
        math.sqrt(sum(g.move_sigma**2 for g in mine)),
    )  # fmt: skip


def _make_piece(
    t: F64, bx: F64, by: F64, length: F64, scale: float, i0: int, i1: int, keep_t: list[float],
    stops: Sequence[tuple[Any, ...]], yaw: F64 | None,
) -> _Piece:  # fmt: skip
    span = float(t[i1 - 1] - t[i0])
    stride = max(int(round((i1 - i0 - 1) / max(span * SOLVE_HZ, 1.0))), 1) if i1 - i0 > 1 else 1
    extra = np.array(keep_t + [float(s[0]) for s in stops if t[i0] <= float(s[0]) <= t[i1 - 1]], np.float64)
    j = np.clip(np.searchsorted(t, extra, side="right") - 1, i0, i1 - 1)
    nodes = np.unique(np.concatenate([np.arange(i0, i1, stride), j, np.minimum(j + 1, i1 - 1), [i1 - 1]]))
    nodes = nodes.astype(np.int64)
    base = np.stack([bx[nodes], by[nodes]], axis=1)
    dt = np.maximum(np.diff(t[nodes]), 0.0)
    ln = np.asarray(length, np.float64)[nodes] * scale
    ds = np.maximum(np.diff(ln), np.hypot(*np.diff(base, axis=0).T)) if len(nodes) > 1 else np.zeros(0)
    yn = tr = None
    if yaw is not None:
        yn = yaw[nodes] - yaw[i0]
        cum = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(yaw[i0:i1])))])
        tr = np.degrees(np.diff(cum[nodes - i0]))
    return _Piece(i0, i1, nodes, base, dt, ds, yn, tr, np.stack([bx[i0:i1], by[i0:i1]], axis=1))


def _points(pc: _Piece, t: F64, tv: Sequence[float] | F64) -> tuple[I64, F64]:
    """For trial seconds ``tv``: the node step that holds each and how far into it (0..1)."""
    tv = np.asarray(tv, np.float64)
    tn = t[pc.nodes]
    if len(tn) < 2:
        return np.zeros(len(tv), np.int64), np.zeros(len(tv))
    j = np.clip(np.searchsorted(tn, tv, side="right") - 1, 0, len(tn) - 2)
    span = tn[j + 1] - tn[j]
    f = np.where(span > 1e-9, np.clip((tv - tn[j]) / np.maximum(span, 1e-9), 0.0, 1.0), (tv >= tn[j + 1]) * 1.0)
    return j.astype(np.int64), f


def _offsets(pc: _Piece, t: F64, tv: Sequence[float], jp: I64) -> F64:
    """Where moments ``tv`` lie in the base, relative to the node that starts their step (N, 2): the recorded shape
    between two nodes, exactly as ``_render`` draws it - so a keyframe put on the drawn route is predicted where it is
    drawn, whether or not a node is there (the node grid never depends on the keyframes: round 2, idempotence)."""
    if pc.samples is None or len(pc.base) < 2:
        return _base_at(pc, t, tv) - pc.base[jp]
    ts = t[pc.i0 : pc.i1]
    tv = np.asarray(tv, np.float64)
    bxy = np.stack([np.interp(tv, ts, pc.samples[:, 0]), np.interp(tv, ts, pc.samples[:, 1])], axis=1)
    return bxy - pc.base[jp]


def _base_at(pc: _Piece, t: F64, tv: Sequence[float]) -> F64:
    """Base map positions at trial seconds ``tv`` (N, 2)."""
    if len(pc.base) < 2:
        return np.repeat(pc.base[:1], len(tv), axis=0)
    j, f = _points(pc, t, tv)
    return pc.base[j] + f[:, None] * (pc.base[j + 1] - pc.base[j])


def _rigid_init(
    pc: _Piece, t: F64, mine: list[Anchor], trial: _Trial, follow: F64 | None, ref: float = 0.0, fit_size: bool = True
) -> tuple[float, float, F64]:
    """Where the elastic step STARTS (turn rad, size, start position relative to the base) - never what it is pulled
    to: without anchors the turn ``ref`` and the trial's size, from ``follow`` (where the piece before ended, as far
    from it as the recorded route says); one anchor: the same, moved onto it; more: a weighted Procrustes fit (a
    little IRLS, Huber at RIGID_HUBER_M, the turn ``ref`` counting like anchors RIGID_PRIOR_SIGMAS off)."""
    start = pc.base[0]
    s_prior = math.exp(trial.log_s)
    if not mine:
        return ref, s_prior, (np.asarray(follow, np.float64) if follow is not None else start.copy())
    p = _base_at(pc, t, [a_.t for a_ in mine]) - start  # route (base) offsets from the piece start
    q = np.array([(a_.x, a_.y) for a_ in mine])
    if len(mine) == 1:
        cr, sr = s_prior * math.cos(ref), s_prior * math.sin(ref)
        return ref, s_prior, q[0] - np.array([cr * p[0, 0] - sr * p[0, 1], sr * p[0, 0] + cr * p[0, 1]])
    sig = np.array([max(a_.sigma_m, 0.25) for a_ in mine])
    w0 = 1.0 / sig**2
    w = w0.copy()
    theta, s = ref, s_prior
    c0 = q.mean(0)
    for _ in range(4):
        mp, mq = (w[:, None] * p).sum(0) / w.sum(), (w[:, None] * q).sum(0) / w.sum()
        pa, qb = p - mp, q - mq
        c = float((w * (pa * qb).sum(1)).sum())
        sn = float((w * (pa[:, 0] * qb[:, 1] - pa[:, 1] * qb[:, 0])).sum())
        a2 = float((w * (pa * pa).sum(1)).sum())
        p_rot = float((w * (RIGID_PRIOR_SIGMAS * sig) ** 2).sum()) * s_prior
        theta = math.atan2(sn + p_rot * math.sin(ref), c + p_rot * math.cos(ref))
        s_data = (c * math.cos(theta) + sn * math.sin(theta)) / a2 if a2 > 1e-9 else s_prior
        p_s = 1.0 / (s_prior**2 * _size_var(trial))
        s = float(np.clip((a2 * s_data + p_s * s_prior) / (a2 + p_s), RIGID_SCALE[0] * s_prior,
                          RIGID_SCALE[1] * s_prior)) if fit_size else s_prior  # fmt: skip
        co, si = s * math.cos(theta), s * math.sin(theta)
        c0 = mq - (co * mp[0] - si * mp[1], si * mp[0] + co * mp[1])
        fit = np.stack([co * p[:, 0] - si * p[:, 1], si * p[:, 0] + co * p[:, 1]], axis=1) + c0
        res = np.hypot(*(fit - q).T)
        w = w0 * np.where(res > RIGID_HUBER_M, RIGID_HUBER_M / np.maximum(res, 1e-9), 1.0)
    return theta, s, np.asarray(c0, np.float64)


_Tether = tuple[float, float | None, tuple[float, float] | None, float]


def _tether_sigma(g: ObjectGroup) -> float:
    return ro.sigma_m(0.0, kind=g.kind) / math.sqrt(max(g.sure, 1e-3))


def _tethers(
    objects: Sequence[ObjectGroup],
    closed: Sequence[ro.Closure],
    solved: dict[float, tuple[float, float]],
    t_lo: float,
    t_hi: float,
) -> list[_Tether]:
    """(visit time here, earlier visit time in this piece or None, fixed position of a visit in an earlier piece,
    sigma) for every group sure enough to apply: the closures inside the piece, and one tie to where an earlier piece
    put the object."""
    out: list[_Tether] = []
    sure = [g for g in objects if g.sure >= ro.APPLY_SURE]
    for g in sure:
        here = [v for v in g.visits if t_lo <= v <= t_hi]
        before = [solved[v] for v in g.visits if v < t_lo and v in solved]
        if here and before:
            out.append((here[0], None, before[-1], _tether_sigma(g)))
    for c in closed:
        if t_lo <= c.t_a <= t_hi and t_lo <= c.t_b <= t_hi and c.sure >= ro.APPLY_SURE:
            g = next((g for g in sure if c.t_a in g.visits or c.t_b in g.visits), None)
            if g is not None:
                out.append((c.t_b, c.t_a, None, _tether_sigma(g)))
    return out


def _heading(pc: _Piece, sol: _Sol) -> F64:
    """Heading correction per step (rad): the rigid turn, the walk, and the turn scale times the counted turn."""
    dlt = sol.theta0 + np.cumsum(sol.dd)
    if pc.yaw is not None and sol.k != 0.0:
        dlt = dlt + sol.k * pc.yaw[:-1]
    return dlt


def _shape(pc: _Piece, sol: _Sol) -> F64:
    """Node positions (G, 2) under ``sol``."""
    dlt = _heading(pc, sol)
    ell = math.log(sol.s0) + np.cumsum(sol.dl)
    st = np.diff(pc.base, axis=0)
    co, si, e = np.cos(dlt), np.sin(dlt), np.exp(ell)
    steps = np.stack([e * (co * st[:, 0] - si * st[:, 1]), e * (si * st[:, 0] + co * st[:, 1])], axis=1)
    return np.vstack([sol.c[None, :], sol.c[None, :] + np.cumsum(steps, axis=0)])


def _walk_var(pc: _Piece, law: str) -> F64:
    """Prior variance (rad^2) of the heading walk per step under ``law``."""
    if law == "turn" and pc.turned is not None:
        return HEADING_WALK_DEG2_PER_DEG * _DEG**2 * pc.turned
    if law == "time":
        return HEADING_WALK_DEG2_PER_S * _DEG**2 * pc.dt
    return HEADING_WALK_DEG2_PER_M * _DEG**2 * pc.ds


def _elastic(
    pc: _Piece,
    t: F64,
    theta0: float,
    s0: float,
    c0: F64,
    mine: list[Anchor],
    tethers: list[_Tether],
    prev_end: tuple[float, float] | None,
    gap: Gap | None,
    prior: _Prior,
    law: str,
    k_prior: tuple[float, float],
    move: F64 | None = None,
    centre: F64 | None = None,
    turn_only: Sequence[Anchor] = (),
    chord: tuple[float, float, F64, float] | None = None,
    alt: tuple[float, float, F64] | None = None,
    fade: float = 0.0,
) -> _Sol:
    """The piece's MAP (dual-form Gauss-Newton from the rigid start ``theta0, s0, c0``). Its turn, size and turn scale
    have prior means and variances that never depend on its own anchors (``prior``, ``k_prior``); the robust turn
    prior is a Cauchy (IRLS on its variance). Also the posterior variances of turn, size and turn scale."""
    g_n = len(pc.base)
    kbar, kvar = k_prior if pc.yaw is not None else (0.0, 0.0)
    mu0 = math.remainder(prior.th - theta0, 2 * math.pi)  # the prior means, relative to the start
    lmu0 = prior.ls - math.log(s0)
    sol = _Sol(theta0, s0, np.zeros(max(g_n - 1, 0)), np.zeros(max(g_n - 1, 0)), c0.copy(), kbar, kvar)
    sol.th_var, sol.ls, sol.ls_var = prior.th_var, prior.ls, prior.ls_var
    if len(sol.dd):  # without evidence a piece is its prior
        sol.dd[0], sol.dl[0] = mu0, lmu0
    if g_n < 2:
        if mine:  # one sample: it simply goes where its anchors say
            w = np.array([1.0 / a_.sigma_m**2 for a_ in mine])
            sol.c = (w[:, None] * np.array([(a_.x, a_.y) for a_ in mine])).sum(0) / w.sum()
        return sol
    pts: list[float] = []  # point functionals: trial seconds
    meas: list[_Meas] = []

    def pt(tv: float) -> int:
        pts.append(tv)
        return len(pts) - 1

    for an in mine:  # a hold / draft gives way sooner (its Huber at 1 sigma); the player's word at ANCHOR_HUBER
        hub = YIELD_HUBER if an.source in GIVES_WAY else ANCHOR_HUBER
        meas.append(_Meas([(pt(an.t), 1.0)], np.array([an.x, an.y]), max(an.sigma_m, 0.25), hub))
    if chord is not None:  # the placement's vote on the piece's turn (start -> far node), robust
        chord_i = len(meas)
        meas.append(_Meas([(pt(chord[1]), 1.0), (pt(chord[0]), -1.0)], chord[2], chord[3], CHORD_HUBER))
    if turn_only and mine:  # proposals beside ONE player's keyframe: only where they lie FROM it, all together as one
        p0, spread = mine[0], math.sqrt(len(turn_only))
        for an in turn_only:
            meas.append(_Meas([(pt(an.t), 1.0), (pt(p0.t), -1.0)], np.array([an.x - p0.x, an.y - p0.y]),
                              max(an.sigma_m, 0.25) * spread, ANCHOR_HUBER))  # fmt: skip
    for tb, ta, fixed, tsig in tethers:
        if fixed is not None:
            meas.append(_Meas([(pt(tb), 1.0)], np.array(fixed, np.float64), tsig, TETHER_HUBER))
        elif ta is not None:
            meas.append(_Meas([(pt(tb), 1.0), (pt(ta), -1.0)], np.zeros(2), tsig, TETHER_HUBER))
    if prev_end is not None and gap is not None and fade < 1.0:  # placed by keyframes that tell its turn: checked
        lim = gap.soft_limit_m if gap.soft_limit_m is not None else gap.limit_m
        sig_l = math.hypot(LINK_SIGMA_M, max(gap.limit_m - lim, 0.0) / 2.0)  # a soft cost up to the hard bound
        sig_l /= math.sqrt(1.0 - fade)  # fading out while the keyframes learn to tell the turn (no jump in a drag)
        piv = None
        if mine and LINK_TURN_ONLY:  # keyframes that cannot tell the turn: the link only TURNS the piece about them
            w_k = 1.0 / np.array([max(a_.sigma_m, 0.25) for a_ in mine]) ** 2
            piv = tuple((pt(a_.t), float(wi)) for a_, wi in zip(mine, w_k / w_k.sum(), strict=True))
        meas.append(_Meas([(pt(float(t[pc.nodes[0]])), 1.0)], np.array(prev_end, np.float64), sig_l, LINK_HUBER,
                          max(lim, 0.0), piv))  # fmt: skip
        if move is not None:
            meas.append(_Meas([(pt(float(t[pc.nodes[0]])), 1.0)], np.array(prev_end, np.float64) + move,
                              math.hypot(LINK_SIGMA_M, gap.move_sigma) / math.sqrt(1.0 - fade), MOVE_HUBER, 0.0,
                              piv))  # fmt: skip
    # (a 2-D hinge pulling the start of a piece with a keyframe bent the free walk when the circle was out of reach of
    # a turn, and a pin far enough away to end the pull released it: 5-17 m in the lead's wide walks. A fixed BEARING
    # instead broke locality - always active, it swung piece 1 of the hard case 14 m with a generator of piece 0.)
    if not meas:
        return sol
    jp, _fp = _points(pc, t, pts)
    boff = _offsets(pc, t, pts, jp)
    n_p, n_m = len(pts), len(meas)
    q = _walk_var(pc, law)
    q_walk0 = float(q[0])
    q[0] = q_walk0 + prior.th_var
    rr = LENGTH_WALK_PER_M * pc.ds
    rr[0] += prior.ls_var
    sc2 = TRANSLATE_SIGMA_M**2
    # the place prior's centre: where the placement puts the start - never the rigid start ``c0`` (a fit of the piece's
    # own keyframes) nor where the piece before ended: with a long lever its 1e-6 weight still decides a weakly held
    # turn (3 % on Coal Tower; a lost piece with one keyframe has a FLAT turn and swung 12 m with an edit before it).
    # Only a piece without keyframes is centred where it follows on (``centre``): nothing else places it.
    # A piece with a keyframe has its place from it: the place prior's centre then follows the solution (no vote). The
    # one free motion left (a turn about one keyframe, or two close ones) is the chord vote's or the turn prior's - a
    # 1-D vote on a 1-D freedom bends nothing; the 2-D place prior did: at 1000 m it bent 180 s of free walk by 8 deg
    # when the placement's start lay a few hundred metres off, and a pin on the drawn route released it (35 m).
    place0 = np.asarray(pc.base[0] if centre is None else centre, np.float64).copy()
    cpri = place0.copy()
    follows = 1.0 if mine else 0.0
    turn_follows = 1.0 if mine else 0.0  # (the turn prior's vote: see the Gauss-Newton loop)
    lmat = np.zeros((2 * n_m, 2 * n_p))  # measurement rows <- point columns (2 x 2 identity blocks)
    for i, ms in enumerate(meas):
        for pi, cf in ms.pts:
            lmat[2 * i, 2 * pi] += cf
            lmat[2 * i + 1, 2 * pi + 1] += cf
    z2 = np.array([ms.z for ms in meas], np.float64).reshape(n_m, 2)
    sig = np.array([ms.sigma for ms in meas])
    huber = np.array([ms.huber for ms in meas])
    hinge = np.array([ms.hinge for ms in meas])
    tang = np.array([ms.pivot is not None for ms in meas])
    one_d = tang
    hmask = (hinge > 0.0) | tang  # one-sided measurements (a turn-only hinge may leave nothing: then always active)

    def geometry(h: F64, mpos: F64) -> tuple[F64, F64, F64, F64]:
        """Residuals, their measured length, the axis of turn-only hinges and what each hinge leaves free."""
        r_ = h - z2
        ax_ = np.zeros((n_m, 2))
        hg_ = hinge.copy()
        for i_ in np.flatnonzero(tang):
            cen = sum(wv * mpos[pv] for pv, wv in meas[i_].pivot or ())
            rv = h[i_] - cen
            nr = float(np.hypot(*rv))
            rho_ = rv / nr if nr > 1e-9 else np.array([1.0, 0.0])
            ax_[i_] = (-rho_[1], rho_[0])  # across the radius: what a turn about the pivot moves
            hg_[i_] = math.sqrt(max(hinge[i_] ** 2 - float(r_[i_] @ rho_) ** 2, 0.0))
        d_ = np.where(one_d, np.abs((r_ * ax_).sum(1)), np.hypot(r_[:, 0], r_[:, 1]))
        return r_, d_, ax_, hg_

    qi = np.where(q > 0.0, 1.0 / np.maximum(q, 1e-300), 0.0)  # a step of no length has no walk (0/0 made the cost NaN)
    ri = np.where(rr > 0.0, 1.0 / np.maximum(rr, 1e-300), 0.0)
    ii, jj = np.triu_indices(n_p)  # the kernel is symmetric: half the pairs
    use_k = pc.yaw is not None and kvar > 0.0

    def points(sl: _Sol) -> tuple[F64, F64, F64]:
        m_ = _shape(pc, sl)
        hj_, ej_ = _heading(pc, sl)[jp], np.exp(math.log(sl.s0) + np.cumsum(sl.dl))[jp]
        vo_ = ej_[:, None] * np.stack([np.cos(hj_) * boff[:, 0] - np.sin(hj_) * boff[:, 1],
                                       np.sin(hj_) * boff[:, 0] + np.cos(hj_) * boff[:, 1]], axis=1)  # fmt: skip
        return m_, vo_, m_[jp] + vo_

    def cost(sl: _Sol) -> float:
        """The objective Gauss-Newton minimises (walk, priors, robust measurements) - for the guards."""
        mu_t = prior.th - sl.theta0  # the prior means in this state's own frame
        mu_l = prior.ls - math.log(sl.s0)
        j_ = 0.5 * float((sl.dd[1:] ** 2 * qi[1:]).sum() + (sl.dl[1:] ** 2 * ri[1:]).sum())
        j_ += 0.5 * (1.0 - turn_follows) * math.remainder(float(sl.dd[0]) - mu_t, 2 * math.pi) ** 2 / q[0]
        j_ += 0.5 * (float(sl.dl[0]) - mu_l) ** 2 / rr[0]
        j_ += 0.5 * (1.0 - follows) * float(((sl.c - place0) ** 2).sum()) / sc2
        j_ += 0.5 * (sl.k - kbar) ** 2 / kvar if use_k else 0.0
        mpos_ = points(sl)[2]
        _r, dd_, _ax, hg_ = geometry((lmat @ mpos_.reshape(-1)).reshape(n_m, 2), mpos_)
        e_ = np.maximum(np.where(hmask, dd_ - hg_, dd_), 0.0) / sig
        rho = np.where((huber > 0) & (e_ > huber), huber * e_ - 0.5 * huber**2, 0.5 * e_**2)
        return j_ + float(rho.sum())

    if chord is not None:  # the vote's target from this model itself at the placement (turn 0, the size prior): the
        # recorded nodes' chord differed from it by 5 cm and turned a piece nobody touched by 0.04 deg
        ref_sol = _Sol(0.0, math.exp(prior.ls), np.zeros(g_n - 1), np.zeros(g_n - 1), place0.copy(), kbar, kvar)
        pos = points(ref_sol)[2]
        z2[chord_i] = sum(cf * pos[pi] for pi, cf in meas[chord_i].pts)
    if alt is not None:  # start from the better of the rigid fits: with and without the piece's own size
        cand = _Sol(alt[0], alt[1], np.zeros(g_n - 1), np.zeros(g_n - 1), np.asarray(alt[2], np.float64).copy(), kbar,
                    kvar)  # fmt: skip
        here = _Sol(theta0, s0, np.zeros(g_n - 1), np.zeros(g_n - 1), c0.copy(), kbar, kvar)
        if cost(cand) < cost(here):
            theta0, s0, c0 = alt[0], alt[1], np.asarray(alt[2], np.float64).copy()
            mu0 = math.remainder(prior.th - theta0, 2 * math.pi)
            lmu0 = prior.ls - math.log(s0)
            sol = _Sol(theta0, s0, np.zeros(g_n - 1), np.zeros(g_n - 1), c0.copy(), kbar, kvar)
            sol.th_var, sol.ls, sol.ls_var = prior.th_var, prior.ls, prior.ls_var
    lin: tuple[F64, F64, F64, F64] | None = None
    last: F64 | None = None
    sol.dd[0], sol.dl[0] = 0.0, 0.0  # Gauss-Newton starts at the rigid fit
    damped = False
    # One vote per free motion: with a keyframe the turn prior has none (its centre follows the solution) - the
    # keyframes, the chord vote or the link set the turn, and where none of them acts the piece keeps the turn it
    # started from (the prior's). Even flat (1000 deg) it bent free walk: 0.2 deg over 146 s before two keyframes,
    # and against the link's hinge beside one (0.8-0.9 m when a pin was added on the drawn route, lead's wide walks).
    mu0_fix = mu0
    for it in range(GN_ITERS):
        q_moved = False
        if follows > 0.0:
            cpri = (1.0 - follows) * place0 + follows * sol.c
        if turn_follows > 0.0:
            mu0 = (1.0 - turn_follows) * mu0_fix + turn_follows * float(sol.dd[0])
        if prior.robust:  # Cauchy on the piece's turn (scale sqrt(2 var): N(0, var) near the prior mean)
            dev = math.remainder(float(sol.dd[0]) - mu0, 2 * math.pi)
            q0_new = q_walk0 + prior.th_var + 0.5 * dev * dev
            q_moved = abs(q0_new - q[0]) > 1e-3 * q[0]
            q[0] = q0_new
        m = _shape(pc, sol)
        st = np.diff(m, axis=0)
        hj, ej = _heading(pc, sol)[jp], np.exp(math.log(sol.s0) + np.cumsum(sol.dl))[jp]
        vo = ej[:, None] * np.stack([np.cos(hj) * boff[:, 0] - np.sin(hj) * boff[:, 1],
                                     np.sin(hj) * boff[:, 0] + np.cos(hj) * boff[:, 1]], axis=1)  # fmt: skip
        mp = m[jp] + vo  # current point positions (each moves with the step it lies in)
        # converged when NO node moved (not only the measured points: two keyframes close together are the pivot of
        # a turn that still swings the rest of the piece - stopping on them made the result depend on the start)
        if last is not None and float(np.abs(m - last).max()) < GN_TOL_M and not q_moved and not damped and it > 1:
            break
        last = m
        mk = m[:-1]
        # the linear prediction at the prior mean, h(x) + G (xbar - x), per point
        d0, d1 = np.cumsum(sol.dd), np.cumsum(sol.dd[:, None] * mk, axis=0)
        l0, l1 = np.cumsum(sol.dl), np.cumsum(sol.dl[:, None] * mk, axis=0)
        pred = mp - _perp(mp * d0[jp][:, None] - d1[jp]) - (mp * l0[jp][:, None] - l1[jp]) + (cpri - sol.c)[None, :]
        pred = pred + _perp(mp - mk[0]) * mu0 + (mp - mk[0]) * lmu0  # prior means of the piece's turn and size
        gk = np.zeros((n_p, 2))
        if use_k:  # d pos / d k: each step turned by k x its counted heading
            assert pc.yaw is not None
            ck = np.vstack([np.zeros((1, 2)), np.cumsum(_perp(st) * pc.yaw[:-1, None], axis=0)])
            gk = ck[jp] + _perp(vo) * pc.yaw[jp][:, None]
            pred = pred + gk * (kbar - sol.k)
        # kernel between points: J Mq J^T + Mr + sc2 I (+ the turn scale)
        pre = _Prefix(q, rr, mk, jp)
        nn = np.minimum(jp[ii], jp[jj])
        mq_ = pre.pair(nn, mp[ii], mp[jj], 0)
        mr_ = pre.pair(nn, mp[ii], mp[jj], 1)
        kq = np.stack([np.stack([mq_[:, 1, 1], -mq_[:, 1, 0]], -1), np.stack([-mq_[:, 0, 1], mq_[:, 0, 0]], -1)], -2)
        blk = np.empty((n_p, n_p, 2, 2))
        blk[ii, jj] = kq + mr_ + sc2 * np.eye(2)[None]
        blk[jj, ii] = blk[ii, jj].transpose(0, 2, 1)
        kk = blk.transpose(0, 2, 1, 3).reshape(2 * n_p, 2 * n_p)
        if use_k:
            kk = kk + kvar * np.outer(gk.ravel(), gk.ravel())
        kmat = lmat @ kk @ lmat.T
        h_cur = (lmat @ mp.reshape(-1)).reshape(n_m, 2)
        zhat = lmat @ pred.reshape(-1)
        # targets and weights (Huber, hinges) from the current residuals
        r_vec, d, ax, hg = geometry(h_cur, mp)
        active = ~hmask | (d > hg)
        side = np.sign((r_vec * ax).sum(1))[:, None] * ax * hg[:, None]  # a turn-only hinge: to its edge, across
        rad = r_vec * (hg / np.maximum(d, 1e-9))[:, None]
        z = (z2 + np.where((hmask & active)[:, None], np.where(tang[:, None], side, rad), 0.0)).ravel()
        excess = np.where(hmask, d - hg, d) / sig
        w = np.where((huber > 0) & (excess > huber), huber / np.maximum(excess, 1e-9), 1.0)
        # noise blocks: isotropic, except an active hinge - it measures only ALONG the link (the side is free); a
        # full 2-D target on the circle turned the hinge into a fixed-point iteration (30 GN steps, round 2)
        var = np.where(active, sig**2 / np.maximum(w, 1e-9), _BIG)
        nvec = r_vec / np.maximum(d, 1e-9)[:, None]
        along = np.where((hmask & active)[:, None, None], nvec[:, :, None] * nvec[:, None, :], np.eye(2)[None])
        along = np.where(one_d[:, None, None], ax[:, :, None] * ax[:, None, :], along)
        nblk = var[:, None, None] * along + _BIG * (np.eye(2)[None] - along)
        a_mat = kmat.copy()
        for mi in range(n_m):
            a_mat[2 * mi : 2 * mi + 2, 2 * mi : 2 * mi + 2] += nblk[mi]
        try:
            mu = np.linalg.solve(a_mat, z - zhat)
        except np.linalg.LinAlgError:
            break
        nu = (lmat.T @ mu).reshape(n_p, 2)  # dual per point
        # back to increments: dd_k = q_k sum_{p: j_p >= k} nu_p^T J (m_p - m_k); dl_k = r_k sum nu_p^T (m_p - m_k)
        g1 = g_n - 1
        a_s = np.cumsum(np.bincount(jp, (nu * _perp(mp)).sum(1), g1)[::-1])[::-1]
        b_s = np.stack([np.bincount(jp, nu[:, 0], g1), np.bincount(jp, nu[:, 1], g1)], axis=1)
        b_s = np.cumsum(b_s[::-1], axis=0)[::-1]
        c_s = np.cumsum(np.bincount(jp, (nu * mp).sum(1), g1)[::-1])[::-1]
        new = _Sol(theta0, s0, q * (a_s - (b_s * _perp(mk)).sum(1)), rr * (c_s - (b_s * mk).sum(1)),
                   cpri + sc2 * nu.sum(0), kbar, kvar)  # fmt: skip
        new.dd[0] += mu0
        new.dl[0] += lmu0
        if use_k:
            new.k = kbar + kvar * float((nu * gk).sum())
        # damped: no step turns any part of the piece by more than GN_MAX_TURN_STEP (a flat turn prior with one
        # keyframe and a pulling link let a full step spin the piece by 40 rad and throw it 800 m off, round 2)
        dh = float(np.abs(np.cumsum(new.dd) - np.cumsum(sol.dd)).max()) if len(new.dd) else 0.0
        if dh > GN_MAX_TURN_STEP:
            al = GN_MAX_TURN_STEP / dh
            new = _Sol(theta0, s0, sol.dd + al * (new.dd - sol.dd), sol.dl + al * (new.dl - sol.dl),
                       sol.c + al * (new.c - sol.c), sol.k + al * (new.k - sol.k), kvar)  # fmt: skip
            damped = True  # not converged while damped
        else:
            damped = False
        # the full cost must go down at every step (halving the step, at most GN_BACKTRACK times; else stop here)
        j_old, j_new = cost(sol), cost(new)
        tries = 0
        while j_new > j_old + 1e-9 * max(abs(j_old), 1.0) and tries < GN_BACKTRACK:
            new = _Sol(theta0, s0, 0.5 * (sol.dd + new.dd), 0.5 * (sol.dl + new.dl), 0.5 * (sol.c + new.c),
                       0.5 * (sol.k + new.k), kvar)  # fmt: skip
            j_new, tries, damped = cost(new), tries + 1, True
        if j_new > j_old + 1e-9 * max(abs(j_old), 1.0):
            break
        sol = new
        lin = (a_mat, gk, mp, m)
    # last guard: never worse than the rigid fit, never a player's keyframe missed by more than 3 sigma that the rigid
    # fit meets - then the rigid fit is returned and the piece says so (lead's checks: wide walks flew 800-1870 m apart)
    rigid = _Sol(theta0, s0, np.zeros(g_n - 1), np.zeros(g_n - 1), c0.copy(), kbar, kvar)
    rigid.th_var, rigid.ls, rigid.ls_var = prior.th_var, prior.ls, prior.ls_var
    own = np.array([i < len(mine) and mine[i].source == "player" for i in range(n_m)])

    def misses(sl: _Sol) -> bool:
        hc = (lmat @ points(sl)[2].reshape(-1)).reshape(n_m, 2) - z2
        far = np.hypot(hc[:, 0], hc[:, 1]) > np.maximum(CONFLICT_Z * sig, CONFLICT_MIN_M)
        return bool((far & own).any())

    sol.cost, rigid.cost = cost(sol), cost(rigid)
    if sol.cost > rigid.cost * (1.0 + 1e-6) + 1e-9 or (FALLBACK_ON_MISS and misses(sol) and not misses(rigid)):
        rigid.fallback = True
        rigid.ls = math.log(rigid.s0)
        return rigid
    if lin is not None:  # posterior variances: turn scale, the piece's turn and its size
        a_l, gk_l, mp_l, m_l = lin
        u_t = lmat @ _perp(mp_l - m_l[0]).ravel()
        u_s = lmat @ (mp_l - m_l[0]).ravel()
        gm = lmat @ gk_l.ravel()
        try:
            sw = np.linalg.solve(a_l, np.stack([gm, u_t, u_s], axis=1))
            if use_k:
                sol.k_var = max(kvar - kvar**2 * float(gm @ sw[:, 0]), 1e-8)
            sol.th_var = max(float(q[0]) - float(q[0]) ** 2 * float(u_t @ sw[:, 1]), 1e-8)
            sol.ls_var = max(float(rr[0]) - float(rr[0]) ** 2 * float(u_s @ sw[:, 2]), 1e-8)
        except np.linalg.LinAlgError:
            pass
    sol.ls = math.log(sol.s0) + (float(sol.dl[0]) if len(sol.dl) else 0.0)
    return sol


def _size_var(trial: _Trial) -> float:
    """Prior variance of a piece's log size: the trial's so far plus how pieces differ, or the wide prior at first."""
    return trial.var_s + PIECE_SCALE_SPREAD**2 if trial.s_seen else LENGTH_SCALE_SIGMA**2


def _end_var(pc: _Piece, t: F64, sol: _Sol, mine: list[Anchor], law: str) -> float:
    """How far the END of a solved piece may be off (m^2 per axis; the link's report only): the heading and length
    walk from the piece's last anchor to its end, levered by the distance still to go; the piece's own turn and size
    as the solve left them (posterior variances), levered by the distance from the anchors' centre; the turn scale's
    sigma times the turn counted after the last anchor; and the anchor's own sigma."""
    if len(pc.base) < 2:
        return 0.0 if mine else LINK_SIGMA_M**2
    q = _walk_var(pc, law)
    rr = LENGTH_WALK_PER_M * pc.ds
    m = _shape(pc, sol)
    extra = 0.0
    if mine:
        j, f = _points(pc, t, [a_.t for a_ in mine])
        k0 = int(j.max())
        pa = m[j] + f[:, None] * (m[j + 1] - m[j])
        w = np.array([1.0 / max(a_.sigma_m, 0.25) ** 2 for a_ in mine])
        cen = (w[:, None] * pa).sum(0) / w.sum()
        extra = 0.5 * (sol.th_var + sol.ls_var) * float(((m[-1] - cen) ** 2).sum()) + 1.0 / w.sum()
    else:
        k0 = 0
        q[0] += sol.th_var
    if pc.yaw is not None and sol.k_var > 0.0:
        st = np.diff(m, axis=0)[k0:]
        g = (_perp(st) * (pc.yaw[k0:-1] - pc.yaw[k0])[:, None]).sum(0)
        extra += 0.5 * sol.k_var * float((g**2).sum())
    d2 = ((m[-1] - m[k0:-1]) ** 2).sum(1)
    return float(extra + 0.5 * ((q[k0:] + rr[k0:]) * d2).sum())


def _render(pc: _Piece, rx: F64, ry: F64, a: float, b: float, sol: _Sol) -> tuple[F64, F64, F64, F64]:
    """Every sample of the piece under ``sol`` (heading / length constant along each thinned step: exact at nodes),
    and the heading correction and log length per sample (of the step that starts there)."""
    i0, i1 = pc.i0, pc.i1
    nn = i1 - i0
    if len(pc.nodes) < 2:
        return np.full(nn, sol.c[0]), np.full(nn, sol.c[1]), np.full(nn, sol.theta0), np.full(nn, math.log(sol.s0))
    dlt = _heading(pc, sol)
    ell = math.log(sol.s0) + np.cumsum(sol.dl)
    co, si, e = np.cos(dlt), np.sin(dlt), np.exp(ell)
    k = np.repeat(np.arange(len(dlt)), np.diff(pc.nodes))  # sample step i -> i+1 lies in node step k
    sx, sy = np.diff(a * rx[i0:i1] - b * ry[i0:i1]), np.diff(b * rx[i0:i1] + a * ry[i0:i1])
    ck, sk, ek = co[k], si[k], e[k]
    x = np.empty(nn)
    y = np.empty(nn)
    x[0], y[0] = sol.c
    np.cumsum(ek * (ck * sx - sk * sy), out=x[1:])
    np.cumsum(ek * (sk * sx + ck * sy), out=y[1:])
    x[1:] += sol.c[0]
    y[1:] += sol.c[1]
    kk = np.append(k, len(dlt) - 1)
    return x, y, dlt[kk], ell[kk]


def _strain(pc: _Piece, t: F64, dlt: F64, ell: F64, prior: _Prior, sol: _Sol, law: str) -> F64:
    """Per sample, the largest of: the heading bend within ``STRAIN_WINDOW_S`` against the walk the law allows over it
    (plus ``STRAIN_FLOOR_DEG``), the piece's size against what the trial told it (its prior: a size the whole trial
    shares is in ``Solved.scales``, not in every piece's strain), the turn scale against its prior - each in STRAIN_Z
    sigmas. Measured at the thinned nodes."""
    if len(t) == 0:
        return np.zeros(0)
    ix = pc.nodes - pc.i0
    tn = t[ix]
    walk = np.cumsum(sol.dd) - (sol.dd[0] if len(sol.dd) else 0.0)  # the bend, without the turn of the whole piece
    if len(tn) < 2:
        s_h = np.zeros(len(t))
    else:
        dn = np.append(walk, walk[-1])  # the walk at the nodes (without the rigid turn and the turn scale)
        qc = np.concatenate([[0.0], np.cumsum(_walk_var(pc, law))])
        half = 0.5 * STRAIN_WINDOW_S
        lo = np.searchsorted(tn, tn - half, side="left")
        hi = np.clip(np.searchsorted(tn, tn + half, side="right") - 1, 0, len(tn) - 1)
        var = qc[hi] - qc[lo] + (STRAIN_FLOOR_DEG * _DEG) ** 2
        s_node = np.abs(dn[hi] - dn[lo]) / (STRAIN_Z * np.sqrt(var))
        step = np.repeat(np.arange(len(tn) - 1), np.diff(pc.nodes))
        s_h = s_node[np.append(step, len(tn) - 1)]
    out = np.maximum(s_h, np.abs(ell - prior.ls) / (STRAIN_Z * math.sqrt(max(prior.ls_var, 1e-12))))
    if pc.yaw is not None and sol.k != 0.0:
        out = np.maximum(out, abs(sol.k) / (STRAIN_Z * TURN_SCALE_SIGMA))
    return out

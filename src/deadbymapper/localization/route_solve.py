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
# real routes were 16-24 % long (outlook.md 4.3, Toba 25 %): the prior of a piece's size is wider than the strain
# limit, so two anchors can fix the size, while one wrong anchor among them still cannot double it.
SPEED_SCALE_SIGMA = 0.05
LENGTH_SCALE_SIGMA = 0.15
PIECE_SCALE_SPREAD = 0.05  # ASSUMPTION: the size of two pieces of one trial differs this much (haste after an unhook)
# The turn of a whole piece: the first one is the player's own placement (turned by hand on the Routes page; ASSUMPTION
# good to ~15 deg); after a gap the heading is lost (heading audit: carries turn the camera by 139-165 deg).
FIRST_TURN_SIGMA_DEG = 15.0
LOST_TURN_SIGMA_DEG = 90.0
# Room for a whole piece to turn / change size beyond its rigid fit in the elastic step. The rigid fit already holds the
# large ones: two keyframes fix turn and size (no heading walk may absorb a 40 deg misplacement). Because that fit used
# the same anchors, what a piece passes on (the turn scale) is computed with the FULL sigmas above instead.
ROOM_TURN_SIGMA_DEG = 3.0
ROOM_SCALE_SIGMA = 0.03
TRANSLATE_SIGMA_M = 1000.0  # a piece's place is free: anchors and links decide it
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
GN_ITERS = 8
GN_TOL_M = 0.05  # Gauss-Newton stops when no measured point moved more than this (below one drawn pixel)
# ---- reports
STRAIN_Z = 3.0  # strain 1 = this many sigmas of the error model
STRAIN_WINDOW_S = 20.0  # heading strain: the bend within this window against the heading walk over it
STRAIN_FLOOR_DEG = 5.0  # ... plus this in quadrature (a window with no counted turn still turns a little)
CONFLICT_Z = 3.0  # an anchor missed by more than this many sigmas (and CONFLICT_MIN_M) is reported
CONFLICT_MIN_M = 1.5
# ---- the evidence test (round 2): a piece is drawn rigid (moved and turned only, at the trial's size) unless the bend
# buys this much robust misfit (squared sigmas) over it; blended over EVIDENCE_SOFT. Tuned on seeds 1000-1049.
EVIDENCE_GAIN = 0.0
EVIDENCE_SOFT = 1.0

_DEG = math.pi / 180.0
_BIG = 1e12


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
    k_var: float = field(default=TURN_SCALE_SIGMA**2)  # ... and what the piece passes on (full sigmas: _elastic)
    k_pass: float = 0.0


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
def solve_route(inp: RouteInput, edit: RouteEdit, outline: F64 | None = None, *, law: str | None = None) -> Solved:
    """The whole route on the map: ``route_edit.solve`` with the full model (module docstring). ``law``: how the heading
    may wander (``HEADING_LAWS``); default ``HEADING_LAW`` when ``inp.yaw`` is known, else "distance"."""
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

    objects = _re.group_objects(inp, edit) if n else ()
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
    anchors = sorted((a_ for a_ in edit.anchors if math.isfinite(a_.t)), key=lambda v: (v.t, v.x, v.y))
    solved_pos: dict[float, tuple[float, float]] = {}  # visit time -> solved map position (earlier pieces)
    closed = ro.closures(inp, objects)  # two visits of one object inside one piece
    trial = _Trial()
    prev_end: tuple[float, float] | None = None
    prev_var = 0.0  # how uncertain that end is (m^2 per axis): it drifted since the piece's last anchor
    prev_turn = edit.psi % 360.0
    prev_dlt = 0.0  # the heading correction the piece before ended with (rad; without the turn scale's share)
    for k, (i0, i1) in enumerate(pieces):
        t_lo, t_hi = float(t[i0]), float(t[i1 - 1])
        mine = [a_ for a_ in anchors if t_lo <= a_.t <= t_hi]
        gap = _gap_before(inp.gaps, t, pieces, k)
        tied = [v for g in objects if g.sure >= ro.APPLY_SURE for v in g.visits if t_lo <= v <= t_hi]
        keep = [a_.t for a_ in mine] + tied  # tied visits: any moment, stop or not
        pc = _make_piece(t, bx, by, inp.length, edit.scale, i0, i1, keep, inp.stops, yaw)
        follow = None  # no anchors: start where the piece before ended, as far from it as the recorded route says
        ref = prev_dlt
        if prev_end is not None:
            j_end = pieces[k - 1][1] - 1
            off = pc.base[0] - (bx[j_end], by[j_end])
            cr, sr = math.cos(ref), math.sin(ref)
            follow = np.array(prev_end) + np.array([cr * off[0] - sr * off[1], sr * off[0] + cr * off[1]])
        theta0, s0, c0, info_s = _rigid_init(pc, t, mine, trial, prev_end, gap, follow, ref)
        tethers = _tethers(objects, closed, solved_pos, t_lo, t_hi)
        link_sigma = math.sqrt(LINK_SIGMA_M**2 + prev_var)
        sol = _elastic(pc, t, theta0, s0, c0, mine, tethers, prev_end, gap, k > 0, law, trial, link_sigma)
        # the evidence test: does the bend (size, walk, turn scale) buy enough fit over the piece moved and turned
        # rigidly at the trial's size? Its weight w blends the two smoothly (a drag stays continuous).
        th_r, _s, c_r, _i = _rigid_init(pc, t, mine, trial, prev_end, gap, follow, ref, fix_scale=True)
        rig = _Sol(th_r, math.exp(trial.log_s), np.zeros_like(sol.dd), np.zeros_like(sol.dl), c_r, 0.0, 0.0)
        xs, ys, dl_s, el_s = _render(pc, rx, ry, a, b, sol)
        xr, yr, dl_r, el_r = _render(pc, rx, ry, a, b, rig)
        tp = t[i0:i1]
        gain = _misfit(tp, xr, yr, mine, tethers, prev_end, gap, link_sigma) - _misfit(
            tp, xs, ys, mine, tethers, prev_end, gap, link_sigma
        )
        zg = min(max((gain - EVIDENCE_GAIN) / EVIDENCE_SOFT, -50.0), 50.0)
        w = 1.0 / (1.0 + math.exp(-zg)) if EVIDENCE_GAIN > 0.0 else 1.0
        if info_s > 0.0 and w > 0.0:  # the size this piece measured: the trial's length scale for the pieces after it
            s_fit = sol.s0 * math.exp(float(sol.dl[0])) if len(sol.dl) else s0
            info = w * info_s
            var = 1.0 / (1.0 / trial.var_s + info)
            trial.log_s = var * (trial.log_s / trial.var_s + info * math.log(s_fit))
            trial.var_s, trial.s_seen = var, True
        if pc.yaw is not None and sol.k_var < trial.var_k * 0.999 and w > 0.0:
            p_old, p_new = 1.0 / trial.var_k, 1.0 / sol.k_var
            p_mix = p_old + w * (p_new - p_old)
            trial.k = (p_old * trial.k + w * (p_new * sol.k_pass - p_old * trial.k)) / p_mix
            trial.var_k, trial.k_seen = 1.0 / p_mix, True
        x[i0:i1], y[i0:i1] = xr + w * (xs - xr), yr + w * (ys - yr)
        dlt = dl_r + w * np.remainder(dl_s - dl_r + math.pi, 2 * math.pi) - w * math.pi
        turn[i0:i1] = (edit.psi + np.degrees(dlt)) % 360.0
        st_s = _strain(pc, tp, dl_s, el_s, edit.scale, sol, law)
        st_r = _strain(pc, tp, dl_r, el_r, edit.scale, rig, law)
        strain[i0:i1] = st_r + w * (st_s - st_r)
        worst: tuple[float, Anchor, float] | None = None
        for an in mine:
            d = math.hypot(float(np.interp(an.t, t[i0:i1], x[i0:i1])) - an.x,
                           float(np.interp(an.t, t[i0:i1], y[i0:i1])) - an.y)  # fmt: skip
            miss[an.t] = d
            zz = d / max(an.sigma_m, 1e-6)
            if zz > CONFLICT_Z and d > CONFLICT_MIN_M and (worst is None or zz > worst[0]):
                worst = (zz, an, d)
        if worst is not None:
            issues.append(_conflict_issue(worst[1], worst[2], len(mine)))
        for g in objects:  # where the visits of this piece ended up (for tethers of later pieces)
            for v in g.visits:
                if t_lo <= v <= t_hi:
                    solved_pos[v] = (float(np.interp(v, t[i0:i1], x[i0:i1])), float(np.interp(v, t[i0:i1], y[i0:i1])))
        if prev_end is not None and gap is not None:
            ax_, ay_ = prev_end
            bx_, by_ = float(x[i0]), float(y[i0])
            d = math.hypot(bx_ - ax_, by_ - ay_)
            tol = max(LINK_TOL_M, 2.0 * math.sqrt(prev_var))  # contradicted only beyond what the ends can drift
            ok = d <= gap.limit_m + tol
            links.append(Link(gap.t0, gap.t1, ax_, ay_, bx_, by_, gap.why, gap.limit_m, ok))
            j0 = pieces[k - 1][1]
            if i0 > j0:
                u = np.arange(1, i0 - j0 + 1) / (i0 - j0 + 1)
                x[j0:i0], y[j0:i0] = ax_ + u * (bx_ - ax_), ay_ + u * (by_ - ay_)
                turn[j0:i0] = prev_turn
                strain[j0:i0] = d / max(gap.limit_m + tol, 1e-6)
            if not ok:
                text = f"The killer cannot have carried you this far: {d:.0f} m, at most {gap.limit_m:.0f} m."
                issues.append(Issue(gap.t1, "gap_too_long", text))
        prev_end = (float(x[i1 - 1]), float(y[i1 - 1]))
        prev_var = _end_var(pc, t, sol, mine, law, k > 0)
        prev_turn = float(turn[i1 - 1])
        prev_dlt = float(dlt[-1]) - (w * sol.k * float(pc.yaw[-1]) if pc.yaw is not None else 0.0)  # k x yaw restarts
    for an in anchors:  # anchors inside a gap: measured against the drawn link
        if an.t not in miss and t[0] <= an.t <= t[-1]:
            miss[an.t] = math.hypot(float(np.interp(an.t, t, x)) - an.x, float(np.interp(an.t, t, y)) - an.y)
    scales: dict[str, float] = {}
    if trial.k_seen:
        scales.update(turn=round(trial.k, 4), turn_sigma=round(math.sqrt(trial.var_k), 4))
    if trial.s_seen:
        scales.update(
            length=round(edit.scale * math.exp(trial.log_s), 4), length_sigma=round(math.sqrt(trial.var_s), 4)
        )
    issues += ro.issues(objects)  # what counting decided (a third gate, an eighth generator)
    return Solved(np.nan_to_num(x), np.nan_to_num(y), turn, np.nan_to_num(strain), tuple(links), objects, tuple(issues),
                  miss, scales)  # fmt: skip


def _misfit(
    tp: F64,
    xs: F64,
    ys: F64,
    mine: list[Anchor],
    tethers: list[_Tether],
    prev_end: tuple[float, float] | None,
    gap: Gap | None,
    link_sigma: float,
) -> float:
    """The robust misfit (Huber, in squared sigmas) of a drawn piece to its keyframes, tethers and link."""

    def hub(z: float, h: float) -> float:
        return z * z if z <= h else 2.0 * h * z - h * h

    def at(tv: float) -> tuple[float, float]:
        return float(np.interp(tv, tp, xs)), float(np.interp(tv, tp, ys))

    out = 0.0
    for an in mine:
        px, py = at(an.t)
        out += hub(math.hypot(px - an.x, py - an.y) / max(an.sigma_m, 0.25), ANCHOR_HUBER)
    for tb, ta, fixed, tsig in tethers:
        bx_, by_ = at(tb)
        ax_, ay_ = fixed if fixed is not None else at(ta if ta is not None else tb)
        out += hub(math.hypot(bx_ - ax_, by_ - ay_) / tsig, TETHER_HUBER)
    if prev_end is not None and gap is not None and len(xs):
        d = math.hypot(float(xs[0]) - prev_end[0], float(ys[0]) - prev_end[1])
        out += hub(max(d - gap.limit_m, 0.0) / link_sigma, LINK_HUBER)
    return out


def _conflict_issue(an: Anchor, d: float, count: int) -> Issue:
    if count <= 1:
        return Issue(an.t, "anchor_conflict", f"The route cannot reach this point: it misses it by {d:.0f} m.")
    return Issue(an.t, "anchor_conflict", f"This point does not fit the others: the route misses it by {d:.0f} m.")


def _gap_before(gaps: Sequence[Gap], t: F64, pieces: list[tuple[int, int]], k: int) -> Gap | None:
    """The gap(s) between piece k-1 and piece k as one (limits added up)."""
    if k == 0:
        return None
    t_end, t_start = float(t[pieces[k - 1][1] - 1]), float(t[pieces[k][0]])
    mine = [g for g in gaps if g.t1 >= t_end - 1e-9 and g.t0 <= t_start + 1e-9]
    if not mine:
        return Gap(t_end, t_start, "carry", 0.0)
    why = "carry" if any(g.why == "carry" for g in mine) else mine[0].why
    return Gap(min(g.t0 for g in mine), max(g.t1 for g in mine), why, float(sum(g.limit_m for g in mine)))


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
    return _Piece(i0, i1, nodes, base, dt, ds, yn, tr)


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


def _base_at(pc: _Piece, t: F64, tv: Sequence[float]) -> F64:
    """Base map positions at trial seconds ``tv`` (N, 2)."""
    if len(pc.base) < 2:
        return np.repeat(pc.base[:1], len(tv), axis=0)
    j, f = _points(pc, t, tv)
    return pc.base[j] + f[:, None] * (pc.base[j + 1] - pc.base[j])


def _rigid_init(
    pc: _Piece,
    t: F64,
    mine: list[Anchor],
    trial: _Trial,
    prev_end: tuple[float, float] | None,
    gap: Gap | None,
    follow: F64 | None,
    ref: float = 0.0,
    *,
    fix_scale: bool = False,
) -> tuple[float, float, F64, float]:
    """(turn rad, size, start position, information on the log size) of the piece relative to the base (step 1).
    ``ref``: the turn it has without anchors - the placement's for the first piece, after a gap the correction the
    piece before ended with (its drift and turn-rate error go on; what the carry turned is unknown either way)."""
    start = pc.base[0]
    s_prior = math.exp(trial.log_s)
    if not mine:
        return ref, s_prior, (np.asarray(follow, np.float64) if follow is not None else start.copy()), 0.0
    p = _base_at(pc, t, [a_.t for a_ in mine]) - start  # route (base) offsets from the piece start
    q = np.array([(a_.x, a_.y) for a_ in mine])
    sig = np.array([max(a_.sigma_m, 0.25) for a_ in mine])
    w0 = 1.0 / sig**2
    w = w0.copy()
    theta, s, a2 = 0.0, s_prior, 0.0
    c0 = q.mean(0)
    for _ in range(4):  # a little IRLS: anchors far off the rigid fit count less (Huber at RIGID_HUBER_M)
        mp, mq = (w[:, None] * p).sum(0) / w.sum(), (w[:, None] * q).sum(0) / w.sum()
        pa, qb = p - mp, q - mq
        c = float((w * (pa * qb).sum(1)).sum())
        sn = float((w * (pa[:, 0] * qb[:, 1] - pa[:, 1] * qb[:, 0])).sum())
        a2 = float((w * (pa * pa).sum(1)).sum())
        p_rot = float((w * (RIGID_PRIOR_SIGMAS * sig) ** 2).sum()) * s_prior  # the placement's turn, as anchors
        theta = math.atan2(sn + p_rot * math.sin(ref), c + p_rot * math.cos(ref))
        s_data = (c * math.cos(theta) + sn * math.sin(theta)) / a2 if a2 > 1e-9 else s_prior
        # the trial's size so far as the prior - widened by how much pieces of one trial differ (haste, hindered):
        # a piece's own anchors decide its size, the earlier pieces only where it has too few
        p_s = 1.0 / (s_prior**2 * _size_var(trial))
        s = (a2 * s_data + p_s * s_prior) / (a2 + p_s) if not fix_scale else s_prior
        s = float(np.clip(s, RIGID_SCALE[0] * s_prior, RIGID_SCALE[1] * s_prior))
        co, si = s * math.cos(theta), s * math.sin(theta)
        c0 = mq - (co * mp[0] - si * mp[1], si * mp[0] + co * mp[1])
        fit = np.stack([co * p[:, 0] - si * p[:, 1], si * p[:, 0] + co * p[:, 1]], axis=1) + c0
        res = np.hypot(*(fit - q).T)
        w = w0 * np.where(res > RIGID_HUBER_M, RIGID_HUBER_M / np.maximum(res, 1e-9), 1.0)
    if len(mine) == 1 and prev_end is not None and gap is not None:
        cr, sr = math.cos(ref), math.sin(ref)
        p_ref = np.array([cr * p[0, 0] - sr * p[0, 1], sr * p[0, 0] + cr * p[0, 1]])
        theta = ref + _turn_to_link(p_ref, q[0], s, np.array(prev_end), gap.limit_m)
        co, si = s * math.cos(theta), s * math.sin(theta)
        c0 = q[0] - np.array([co * p[0, 0] - si * p[0, 1], si * p[0, 0] + co * p[0, 1]])
    return theta, s, np.asarray(c0, np.float64), a2 * s * s


def _turn_to_link(p: F64, q: F64, s: float, e: F64, limit: float) -> float:
    """One anchor after a gap: the smallest turn about the anchor that brings the piece's start within ``limit`` of
    where the piece before ended (none if it already is; as close as possible if it cannot be)."""
    rr = s * float(np.hypot(*p))  # start <-> anchor
    dd = float(np.hypot(*(e - q)))  # previous end <-> anchor
    if rr < 1e-6 or dd < 1e-6:
        return 0.0
    start_dir = math.atan2(-p[1], -p[0])  # anchor -> start, before turning
    want = math.atan2(e[1] - q[1], e[0] - q[0])  # anchor -> previous end
    phi = math.remainder(start_dir - want, 2 * math.pi)
    cos_max = (rr * rr + dd * dd - limit * limit) / (2 * rr * dd)
    if cos_max <= -1.0:
        return 0.0
    phi_max = math.acos(min(cos_max, 1.0))
    if abs(phi) <= phi_max:
        return 0.0
    return -(phi - math.copysign(phi_max, phi))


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
    lost: bool,
    law: str,
    trial: _Trial,
    link_sigma: float = LINK_SIGMA_M,
) -> _Sol:
    g_n = len(pc.base)
    kbar, kvar = (trial.k, trial.var_k) if pc.yaw is not None else (0.0, 0.0)
    sol = _Sol(theta0, s0, np.zeros(max(g_n - 1, 0)), np.zeros(max(g_n - 1, 0)), c0.copy(), kbar, kvar)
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

    for an in mine:
        meas.append(_Meas([(pt(an.t), 1.0)], np.array([an.x, an.y]), max(an.sigma_m, 0.25), ANCHOR_HUBER))
    for tb, ta, fixed, tsig in tethers:
        if fixed is not None:
            meas.append(_Meas([(pt(tb), 1.0)], np.array(fixed, np.float64), tsig, TETHER_HUBER))
        elif ta is not None:
            meas.append(_Meas([(pt(tb), 1.0), (pt(ta), -1.0)], np.zeros(2), tsig, TETHER_HUBER))
    if prev_end is not None and gap is not None:
        meas.append(_Meas([(pt(float(t[pc.nodes[0]])), 1.0)], np.array(prev_end, np.float64), link_sigma, LINK_HUBER,
                          max(gap.limit_m, 0.0)))  # fmt: skip
    if not meas:
        return sol
    jp, fp = _points(pc, t, pts)
    n_p, n_m = len(pts), len(meas)
    q = _walk_var(pc, law)
    q[0] += (LOST_TURN_SIGMA_DEG if lost else ROOM_TURN_SIGMA_DEG) ** 2 * _DEG**2
    rr = LENGTH_WALK_PER_M * pc.ds
    rr[0] += ROOM_SCALE_SIGMA**2
    wide_q = max((LOST_TURN_SIGMA_DEG if lost else FIRST_TURN_SIGMA_DEG) ** 2 * _DEG**2 - q[0], 0.0)
    wide_r = max(_size_var(trial) - ROOM_SCALE_SIGMA**2, 0.0)
    sc2 = TRANSLATE_SIGMA_M**2
    lmat = np.zeros((2 * n_m, 2 * n_p))  # measurement rows <- point columns (2 x 2 identity blocks)
    for i, ms in enumerate(meas):
        for pi, cf in ms.pts:
            lmat[2 * i, 2 * pi] += cf
            lmat[2 * i + 1, 2 * pi + 1] += cf
    z2 = np.array([ms.z for ms in meas], np.float64).reshape(n_m, 2)
    sig = np.array([ms.sigma for ms in meas])
    huber = np.array([ms.huber for ms in meas])
    hinge = np.array([ms.hinge for ms in meas])
    ii, jj = np.triu_indices(n_p)  # the kernel is symmetric: half the pairs
    use_k = pc.yaw is not None and kvar > 0.0
    q_moved = False
    a_mat, z, zhat = np.eye(2 * n_m), np.zeros(2 * n_m), np.zeros(2 * n_m)
    lin: tuple[F64, F64, F64, F64, F64] | None = None
    jumps = 0
    max_jumps = int(float(pc.dt.sum()) / JUMP_EVERY_S) + 1 if JUMP_EVERY_S > 0.0 else 0
    last: F64 | None = None
    for _ in range(GN_ITERS + 2 * max_jumps):
        m = _shape(pc, sol)
        st = np.diff(m, axis=0)
        mp = m[jp] + fp[:, None] * st[jp]  # current point positions
        if last is not None and float(np.abs(mp - last).max()) < GN_TOL_M and not q_moved:
            if jumps >= max_jumps or not _add_jump(pc, t, q, a_mat, z - zhat, lmat, mp, m, jp):
                break
            jumps += 1
        last = mp
        mk = m[:-1]
        # the linear prediction at the prior mean, h(x) + G (xbar - x), per point
        d0, d1 = np.cumsum(sol.dd), np.cumsum(sol.dd[:, None] * mk, axis=0)
        l0, l1 = np.cumsum(sol.dl), np.cumsum(sol.dl[:, None] * mk, axis=0)
        pred = mp - _perp(mp * d0[jp][:, None] - d1[jp]) - (mp * l0[jp][:, None] - l1[jp]) + (c0 - sol.c)[None, :]
        gk = np.zeros((n_p, 2))
        if use_k:  # d pos / d k: each step turned by k x its counted heading
            assert pc.yaw is not None
            ck = np.vstack([np.zeros((1, 2)), np.cumsum(_perp(st) * pc.yaw[:-1, None], axis=0)])
            gk = ck[jp] + fp[:, None] * _perp(st[jp]) * pc.yaw[jp][:, None]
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
        r_vec = h_cur - z2
        d = np.hypot(r_vec[:, 0], r_vec[:, 1])
        hinged = hinge > 0.0
        active = ~hinged | (d > hinge)
        z = (z2 + np.where((hinged & active)[:, None], r_vec * (hinge / np.maximum(d, 1e-9))[:, None], 0.0)).ravel()
        excess = np.where(hinged, d - hinge, d) / sig
        w = np.where((huber > 0) & (excess > huber), huber / np.maximum(excess, 1e-9), 1.0)
        winv = np.repeat(np.where(active, sig**2 / np.maximum(w, 1e-9), _BIG), 2)
        try:
            a_mat = kmat + np.diag(winv)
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
                   c0 + sc2 * nu.sum(0), kbar, kvar)  # fmt: skip
        if use_k:
            new.k = kbar + kvar * float((nu * gk).sum())
        sol = new
        lin = (a_mat, z - zhat, gk, mp, m)
    if use_k and lin is not None:
        # what this piece says about k with its turn and size as free as they really are: the rigid fit's room
        # widened to the full sigmas, two rank-1 terms (a turn / size change about the piece start)
        a_l, r_l, gk_l, mp_l, m_l = lin
        u = (lmat @ _perp(mp_l - m_l[0]).ravel(), lmat @ (mp_l - m_l[0]).ravel())
        a_w = a_l + wide_q * np.outer(u[0], u[0]) + wide_r * np.outer(u[1], u[1])
        gm = lmat @ gk_l.ravel()
        try:
            sw = np.linalg.solve(a_w, np.stack([gm, r_l], axis=1))
            sol.k_pass = kbar + kvar * float(sw[:, 1] @ gm)
            sol.k_var = max(kvar - kvar**2 * float(gm @ sw[:, 0]), 1e-8)
        except np.linalg.LinAlgError:
            sol.k_pass, sol.k_var = kbar, kvar
    return sol


def _add_jump(pc: _Piece, t: F64, q: F64, a_mat: F64, resid: F64, lmat: F64, mp: F64, m: F64, jp: I64) -> bool:
    """The change-point test (JUMP_EVERY_S): widen ``q`` in place at the step where a heading jump explains the
    measurements best, if the Bayes factor beats the prior odds of a jump there. True if one was added."""
    g1 = len(m) - 1
    if g1 < 3:
        return False
    var = (JUMP_SIGMA_DEG * _DEG) ** 2
    # u_k: what a unit turn at step k does to every measurement (points at or after k turn about m_k)
    after = jp[None, :] >= np.arange(g1)[:, None]  # (G-1, P)
    rel = mp[None, :, :] - m[:-1, None, :]  # (G-1, P, 2)
    u = (_perp(rel) * after[:, :, None]).reshape(g1, -1) @ lmat.T  # (G-1, 2M)
    try:
        ai = np.linalg.solve(a_mat, np.vstack([resid, u]).T)  # (2M, 1 + G-1)
    except np.linalg.LinAlgError:
        return False
    ur = u @ ai[:, 0]
    uu = np.einsum("km,mk->k", u, ai[:, 1:])
    gain = var * ur**2 / (1.0 + var * uu) - np.log1p(var * uu)  # -2 log marginal likelihood, before - after
    odds = 2.0 * np.log(np.maximum(JUMP_EVERY_S / np.maximum(pc.dt, 1e-3), 1.0))
    score = gain - odds
    score[0] = -np.inf  # the first step is the piece's own turn
    k = int(np.argmax(score))
    if not np.isfinite(score[k]) or score[k] <= 0.0:
        return False
    q[k] += var
    return True


def _size_var(trial: _Trial) -> float:
    """Prior variance of a piece's log size: the trial's so far plus how pieces differ, or the wide prior at first."""
    return trial.var_s + PIECE_SCALE_SPREAD**2 if trial.s_seen else LENGTH_SCALE_SIGMA**2


def _end_var(pc: _Piece, t: F64, sol: _Sol, mine: list[Anchor], law: str, lost: bool) -> float:
    """How far the END of a solved piece may be off (m^2 per axis): the heading and length walk from the piece's last
    anchor to its end, levered by the distance still to go; the piece's own turn and size as far as its anchors fix
    them (Procrustes information), levered by the distance from their centre; the turn scale's sigma times the turn
    counted after the last anchor; and the anchor's own sigma. A piece without anchors: from its start, with its turn
    as uncertain as it is (the placement's, or lost after a gap)."""
    if len(pc.base) < 2:
        return 0.0 if mine else LINK_SIGMA_M**2
    q = _walk_var(pc, law)
    rr = LENGTH_WALK_PER_M * pc.ds
    m = _shape(pc, sol)
    turn_var = (LOST_TURN_SIGMA_DEG if lost else FIRST_TURN_SIGMA_DEG) ** 2 * _DEG**2
    extra = 0.0
    if mine:
        j, f = _points(pc, t, [a_.t for a_ in mine])
        k0 = int(j.max())
        pa = m[j] + f[:, None] * (m[j + 1] - m[j])
        w = np.array([1.0 / max(a_.sigma_m, 0.25) ** 2 for a_ in mine])
        cen = (w[:, None] * pa).sum(0) / w.sum()
        info = float((w * ((pa - cen) ** 2).sum(1)).sum())
        lever2 = float(((m[-1] - cen) ** 2).sum())
        rot = 1.0 / (1.0 / turn_var + info)  # rad^2
        size = 1.0 / (1.0 / LENGTH_SCALE_SIGMA**2 + info)
        extra = 0.5 * (rot + size) * lever2 + 1.0 / w.sum()
    else:
        k0 = 0
        q[0] += turn_var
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


def _strain(pc: _Piece, t: F64, dlt: F64, ell: F64, edit_scale: float, sol: _Sol, law: str) -> F64:
    """Per sample, the largest of: the heading bend within ``STRAIN_WINDOW_S`` against the walk the law allows over it
    (plus ``STRAIN_FLOOR_DEG``), the size against the trial's speed scale, the turn scale against its prior - each in
    STRAIN_Z sigmas. Measured at the thinned nodes."""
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
    total = ell + math.log(max(edit_scale, 1e-6))
    out = np.maximum(s_h, np.abs(total) / (STRAIN_Z * SPEED_SCALE_SIGMA))
    if pc.yaw is not None and sol.k != 0.0:
        out = np.maximum(out, abs(sol.k) / (STRAIN_Z * TURN_SCALE_SIGMA))
    return out

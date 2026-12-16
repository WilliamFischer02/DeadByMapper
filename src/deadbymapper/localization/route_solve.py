"""The route on its map, given what the player said about it (M16 lane ``solver``; entry ``route_edit.solve``).

A route is a list of PIECES that part at carries and hooks (``RouteInput.pieces``). Each piece is placed in two steps:

1. **Rigid**: a weighted Procrustes fit of the piece onto its anchors (turn, size, place). One anchor only moves the
   piece; two fix its turn and size; a weak pull toward the player's whole-route placement (``RIGID_PRIOR_M``) keeps
   anchors that lie almost on one spot from spinning it. A piece without anchors keeps the placement's turn and starts
   where the piece before it ended (a gap moves the player, it says nothing about the turn: the heading is lost).
2. **Elastic**: the piece then gives way the way dead reckoning really errs - the heading as a random walk in time
   (``HEADING_WALK_DEG2_PER_S``) and the length as a random walk along the path (``LENGTH_WALK_PER_M``) - so that it
   follows the anchors, the tethers of revisited objects and the link to the piece before it. Least squares with the
   random walks as the prior, solved in its DUAL form: every heading / length increment of the route is an unknown,
   yet the system to solve is only as large as the number of measurements (2 per anchor), because the increments
   that explain a set of point measurements are a closed form of them (prefix sums along the path). Gauss-Newton on
   the exact (rotating) model, a few iterations; anchors are robust (Huber) so one wrong anchor bends the route a
   bounded amount and stays visible as a miss.

The heading and the length are integrated, never set point by point: a placed route cannot tear, kink or mirror
(the length factor is an exponential), and a fold would need the heading to turn by 180 deg within a few metres,
which the random walk prices out. Pieces are solved in TIME ORDER and an earlier piece never sees a later one:
nothing before a gap turns or moves because of something after it (a gap passes only the position of the next link).

``strain`` per sample: how far the route had to give, in units of what dead reckoning plausibly errs (1 = the
limit, ``STRAIN_Z`` sigmas). Inside a gap: the link's length over what the killer can have walked.

Pure numpy, no I/O. Costs: ``tools/bench_route_solve.py``; constants and why: docs/LOCALIZATION.md "Route solver".
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .route_edit import Anchor, Gap, Issue, Link, ObjectGroup, RouteEdit, RouteInput, Solved

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]

# ---- the error model of dead reckoning (docs/LOCALIZATION.md "Heading audit", "Round 8")
# Heading: causeless wander like a random walk, (15 deg)^2 per minute - the heading audit measured 10-25 deg lost within
# a minute between visits of one place (carry-free); leg_review.HEADING_WALK_DEG2_PER_S is the same number.
HEADING_WALK_DEG2_PER_S = 4.0
# Length: speed is known per gait, but haste / hindered, obstacles the keys push against and vault lunges are not
# (Realism speed bursts 1.5x for 3 s, obstacles 0.6-1.5 s): ASSUMPTION about 10 % over 50 m, (0.1)^2 / 50 m.
LENGTH_WALK_PER_M = 2.0e-4
# The trial's walking-speed scale is right within ~5 % (leg_review bench: median sigma 0.046 log); STRAIN_Z of it
# is the most dead reckoning can be off in size.
SPEED_SCALE_SIGMA = 0.05
# Room for small turns / size changes of a whole piece beyond its rigid fit (the fit already holds the large ones).
FIRST_TURN_SIGMA_DEG = 3.0
LOST_TURN_SIGMA_DEG = 90.0  # a piece after a gap: its heading is unknown (heading audit: carries turn the camera)
PIECE_SCALE_SIGMA = 0.03
TRANSLATE_SIGMA_M = 1000.0  # a piece's place is free: anchors and links decide it
# ---- rigid fit
RIGID_PRIOR_M = 1.0  # the placement's own turn / size count like anchors spread over this many metres
RIGID_SCALE = (0.6, 1.6)  # what a rigid fit may make of a piece's size (relative to the placement's)
RIGID_HUBER_M = 5.0  # anchors further than this from the rigid fit count less in it (drift is for the elastic step)
# ---- measurements
ANCHOR_HUBER = 3.0  # an anchor missed by more than this many sigmas pulls no harder (one wrong anchor: bounded bend)
LINK_SIGMA_M = 2.0  # a link longer than the killer can have walked pulls with this sigma (one-sided)
LINK_TOL_M = 3.0  # ... and is reported beyond this many metres over the limit (the ends drift too)
# Visits of one object: the player stands at it, on any side - 2 x GENERATOR_STANDOFF_M (1 m) plus the generator
# itself (~1.5 m) apart at most; beyond that the tether pulls (one-sided, robust: a grouping can be wrong).
TETHER_FREE_M = 3.0
TETHER_SIGMA_M = 1.5
TETHER_HUBER = 2.0
# ---- numerics
SOLVE_HZ = 2.0  # the elastic step runs on the route thinned to this rate (anchor moments are kept exactly)
GN_ITERS = 8
GN_TOL_M = 0.01  # Gauss-Newton stops when no measured point moved more than this (3 iterations on the bench)
# ---- reports
STRAIN_Z = 3.0  # strain 1 = this many sigmas of the error model
STRAIN_WINDOW_S = 20.0  # heading strain: the bend within this window against the random walk over it
CONFLICT_Z = 3.0  # an anchor missed by more than this many sigmas (and CONFLICT_MIN_M) is reported
CONFLICT_MIN_M = 1.5

_DEG = math.pi / 180.0
_J = np.array([[0.0, -1.0], [1.0, 0.0]])  # +90 deg in the map frame (+y down: clockwise on screen)


# ================================================================================================= small helpers
def _rot(a: F64 | float) -> tuple[F64, F64]:
    return np.cos(a), np.sin(a)


def _perp(v: F64) -> F64:
    """J v for (..., 2) vectors."""
    return np.stack([-v[..., 1], v[..., 0]], axis=-1)


def _huber_w(z: float, k: float) -> float:
    return 1.0 if z <= k else k / z


@dataclass
class _Meas:
    """One measurement: sum_c w_c * pos(point_c) = z (2-D), weight 1 / sigma^2 per axis."""

    pts: list[tuple[int, float]]  # (point index, coefficient)
    z: F64
    sigma: float
    huber: float  # in sigmas; 0 = none
    hinge: float = 0.0  # > 0: one-sided - only the part of the vector beyond this length counts
    tag: float = -1.0  # anchor time (for residuals) or -1


@dataclass
class _Piece:
    i0: int
    i1: int
    nodes: I64  # full-sample indices of the thinned route (first = i0, last = i1 - 1)
    base: F64  # (G, 2) base map positions at the nodes
    dt: F64  # (G - 1,) seconds per step
    ds: F64  # (G - 1,) base metres per step


class _Prefix:
    """Prefix sums of w_k, w_k m_k, w_k m_k m_k^T over nodes k <= n, for the few n that are asked (``at``) only: one
    pass over the route (``reduceat`` between the asked nodes), for two weightings at once."""

    def __init__(self, w: F64, v: F64, m: F64, at: I64) -> None:
        cols = np.stack([np.ones(len(m)), m[:, 0], m[:, 1], m[:, 0] ** 2, m[:, 0] * m[:, 1], m[:, 1] ** 2], axis=1)
        both = np.concatenate([w[:, None] * cols, v[:, None] * cols], axis=1)
        self.at = np.unique(at)
        ends = self.at + 1
        starts = np.concatenate([[0], ends[:-1]])
        seg = np.add.reduceat(both, starts, axis=0) if len(starts) else np.zeros((0, 12))
        seg[starts >= ends] = 0.0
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


# ================================================================================================= the solver
def solve_route(inp: RouteInput, edit: RouteEdit, outline: F64 | None = None) -> Solved:
    """The whole route on the map: ``route_edit.solve`` with the full model (module docstring)."""
    n = len(inp.t)
    t = np.asarray(inp.t, np.float64)
    rx, ry = np.asarray(inp.x, np.float64), np.asarray(inp.y, np.float64)
    from . import route_edit as _re  # the tether lane replaces group_objects there

    objects = _re.group_objects(inp, edit) if n else ()
    if n == 0:
        z = np.zeros(0)
        return Solved(z, z.copy(), z.copy(), z.copy(), (), objects, (), {})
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
    anchors = sorted((a_ for a_ in edit.anchors if math.isfinite(a_.t)), key=lambda v: v.t)
    solved_pos: dict[float, tuple[float, float]] = {}  # visit time -> solved map position (earlier pieces)
    visits = {v: g for g in objects for v in g.visits} if objects else {}
    scale_log, scale_w = 0.0, 0.0  # the trial's size from anchored pieces so far (passed forward, never back)
    prev_end: tuple[float, float] | None = None
    prev_turn = edit.psi % 360.0
    for k, (i0, i1) in enumerate(pieces):
        t_lo, t_hi = float(t[i0]), float(t[i1 - 1])
        mine = [a_ for a_ in anchors if t_lo <= a_.t <= t_hi]
        gap = _gap_before(inp.gaps, t, pieces, k)
        pc = _make_piece(t, bx, by, inp.length, edit.scale, i0, i1, [a_.t for a_ in mine], inp.stops)
        prior_scale = math.exp(scale_log / scale_w) if scale_w > 0 else 1.0
        follow = None  # no anchors: start where the piece before ended, as far from it as the recorded route says
        if prev_end is not None:
            j_end = pieces[k - 1][1] - 1
            follow = np.array(prev_end) + (pc.base[0] - (bx[j_end], by[j_end]))
        theta0, s0, c0 = _rigid_init(pc, t, mine, prior_scale, prev_end if k > 0 else None, gap, follow)
        if mine:
            spread = _spread(pc, t, mine)
            if spread > 0.0:
                wgt = spread**2 / (spread**2 + RIGID_PRIOR_M**2)
                scale_log, scale_w = scale_log + wgt * math.log(s0), scale_w + wgt
        tethers = _tethers(objects, visits, solved_pos, t_lo, t_hi)
        sol = _elastic(pc, t, theta0, s0, c0, mine, tethers, prev_end if k > 0 else None, gap, k > 0)
        x[i0:i1], y[i0:i1], dlt, ell = _render(pc, t, rx, ry, a, b, sol)
        turn[i0:i1] = (edit.psi + np.degrees(dlt)) % 360.0
        strain[i0:i1] = _strain(pc, t[i0:i1], dlt, ell, edit.scale)
        # residuals and conflicts
        worst: tuple[float, Anchor, float] | None = None
        for an in mine:
            mx = float(np.interp(an.t, t[i0:i1], x[i0:i1]))
            my = float(np.interp(an.t, t[i0:i1], y[i0:i1]))
            d = math.hypot(mx - an.x, my - an.y)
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
        # the link from the piece before
        if prev_end is not None and gap is not None:
            ax_, ay_ = prev_end
            bx_, by_ = float(x[i0]), float(y[i0])
            d = math.hypot(bx_ - ax_, by_ - ay_)
            ok = d <= gap.limit_m + LINK_TOL_M
            links.append(Link(gap.t0, gap.t1, ax_, ay_, bx_, by_, gap.why, gap.limit_m, ok))
            j0 = pieces[k - 1][1]
            if i0 > j0:
                u = (np.arange(1, i0 - j0 + 1) / (i0 - j0 + 1))
                x[j0:i0], y[j0:i0] = ax_ + u * (bx_ - ax_), ay_ + u * (by_ - ay_)
                turn[j0:i0] = prev_turn
                strain[j0:i0] = d / max(gap.limit_m + LINK_TOL_M, 1e-6)
            if not ok:
                issues.append(
                    Issue(
                        gap.t1, "gap_too_long",
                        f"The killer cannot have carried you this far: {d:.0f} m, at most {gap.limit_m:.0f} m.",
                    )
                )  # fmt: skip
        prev_end = (float(x[i1 - 1]), float(y[i1 - 1]))
        prev_turn = float(turn[i1 - 1])
    # anchors inside a gap: measured against the drawn link
    for an in anchors:
        if an.t not in miss and t[0] <= an.t <= t[-1]:
            miss[an.t] = math.hypot(float(np.interp(an.t, t, x)) - an.x, float(np.interp(an.t, t, y)) - an.y)
    x, y = np.nan_to_num(x), np.nan_to_num(y)
    return Solved(x, y, turn, np.nan_to_num(strain), tuple(links), objects, tuple(issues), miss)


def _conflict_issue(an: Anchor, d: float, count: int) -> Issue:
    if count <= 1:
        text = f"The route cannot reach this point: it misses it by {d:.0f} m."
    else:
        text = f"This point does not fit the others: the route misses it by {d:.0f} m."
    return Issue(an.t, "anchor_conflict", text)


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
    stops: Sequence[tuple],
) -> _Piece:
    span = float(t[i1 - 1] - t[i0])
    stride = max(int(round((i1 - i0 - 1) / max(span * SOLVE_HZ, 1.0))), 1) if i1 - i0 > 1 else 1
    extra = np.array(keep_t + [float(s[0]) for s in stops if t[i0] <= float(s[0]) <= t[i1 - 1]], np.float64)
    j = np.clip(np.searchsorted(t, extra, side="right") - 1, i0, i1 - 1)
    nodes = np.unique(np.concatenate([np.arange(i0, i1, stride), j, np.minimum(j + 1, i1 - 1), [i1 - 1]]).astype(np.int64))
    base = np.stack([bx[nodes], by[nodes]], axis=1)
    dt = np.diff(t[nodes]) if len(nodes) > 1 else np.zeros(0)
    ln = np.asarray(length, np.float64)[nodes] * scale
    ds = np.maximum(np.diff(ln), np.hypot(*np.diff(base, axis=0).T)) if len(nodes) > 1 else np.zeros(0)
    return _Piece(i0, i1, nodes, base, np.maximum(dt, 0.0), ds)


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


def _spread(pc: _Piece, t: F64, mine: list[Anchor]) -> float:
    if len(mine) < 2:
        return 0.0
    p = _base_at(pc, t, [a_.t for a_ in mine])
    return float(np.sqrt(((p - p.mean(0)) ** 2).sum(1).mean()))


def _rigid_init(
    pc: _Piece,
    t: F64,
    mine: list[Anchor],
    prior_scale: float,
    prev_end: tuple[float, float] | None,
    gap: Gap | None,
    follow: F64 | None = None,
) -> tuple[float, float, F64]:
    """(turn rad, size, start position) of the piece relative to the base: the module docstring's step 1."""
    start = pc.base[0]
    if not mine:
        return 0.0, prior_scale, (np.asarray(follow, np.float64) if follow is not None else start.copy())
    p = _base_at(pc, t, [a_.t for a_ in mine]) - start  # route (base) offsets from the piece start
    q = np.array([(a_.x, a_.y) for a_ in mine])
    w0 = np.array([1.0 / max(a_.sigma_m, 0.25) ** 2 for a_ in mine])
    w = w0.copy()
    theta, s = 0.0, prior_scale
    for _ in range(4):  # a little IRLS: anchors far off the rigid fit count less (Huber at RIGID_HUBER_M)
        mp, mq = (w[:, None] * p).sum(0) / w.sum(), (w[:, None] * q).sum(0) / w.sum()
        pa, qb = p - mp, q - mq
        c = float((w * (pa * qb).sum(1)).sum())
        sn = float((w * (pa[:, 0] * qb[:, 1] - pa[:, 1] * qb[:, 0])).sum())
        a2 = float((w * (pa * pa).sum(1)).sum())
        prior = w.sum() * RIGID_PRIOR_M**2
        theta = math.atan2(sn, c + prior * prior_scale)
        s_data = (c * math.cos(theta) + sn * math.sin(theta)) / a2 if a2 > 1e-9 else prior_scale
        s = (a2 * s_data + prior * prior_scale) / (a2 + prior)
        s = float(np.clip(s, RIGID_SCALE[0] * prior_scale, RIGID_SCALE[1] * prior_scale))
        co, si = s * math.cos(theta), s * math.sin(theta)
        fit = np.stack([co * p[:, 0] - si * p[:, 1], si * p[:, 0] + co * p[:, 1]], axis=1)
        c0 = mq - (co * mp[0] - si * mp[1], si * mp[0] + co * mp[1])
        res = np.hypot(*(fit + c0 - q).T)
        w = w0 * np.where(res > RIGID_HUBER_M, RIGID_HUBER_M / np.maximum(res, 1e-9), 1.0)
    c0 = start + c0 - start  # the start position maps to c0 (p was relative to the start)
    if len(mine) == 1 and prev_end is not None and gap is not None:
        theta = _turn_to_link(pc, p[0], q[0], s, np.array(prev_end), gap.limit_m)
        co, si = s * math.cos(theta), s * math.sin(theta)
        c0 = q[0] - np.array([co * p[0, 0] - si * p[0, 1], si * p[0, 0] + co * p[0, 1]])
    return theta, s, np.asarray(c0, np.float64)


def _turn_to_link(pc: _Piece, p: F64, q: F64, s: float, e: F64, limit: float) -> float:
    """One anchor after a gap: the smallest turn about the anchor that brings the piece's start within ``limit`` of
    where the piece before ended (none if it already is; as close as possible if it cannot be)."""
    rr = s * float(np.hypot(*p))  # start <-> anchor
    dd = float(np.hypot(*(e - q)))  # previous end <-> anchor
    if rr < 1e-6 or dd < 1e-6:
        return 0.0
    start_dir = math.atan2(-p[1], -p[0])  # anchor -> start, before turning
    want = math.atan2(e[1] - q[1], e[0] - q[0])  # anchor -> previous end
    phi = math.remainder(start_dir - want, 2 * math.pi)  # current angle between them
    cos_max = (rr * rr + dd * dd - limit * limit) / (2 * rr * dd)
    if cos_max <= -1.0:
        return 0.0  # any turn is within the limit
    phi_max = math.acos(min(cos_max, 1.0))
    if abs(phi) <= phi_max:
        return 0.0
    return -(phi - math.copysign(phi_max, phi))


def _tethers(
    objects: Sequence[ObjectGroup], visits: dict[float, ObjectGroup], solved: dict[float, tuple[float, float]],
    t_lo: float, t_hi: float,
) -> list[tuple[float, float | None, tuple[float, float] | None]]:
    """(visit time here, earlier visit time in this piece or None, fixed position of a visit in an earlier piece)."""
    out: list[tuple[float, float | None, tuple[float, float] | None]] = []
    for g in objects:
        here = [v for v in g.visits if t_lo <= v <= t_hi]
        if not here:
            continue
        before = [solved[v] for v in g.visits if v < t_lo and v in solved]
        if before:
            out.append((here[0], None, before[-1]))
        out += [(b_, a_, None) for a_, b_ in zip(here, here[1:], strict=False)]
    return out


@dataclass
class _Sol:
    theta0: float
    s0: float
    dd: F64  # (G - 1,) heading increments (rad), applied from step k on
    dl: F64  # (G - 1,) log-length increments
    c: F64  # (2,) start position


def _shape(pc: _Piece, sol: _Sol) -> tuple[F64, F64, F64]:
    """Node positions (G, 2), heading (G - 1,) and log length (G - 1,) per step under ``sol``."""
    dlt = sol.theta0 + np.cumsum(sol.dd)
    ell = math.log(sol.s0) + np.cumsum(sol.dl)
    st = np.diff(pc.base, axis=0)
    co, si = np.cos(dlt), np.sin(dlt)
    e = np.exp(ell)
    steps = np.stack([e * (co * st[:, 0] - si * st[:, 1]), e * (si * st[:, 0] + co * st[:, 1])], axis=1)
    m = np.vstack([sol.c[None, :], sol.c[None, :] + np.cumsum(steps, axis=0)])
    return m, dlt, ell


def _elastic(
    pc: _Piece,
    t: F64,
    theta0: float,
    s0: float,
    c0: F64,
    mine: list[Anchor],
    tethers: list[tuple[float, float | None, tuple[float, float] | None]],
    prev_end: tuple[float, float] | None,
    gap: Gap | None,
    lost: bool,
) -> _Sol:
    g_n = len(pc.base)
    sol = _Sol(theta0, s0, np.zeros(max(g_n - 1, 0)), np.zeros(max(g_n - 1, 0)), c0.copy())
    if g_n < 2:
        if mine:  # one sample: it simply goes where its anchors say
            w = np.array([1.0 / a_.sigma_m**2 for a_ in mine])
            sol.c = (w[:, None] * np.array([(a_.x, a_.y) for a_ in mine])).sum(0) / w.sum()
        return sol
    # point functionals and measurements
    pts: list[float] = []  # point functionals: trial seconds
    meas: list[_Meas] = []

    def pt(tv: float) -> int:
        pts.append(tv)
        return len(pts) - 1

    for an in mine:
        meas.append(_Meas([(pt(an.t), 1.0)], np.array([an.x, an.y]), max(an.sigma_m, 0.25), ANCHOR_HUBER, tag=an.t))
    for tb, ta, fixed in tethers:
        if fixed is not None:
            meas.append(_Meas([(pt(tb), 1.0)], np.array(fixed, np.float64), TETHER_SIGMA_M, TETHER_HUBER, TETHER_FREE_M))
        elif ta is not None:
            meas.append(_Meas([(pt(tb), 1.0), (pt(ta), -1.0)], np.zeros(2), TETHER_SIGMA_M, TETHER_HUBER, TETHER_FREE_M))
    if prev_end is not None and gap is not None:
        meas.append(_Meas([(pt(float(t[pc.nodes[0]])), 1.0)], np.array(prev_end, np.float64), LINK_SIGMA_M, 0.0,
                          max(gap.limit_m, 0.0)))  # fmt: skip
    if not meas:
        return sol
    jp, fp = _points(pc, t, pts)
    # prior variances per step
    q = HEADING_WALK_DEG2_PER_S * _DEG**2 * pc.dt
    q[0] += (LOST_TURN_SIGMA_DEG if lost else FIRST_TURN_SIGMA_DEG) ** 2 * _DEG**2
    rr = LENGTH_WALK_PER_M * pc.ds
    rr[0] += PIECE_SCALE_SIGMA**2
    sc2 = TRANSLATE_SIGMA_M**2
    n_m = len(meas)
    lmat = np.zeros((2 * n_m, 2 * len(pts)))  # measurement rows <- point columns (2 x 2 identity blocks)
    for i, ms in enumerate(meas):
        for pi, cf in ms.pts:
            lmat[2 * i, 2 * pi] += cf
            lmat[2 * i + 1, 2 * pi + 1] += cf
    z2 = np.array([ms.z for ms in meas], np.float64).reshape(n_m, 2)
    sig = np.array([ms.sigma for ms in meas])
    huber = np.array([ms.huber for ms in meas])
    hinge = np.array([ms.hinge for ms in meas])
    ii, jj = (v.ravel() for v in np.meshgrid(np.arange(len(pts)), np.arange(len(pts)), indexing="ij"))
    last: F64 | None = None
    for _ in range(GN_ITERS):
        m, _dlt, _ell = _shape(pc, sol)
        st = np.diff(m, axis=0)
        mp = m[jp] + fp[:, None] * st[jp]  # current point positions
        if last is not None and float(np.abs(mp - last).max()) < GN_TOL_M:
            break
        last = mp
        # the linear prediction at the prior mean: h(x) + G (xbar - x), per point
        d0, d1 = np.cumsum(sol.dd), np.cumsum(sol.dd[:, None] * m[:-1], axis=0)
        l0, l1 = np.cumsum(sol.dl), np.cumsum(sol.dl[:, None] * m[:-1], axis=0)
        g_dd = _perp(mp * d0[jp][:, None] - d1[jp])  # G_delta x_cur
        g_dl = mp * l0[jp][:, None] - l1[jp]  # G_ell x_cur
        pred = mp - g_dd - g_dl + (c0 - sol.c)[None, :]
        # kernel between points: J Mq J^T + Mr + sc2 I
        pre = _Prefix(q, rr, m[:-1], jp)
        nn = np.minimum(jp[ii], jp[jj])
        mq_ = pre.pair(nn, mp[ii], mp[jj], 0)
        mr_ = pre.pair(nn, mp[ii], mp[jj], 1)
        kq = np.stack([np.stack([mq_[:, 1, 1], -mq_[:, 1, 0]], -1), np.stack([-mq_[:, 0, 1], mq_[:, 0, 0]], -1)], -2)
        kk = (kq + mr_ + sc2 * np.eye(2)[None]).reshape(len(pts), len(pts), 2, 2)
        kpts = kk.transpose(0, 2, 1, 3).reshape(2 * len(pts), 2 * len(pts))
        kmat = lmat @ kpts @ lmat.T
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
        winv = np.repeat(np.where(active, sig**2 / np.maximum(w, 1e-9), 1e12), 2)
        try:
            mu = np.linalg.solve(kmat + np.diag(winv), z - zhat)
        except np.linalg.LinAlgError:
            break
        nu = (lmat.T @ mu).reshape(len(pts), 2)  # dual per point
        # back to increments: dd_k = q_k sum_{p: j_p >= k} nu_p^T J (m_p - m_k); dl_k = r_k sum nu_p^T (m_p - m_k)
        g_n1 = g_n - 1
        a_s = np.bincount(jp, (nu * _perp(mp)).sum(1), g_n1)  # nu^T J m_p
        b_s = np.stack([np.bincount(jp, nu[:, 0], g_n1), np.bincount(jp, nu[:, 1], g_n1)], axis=1)
        c_s = np.bincount(jp, (nu * mp).sum(1), g_n1)
        a_s, c_s = np.cumsum(a_s[::-1])[::-1], np.cumsum(c_s[::-1])[::-1]
        b_s = np.cumsum(b_s[::-1], axis=0)[::-1]
        mk = m[:-1]
        new_dd = q * (a_s - (b_s * _perp(mk)).sum(1))
        new_dl = rr * (c_s - (b_s * mk).sum(1))
        new_c = c0 + sc2 * nu.sum(0)
        sol = _Sol(theta0, s0, new_dd, new_dl, new_c)
    return sol


def _render(pc: _Piece, t: F64, rx: F64, ry: F64, a: float, b: float, sol: _Sol) -> tuple[F64, F64, F64, F64]:
    """Every sample of the piece under ``sol`` (heading / length constant along each thinned step: exact at nodes).
    Also the heading correction and log length per sample (of the step that starts there)."""
    i0, i1 = pc.i0, pc.i1
    nn = i1 - i0
    if len(pc.nodes) < 2:
        return np.full(nn, sol.c[0]), np.full(nn, sol.c[1]), np.full(nn, sol.theta0), np.full(nn, math.log(sol.s0))
    dlt = sol.theta0 + np.cumsum(sol.dd)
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


def _strain(pc: _Piece, t: F64, dlt: F64, ell: F64, edit_scale: float) -> F64:
    """Per sample: the heading bend within ``STRAIN_WINDOW_S`` against the heading walk over it, and the size against
    the trial's speed scale (both in STRAIN_Z sigmas); the larger counts. Measured at the thinned nodes."""
    if len(t) == 0:
        return np.zeros(0)
    tn = t[pc.nodes - pc.i0]
    dn = dlt[pc.nodes - pc.i0]
    half = 0.5 * STRAIN_WINDOW_S
    lo = np.searchsorted(tn, tn - half, side="left")
    hi = np.clip(np.searchsorted(tn, tn + half, side="right") - 1, 0, len(tn) - 1)
    span = np.maximum(tn[hi] - tn[lo], STRAIN_WINDOW_S)
    s_head = np.abs(dn[hi] - dn[lo]) / (STRAIN_Z * np.sqrt(HEADING_WALK_DEG2_PER_S * _DEG**2 * span))
    step = np.repeat(np.arange(len(tn) - 1), np.diff(pc.nodes)) if len(tn) > 1 else np.zeros(0, np.int64)
    s_h = s_head[np.append(step, len(tn) - 1)]
    total = ell + math.log(max(edit_scale, 1e-6))
    return np.maximum(s_h, np.abs(total) / (STRAIN_Z * SPEED_SCALE_SIGMA))

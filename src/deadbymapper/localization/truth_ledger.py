"""The truth ledger (M17 lane ``truth``, outlook.md proposal 2): real errors in metres from the player's own keyframes.

A trial the player pinned with many points of their own (``Anchor.source == "player"``) is, for the first time, a place
and a heading known along a whole real route. The ledger hides points and asks the solver (``route_solve``) to find
them from the rest:

* ``leave_one_out``: each GROUP of the player's points in turn (points closer than ``DUP_S`` in time are one group: the
  page made several of them < 1 s apart, hiding one while its twin stays would score nothing), solved from the others;
  the error at the hidden point in metres.
* ``keep_k``: per piece only ``k`` groups kept (random, ``reps`` draws), the error over all the others.
* Controls that know nothing: the hidden point compared with the solved route at a RANDOM time of its piece
  (``random_time_errors``), and the solve of ANOTHER trial's route with this trial's points (``swap_route``).

Hidden times also leave the player's joins (a join to a pinned visit would hand the hidden point its answer).

Caveat that every report states: the owner placed these points on a page that SHOWED the program's route, so part of
any agreement may come from that suggestion (outlook.md 4.2: only ``blind`` points may score the program).

``scales``: what the points say about the dead reckoning itself - the length scale (map chord / route chord) and the
turn (map chord direction minus route chord direction) between consecutive groups of one piece, the heading drift per
minute, and a turn scale k from the change of that turn against the counted turn between the chords.

Pure numpy, no I/O; the tool is ``tools/truth_ledger.py``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from .route_edit import Anchor, RouteEdit, RouteInput
from .route_solve import solve_route

F64 = NDArray[np.float64]

DUP_S = 1.5  # player's points closer than this in time are one group (hidden together, counted once)
CHORD_MIN_M = 8.0  # a pair of groups whose route chord is shorter than this says nothing about length or turn
SIM_PROMISE_M = {1: 16.0, 2: 5.5, 3: 4.0, 5: 2.4}  # outlook / solver bench: whole-route median with k keyframes (READ)


@dataclass(frozen=True, slots=True)
class Hidden:
    t: float  # time of the group's first point
    kind: str
    piece: int  # -1: inside a gap
    err_m: float  # solved position at the hidden time vs the player's point
    left_in_piece: int  # groups of the player still pinned on that piece


def player_groups(anchors: Sequence[Anchor], dup_s: float = DUP_S) -> list[list[Anchor]]:
    """The player's points in time order, near-duplicates (< ``dup_s`` apart) grouped."""
    mine = sorted((a for a in anchors if a.source == "player"), key=lambda a: a.t)
    out: list[list[Anchor]] = []
    for a in mine:
        if out and a.t - out[-1][-1].t < dup_s:
            out[-1].append(a)
        else:
            out.append([a])
    return out


def piece_of(inp: RouteInput, tv: float) -> int:
    t = inp.t
    for k, (i0, i1) in enumerate(inp.pieces):
        if t[i0] - 1e-6 <= tv <= t[i1 - 1] + 1e-6:
            return k
    return -1


def edit_without(edit: RouteEdit, groups: Sequence[Sequence[Anchor]], keep: Sequence[int]) -> RouteEdit:
    """The edit with only the player's groups ``keep`` (other sources dropped: holds and drafts lie where the PROGRAM
    drew the route), and hidden times taken out of the joins."""
    kept = [a for i in keep for a in groups[i]]
    hidden = {round(a.t, 2) for i, g in enumerate(groups) if i not in set(keep) for a in g}
    joins = tuple(j2 for j in edit.joins if len(j2 := tuple(v for v in j if round(v, 2) not in hidden)) >= 2)
    return replace(edit, anchors=tuple(sorted(kept, key=lambda a: a.t)), joins=joins)


def _err(sol_x: F64, sol_y: F64, t: F64, g: Sequence[Anchor]) -> float:
    return float(np.mean([math.hypot(float(np.interp(a.t, t, sol_x)) - a.x, float(np.interp(a.t, t, sol_y)) - a.y)
                          for a in g]))  # fmt: skip


def leave_one_out(inp: RouteInput, edit: RouteEdit, *, law: str | None = None) -> list[Hidden]:
    groups = player_groups(edit.anchors)
    pcs = [piece_of(inp, g[0].t) for g in groups]
    out = []
    for h, g in enumerate(groups):
        keep = [i for i in range(len(groups)) if i != h]
        sol = solve_route(inp, edit_without(edit, groups, keep), law=law)
        left = sum(1 for i in keep if pcs[i] == pcs[h])
        out.append(Hidden(g[0].t, g[0].kind, pcs[h], _err(sol.x, sol.y, inp.t, g), left))
    return out


def keep_k(inp: RouteInput, edit: RouteEdit, k: int, *, reps: int = 8, seed: int = 0) -> list[float]:
    """Per piece keep ``k`` random groups (all when it has <= k), error at every hidden group (all draws pooled)."""
    groups = player_groups(edit.anchors)
    pcs = [piece_of(inp, g[0].t) for g in groups]
    rng = np.random.default_rng(seed)
    errs: list[float] = []
    for _ in range(reps):
        keep: list[int] = []
        for p in sorted(set(pcs)):
            idx = [i for i in range(len(groups)) if pcs[i] == p]
            keep += idx if len(idx) <= k else [int(v) for v in rng.choice(idx, size=k, replace=False)]
        hidden = [i for i in range(len(groups)) if i not in set(keep)]
        if not hidden:
            continue
        sol = solve_route(inp, edit_without(edit, groups, keep))
        errs += [_err(sol.x, sol.y, inp.t, groups[i]) for i in hidden]
    return errs


def random_time_errors(inp: RouteInput, edit: RouteEdit, *, reps: int = 4, seed: int = 1) -> list[float]:
    """CONTROL: the leave-one-out solve, but the hidden point compared with the route at a random time of its piece."""
    groups = player_groups(edit.anchors)
    rng = np.random.default_rng(seed)
    out = []
    for h, g in enumerate(groups):
        p = piece_of(inp, g[0].t)
        if p < 0:
            continue
        i0, i1 = inp.pieces[p]
        sol = solve_route(inp, edit_without(edit, groups, [i for i in range(len(groups)) if i != h]))
        for _ in range(reps):
            j = int(rng.integers(i0, i1))
            out.append(math.hypot(float(sol.x[j]) - g[0].x, float(sol.y[j]) - g[0].y))
    return out


def swap_route(inp_other: RouteInput, edit: RouteEdit, t_end_own: float) -> list[float]:
    """CONTROL: another trial's route with this trial's points (times stretched to its length), leave-one-out."""
    f = float(inp_other.t[-1] - inp_other.t[0]) / max(t_end_own, 1e-6)
    moved = tuple(replace(a, t=float(inp_other.t[0]) + a.t * f) for a in edit.anchors)
    sw = replace(edit, anchors=moved, joins=tuple(tuple(float(inp_other.t[0]) + v * f for v in j) for j in edit.joins))
    return [h.err_m for h in leave_one_out(inp_other, sw)]


# ----------------------------------------------------------------------------------------------- dead-reckoning truth
@dataclass(frozen=True, slots=True)
class Chord:
    piece: int
    t0: float
    t1: float
    route_m: float
    map_m: float
    turn_deg: float  # map chord direction - route chord direction (clockwise, wrapped to +-180)
    counted_deg: float  # counted heading at the chord's middle (route frame, signed cumulative), nan if unknown


def chords(inp: RouteInput, edit: RouteEdit, min_m: float = CHORD_MIN_M) -> list[Chord]:
    """Consecutive group pairs of one piece: route chord against map chord (group means)."""
    groups = player_groups(edit.anchors)
    out = []
    for g0, g1 in itertools.pairwise(groups):
        p = piece_of(inp, g0[0].t)
        if p < 0 or p != piece_of(inp, g1[-1].t):
            continue
        ta, tb = float(np.mean([a.t for a in g0])), float(np.mean([a.t for a in g1]))
        ra = np.array([np.interp(ta, inp.t, inp.x), np.interp(ta, inp.t, inp.y)])
        rb = np.array([np.interp(tb, inp.t, inp.x), np.interp(tb, inp.t, inp.y)])
        ma = np.array([np.mean([a.x for a in g0]), np.mean([a.y for a in g0])])
        mb = np.array([np.mean([a.x for a in g1]), np.mean([a.y for a in g1])])
        dr, dm = rb - ra, mb - ma
        lr, lm = float(np.hypot(*dr)), float(np.hypot(*dm))
        if lr < min_m or lm < min_m:
            continue
        turn = math.degrees(math.atan2(dm[1], dm[0]) - math.atan2(dr[1], dr[0]))
        turn = (turn + 180.0) % 360.0 - 180.0
        yaw = float(np.interp(0.5 * (ta + tb), inp.t, inp.yaw)) if inp.yaw is not None else float("nan")
        out.append(Chord(p, ta, tb, lr, lm, turn, yaw))
    return out


def unwrap_turns(cs: Sequence[Chord]) -> F64:
    """The chords' turns unwrapped along time within each piece (a piece's turn changes slowly)."""
    out = np.array([c.turn_deg for c in cs], float)
    for k in range(1, len(cs)):
        if cs[k].piece == cs[k - 1].piece:
            d = (out[k] - out[k - 1] + 180.0) % 360.0 - 180.0
            out[k] = out[k - 1] + d
    return out


@dataclass(frozen=True, slots=True)
class Scales:
    n_chords: int
    length_scale: float  # median map / (scale x route) chord length over chords >= LONG_CHORD_M (1 = right; < 1: long)
    length_n: int
    turn_spread_deg: float  # robust spread (1.4826 MAD) of the chords' turn around their piece's median
    turn_slope_deg_per_min: float  # largest |slope| of a line fitted to turn vs time within a piece (>= 3 chords)
    turn_scale_k: float  # within-piece least squares turn = a_piece + k * counted heading; nan without counts
    k_n: int


LONG_CHORD_M = 20.0  # length: only chords this long (a 2 m pin on an 8 m chord biases the ratio upwards)


def scales(inp: RouteInput, edit: RouteEdit, min_m: float = CHORD_MIN_M) -> Scales:
    """What the player's points say about dead reckoning, from chords between consecutive groups of one piece. A pin
    error of ~2 m makes a turn on a 15 m chord good to ~10 deg: spread and slope include that noise (upper bounds)."""
    cs = chords(inp, edit, min_m)
    nan = float("nan")
    if not cs:
        return Scales(0, nan, 0, nan, nan, nan, 0)
    long = [c.map_m / (edit.scale * c.route_m) for c in cs if c.route_m >= LONG_CHORD_M]
    turns = unwrap_turns(cs)
    pcs = np.array([c.piece for c in cs])
    resid, slopes, xs, ys = [], [], [], []
    for p in sorted(set(pcs.tolist())):
        sel = pcs == p
        tv = turns[sel]
        resid += (tv - np.median(tv)).tolist()
        tm = np.array([0.5 * (c.t0 + c.t1) / 60.0 for c in np.array(cs, dtype=object)[sel]])
        if sel.sum() >= 3 and np.ptp(tm) > 0:
            slopes.append(abs(float(np.polyfit(tm, tv, 1)[0])))
        cy = np.array([c.counted_deg for c in np.array(cs, dtype=object)[sel]], float)
        if sel.sum() >= 3 and np.isfinite(cy).all() and np.ptp(cy) > 0:
            xs += (cy - cy.mean()).tolist()
            ys += (tv - tv.mean()).tolist()
    xa, ya = np.array(xs), np.array(ys)
    k = float(np.sum(xa * ya) / np.sum(xa * xa)) if len(xa) and float(np.sum(xa * xa)) > 0 else nan
    spread = float(1.4826 * np.median(np.abs(resid))) if resid else nan
    return Scales(len(cs), float(np.median(long)) if long else nan, len(long), spread,
                  max(slopes) if slopes else nan, k, len(xa))  # fmt: skip


@dataclass(frozen=True, slots=True)
class GapJump:
    t0: float
    t1: float
    why: str
    move_m: float  # where the solved route (all of the player's points) puts the player after the gap vs before
    limit_m: float
    turn_jump_deg: float  # solved map-minus-recorded turn after the gap minus before it (the heading lost)
    pinned_both: bool  # both pieces carry >= 2 groups (otherwise the jump is mostly the solver's prior)


def gap_jumps(inp: RouteInput, edit: RouteEdit) -> list[GapJump]:
    groups = player_groups(edit.anchors)
    sol = solve_route(inp, edit_without(edit, groups, list(range(len(groups)))))
    pcs = [piece_of(inp, g[0].t) for g in groups]
    out = []
    for g in inp.gaps:
        a = int(np.searchsorted(inp.t, g.t0, side="right")) - 1
        b = int(np.searchsorted(inp.t, g.t1, side="left"))
        if a < 0 or b >= len(inp.t):
            continue
        pa, pb = piece_of(inp, float(inp.t[a])), piece_of(inp, float(inp.t[b]))
        both = pa >= 0 and pb >= 0 and pcs.count(pa) >= 2 and pcs.count(pb) >= 2
        tj = (float(sol.turn[b]) - float(sol.turn[a]) + 180.0) % 360.0 - 180.0
        out.append(GapJump(g.t0, g.t1, g.why, math.hypot(float(sol.x[b] - sol.x[a]), float(sol.y[b] - sol.y[a])),
                           g.limit_m, tj, both))  # fmt: skip
    return out


def distance_to_outline(x: float, y: float, poly: F64) -> float:
    """Distance (m) from a point to a closed polygon's edges."""
    p = np.asarray(poly, float)
    a, b = p, np.roll(p, -1, axis=0)
    ab = b - a
    tt = np.clip(((x - a[:, 0]) * ab[:, 0] + (y - a[:, 1]) * ab[:, 1]) / np.maximum((ab**2).sum(1), 1e-12), 0.0, 1.0)
    return float(np.min(np.hypot(a[:, 0] + tt * ab[:, 0] - x, a[:, 1] + tt * ab[:, 1] - y)))


def summary(errs: Sequence[float]) -> dict[str, float]:
    if not len(errs):
        return {"n": 0, "median": float("nan"), "p90": float("nan")}
    v = np.asarray(errs, float)
    return {"n": len(v), "median": float(np.median(v)), "p90": float(np.percentile(v, 90))}

"""Whole-trial batch alignment: where did a FINISHED route sit on the map?

Online, the start-pose grid (global_match.py) only knows the route so far. After the trial the whole
route is known, which constrains the pose far more - and the route can be scored at several turn
scales ``k`` (the remaining mouse-calibration error) so the shape itself is corrected too.

Forward-backward smoothing over the re-anchored grid:
  * anchors every ``REANCHOR_M`` of route (and on both sides of every carry by the killer, where the
    route frame breaks by an unknown displacement up to carry speed x duration);
  * forward pass  f_j(P_j) = p(pose of anchor j | route before j)     (snapshots kept);
  * reverse pass  b_j(P_j) = p(route from j on | pose of anchor j)    (the same grid run backwards);
  * smoothed      s_j = f_j * b_j: the pose of every anchor given the WHOLE route. Interaction stops
    take their map position from the nearest anchor (drift over <= 20 m instead of the whole route).
  * the start pose (what the placement UI pre-positions) is s_0 = b_0.
Turn scale: the forward pass of each candidate ``k`` yields the route's marginal likelihood; the best
``k`` (times a prior from the learned calibration) is smoothed. Cost: (number of k + 2) passes of
~1 ms per 2 m of route on a 96 x 144 m map - seconds per trial, only between trials (checkpointed).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .exit_tail import exit_index
from .global_match import REANCHOR_M, Mode, StartPoseGrid
from .occupancy import Occupancy
from .path_matcher import LandmarkSet
from .track import Route

F64 = NDArray[np.float64]

STEP_M = 2.0
MODE_RADIUS_M = 6.0
K_PRIOR_FLOOR = 0.03  # the turn-scale prior is never narrower than 3 % (one-trial calibrations are unsettled)
K_SPAN_SIGMAS = 2.0  # candidate turn scales cover +-2 prior sigma ...
K_MAX_SPAN = 0.25  # ... but never beyond +-25 %
K_STEP_MIN = 0.02
# Round 6: across a heading break (``Route.breaks``: the camera was the killer's / the hook's) the route's
# heading offset keeps this share of its belief; the rest is uniform. 0 = a FREE rotation joins the pieces
# (the owner's Thompson House trial: downed, carried and hooked 340-396 s; the camera after the hook faces
# wherever the killer left it). Position is kept, widened by the break's own radius (motion inside it).
BREAK_PSI_KEEP = 0.0
BREAK_PSI_SIGMA_DEG = 30.0  # (only used when BREAK_PSI_KEEP > 0)


@dataclass
class StopFix:
    index: int  # sample index of the stop in the route
    kind: str
    x: float  # map frame (m)
    y: float
    mass: float  # smoothed posterior mass of the mode the position comes from (0..1)


@dataclass
class TrialAlignment:
    x0: float  # map = (x0, y0) + R(psi) @ route_point   (route integrated at deg/count x k)
    y0: float
    psi: float
    conf: float  # mass of the best start mode, times the share of the turn-scale posterior behind it
    k: float
    k_sigma: float
    modes: list[Mode]  # start-pose modes (current position = the route origin)
    stops: list[StopFix] = field(default_factory=list)
    k_evidence: list[tuple[float, float]] = field(default_factory=list)  # (k, log marginal likelihood)
    n_points: int = 0
    start_logp: F64 | None = None  # (H, P) smoothed start-pose log posterior on the grid geometry


Checkpoint = Callable[[], None]
# A per-hypothesis log-likelihood at a route sample: (sample index, fn(grid, rel point, heading offset) -> (H, P)
# log array[, weight]) - e.g. outline.OutlineFields.gate_here_grid at an exit-gate stop (round 5).
FieldFn = Callable[[StartPoseGrid, tuple[float, float], float], NDArray[np.floating]]
Fields = list[tuple[int, FieldFn] | tuple[int, FieldFn, float]]


def anchor_plan(route: Route, reanchor_m: float = REANCHOR_M) -> tuple[list[int], dict[int, float], dict[int, float]]:
    """Anchor sample indices, plus carry diffusion radii keyed by the carry's end index (forward pass)
    and by its start index (reverse pass)."""
    n = len(route.length)
    anchors = {0, n - 1}
    fwd: dict[int, float] = {}
    rev: dict[int, float] = {}
    for c in route.carries:
        i0, i1 = min(c.i0, n - 1), min(c.i1, n - 1)
        if i1 <= i0:
            continue
        anchors |= {i0, i1}
        r = c.radius_m()
        fwd[i1] = fwd.get(i1, 0.0) + r
        rev[i0] = rev.get(i0, 0.0) + r
    for b in route.breaks:
        i0, i1 = min(b.i0, n - 1), min(b.i1, n - 1)
        if i1 > i0:
            anchors |= {i0, i1}
    nxt = reanchor_m
    for i in range(n):
        if route.length[i] >= nxt:
            anchors.add(i)
            nxt = route.length[i] + reanchor_m
    return sorted(anchors), fwd, rev


def break_plan(route: Route) -> tuple[dict[int, float], dict[int, float]]:
    """Heading breaks keyed by their end index (forward pass) and start index (reverse pass) -> extra
    position radius (motion inside the break)."""
    n = len(route.length)
    fwd: dict[int, float] = {}
    rev: dict[int, float] = {}
    for b in route.breaks:
        i0, i1 = min(b.i0, n - 1), min(b.i1, n - 1)
        if i1 > i0:
            fwd[i1] = fwd.get(i1, 0.0) + b.radius_m
            rev[i0] = rev.get(i0, 0.0) + b.radius_m
    return fwd, rev


def _break(g: StartPoseGrid, radius_m: float) -> None:
    """The transition across a heading break (symmetric: used forward at its end, reverse at its start)."""
    if radius_m > 0.0:
        g.diffuse(radius_m)
    g.lose_heading(keep=BREAK_PSI_KEEP, sigma_deg=BREAK_PSI_SIGMA_DEG)


def _grid(occ: Occupancy, outside: NDArray[np.float32] | None) -> StartPoseGrid:
    g = StartPoseGrid(occ, outside=outside)
    g.track_evidence = True
    return g


def _stops_by_index(stops: list[tuple[int, LandmarkSet]] | None) -> dict[int, list[LandmarkSet]]:
    out: dict[int, list[LandmarkSet]] = {}
    for i, lm in stops or []:
        out.setdefault(int(i), []).append(lm)
    return out


def _fields_by_index(fields: Fields | None) -> dict[int, list[tuple[FieldFn, float]]]:
    out: dict[int, list[tuple[FieldFn, float]]] = {}
    for item in fields or []:
        i, fn = int(item[0]), item[1]
        w = float(item[2]) if len(item) > 2 else 1.0  # type: ignore[misc]
        out.setdefault(i, []).append((fn, w))
    return out


def _apply_fields(g: StartPoseGrid, rel: tuple[float, float], fns: list[tuple[FieldFn, float]]) -> None:
    for fn, w in fns:
        g.apply_loglik(w * np.asarray(fn(g, rel, 0.0), dtype=np.float32))


def forward_pass(
    occ: Occupancy,
    outside: NDArray[np.float32] | None,
    route: Route,
    *,
    landmarks: list[tuple[int, LandmarkSet]] | None = None,
    p_unknown: float | None = None,
    snapshots: bool = False,
    checkpoint: Checkpoint | None = None,
    fields: Fields | None = None,
    exit_t: float | None = None,
) -> tuple[StartPoseGrid, dict[int, NDArray[np.float32]]]:
    """``exit_t``: the trial time from which the player could escape (``exit_tail.exit_from_t``): the route's
    trailing ``EXIT_TAIL_M`` after it may lie past the outer wall."""
    xy = np.stack([route.x, route.y], axis=1)
    ei = exit_index(route.t_s, route.length, exit_t)
    anchors, carry_fwd, _ = anchor_plan(route)
    brk_fwd, _ = break_plan(route)
    anchor_set = set(anchors[1:])
    lms = _stops_by_index(landmarks)
    fls = _fields_by_index(fields)
    g = _grid(occ, outside)
    g.anchor_rel = (float(xy[0, 0]), float(xy[0, 1]))
    g.anchor_len = 0.0
    snaps: dict[int, NDArray[np.float32]] = {}
    area = occ.free_area_m2
    nxt = 0.0
    for i in range(len(xy)):
        L = float(route.length[i])
        if nxt <= L:
            g.add_point((float(xy[i, 0]), float(xy[i, 1])), L, exit_ok=i >= ei)
            nxt = L + STEP_M
            if checkpoint is not None and g.n_points % 25 == 0:
                checkpoint()
        for lm in lms.get(i, ()):
            g.add_landmark((float(xy[i, 0]), float(xy[i, 1])), L, lm, p_unknown=p_unknown, area_m2=area)
        if i in fls:
            _apply_fields(g, (float(xy[i, 0]), float(xy[i, 1])), fls[i])
        if i == 0 and snapshots:
            # the start's forward snapshot holds what happened AT the first sample (the reverse pass adds
            # those terms only after its own read-out at the start, like at every other anchor)
            snaps[0] = g.logp.astype(np.float32)
        if i in anchor_set:
            g.reanchor((float(xy[i, 0]), float(xy[i, 1])), L)
            if i in carry_fwd:
                g.diffuse(carry_fwd[i])
            if i in brk_fwd:
                _break(g, brk_fwd[i])
            if snapshots:
                snaps[i] = g.logp.astype(np.float32)
    return g, snaps


def view(template: StartPoseGrid, logp: F64, anchor: tuple[float, float]) -> StartPoseGrid:
    """A grid object sharing ``template``'s geometry with another posterior (read-outs only)."""
    v = StartPoseGrid.__new__(StartPoseGrid)
    v.__dict__.update(template.__dict__)
    v.logp = logp
    v.anchor_rel = anchor
    return v


def _modes_of(template: StartPoseGrid, logp: F64, anchor: tuple[float, float], at: tuple[float, float]) -> list[Mode]:
    return view(template, logp, anchor).modes(at, n=4, radius_m=MODE_RADIUS_M)


def smoothed_anchors(
    occ: Occupancy,
    outside: NDArray[np.float32] | None,
    route: Route,
    *,
    landmarks: list[tuple[int, LandmarkSet]] | None = None,
    p_unknown: float | None = None,
    checkpoint: Checkpoint | None = None,
    fields: Fields | None = None,
    exit_t: float | None = None,
) -> tuple[dict[int, F64], StartPoseGrid, list[int]]:
    """Forward + reverse pass: the smoothed log posterior of every anchor's pose (anchor = the route
    point at that sample index; ``view(grid, s[a], route point a)`` reads it), the grid (geometry) and the
    sorted anchor indices. Across a heading break the pose of the later anchors is NOT tied to the start's
    rotation: read their families there, not through the start (round 6)."""
    xy = np.stack([route.x, route.y], axis=1)
    n = len(xy)
    anchors, _, carry_rev = anchor_plan(route)
    _, brk_rev = break_plan(route)
    _, fsnaps = forward_pass(
        occ, outside, route, landmarks=landmarks, p_unknown=p_unknown, snapshots=True, checkpoint=checkpoint,
        fields=fields, exit_t=exit_t,
    )  # fmt: skip
    ei = exit_index(route.t_s, route.length, exit_t)
    total = float(route.length[-1])
    rev_len = total - route.length
    lms = _stops_by_index(landmarks)
    fls = _fields_by_index(fields)
    area = occ.free_area_m2
    g = _grid(occ, outside)
    g.anchor_rel = (float(xy[-1, 0]), float(xy[-1, 1]))
    g.anchor_len = 0.0
    smoothed: dict[int, F64] = {}
    anchor_set = set(anchors[:-1])
    nxt = 0.0
    for i in range(n - 1, -1, -1):
        L = float(rev_len[i])
        if i in anchor_set:
            g.reanchor((float(xy[i, 0]), float(xy[i, 1])), L)
            if i in carry_rev:
                g.diffuse(carry_rev[i])
            if i in brk_rev:
                _break(g, brk_rev[i])
            s = g.logp + fsnaps[i]
            smoothed[i] = s - float(np.max(s))
        if nxt <= L:
            g.add_point((float(xy[i, 0]), float(xy[i, 1])), L, exit_ok=i >= ei)
            nxt = L + STEP_M
            if checkpoint is not None and g.n_points % 25 == 0:
                checkpoint()
        for lm in lms.get(i, ()):
            g.add_landmark((float(xy[i, 0]), float(xy[i, 1])), L, lm, p_unknown=p_unknown, area_m2=area)
        if i in fls:
            _apply_fields(g, (float(xy[i, 0]), float(xy[i, 1])), fls[i])
    # the last anchor (route end) is never reanchored to in reverse: its smoothed posterior is f alone
    smoothed[n - 1] = fsnaps[n - 1].astype(np.float64)
    return smoothed, g, anchors


def smooth(
    occ: Occupancy,
    outside: NDArray[np.float32] | None,
    route: Route,
    stops: list[tuple[int, str]],
    *,
    landmarks: list[tuple[int, LandmarkSet]] | None = None,
    p_unknown: float | None = None,
    checkpoint: Checkpoint | None = None,
    fields: Fields | None = None,
    exit_t: float | None = None,
) -> tuple[list[Mode], list[StopFix], StartPoseGrid, F64]:
    """Forward + reverse pass for one route: start-pose modes, the smoothed map position of every
    stop (taken from the anchor nearest to it along the route, following the start mode's branch),
    the grid (geometry) and the smoothed start-pose log posterior."""
    xy = np.stack([route.x, route.y], axis=1)
    n = len(xy)
    smoothed, g, anchors = smoothed_anchors(
        occ, outside, route, landmarks=landmarks, p_unknown=p_unknown, checkpoint=checkpoint, fields=fields,
        exit_t=exit_t,
    )  # fmt: skip
    o = (float(xy[0, 0]), float(xy[0, 1]))
    start_modes = _modes_of(g, smoothed[0], o, o)
    if not start_modes:
        return [], [], g, smoothed[0]
    # follow the start mode's branch from anchor to anchor
    chosen: dict[int, Mode] = {}
    prev_i, prev = 0, start_modes[0]
    chosen[0] = prev
    for a in anchors[1:]:
        pa = (float(xy[a, 0]), float(xy[a, 1]))
        modes = _modes_of(g, smoothed[a], pa, pa)
        if not modes:
            continue
        r = math.radians(prev.psi_deg)
        dx, dy = xy[a] - xy[prev_i]
        px = prev.x + math.cos(r) * dx - math.sin(r) * dy
        py = prev.y + math.sin(r) * dx + math.cos(r) * dy
        radius = 8.0 + 0.04 * float(route.length[a] - route.length[prev_i])
        radius += sum(c.radius_m() for c in route.carries if prev_i <= c.i0 < a)
        broke = [b for b in route.breaks if prev_i <= b.i0 < a]
        radius += sum(b.radius_m for b in broke)
        best = None
        for md in modes:
            dpsi = abs((md.psi_deg - prev.psi_deg + 180.0) % 360.0 - 180.0)
            if math.hypot(md.x - px, md.y - py) <= radius and (dpsi <= 30.0 or broke):
                best = md
                break
        if best is None:
            continue
        chosen[a] = best
        prev_i, prev = a, best
    fixes: list[StopFix] = []
    cand = sorted(chosen)
    for idx, kind in stops:
        if not cand:
            break
        j = min(cand, key=lambda a: abs(float(route.length[a]) - float(route.length[min(idx, n - 1)])))
        md = chosen[j]
        r = math.radians(md.psi_deg)
        dx, dy = xy[min(idx, n - 1)] - xy[j]
        fixes.append(
            StopFix(
                idx,
                kind,
                md.x + math.cos(r) * dx - math.sin(r) * dy,
                md.y + math.sin(r) * dx + math.cos(r) * dy,
                md.mass,
            )
        )
    return start_modes, fixes, g, smoothed[0]


def k_candidates(prior_sigma: float) -> list[float]:
    sig = max(prior_sigma, K_PRIOR_FLOOR)
    span = min(K_SPAN_SIGMAS * sig, K_MAX_SPAN)
    step = max(K_STEP_MIN, sig / 2.0)
    n = max(1, int(math.floor(span / step + 1e-9)))
    return [1.0 + i * step for i in range(-n, n + 1)]


def align_trial(
    occ: Occupancy,
    outside: NDArray[np.float32] | None,
    route_at: Callable[[float], Route],
    stops: list[tuple[int, str]],
    *,
    k_prior_sigma: float = 0.05,
    landmarks_at: Callable[[Route], list[tuple[int, LandmarkSet]]] | None = None,
    p_unknown: float | None = None,
    checkpoint: Checkpoint | None = None,
    fields_at: Callable[[Route], Fields] | None = None,
    k_values: list[float] | None = None,
    exit_t: float | None = None,
) -> TrialAlignment | None:
    """Align one finished trial. ``route_at(k)`` integrates the route with deg/count x k; ``stops``
    are (sample index, kind) whose map positions are wanted; ``landmarks_at(route)`` optionally adds
    "this stop was at one of these spots" terms (learned spots of OTHER trials)."""
    ks = [float(k) for k in k_values] if k_values else k_candidates(k_prior_sigma)
    sig = max(k_prior_sigma, K_PRIOR_FLOOR)
    ev: list[tuple[float, float]] = []
    n_points = 0
    for k in ks:
        r = route_at(k)
        if len(r.length) < 2 or r.length[-1] < 2 * STEP_M:
            return None
        lm = landmarks_at(r) if landmarks_at else None
        fl = fields_at(r) if fields_at else None
        g, _ = forward_pass(
            occ, outside, r, landmarks=lm, p_unknown=p_unknown, checkpoint=checkpoint, fields=fl, exit_t=exit_t
        )
        ev.append((k, g.log_evidence - 0.5 * ((k - 1.0) / sig) ** 2))
        n_points = g.n_points
    e = np.array([v for _, v in ev])
    pk = np.exp(e - e.max())
    pk /= pk.sum()
    kv = np.array(ks)
    ib = int(np.argmax(pk))
    k_best = float(kv[ib])
    k_mean = float(np.sum(pk * kv))
    k_sigma = math.sqrt(float(np.sum(pk * (kv - k_mean) ** 2)) + (0.5 * (ks[1] - ks[0] if len(ks) > 1 else 0.0)) ** 2)
    near = float(np.sum(pk[max(ib - 1, 0) : ib + 2]))
    r = route_at(k_best)
    lm = landmarks_at(r) if landmarks_at else None
    fl = fields_at(r) if fields_at else None
    modes, fixes, _, start_logp = smooth(
        occ, outside, r, stops, landmarks=lm, p_unknown=p_unknown, checkpoint=checkpoint, fields=fl, exit_t=exit_t
    )
    if not modes:  # flat posterior: no opinion, but the posterior itself still helps joint learning
        h, j = np.unravel_index(int(np.argmax(start_logp)), start_logp.shape)
        tmpl = _grid(occ, outside)
        return TrialAlignment(
            float(tmpl.x0[h]), float(tmpl.y0[h]), float(tmpl.psi[j]), 0.0, k_best, k_sigma, [], [], ev, n_points,
            start_logp,
        )  # fmt: skip
    top = modes[0]
    return TrialAlignment(
        top.x, top.y, top.psi_deg, top.mass * near, k_best, k_sigma, modes, fixes, ev, n_points, start_logp
    )

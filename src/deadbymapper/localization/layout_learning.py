"""Learning a map's landmarks (generator / exit-gate spots) from many trials' routes - and placing them.

Each trial's route lives in its own trial frame (unknown start position and heading offset). Per map:
  1. every finished trial is BATCH-aligned to the outline (localization/batch_align.py: forward-backward
     smoothing over the whole route, turn scale searched, carries modelled) - done once per trial at
     extraction time, the start-pose posterior is kept as a small sidecar;
  2. a trial is placed by (in order of trust) the player's ``alignment`` label (any owner; the review
     screen's wins), its own confident batch alignment, the outline + the spots learned from OTHER
     trials (leave-one-out, so a trial can never confirm itself), or a JOINT alignment with other
     trials through shared repair stops - only when the registrations are loop-consistent
     (A->B->C->A composes to identity) or, for a pair, when the outline independently agrees;
  3. stops of placed trials are clustered into candidates with visit / trial counts and a sigma.
More play -> more and tighter spots -> faster lock on the next trial (tools/bench_learning.py).

The placement backend (``routes_for_placement`` / ``apply_placement``, called by learning/placement.py)
lives here too: it shows each trial's route the way the alignment saw it and writes the player's
placement as an ``alignment`` label, then re-learns the map at once.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ..world.map_model import ExitGateCandidate, MapData, SpawnCandidate
from . import exit_tail
from .batch_align import align_trial, view
from .global_match import LOGP_FLOOR, POS_STEP_M, PSI_STEP_DEG, StartPoseGrid
from .measurements import EXIT_GATE_STANDOFF_M, GENERATOR_STANDOFF_M
from .occupancy import Occupancy
from .old_labels import Pin, pins_from, pins_used
from .path_matcher import LandmarkSet
from .route_edit import Anchor, anchors_from
from .track import Route, TrackSamples, integrate, thin_route

if TYPE_CHECKING:
    from ..learning.placement import TrialRoute
    from ..learning.store import KnowledgeStore
    from ..world.map_registry import MapRegistry

F64 = NDArray[np.float64]

ALIGN_MIN_CONF = 0.75  # best-mode mass needed to use a trial's stops (0.45 let wrong alignments form spots)
CLUSTER_RADIUS_M = 5.0
# A spot is CONFIRMED by a trial only where that trial knows its stop better than the cluster is wide: weight
# 1 / (1 + (drift / 3)^2) at a drift of CLUSTER_RADIUS_M. A stop that may be 40 m off and lies within 5 m of
# another trial's does so by chance (review 12: a near-zero weight used to count as a whole second trial).
CONFIRM_MIN_WEIGHT = 1.0 / (1.0 + (CLUSTER_RADIUS_M / 3.0) ** 2)
COREG_TOL_M = 3.0  # stops of two trials at the same spawn spot agree within this after registration
COREG_MIN_INLIERS = 3  # two points always fit a rigid transform; three shared spots are evidence
JOINT_PAIR_MIN_CONF = 0.85  # a lone pair (no loop to check) must be confirmed this strongly by the outline
LOOP_TOL_M = 3.0
LOOP_TOL_DEG = 6.0
MIN_SIGMA_M = 1.5
KINDS = ("generator", "exit_gate")
INPUT_ONLY_CONF = 0.6  # x the stop's own 0.5: "interact held without moving" may be a heal / chest / totem
CARRY_TRUST = 0.5  # rigid placements: stops after each carry count this much less (the route frame broke)
STOP_DRIFT_FRAC = 0.02  # rigid placement from the start pose: a stop's error grows ~2 % of the route to it
CONFIRM_MIN_CONF = 0.4  # below ALIGN_MIN_CONF a trial may still CONFIRM existing spots (never create one)
CONFIRM_RADIUS_M = 3.0
SPOT_LANDMARK_SIGMA_M = 1.5  # floor of a learned spot's sigma as a landmark (the clustering spread is used above it)
EXPECTED_GEN_SPOTS = 14  # ASSUMPTION (unverified), same as localizer.EXPECTED_GEN_SPOTS
SUGGEST_SHAPE_CONF = 0.0  # the batch turn scale (its MAP estimate incl. the calibration prior) shapes the route
POST_Q = 6.0  # start posteriors are stored as uint8: 1/6 nat steps, 0..42 nats below the best
BATCH_VERSION = 1
# Round 6 (lane m11/placement): AUTOMATIC PLACEMENT of a finished trial by a strict rule - built, OFF. A trial
# places itself only when its start-pose FAMILY (modes within AUTO_FAMILY_M / AUTO_FAMILY_DEG pooled) holds
# >= AUTO_MIN_MASS and leads the runner-up family >= AUTO_MIN_RATIO : 1 under BOTH the learned turn-rate prior
# (the trial's own k_sigma) and a wide one (AUTO_WIDE_K_SIGMA), both pick the same family, and the placed
# generator stops agree with the generator pairs: no two of them closer than AUTO_GEN_GAP_M unless they are one
# generator (<= AUTO_SAME_M), plus any explicit same / different pairs (e.g. read from the recorded picture). With
# the switch ON the old self-placement (batch conf >= ALIGN_MIN_CONF) is replaced by this rule; spots that only
# auto-placed trials made are APPROXIMATE: their weight is AUTO_SPOT_WEIGHT, their sigma at least
# AUTO_SPOT_SIGMA_M, and they reach the map (merge_learned) only once a second trial agrees, whatever min_trials
# the caller asks for. tools/bench_placement.py has the false-placement row (> 10 m or > 30 deg).
AUTO_PLACE = False
AUTO_MIN_MASS = 0.8
AUTO_MIN_RATIO = 5.0
AUTO_WIDE_K_SIGMA = 0.25  # a turn rate carried between setups was 20-25 % off (Thompson House, round 5)
AUTO_FAMILY_M = 10.0
AUTO_FAMILY_DEG = 30.0
AUTO_SAME_M = 6.0  # two repairs of one generator from different sides (turn_scale.STANDOFF_GAP_M, generous)
AUTO_GEN_GAP_M = 12.0  # ASSUMPTION: distinct generators stand further apart (turn_scale.DIFF_MIN_GAP_M)
AUTO_SPOT_WEIGHT = 0.5
AUTO_SPOT_SIGMA_M = 3.0
AUTO_VERSION = 1
# A stored batch alignment is only as good as the turn rate known when it was made: one further than this from
# today's rate (in sigmas of it, at least STALE_DPC_MIN_REL) was shaped by a rate since disproved. The laptop's
# first Thompson House trial was aligned at 0.045 deg/count (the placeholder) and drawn 358 x 271 m on a
# 112 x 112 m map after 0.1324 had been learned (2026-12-15).
STALE_DPC_SIGMAS = 3.0
STALE_DPC_MIN_REL = 0.15
PLACED_SCALE_RANGE = (0.4, 2.0)  # what the Routes page lets the player set (size of the route on the map)


# =========================================================================== data
@dataclass
class TrackInput:
    """One trial (legacy / simulator form): relative route + its stops (relative position, path length
    at the stop, kind, confidence). ``data`` carries the raw input when available (new engine)."""

    key: str  # stable id, e.g. "<session>#<trial>"
    xy: F64  # (N, 2) relative route samples
    length: F64  # (N,) cumulative path length
    stops: list[tuple[tuple[float, float], float, str, float]]
    alignment: tuple[float, float, float] | None = None  # manual (x0, y0, psi_deg): map = (x0,y0) + R(psi) rel
    data: TrialData | None = None


@dataclass
class TrialData:
    """Everything map learning needs about one trial, re-integrable at any turn rate."""

    key: str
    samples: TrackSamples
    stops: list[dict[str, Any]]  # trial_tracks stop dicts: t0_s, t1_s, what, conf
    dpc: float  # deg/count the route is integrated with by default (current knowledge)
    k_sigma: float = 0.05  # relative uncertainty of dpc
    statuses: list[tuple[float, str]] = field(default_factory=list)
    manual: tuple[float, float, float, float | None] | None = None  # player's (x0, y0, psi, dpc used)
    manual_scale: float = 1.0  # the size the player gave the route (map = scale * R(psi) @ route + (x0, y0))
    pins: tuple[Pin, ...] = ()  # single stops the player moved to where they really were (old labels: old_labels)
    anchors: tuple[Anchor, ...] = ()  # the player's keyframes (route_edit; label key "anchors")
    joins: tuple[tuple[float, ...], ...] = ()  # stop times the player said are one object
    splits: tuple[float, ...] = ()  # ... and the ones they said are not
    guess: bool = False  # the saved placement is OUR proposal, accepted without any change (label "origin")
    batch: dict[str, Any] | None = None  # evidence item of the batch alignment
    start_logp: F64 | None = None  # (H, P) smoothed start-pose log posterior (map grid geometry)
    cues: list[tuple[float, str]] = field(default_factory=list)  # (t_s, exit_tail.EXIT_TICK_KINDS) if known
    counter: list[tuple[float, int]] = field(default_factory=list)  # HUD generator-counter readings (t_s, remaining)
    _routes: dict[float, Route] = field(default_factory=dict, repr=False)

    @property
    def exit_t(self) -> float | None:
        """From when this trial's route may end past the outer wall (``exit_tail.exit_open_t``, whole trial known):
        power / an opened gate, else an exit-gate stop or F10 the counter does not contradict; None when there is
        none, the player died, or the exit tail is switched off."""
        if not exit_tail.EXIT_TAIL_ON:
            return None
        moments = [(float(s.get("t0_s", 0.0)), "stop_exit_gate") for s in self.stops if s.get("what") == "exit_gate"]
        moments += [(t, kind) for t, kind in self.cues if kind in exit_tail.EXIT_TICK_KINDS]
        died = any(st == "dead" for _t, st in self.statuses)
        return exit_tail.exit_open_t(moments, self.counter, died=died, complete=True)

    def route(self, dpc: float | None = None) -> Route:
        d = round(float(self.dpc if dpc is None else dpc), 7)
        r = self._routes.get(d)
        if r is None:
            r = self._routes[d] = integrate(self.samples, d, statuses=self.statuses)
            if len(self._routes) > 16:
                self._routes.pop(next(iter(self._routes)))
        return r

    def used_pins(self, route: Route) -> tuple[Pin, ...]:
        """The old pins that still belong to a stop of this trial (``old_labels.pins_used``)."""
        if not self.pins or not len(route.t_s):
            return ()
        return pins_used(self.pins, [(float(s.get("t0_s", 0.0)), str(s.get("what", ""))) for s in self.stops])

    def edit_anchors(self, route: Route, placement: tuple[float, float, float, float]) -> tuple[Anchor, ...]:
        """Every keyframe of this trial: the label's ``anchors`` and the old ``pins`` that still match a stop (a pin
        whose stop is gone says nothing, as before). One per moment, the new key wins. (``placement``: unused since
        the pins are read without route_bend; kept for the callers.)"""
        legacy = [p.to_json() for p in self.used_pins(route)]
        return anchors_from([*legacy, *(a.to_json() for a in self.anchors)])

    def learn_stops(self, route: Route) -> list[tuple[int, str, float, float]]:
        """(sample index, kind, confidence, t0_s) of stops that can become spots."""
        out = []
        for s in self.stops:
            k = stop_kind(str(s.get("what", "")))
            if k is None:
                continue
            i = int(np.clip(np.searchsorted(route.t_s, float(s.get("t0_s", 0.0))), 0, len(route.t_s) - 1))
            out.append((i, k[0], k[1] * float(s.get("conf", 1.0)), float(s.get("t0_s", 0.0))))
        return out

    @property
    def aligned_dpc(self) -> float:
        """The turn rate the trial's best alignment used (the shape that fits the map best)."""
        if self.manual is not None and self.manual[3]:
            return float(self.manual[3])
        if self.batch is not None and float(self.batch.get("conf", 0.0)) >= SUGGEST_SHAPE_CONF:
            return float(self.batch.get("dpc", self.dpc))
        return self.dpc

    def batch_is_stale(self, batch: dict[str, Any]) -> bool:
        """The alignment was made with a turn rate that today's knowledge rules out (STALE_DPC_*). The rate
        it STARTED from counts (``dpc_base``): its own correction k is a measurement, not a mistake."""
        try:
            d = float(batch.get("dpc_base") or batch.get("dpc", self.dpc))
        except (TypeError, ValueError):
            return True
        if not (d > 0.0 and self.dpc > 0.0):
            return True
        return abs(math.log(d / self.dpc)) > max(STALE_DPC_SIGMAS * self.k_sigma, STALE_DPC_MIN_REL)


def stop_kind(what: str) -> tuple[str, float] | None:
    if what in KINDS:
        return what, 1.0
    if what == "interact?":
        return "generator", INPUT_ONLY_CONF
    return None


@dataclass
class Alignment:
    x0: float
    y0: float
    psi: float
    conf: float
    source: str  # "manual" | "outline" | "outline+spots" | "joint (n trials)"
    dpc: float | None = None  # turn rate the route was integrated with for this alignment
    scale: float = 1.0  # size of the route on the map (only the player's own placement changes it)

    def apply(self, rel: tuple[float, float]) -> tuple[float, float]:
        r = math.radians(self.psi)
        c, s = self.scale * math.cos(r), self.scale * math.sin(r)
        return self.x0 + c * rel[0] - s * rel[1], self.y0 + s * rel[0] + c * rel[1]


@dataclass
class Candidate:
    kind: str
    x: float
    y: float
    sigma: float
    visits: int
    trials: int
    weight: float
    members: list[str] = field(default_factory=list)
    approx: bool = False  # made only by automatically placed trials (AUTO_PLACE): never alone on the map


@dataclass
class LayoutResult:
    candidates: list[Candidate]
    alignments: dict[str, Alignment]  # every trial the learner has an opinion about (any confidence)


# =========================================================================== clustering
def cluster_stops(
    points: list[tuple[str, float, float, float, str]], radius_m: float = CLUSTER_RADIUS_M
) -> list[Candidate]:
    """points: (kind, x, y, weight, trial key). Greedy weighted clustering per kind."""
    out: list[Candidate] = []
    for kind in KINDS:
        pts = [p for p in points if p[0] == kind and p[3] > 0.0]
        if not pts:
            continue
        xy = np.array([[p[1], p[2]] for p in pts])
        w = np.array([p[3] for p in pts])
        keys = [p[4] for p in pts]
        alive = np.ones(len(pts), dtype=bool)
        d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
        while alive.any():
            nb = ((d2 <= radius_m**2) & alive[None, :] & alive[:, None]) * w[None, :]
            score = np.where(alive, nb.sum(1), -1.0)
            i = int(np.argmax(score))
            members = alive & (d2[i] <= radius_m**2)
            for _ in range(3):
                c = np.average(xy[members], axis=0, weights=w[members])
                members = alive & (((xy - c) ** 2).sum(1) <= radius_m**2)
                if not members.any():
                    members = alive & (d2[i] <= radius_m**2)
                    break
            ww = w[members]
            c = np.average(xy[members], axis=0, weights=ww)
            spread = (
                math.sqrt(float(np.average(((xy[members] - c) ** 2).sum(1), weights=ww)) / 2.0)
                if members.sum() > 1
                else 3.0
            )
            trials = {keys[j] for j in np.flatnonzero(members)}
            sure = {keys[j] for j in np.flatnonzero(members) if w[j] >= CONFIRM_MIN_WEIGHT}
            out.append(
                Candidate(
                    kind,
                    float(c[0]),
                    float(c[1]),
                    max(spread, MIN_SIGMA_M),
                    int(members.sum()),
                    max(len(sure), 1),
                    float(ww.sum()),
                    sorted(trials),
                )
            )
            alive &= ~members
    return out


def _landmarks(cands: list[Candidate], kind: str) -> LandmarkSet | None:
    sel = [c for c in cands if c.kind == kind]
    if not sel:
        return None
    standoff = GENERATOR_STANDOFF_M if kind == "generator" else EXIT_GATE_STANDOFF_M
    return LandmarkSet(
        np.array([[c.x, c.y] for c in sel]),
        np.array([max(c.sigma, SPOT_LANDMARK_SIGMA_M) for c in sel]),
        standoff,
    )


def p_unknown_for(cands: list[Candidate]) -> float:
    n = sum(1 for c in cands if c.kind == "generator")
    return 1.0 - min(0.9, max(0.1, n / EXPECTED_GEN_SPOTS))


# =========================================================================== rigid transforms
Rigid = tuple[float, float, float]  # (theta_deg, tx, ty): p' = R(theta) p + t, R = [[c, -s], [s, c]]


def _apply(T: Rigid, p: F64) -> F64:
    r = math.radians(T[0])
    c, s = math.cos(r), math.sin(r)
    return np.stack([c * p[..., 0] - s * p[..., 1] + T[1], s * p[..., 0] + c * p[..., 1] + T[2]], axis=-1)


def _compose(outer: Rigid, inner: Rigid) -> Rigid:
    """outer o inner."""
    t = _apply(outer, np.array([inner[1], inner[2]]))
    return ((outer[0] + inner[0]) % 360.0, float(t[0]), float(t[1]))


def _invert(T: Rigid) -> Rigid:
    r = math.radians(-T[0])
    c, s = math.cos(r), math.sin(r)
    return ((-T[0]) % 360.0, -(c * T[1] - s * T[2]), -(s * T[1] + c * T[2]))


def _rigid_error(T: Rigid) -> tuple[float, float]:
    """(translation m, rotation deg) of a transform that should be the identity."""
    return math.hypot(T[1], T[2]), abs((T[0] + 180.0) % 360.0 - 180.0)


def register_pair(a: F64, b: F64, *, tol_m: float = COREG_TOL_M) -> tuple[Rigid, int, float] | None:
    """RANSAC-style rigid registration of stop constellation ``b`` onto ``a`` (exhaustive over pairs:
    constellations are a handful of points). Returns (transform b->a, inliers, rms) of the best."""
    if len(a) < 2 or len(b) < 2:
        return None
    best: tuple[Rigid, int, float] | None = None
    for i in range(len(a)):
        for j in range(len(a)):
            if i == j:
                continue
            va = a[j] - a[i]
            la = float(np.hypot(*va))
            for k in range(len(b)):
                for m in range(len(b)):
                    if k == m:
                        continue
                    vb = b[m] - b[k]
                    if abs(float(np.hypot(*vb)) - la) > tol_m:
                        continue
                    th = math.degrees(math.atan2(va[1], va[0]) - math.atan2(vb[1], vb[0]))
                    r = math.radians(th)
                    t = a[i] - np.array(
                        [math.cos(r) * b[k, 0] - math.sin(r) * b[k, 1], math.sin(r) * b[k, 0] + math.cos(r) * b[k, 1]]
                    )
                    T: Rigid = (th % 360.0, float(t[0]), float(t[1]))
                    bb = _apply(T, b)
                    d = np.min(np.hypot(bb[:, None, 0] - a[None, :, 0], bb[:, None, 1] - a[None, :, 1]), axis=1)
                    inl = d < tol_m
                    n_in = int(inl.sum())
                    rms = float(np.sqrt(np.mean(d[inl] ** 2))) if n_in else 1e9
                    if best is None or n_in > best[1] or (n_in == best[1] and rms < best[2]):
                        best = (T, n_in, rms)
    return best


def _reg_points(td: TrialData, merge_m: float = 2.5) -> F64:
    """Distinct, confidently labelled generator stops in the route frame of the trial's alignment dpc."""
    r = td.route(td.aligned_dpc)
    pts: list[tuple[float, float]] = []
    for i, kind, conf, _t in td.learn_stops(r):
        if kind != "generator" or conf < 0.8:
            continue
        p = (float(r.x[i]), float(r.y[i]))
        if all(math.hypot(p[0] - q[0], p[1] - q[1]) > merge_m for q in pts):
            pts.append(p)
    return np.array(pts, dtype=np.float64).reshape(-1, 2)


# =========================================================================== dense start posteriors
def quantize_logp(logp: F64) -> NDArray[np.uint8]:
    lp = np.asarray(logp, dtype=np.float64)
    return np.clip(np.round(-(lp - float(np.max(lp))) * POST_Q), 0, 255).astype(np.uint8)


def dequantize_logp(q: NDArray[np.uint8]) -> F64:
    return -q.astype(np.float64) / POST_Q


def _lookup(template: StartPoseGrid, lp: F64, x: F64, y: F64, psi: F64) -> F64:
    """Start-pose log posterior ``lp`` (template geometry) at arbitrary poses (nearest cell / psi bin)."""
    ix = np.floor(x / template.pos_step).astype(np.int64)
    iy = np.floor(y / template.pos_step).astype(np.int64)
    inside = (ix >= 0) & (ix < template.gcols) & (iy >= 0) & (iy < template.grows)
    dense = np.where(inside, iy * template.gcols + ix, 0)
    h = np.where(inside, template._snap[dense], -1)
    step = float(template.psi[1] - template.psi[0])
    j = np.round(np.mod(psi, 360.0) / step).astype(np.int64) % template.psi.size
    out = np.full(x.shape, -LOGP_FLOOR)
    ok = h >= 0
    out[ok] = lp[h[ok], j[ok]]
    return out


def _compose_start(template: StartPoseGrid, T: Rigid) -> tuple[F64, F64, F64]:
    """For every start pose A of the template grid (H, P): the start pose of a trial whose route frame
    maps into A's route frame by T (rel_a = T(rel_b)):  B = (x0 + R(psi) t, psi + theta)."""
    c = template.c[None, :]
    s = template.s[None, :]
    bx = template.x0[:, None] + c * T[1] - s * T[2]
    by = template.y0[:, None] + s * T[1] + c * T[2]
    bpsi = np.broadcast_to(template.psi[None, :] + T[0], bx.shape)
    return bx, by, bpsi


def _top(template: StartPoseGrid, lp: F64) -> tuple[Alignment, list] | None:
    v = view(template, lp.astype(np.float32), (0.0, 0.0))
    modes = v.modes((0.0, 0.0), n=3, radius_m=6.0)
    if not modes:
        return None
    md = modes[0]
    return Alignment(md.x, md.y, md.psi_deg, md.mass, "outline"), modes


def spots_loglik(template: StartPoseGrid, td: TrialData, dpc: float, cands: list[Candidate], area: float) -> F64:
    """Log-likelihood over start poses that this trial's stops sit on learned spots (rigid route from
    the start pose; the tolerance grows with the route length to each stop)."""
    v = view(template, np.zeros_like(template.logp), (0.0, 0.0))
    v.drift_frac = STOP_DRIFT_FRAC  # the route shape is turn-scale corrected: ~2 % drift, not the online 4 %
    r = td.route(dpc)
    pu = p_unknown_for(cands)
    n_carry = 0
    for i, kind, conf, _t in td.learn_stops(r):
        lm = _landmarks(cands, kind)
        if lm is None:
            continue
        n_carry = sum(1 for c in r.carries if c.i1 <= i)
        if n_carry:
            continue  # beyond a carry the rigid route no longer holds
        v.add_landmark((float(r.x[i]), float(r.y[i])), float(r.length[i]), lm, conf, p_unknown=pu, area_m2=area)
    return v.logp.astype(np.float64)


# =========================================================================== per-trial batch (extraction)
def batch_trial(
    occ: Occupancy,
    td: TrialData,
    spots: list[Candidate] | None = None,
    *,
    checkpoint: Callable[[], None] | None = None,
) -> tuple[dict[str, Any], F64 | None] | None:
    """Batch-align one trial (seconds). ``spots``: learned spots of OTHER trials (stops must land on them).
    Returns the evidence item and the dense start-pose log posterior."""
    base = td.route()
    if len(base.length) < 2 or base.length[-1] < 10.0:
        return None
    stops = td.learn_stops(base)
    spot_list = [c for c in (spots or []) if c.kind in KINDS]
    pu = p_unknown_for(spot_list) if spot_list else None

    def landmarks_at(route: Route) -> list[tuple[int, LandmarkSet]]:
        out = []
        for i, kind, _conf, _t in stops:
            lm = _landmarks(spot_list, kind)
            if lm is not None:
                out.append((i, lm))
        return out

    al = align_trial(
        occ,
        None,
        lambda k: td.route(td.dpc * k),
        [(i, kind) for i, kind, _c, _t in stops],
        k_prior_sigma=td.k_sigma,
        landmarks_at=landmarks_at if spot_list else None,
        p_unknown=pu,
        checkpoint=checkpoint,
        exit_t=td.exit_t,
    )
    if al is None:
        return None
    t_of = {i: t for i, _k, _c, t in stops}
    item = {
        "kind": "batch",
        "version": BATCH_VERSION,
        "dpc_base": td.dpc,
        "k": round(al.k, 4),
        "k_sigma": round(al.k_sigma, 4),
        "dpc": td.dpc * al.k,
        "x0": round(al.x0, 2),
        "y0": round(al.y0, 2),
        "psi": round(al.psi, 2),
        "conf": round(al.conf, 4),
        "modes": [[round(m.x, 2), round(m.y, 2), round(m.psi_deg, 1), round(m.mass, 4)] for m in al.modes],
        "stops": [
            {
                "t0_s": t_of.get(f.index, 0.0),
                "what": f.kind,
                "x": round(f.x, 2),
                "y": round(f.y, 2),
                "mass": round(f.mass, 3),
            }
            for f in al.stops
        ],
        "k_evidence": [[round(k, 4), round(e, 2)] for k, e in al.k_evidence],
        "points": al.n_points,
        "spots_used": len(spot_list),
        "grid": [POS_STEP_M, PSI_STEP_DEG],
    }
    if AUTO_PLACE and not spot_list:  # (a trial placed with other trials' spots is not its own evidence)
        item["auto"] = auto_place(occ, td, checkpoint=checkpoint).to_json()
    return item, al.start_logp


# =========================================================================== automatic placement (AUTO_PLACE)
@dataclass
class Family:
    x: float
    y: float
    psi: float
    mass: float


@dataclass
class AutoVerdict:
    placed: bool
    reason: str
    x0: float = 0.0
    y0: float = 0.0
    psi: float = 0.0
    dpc: float = 0.0
    mass: float = 0.0  # the top family's mass under the LEARNED prior (the lower of the two is in `families`)
    families: dict[str, list[list[float]]] = field(default_factory=dict)  # prior -> [[x, y, psi, mass], ...]
    learned: list[float] | None = None  # the learned prior's best start pose [x0, y0, psi, conf] (= batch_trial's)

    def to_json(self) -> dict[str, Any]:
        return {
            "version": AUTO_VERSION,
            "placed": self.placed,
            "reason": self.reason,
            "x0": round(self.x0, 2),
            "y0": round(self.y0, 2),
            "psi": round(self.psi, 2),
            "dpc": self.dpc,
            "mass": round(self.mass, 4),
            "families": self.families,
            "learned": self.learned,
        }


def _angle(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def start_families(modes: list[Any], scale: float = 1.0) -> list[Family]:
    """Start-pose modes pooled into families (AUTO_FAMILY_M / AUTO_FAMILY_DEG around the heaviest), heaviest
    first; ``scale`` multiplies the masses (the turn-scale share behind the modes)."""
    left = sorted(modes, key=lambda md: -md.mass)
    out: list[Family] = []
    while left:
        top = left[0]
        same = [
            md
            for md in left
            if math.hypot(md.x - top.x, md.y - top.y) <= AUTO_FAMILY_M
            and _angle(md.psi_deg, top.psi_deg) <= AUTO_FAMILY_DEG
        ]
        out.append(Family(top.x, top.y, top.psi_deg, scale * sum(md.mass for md in same)))
        left = [md for md in left if md not in same]
    return sorted(out, key=lambda f: -f.mass)


def family_verdict(fams: list[Family]) -> tuple[bool, str]:
    """The strict rule for ONE prior: the heaviest family holds >= AUTO_MIN_MASS, >= AUTO_MIN_RATIO x the next."""
    if not fams:
        return False, "no placement"
    top = fams[0].mass
    nxt = fams[1].mass if len(fams) > 1 else 0.0
    if top < AUTO_MIN_MASS:
        return False, f"top family {top:.2f} < {AUTO_MIN_MASS}"
    if nxt > 0.0 and top < AUTO_MIN_RATIO * nxt:
        return False, f"top / runner-up {top / nxt:.1f} < {AUTO_MIN_RATIO}"
    return True, "ok"


def pairs_verdict(
    fixes: list[Any],
    t_of: dict[int, float],
    same_pairs: list[tuple[float, float]] = (),  # type: ignore[assignment]
    diff_pairs: list[tuple[float, float]] = (),  # type: ignore[assignment]
) -> tuple[bool, str]:
    """Placed generator stops vs. what generators are: two stops are ONE generator (<= AUTO_SAME_M) or two
    (>= AUTO_GEN_GAP_M), never in between; explicit pairs (stop start times, s) must hold."""
    gens = [(t_of.get(f.index, -1.0), f.x, f.y) for f in fixes if f.kind == "generator"]
    for i, (ta, xa, ya) in enumerate(gens):
        for tb, xb, yb in gens[i + 1 :]:
            d = math.hypot(xa - xb, ya - yb)
            if AUTO_SAME_M < d < AUTO_GEN_GAP_M:
                return False, f"generator stops at {ta:.0f} / {tb:.0f} s are {d:.1f} m apart"

    def dist(a: float, b: float) -> float | None:
        fa = min(gens, key=lambda g: abs(g[0] - a), default=None)
        fb = min(gens, key=lambda g: abs(g[0] - b), default=None)
        if fa is None or fb is None or abs(fa[0] - a) > 2.0 or abs(fb[0] - b) > 2.0:
            return None
        return math.hypot(fa[1] - fb[1], fa[2] - fb[2])

    for a, b in same_pairs:
        d = dist(a, b)
        if d is not None and d > AUTO_SAME_M:
            return False, f"same generator {a:.0f} / {b:.0f} s placed {d:.1f} m apart"
    for a, b in diff_pairs:
        d = dist(a, b)
        if d is not None and d <= AUTO_SAME_M:
            return False, f"different generators {a:.0f} / {b:.0f} s placed {d:.1f} m apart"
    return True, "ok"


def auto_place(
    occ: Occupancy,
    td: TrialData,
    *,
    same_pairs: list[tuple[float, float]] = (),  # type: ignore[assignment]
    diff_pairs: list[tuple[float, float]] = (),  # type: ignore[assignment]
    checkpoint: Callable[[], None] | None = None,
) -> AutoVerdict:
    """The strict automatic placement of one finished trial (see AUTO_PLACE). Seconds per trial: the batch
    alignment runs once per prior."""
    base = td.route()
    if len(base.length) < 2 or base.length[-1] < 10.0:
        return AutoVerdict(False, "route too short")
    stops = td.learn_stops(base)
    t_of = {i: t for i, _k, _c, t in stops}
    verdicts = {}
    fams_json: dict[str, list[list[float]]] = {}
    learned: list[float] | None = None
    for name, sig in (("learned", td.k_sigma), ("wide", max(td.k_sigma, AUTO_WIDE_K_SIGMA))):
        al = align_trial(
            occ, None, lambda k: td.route(td.dpc * k), [(i, kind) for i, kind, _c, _t in stops],
            k_prior_sigma=sig, checkpoint=checkpoint, exit_t=td.exit_t,
        )  # fmt: skip
        if al is None or not al.modes:
            return AutoVerdict(False, f"{name} prior: no placement", families=fams_json, learned=learned)
        if name == "learned":
            learned = [round(al.x0, 2), round(al.y0, 2), round(al.psi, 2), round(al.conf, 4)]
        near = al.conf / al.modes[0].mass if al.modes[0].mass > 0 else 0.0  # the k share behind the modes
        fams = start_families(al.modes, near)
        fams_json[name] = [[round(f.x, 2), round(f.y, 2), round(f.psi, 1), round(f.mass, 4)] for f in fams[:4]]
        ok, why = family_verdict(fams)
        if not ok:
            return AutoVerdict(False, f"{name} prior: {why}", families=fams_json, learned=learned)
        verdicts[name] = (al, fams[0])
    (al, top), (_alw, topw) = verdicts["learned"], verdicts["wide"]
    if math.hypot(top.x - topw.x, top.y - topw.y) > AUTO_FAMILY_M or _angle(top.psi, topw.psi) > AUTO_FAMILY_DEG:
        return AutoVerdict(False, "the two priors pick different families", families=fams_json, learned=learned)
    ok, why = pairs_verdict(al.stops, t_of, same_pairs, diff_pairs)
    if not ok:
        return AutoVerdict(False, why, families=fams_json, learned=learned)
    return AutoVerdict(True, "ok", al.x0, al.y0, al.psi, td.dpc * al.k, top.mass, fams_json, learned)


# =========================================================================== learning a map
def _rigid_points(td: TrialData, al: Alignment, *, weight: float = 1.0) -> list[tuple[str, float, float, float, str]]:
    r = td.route(al.dpc or td.dpc)
    out = []
    for i, kind, conf, _t in td.learn_stops(r):
        x, y = al.apply((float(r.x[i]), float(r.y[i])))
        drift = STOP_DRIFT_FRAC * float(r.length[i])
        n_carry = sum(1 for c in r.carries if c.i1 <= i)
        w = weight * conf * (CARRY_TRUST**n_carry) / (1.0 + (drift / 3.0) ** 2)
        out.append((kind, x, y, w, td.key))
    return out


ANCHOR_SAME_STOP_S = 1.0  # a keyframe this close to a stop's start is the player's word for that stop
ANCHOR_EXACT_M = 2.0  # Anchor.sigma_m of an "exact" keyframe; what it says beyond that is doubt ("about here")


def _placed_points(td: TrialData, al: Alignment) -> list[tuple[str, float, float, float, str]]:
    """Stops of a trial the player placed: rigid without keyframes (unchanged), else from the solved route
    (``_solved_points``). Only the player's own keyframes (source "player") are learned from; the points with
    which the page holds the route where it is drawn only shape it."""
    r = td.route(al.dpc or td.dpc)
    firm = tuple(a for a in td.edit_anchors(r, (al.x0, al.y0, al.psi, al.scale)) if a.source != "auto")
    if not any(a.source == "player" for a in firm):
        return _rigid_points(td, al)
    return _solved_points(td, al, r, firm)


def _doubt2(a: Anchor) -> float:
    """Variance (m^2) a keyframe admits beyond an exact one."""
    return max(a.sigma_m**2 - ANCHOR_EXACT_M**2, 0.0)


def _solved_points(
    td: TrialData, al: Alignment, r: Route, anchors: tuple[Anchor, ...]
) -> list[tuple[str, float, float, float, str]]:
    """Stops of a trial with keyframes, where the route solver (``route_solve``) puts them. A stop with a keyframe on
    it is the player's word for that very stop: at the keyframe, full weight when it is exact; an "about here" one
    counts for what it says (6 m: below ``CONFIRM_MIN_WEIGHT``, it cannot confirm a spot). The others
    drift from the nearest
    keyframe of their piece (along the path, STOP_DRIFT_FRAC), the farther that one had to be moved from the
    placement the less the route around it is worth (a stop beside one that was 40 m off is most likely off as well),
    a keyframe beyond a carry or hook counts CARRY_TRUST less per break, and where the route had to bend beyond what
    dead reckoning does (strain > 1) the stop counts 1 / strain^2."""
    from .route_edit import RouteEdit
    from .route_solve import route_input_from, solve_route

    inp = route_input_from(td, al.dpc or td.dpc, r)
    sol = solve_route(inp, RouteEdit(al.x0, al.y0, al.psi, al.scale, anchors, td.joins, td.splits))
    c, sn = al.scale * math.cos(math.radians(al.psi)), al.scale * math.sin(math.radians(al.psi))
    pieces = inp.pieces
    t = inp.t

    def piece_of(tv: float) -> int:
        return next((k for k, (i0, i1) in enumerate(pieces) if t[i0] - 1e-6 <= tv <= t[i1 - 1] + 1e-6), -1)

    keys = []
    for a in anchors:
        if a.source != "player":
            continue
        i = int(np.clip(np.searchsorted(t, a.t), 0, len(t) - 1))
        bx, by = c * r.x[i] - sn * r.y[i] + al.x0, sn * r.x[i] + c * r.y[i] + al.y0
        keys.append((a, float(np.interp(a.t, t, r.length)), piece_of(a.t), math.hypot(a.x - bx, a.y - by)))
    out = []
    for i, kind, conf, ts in td.learn_stops(r):
        own = [k for k in keys if abs(k[0].t - ts) <= ANCHOR_SAME_STOP_S]
        if own:
            a = min((k[0] for k in own), key=lambda v: (abs(v.t - ts), v.sigma_m))
            out.append((kind, a.x, a.y, 1.0 / (1.0 + _doubt2(a) / 9.0), td.key))
            continue
        p = piece_of(ts)
        if p < 0:
            continue  # inside a carry / hook: drawn as a link, nothing walked
        here = float(r.length[i])
        a, at, ap, off = min(keys, key=lambda k: (abs(k[2] - p), abs(k[1] - here)))
        x, y = sol.at(ts, t)
        drift = math.sqrt((STOP_DRIFT_FRAC * (at - here)) ** 2 + off**2 + _doubt2(a))
        strain = max(float(sol.strain[i]), 1.0)
        w = conf * (CARRY_TRUST ** abs(ap - p)) / (1.0 + (drift / 3.0) ** 2) / strain**2
        out.append((kind, x, y, w, td.key))
    return out


def _batch_points(td: TrialData) -> list[tuple[str, float, float, float, str]]:
    assert td.batch is not None
    conf_by_t = {round(t, 2): c for _i, _k, c, t in td.learn_stops(td.route())}
    out = []
    for s in td.batch.get("stops", []):
        kind = str(s.get("what", ""))
        if kind not in KINDS:
            continue
        c = conf_by_t.get(round(float(s.get("t0_s", 0.0)), 2), 0.6)
        out.append((kind, float(s["x"]), float(s["y"]), c * float(s.get("mass", 0.0)), td.key))
    return out


def _joint_groups(template: StartPoseGrid, trials: list[TrialData]) -> list[tuple[dict[str, Rigid], float, Alignment]]:
    """Groups of trials registered through shared stops whose joint outline posterior is confident.
    Returns (key -> transform into the root's route frame, confidence, root's start alignment)."""
    usable = [t for t in trials if t.start_logp is not None]
    pts = {t.key: _reg_points(t) for t in usable}
    keys = [t.key for t in usable if len(pts[t.key]) >= COREG_MIN_INLIERS]
    by = {t.key: t for t in usable}
    edges: dict[tuple[str, str], tuple[Rigid, float]] = {}  # (a, b) -> (T b->a, joint conf)
    for i, ka in enumerate(keys):
        for kb in keys[i + 1 :]:
            got = register_pair(pts[ka], pts[kb])
            if got is None or got[1] < COREG_MIN_INLIERS or got[2] > 0.5 * COREG_TOL_M:
                continue
            T = got[0]
            bx, by_, bpsi = _compose_start(template, T)
            joint = by[ka].start_logp + _lookup(template, by[kb].start_logp, bx, by_, bpsi)  # type: ignore[operator]
            top = _top(template, joint)
            if top is None or top[0].conf < ALIGN_MIN_CONF:
                continue
            edges[(ka, kb)] = (T, top[0].conf)
            edges[(kb, ka)] = (_invert(T), top[0].conf)
    # loop consistency: every triangle of registrations must compose to the identity
    bad: set[tuple[str, str]] = set()
    for a in keys:
        for b in keys:
            for c in keys:
                if len({a, b, c}) < 3 or (a, b) not in edges or (b, c) not in edges or (c, a) not in edges:
                    continue
                loop = _compose(edges[(a, b)][0], _compose(edges[(b, c)][0], edges[(c, a)][0]))
                dm, dd = _rigid_error(loop)
                if dm > LOOP_TOL_M or dd > LOOP_TOL_DEG:
                    bad |= {(a, b), (b, a), (b, c), (c, b), (c, a), (a, c)}
    good = {e: v for e, v in edges.items() if e not in bad}
    adj: dict[str, list[str]] = {}
    for a, b in good:
        adj.setdefault(a, []).append(b)
    groups: list[tuple[dict[str, Rigid], float, Alignment]] = []
    seen: set[str] = set()
    for root in sorted(adj, key=lambda k: -len(adj[k])):
        if root in seen:
            continue
        frame: dict[str, Rigid] = {root: (0.0, 0.0, 0.0)}
        queue = [root]
        seen.add(root)
        while queue:
            u = queue.pop(0)
            for v in adj.get(u, []):
                if v in seen:
                    continue
                frame[v] = _compose(frame[u], good[(u, v)][0])  # v's route frame -> root's route frame
                seen.add(v)
                queue.append(v)
        if len(frame) < 2:
            continue
        joint = np.array(by[root].start_logp, dtype=np.float64)
        for k, T in frame.items():
            if k == root:
                continue
            bx, by_, bpsi = _compose_start(template, T)
            joint = joint + _lookup(template, by[k].start_logp, bx, by_, bpsi)  # type: ignore[arg-type]
        top = _top(template, joint)
        if top is None:
            continue
        need = ALIGN_MIN_CONF if len(frame) >= 3 else JOINT_PAIR_MIN_CONF
        if top[0].conf >= need:
            groups.append((frame, top[0].conf, top[0]))
    return groups


def learn_map(m: MapData, trials: list[TrialData], *, iterations: int = 2) -> LayoutResult:
    occ = Occupancy.from_map(m)
    if occ is None:
        return LayoutResult([], {})
    template = StartPoseGrid(occ)
    area = occ.free_area_m2
    for td in trials:  # stored posteriors from another map version / grid: unusable
        if td.start_logp is not None and td.start_logp.shape != template.logp.shape:
            td.start_logp = None
    aligns: dict[str, Alignment] = {}
    points: dict[str, list[tuple[str, float, float, float, str]]] = {}
    opinions: dict[str, Alignment] = {}  # also low-confidence ones (placement suggestions)
    confirming: dict[str, list[tuple[str, float, float, float, str]]] = {}
    auto_keys: set[str] = set()
    for td in trials:
        if td.manual is not None:
            x0, y0, psi, dpc = td.manual
            al = Alignment(x0, y0, psi, 1.0, "manual", dpc or td.dpc, td.manual_scale)
            aligns[td.key] = al
            points[td.key] = _placed_points(td, al)
            if td.guess:
                # proposals are built from learned spots: at full weight a guess would prove itself. It counts like an
                # automatic placement (never alone on the map) until the player moves something in it.
                points[td.key] = [(k, x, y, w * AUTO_SPOT_WEIGHT, key) for k, x, y, w, key in points[td.key]]
                auto_keys.add(td.key)
        elif td.batch is not None:
            b = td.batch
            al = Alignment(
                float(b["x0"]), float(b["y0"]), float(b["psi"]), float(b["conf"]), "outline", float(b["dpc"])
            )
            opinions[td.key] = al
            auto = b.get("auto") if isinstance(b.get("auto"), dict) else None
            if AUTO_PLACE:
                # the strict rule replaces the self-placement at ALIGN_MIN_CONF (round 6, tools/bench_placement.py)
                if auto is not None and auto.get("placed"):
                    al = Alignment(
                        float(auto["x0"]), float(auto["y0"]), float(auto["psi"]), float(auto["mass"]), "auto",
                        float(auto["dpc"]),
                    )  # fmt: skip
                    opinions[td.key] = aligns[td.key] = al
                    points[td.key] = [(k, x, y, w * AUTO_SPOT_WEIGHT, key) for k, x, y, w, key in _batch_points(td)]
                    auto_keys.add(td.key)
            elif al.conf >= ALIGN_MIN_CONF:
                aligns[td.key] = al
                points[td.key] = _batch_points(td)
    for _ in range(iterations):
        changed = False
        # leave-one-out: the outline + spots learned from OTHER placed trials
        for td in trials:
            if td.key in aligns or td.start_logp is None:
                continue
            others = cluster_stops([p for k, ps in points.items() if k != td.key for p in ps])
            others = [c for c in others if c.weight >= 0.3]
            if not others:
                continue
            dpc = float(td.batch["dpc"]) if td.batch else td.dpc
            top = _top(template, td.start_logp + spots_loglik(template, td, dpc, others, area))
            if top is None:
                continue
            al = top[0]
            al.source, al.dpc = "outline+spots", dpc
            if al.conf > opinions.get(td.key, Alignment(0, 0, 0, 0.0, "")).conf:
                opinions[td.key] = al
            if al.conf >= ALIGN_MIN_CONF:
                aligns[td.key] = al
                points[td.key] = _rigid_points(td, al)
                changed = True
            elif al.conf >= CONFIRM_MIN_CONF:
                # not sure enough to place the trial, but its stops that land ON spots other trials made
                # confirm those spots (can never create one): a chance match only re-counts a real spot
                conf_pts = [
                    (kind, x, y, w * al.conf, key)
                    for kind, x, y, w, key in _rigid_points(td, al)
                    if any(c.kind == kind and math.hypot(c.x - x, c.y - y) <= CONFIRM_RADIUS_M for c in others)
                ]
                if conf_pts and confirming.get(td.key) != conf_pts:
                    confirming[td.key] = conf_pts
                    changed = True
        # joint alignment of trials through shared stops (loop-checked)
        for frame, conf, root_al in _joint_groups(template, trials):
            by = {t.key: t for t in trials}
            root = next(k for k, T in frame.items() if T == (0.0, 0.0, 0.0))
            to_map: Rigid = (root_al.psi, root_al.x0, root_al.y0)
            for k, T in frame.items():
                if k in aligns:
                    continue
                th, tx, ty = _compose(to_map, T)
                td = by[k]
                al = Alignment(tx, ty, th, conf, f"joint ({len(frame)} trials)", td.aligned_dpc)
                opinions[k] = al
                aligns[k] = al
                points[k] = _rigid_points(td, al)
                changed = True
            _ = root
        if not changed:
            break
    cands = cluster_stops([p for ps in [*points.values(), *confirming.values()] for p in ps])
    for c in cands:
        c.approx = bool(c.members) and all(k in auto_keys for k in c.members)
        if c.approx:
            c.sigma = max(c.sigma, AUTO_SPOT_SIGMA_M)
    out = dict(opinions)
    out.update(aligns)
    return LayoutResult(cands, out)


def learn_layout(m: MapData, tracks: list[TrackInput], *, iterations: int = 2) -> LayoutResult:
    """Simulator / bench entry: tracks built by sim/learning_sim.track_from_sim (with ``data``)."""
    occ = Occupancy.from_map(m)
    if occ is None:
        return LayoutResult([], {})
    trials = []
    for tr in tracks:
        if tr.data is None:
            raise ValueError("learn_layout needs TrackInput.data (raw input) - use sim.learning_sim.track_from_sim")
        td = tr.data
        if tr.alignment is not None and td.manual is None:
            td.manual = (*tr.alignment, td.dpc)
        if td.batch is None and td.manual is None:
            got = batch_trial(occ, td)
            if got is not None:
                td.batch, td.start_logp = got
        trials.append(td)
    return learn_map(m, trials, iterations=iterations)


def candidates_to_json(cands: list[Candidate]) -> list[dict[str, object]]:
    return [
        {
            "kind": c.kind,
            "x": round(c.x, 2),
            "y": round(c.y, 2),
            "sigma": round(c.sigma, 2),
            "visits": c.visits,
            "trials": c.trials,
            "weight": round(c.weight, 3),
            "members": c.members,
            **({"approx": True} if c.approx else {}),
        }
        for c in cands
    ]


def candidates_from_json(items: list[dict[str, Any]]) -> list[Candidate]:
    out = []
    for c in items:
        try:
            out.append(
                Candidate(
                    str(c.get("kind", "generator")),
                    float(c["x"]),
                    float(c["y"]),
                    float(c.get("sigma", 3.0)),
                    int(c.get("visits", 1)),
                    int(c.get("trials", 1)),
                    float(c.get("weight", 1.0)),
                    list(c.get("members", [])),
                    bool(c.get("approx", False)),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return out


def merge_learned(
    m: MapData, learned: list[dict[str, object]], *, min_trials: int = 2, min_separation_m: float = 4.0
) -> MapData:
    """MapData with learned candidates added (authored ones win; learned spots near them are dropped).

    Only spots seen in at least ``min_trials`` different trials are used by default: a single visit
    may be a misaligned trial, and a wrong candidate costs more than a missing one."""
    gens = list(m.generators)
    gates = list(m.exit_gates)
    for i, c in enumerate(learned):
        approx = bool(c.get("approx", False))
        # an approximate spot (only automatically placed trials made it) needs a second trial, always
        need = max(min_trials, 2) if approx else min_trials
        if int(c.get("trials", 0)) < need:  # type: ignore[call-overload]
            continue
        x, y = float(c["x"]), float(c["y"])  # type: ignore[arg-type]
        sigma = max(float(c.get("sigma", 3.0)), AUTO_SPOT_SIGMA_M if approx else MIN_SIGMA_M)  # type: ignore[arg-type]
        existing = gens if c.get("kind") == "generator" else gates
        if any(math.hypot(e.pos_m[0] - x, e.pos_m[1] - y) < min_separation_m for e in existing):
            continue
        note = f"{'approx: ' if approx else ''}learned from {c.get('trials')} trials ({c.get('visits')} visits)"
        if c.get("kind") == "generator":
            gens.append(SpawnCandidate(id=f"learned_g{i}", pos_m=(x, y), sigma_m=sigma, note=note))
        elif c.get("kind") == "exit_gate":
            gates.append(ExitGateCandidate(id=f"learned_e{i}", pos_m=(x, y), sigma_m=sigma, note=note))
    return m.model_copy(update={"generators": gens, "exit_gates": gates})


# =========================================================================== knowledge-store adapters
def trial_data_from_track(
    t: dict[str, Any], yaw_knowledge: dict[str, Any], *, session: str | None = None
) -> TrialData | None:
    samples = TrackSamples.from_json(t["samples"])
    if len(samples.t_ms) < 2:
        return None
    from ..input.turn_prior import find_learned_entry_for_key, usable_entry
    from .localizer import UNCALIBRATED_DEG_PER_COUNT

    # the app's and trial_tracks' lookup (an older key that recorded less counts; the tightest usable entry)
    found = find_learned_entry_for_key(yaw_knowledge.get("by_settings", {}), str(t.get("settings", "")))
    got = usable_entry(found[1]) if found else None
    if got is not None:
        dpc, k_sigma = got
    else:
        dpc = float(t.get("dpc_used") or UNCALIBRATED_DEG_PER_COUNT)
        k_sigma = 0.1 if t.get("dpc_source") in ("learned", "this_session") else 0.25
    sess = session or str(t.get("_session", ""))
    statuses = [(float(s["t_s"]), str(s["status"])) for s in t.get("statuses", []) if "t_s" in s and s.get("status")]
    cues = [(float(c["t_s"]), str(c["kind"])) for c in t.get("cues", []) if "t_s" in c and c.get("kind")]
    counter = [(float(c["t_s"]), int(c["remaining"])) for c in t.get("cues", [])
               if c.get("kind") == "gen_counter" and "t_s" in c and "remaining" in c]  # fmt: skip
    return TrialData(
        f"{sess}#{t.get('trial', 0)}",
        samples,
        list(t.get("stops", [])),
        dpc,
        k_sigma,
        statuses,
        cues=cues,
        counter=counter,
    )


def placed_scale(v: Any) -> float:
    """A saved size, held to what the page offers; 1.0 for a label without one (or a broken one)."""
    try:
        s = float(v)
    except (TypeError, ValueError):
        return 1.0
    return min(max(s, PLACED_SCALE_RANGE[0]), PLACED_SCALE_RANGE[1]) if math.isfinite(s) and s > 0.0 else 1.0


def alignment_labels(store: KnowledgeStore, session: str) -> dict[int, tuple[float, float, float, float | None, float]]:
    """trial -> the player's (x0, y0, psi_deg, dpc, scale) from EVERY label owner; the review screen wins."""
    from ..learning.placement import REVIEW_OWNER

    root = store.root / "labels"
    files = sorted([root / f"{session}.json", *root.glob(f"{session}.*.json")])
    files.sort(key=lambda p: p.name == f"{session}.{REVIEW_OWNER}.json")  # review last = wins
    out: dict[int, tuple[float, float, float, float | None, float]] = {}
    for path in files:
        if not path.exists():
            continue
        try:
            items = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for it in items if isinstance(items, list) else []:
            if not isinstance(it, dict) or it.get("kind") != "alignment":
                continue
            try:
                out[int(it["trial"])] = (
                    float(it["x0"]),
                    float(it["y0"]),
                    float(it["psi_deg"]) % 360.0,
                    float(it["dpc"]) if it.get("dpc") else None,
                    placed_scale(it.get("scale", 1.0)),
                )
            except (KeyError, TypeError, ValueError):
                continue
    return out


def pin_labels(store: KnowledgeStore, session: str) -> dict[int, tuple[Pin, ...]]:
    """trial -> the stops the player moved one by one (the review screen's alignment label)."""
    from ..learning.placement import REVIEW_OWNER
    from ..learning.store import read_json

    items = read_json(store.root / "labels" / f"{session}.{REVIEW_OWNER}.json", None)
    out: dict[int, tuple[Pin, ...]] = {}
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict) and it.get("kind") == "alignment":
            try:
                out[int(it["trial"])] = pins_from(it.get("pins"))
            except (KeyError, TypeError, ValueError):
                continue
    return out


def guess_labels(store: KnowledgeStore, session: str) -> set[int]:
    """Trials whose saved placement is the program's own proposal, accepted as it was (``"origin": "proposal"``)."""
    from ..learning.placement import REVIEW_OWNER
    from ..learning.store import read_json

    items = read_json(store.root / "labels" / f"{session}.{REVIEW_OWNER}.json", None)
    out: set[int] = set()
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict) and it.get("kind") == "alignment" and it.get("origin") == "proposal":
            try:
                out.add(int(it["trial"]))
            except (KeyError, TypeError, ValueError):
                continue
    return out


def edit_labels(
    store: KnowledgeStore, session: str
) -> dict[int, tuple[tuple[Anchor, ...], tuple[tuple[float, ...], ...], tuple[float, ...]]]:
    """trial -> the player's keyframes, joins and splits (the review screen's alignment label; read defensively)."""
    from ..learning.placement import REVIEW_OWNER
    from ..learning.store import read_json

    items = read_json(store.root / "labels" / f"{session}.{REVIEW_OWNER}.json", None)
    out: dict[int, tuple[tuple[Anchor, ...], tuple[tuple[float, ...], ...], tuple[float, ...]]] = {}
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict) or it.get("kind") != "alignment":
            continue
        try:
            trial = int(it["trial"])
        except (KeyError, TypeError, ValueError):
            continue
        out[trial] = (anchors_from(it.get("anchors")), joins_from(it.get("joins")), splits_from(it.get("splits")))
    return out


def joins_from(raw: Any) -> tuple[tuple[float, ...], ...]:
    out = []
    for j in raw if isinstance(raw, (list, tuple)) else []:
        try:
            ts = tuple(sorted({round(float(v), 2) for v in j if math.isfinite(float(v))}))
        except (TypeError, ValueError):
            continue
        if len(ts) >= 2:
            out.append(ts)
    return tuple(out)


def splits_from(raw: Any) -> tuple[float, ...]:
    out = set()
    for v in raw if isinstance(raw, (list, tuple)) else []:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.add(round(f, 2))
    return tuple(sorted(out))


def load_start_posterior(store: KnowledgeStore, learner: str, session: str, trial: int) -> F64 | None:
    path = store.root / "evidence" / learner / session / f"start_{trial}.npz"
    if not path.exists():
        return None
    try:
        with np.load(path) as z:
            return dequantize_logp(z["q"])
    except (OSError, ValueError, KeyError):
        return None


def save_start_posterior(directory: Any, trial: int, logp: F64) -> None:
    np.savez_compressed(directory / f"start_{trial}.npz", q=quantize_logp(logp))


def map_trials(
    store: KnowledgeStore,
    map_id: str,
    *,
    learner: str = "map_layout",
    rejected: bool = False,
    gone: frozenset[str] | None = None,
) -> list[TrialData]:
    """Every stored trial of one map with its labels, batch alignment and start posterior. ``rejected``: also the ones
    the player rejected (to SHOW them; nothing may be learned from those). ``gone``: the rejected trials as already
    read (``KnowledgeStore.evidence``)."""
    yaw = store.section("mouse_yaw")
    batches = {
        f"{e.get('_session')}#{e.get('trial')}": e
        for e in store.evidence(learner, rejected=rejected, gone=gone)
        if e.get("kind") == "batch" and e.get("map_id") == map_id
    }
    labels: dict[str, dict[int, tuple[float, float, float, float | None, float]]] = {}
    out = []
    for t in store.evidence("trial_tracks", rejected=rejected, gone=gone):
        if t.get("kind") != "track" or t.get("map_id") != map_id:
            continue
        td = trial_data_from_track(t, yaw)
        if td is None:
            continue
        sess = str(t.get("_session", ""))
        if sess not in labels:
            labels[sess] = alignment_labels(store, sess)
        placed = labels[sess].get(int(t.get("trial", 0)))
        if placed is not None:
            td.manual, td.manual_scale = placed[:4], placed[4]
            td.pins = pin_labels(store, sess).get(int(t.get("trial", 0)), ())
            td.anchors, td.joins, td.splits = edit_labels(store, sess).get(int(t.get("trial", 0)), ((), (), ()))
            td.guess = int(t.get("trial", 0)) in guess_labels(store, sess)
        td.batch = batches.get(td.key)
        if td.batch is not None and td.batch_is_stale(td.batch):
            td.batch = None  # made with a turn rate since disproved: neither its shape nor its place counts
        if td.batch is not None:
            td.start_logp = load_start_posterior(store, learner, sess, int(t.get("trial", 0)))
        out.append(td)
    return out


def kept_entry(store: KnowledgeStore, before: dict[str, Any], trials: int | None = None) -> dict[str, Any]:
    """A map's earlier knowledge, kept because rebuilding it failed (one odd trial must not empty the live map):
    marked ``stale``, and without the spots of a placement the player has taken back since (review 12b) or of a trial
    they rejected. ``trials``: how many of the map's trials count today (rejected ones left out); the old count
    included them."""
    from ..learning.rejected import keys

    gone = set(keys(store))
    for key, a in (before.get("alignments") or {}).items():
        sess, _, trial = str(key).rpartition("#")
        if a.get("source") == "manual" and int(trial or 0) not in alignment_labels(store, sess):
            gone.add(key)
    out = {**before, "stale": True, "alignments": {k: a for k, a in (before.get("alignments") or {}).items()
                                                  if k not in gone}}  # fmt: skip
    out["aligned"] = sum(1 for a in out["alignments"].values() if float(a.get("conf", 0.0)) >= ALIGN_MIN_CONF)
    if trials is not None:
        out["trials"] = int(trials)
    for kind in ("generators", "exit_gates"):
        out[kind] = [c for c in before.get(kind) or [] if not gone & set(c.get("members") or [])]
    return out


def layout_entry(m: MapData, trials: list[TrialData]) -> dict[str, Any]:
    """The ``map_layout`` knowledge entry of one map."""
    res = learn_map(m, trials)
    cands = candidates_to_json(res.candidates)
    return {
        "trials": len(trials),
        "aligned": sum(1 for a in res.alignments.values() if a.conf >= ALIGN_MIN_CONF),
        "alignments": {
            k: {
                "conf": round(a.conf, 3),
                "source": a.source,
                "x0": round(a.x0, 2),
                "y0": round(a.y0, 2),
                "psi": round(a.psi, 2),
                "dpc": a.dpc,
                **({"scale": round(a.scale, 4)} if a.scale != 1.0 else {}),
            }
            for k, a in res.alignments.items()
        },
        "generators": [c for c in cands if c["kind"] == "generator"],
        "exit_gates": [c for c in cands if c["kind"] == "exit_gate"],
    }


# =========================================================================== placement backend
def _ledger_started(store: KnowledgeStore) -> dict[str, float | None]:
    out = {}
    for sid, entry in store.ledger().get("sessions", {}).items():
        v = entry.get("started_unix") if isinstance(entry, dict) else None
        out[sid] = float(v) if isinstance(v, (int, float)) else None
    return out


def _display_dpc(td: TrialData) -> float:
    return td.aligned_dpc


def routes_for_placement(store: KnowledgeStore, registry: MapRegistry, *, limit: int = 20) -> list[TrialRoute]:
    """Trials whose route can be drawn on their map (map known, outline known), newest first; rejected ones are in the
    list (so that it can be taken back) and do not count against ``limit``.

    The route is drawn at the turn rate its alignment used (the player's placement, else the batch
    alignment's corrected turn scale when it has any confidence, else the learned turn rate)."""
    from ..learning.placement import RouteStop, TrialRoute
    from ..learning.rejected import keys

    gone = keys(store)

    section = store.section("map_layout").get("by_map", {})
    started = _ledger_started(store)
    tracks = [t for t in store.evidence("trial_tracks", rejected=True) if t.get("kind") == "track" and t.get("map_id")]
    tracks.sort(key=lambda t: (str(t.get("_session", "")), int(t.get("trial", 0))), reverse=True)
    trials_by_map: dict[str, dict[str, TrialData]] = {}
    out: list[TrialRoute] = []
    for t in tracks:
        if sum(1 for r in out if not r.rejected) >= limit:
            break
        map_id = str(t["map_id"])
        if map_id not in registry or not registry.get(map_id).has_geometry:
            continue
        if map_id not in trials_by_map:
            trials_by_map[map_id] = {td.key: td for td in map_trials(store, map_id, rejected=True)}
        key = f"{t.get('_session', '')}#{t.get('trial', 0)}"
        td = trials_by_map[map_id].get(key)
        if td is None:
            continue
        dpc = _display_dpc(td)
        r = td.route(dpc)
        xy = thin_route(np.stack([r.x, r.y], axis=1))
        used = td.used_pins(r) if td.manual is not None else ()
        anchors = td.edit_anchors(r, (*td.manual[:3], td.manual_scale)) if td.manual is not None else ()
        stops = []
        for s in td.stops:
            what = str(s.get("what", ""))
            if what in ("", "idle"):
                continue
            i = int(np.clip(np.searchsorted(r.t_s, float(s.get("t0_s", 0.0))), 0, len(r.t_s) - 1))
            secs = max(float(s.get("t1_s", s.get("t0_s", 0.0))) - float(s.get("t0_s", 0.0)), 0.0)
            stops.append(RouteStop(round(float(r.x[i]), 2), round(float(r.y[i]), 2), what, round(secs, 1)))
        info = section.get(map_id, {}).get("alignments", {}).get(key)
        suggestion = None
        conf = 0.0
        auto = False
        if info and info.get("source") != "manual":
            same_shape = info.get("dpc") is None or abs(float(info["dpc"]) / dpc - 1.0) < 1e-3
            if same_shape:
                suggestion = (float(info["x0"]), float(info["y0"]), float(info["psi"]) % 360.0)
                conf = float(info.get("conf", 0.0))
                auto = conf >= ALIGN_MIN_CONF
        elif td.batch is not None and abs(float(td.batch.get("dpc", dpc)) / dpc - 1.0) < 1e-3:
            b = td.batch
            suggestion = (float(b["x0"]), float(b["y0"]), float(b["psi"]) % 360.0)
            conf = float(b.get("conf", 0.0))
        sess = str(t.get("_session", ""))
        out.append(
            TrialRoute(
                session=sess,
                trial=int(t.get("trial", 0)),
                map_id=map_id,
                started_unix=started.get(sess),
                duration_s=float(t.get("duration_s", r.t_s[-1] if len(r.t_s) else 0.0)),
                length_m=round(float(r.length[-1]), 1),
                route=tuple((round(float(x), 2), round(float(y), 2)) for x, y in xy),
                stops=tuple(stops),
                suggestion=suggestion,
                suggestion_confidence=round(min(max(conf, 0.0), 1.0), 3),
                placed=(td.manual[0], td.manual[1], td.manual[2]) if td.manual is not None else None,
                auto_placed=auto,
                scale=td.manual_scale if td.manual is not None else 1.0,
                dpc=dpc,
                pins=used,
                lost_pins=len(td.pins) - len(used) if td.manual is not None and td.pins else 0,
                on_map=_solved_view(td, r, dpc, anchors) if anchors else None,
                anchors=anchors,
                joins=td.joins if td.manual is not None else (),
                splits=td.splits if td.manual is not None else (),
                guess=td.guess,
                rejected=key in gone,
            )
        )
    return out


def _solved_view(td: TrialData, r: Route, dpc: float, anchors: tuple[Anchor, ...]) -> tuple[tuple[float, float], ...]:
    """The solved line in map metres (``route_solve``, every keyframe incl. proposals), thinned for display."""
    from .route_edit import RouteEdit
    from .route_solve import route_input_from, solve_route

    assert td.manual is not None
    inp = route_input_from(td, dpc, r)
    sol = solve_route(inp, RouteEdit(*td.manual[:3], td.manual_scale, anchors, td.joins, td.splits))
    xy = thin_route(np.stack([sol.x, sol.y], axis=1))
    return tuple((round(float(x), 2), round(float(y), 2)) for x, y in xy)


def apply_placement(
    store: KnowledgeStore,
    session: str,
    trial: int,
    placement: tuple[float, float, float] | None,
    *,
    scale: float = 1.0,
    dpc: float | None = None,
    pins: Sequence[Pin] = (),
    anchors: Sequence[Anchor] = (),
    joins: Sequence[Sequence[float]] = (),
    splits: Sequence[float] = (),
    origin: str | None = None,
) -> None:
    """Write (or remove, ``None``) the player's placement of one trial and re-learn that map now.

    ``anchors`` / ``joins`` / ``splits``: the route editor's keyframes and object decisions (``route_edit``), saved
    next to the old fields (``pins`` stays for old callers: an older app reads it and ignores the new keys).

    ``origin``: "proposal" when the player accepted the program's guess without changing it (``guess_labels``).

    ``scale``: the size the player gave the route. ``dpc``: the turn rate the route was DRAWN with on the
    page (``TrialRoute.dpc``) - the placement is only true for that shape."""
    from ..learning.labels import write_manual_labels
    from ..learning.placement import REVIEW_OWNER

    path = store.root / "labels" / f"{session}.{REVIEW_OWNER}.json"
    try:
        items = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    except (OSError, ValueError):
        items = []
    items = [
        i for i in (items if isinstance(items, list) else [])
        if not (isinstance(i, dict) and i.get("kind") == "alignment" and int(i.get("trial", -1)) == int(trial))
    ]  # fmt: skip
    track = next(
        (
            t
            for t in store.evidence("trial_tracks")
            if t.get("kind") == "track" and t.get("_session") == session and int(t.get("trial", -1)) == int(trial)
        ),
        None,
    )
    map_id = str(track.get("map_id")) if track is not None and track.get("map_id") else None
    if placement is not None:
        dpc = float(dpc) if dpc is not None and math.isfinite(float(dpc)) and float(dpc) > 0.0 else None
        if dpc is None and map_id is not None:
            td = next((x for x in map_trials(store, map_id) if x.key == f"{session}#{trial}"), None)
            if td is not None:
                td.manual = None  # the shape the route was SHOWN with before this placement
                dpc = _display_dpc(td)
        x0, y0, psi = placement
        items.append(
            {
                "kind": "alignment",
                "trial": int(trial),
                "x0": round(float(x0), 3),
                "y0": round(float(y0), 3),
                "psi_deg": round(float(psi) % 360.0, 3),
                "dpc": dpc,
                "scale": round(placed_scale(scale), 4),
                "placed_unix": round(time.time(), 1),
                **({"pins": [p.to_json() for p in pins]} if pins else {}),
                **({"anchors": [a.to_json() for a in anchors_from(list(anchors))]} if anchors else {}),
                **({"joins": [list(j) for j in joins_from(joins)]} if joins_from(joins) else {}),
                **({"splits": list(splits_from(splits))} if splits_from(splits) else {}),
                **({"origin": "proposal"} if origin == "proposal" else {}),
            }
        )
    write_manual_labels(store, session, items, owner=REVIEW_OWNER)
    from ..learning.labels import bump_placed_rev

    placed = bump_placed_rev(store)  # AFTER the label: a section that read the labels before it stays owed
    if map_id is not None:
        relearn_map(store, map_id, placed=placed)


def floors_entry(n_trials: int) -> dict[str, Any]:
    """What is known of a map with more than one floor: nothing is learned there until the localizer has a floor
    state (its outline is the footprint of all floors) - neither by the digest nor by saving a placement."""
    return {"trials": n_trials, "waiting_for": "floors", "generators": [], "exit_gates": []}


def relearn_map(
    store: KnowledgeStore,
    map_id: str,
    *,
    rejected: tuple[frozenset[str], frozenset[str]] | None = None,
    placed: tuple[int, int] | None = None,
) -> bool:
    """Re-aggregate the ``map_layout`` knowledge of one map now (other maps untouched).

    ``rejected`` = (before, after): the player rejected a trial of this map (or took that back); the map is relearned
    without ``after``. A trial belongs to one map, so the whole section then holds ``after`` - if it held ``before``
    until now: the section says so itself (``_meta.rejected``, one document, no second file to race on) and the worker
    does not rebuild all of it again. Returns whether that was claimed.

    The map is computed first and the section read just before it is written: a rebuild by the digest worker in between
    (another process) is lost only within that instant, not during the seconds the map takes (it is rebuilt from the
    evidence by the next digest that touches ``map_layout``). The rejection claim can never be wrong: a worker's section
    written after this one carries its own ``_meta.rejected``.

    ``placed`` = (before, after): the placement counter around the player's placement (``labels.bump_placed_rev``). The
    section's ``_meta.placed_rev`` moves to ``after`` only if it was ``before``: this rebuilds one map and cannot vouch
    for a section that already missed another placement (the worker rebuilds that one)."""
    from ..learning.rejected import applied_notes, built_without
    from ..world.map_registry import MapRegistry

    registry = MapRegistry.load()
    if map_id not in registry or not registry.get(map_id).has_geometry:
        return False
    m = registry.get(map_id)
    gone = rejected[1] if rejected is not None else None  # ONE reading: what the claim says is what was used
    if m.is_multi_floor:
        tracks = [t for t in store.evidence("trial_tracks", gone=gone) if t.get("kind") == "track"]
        entry = floors_entry(sum(1 for t in tracks if t.get("map_id") == map_id))
    else:
        entry = layout_entry(m, map_trials(store, map_id, gone=gone))
    from ..learning.store import _read_json

    # strict: a section held open this instant must not read as empty - written back, it would hold this map only
    section = _read_json(store.root / "map_layout.json", {}, strict=True)
    section = section if isinstance(section, dict) else {}
    section["by_map"] = {**dict(section.get("by_map", {})), map_id: entry}
    meta = dict(section.get("_meta", {}))
    meta["relearned_unix"] = time.time()
    claimed = False
    if rejected is not None and section.get("by_map"):
        before, after = rejected
        if built_without({"_meta": meta}, applied_notes(store), "map_layout") == sorted(before):
            meta["rejected"] = sorted(after)
            claimed = True
    if placed is not None:
        from ..learning.labels import section_placed_rev

        if section_placed_rev({"_meta": meta}) == placed[0]:
            meta["placed_rev"] = placed[1]
    section["_meta"] = meta
    store.write_section("map_layout", section)
    return claimed

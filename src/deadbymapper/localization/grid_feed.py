"""Feeds the live breadcrumb into the start-pose grid (global_match.StartPoseGrid).

Keeps the trial's dead-reckoning STEPS (camera yaw, key intent, distance) and the grid events
(landmarks, carries) so the grid can be REBUILT at a corrected turn scale ``k`` when the online
estimate (turn_scale.py) moves away from the value the breadcrumb was integrated with.

Turn-rate uncertainty is part of the drift model: a point's tolerance grows by sigma_k x |dp/dk|
(the breadcrumb's sensitivity to k since the anchor, accumulated per step), and every re-anchor
widens psi by sigma_k x (yaw turned since the anchor) and position by sigma_k x |dp/dk|. With a
settled calibration this is ~nothing; with a one-trial calibration (15 %) it keeps the outline match
from becoming confidently wrong.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .global_match import CARRY_PSI_KEEP, CARRY_PSI_SIGMA_DEG, HEADING_JUMP_P, REANCHOR_M, Mode, StartPoseGrid
from .occupancy import Occupancy
from .path_matcher import LandmarkSet

GRID_STEP_M = 2.0
KBANK_MAX = 7  # turn-scale slices of the bank (odd: one centred on the calibration)
KBANK_SINGLE_SIGMA = 0.025  # a calibration this sure needs one slice (its residual is the drift model)
KBANK_DROP_W = 1e-3  # slices below this weight are dropped (after KBANK_DROP_AFTER_M of route)
KBANK_DROP_AFTER_M = 60.0
KBANK_SLICES_PER_TICK = 2  # grid updates are spread over ticks: <= 2 slices do work per tick
KBANK_BACKLOG_PENDING = 3  # more queued operations than this on a slice = a refit's replay is being worked off
# Round 4: heavy-tailed heading process (re-anchors) and heading loss at a carry's end (global_match constants;
# CARRY_LOSES_HEADING also re-draws the particles' psi). Both OFF: on the clean simulator each cost end-of-trial
# accuracy (Test Arena outline: within 5 m at the end 7/20 -> 4/20 and 3/20) and neither bought a measurable gain
# on the realism rows; with DOT_MIN_MASS 0.4 the governor alone kept every post-carry dot right in the 120-degree
# carry scans (docs/LOCALIZATION.md Round 4). Switch on (bench: --gov grid_feed.HEADING_JUMPS=1) once a real
# recording shows the jump rate / carry turn this models.
HEADING_JUMPS = False
CARRY_LOSES_HEADING = False


def _span_open(spans: list[list[int | None]], step: int) -> None:
    if not spans or spans[-1][1] is not None:
        spans.append([step, None])


def _span_close(spans: list[list[int | None]], step: int) -> None:
    if spans and spans[-1][1] is None:
        spans[-1][1] = step


def _in_spans(spans: list[list[int | None]], step: int) -> bool:
    """Is the point made after ``step`` steps inside an exit span (after its start, up to its end)?"""
    return any(a is not None and step > a and (b is None or step <= b) for a, b in spans)


@dataclass(frozen=True, slots=True)
class _Landmark:
    lm: LandmarkSet
    weight: float
    p_unknown: float | None


@dataclass(frozen=True, slots=True)
class _Carry:
    radius_m: float
    psi_keep: float = 1.0  # < 1: the heading is (partly) lost here (``Localizer.disturb``)
    psi_sigma_deg: float = 0.0


@dataclass(frozen=True, slots=True)
class _Field:
    """A generic per-hypothesis log-likelihood at the current point (exit gate on the outline...)."""

    fn: object  # Callable[[StartPoseGrid, tuple[float, float], float], ndarray]  (grid, point, heading_deg)
    weight: float
    yaw_deg: float  # camera yaw (k = 1) when it was observed


class GridFeeder:
    def __init__(
        self,
        occ: Occupancy,
        outside,
        k: float = 1.0,
        sigma_k: float = 0.0,
        *,
        evidence: bool = False,
        defer: bool = False,
    ) -> None:
        self.occ = occ
        self.outside = outside
        self.k = float(k)
        self.sigma_k = float(sigma_k)
        self.evidence = evidence  # track the grid's marginal likelihood (turn-scale banks compare slices)
        self.defer = defer  # queue grid work; ``flush`` runs it (banks spread work over ticks)
        self._ops: list[tuple[str, tuple]] = []
        self.steps: list[tuple[float, float, float]] = []  # (yaw deg at k=1, intent deg, metres)
        self.events: list[tuple[int, object]] = []  # (number of steps before it, event)
        # exit tail: [start, end) step spans in which outline points may lie past the outer wall (end None = open)
        self.exit_spans: list[list[int | None]] = []
        self._start()

    def _start(self) -> None:
        self.grid = StartPoseGrid(self.occ, outside=self.outside)
        self.grid.track_evidence = self.evidence
        self._ops = []
        self.x = self.y = self.length = 0.0
        self.jx = self.jy = 0.0
        self.yaw_anchor: float | None = None
        self.yaw_now = 0.0
        self.grid.anchor_rel = (0.0, 0.0)
        self.grid.anchor_len = 0.0
        self._pending_anchor_len = 0.0
        self._next = 0.0
        self._done_steps = 0

    # ------------------------------------------------------------------ live input
    def step(self, yaw_deg: float, intent_deg: float, dist_m: float) -> None:
        self.steps.append((yaw_deg, intent_deg, dist_m))
        self._apply_step(yaw_deg, intent_deg, dist_m)

    def exit_open(self) -> None:
        """From now on the route may leave through the outer wall (``exit_tail``; kept across rebuilds)."""
        _span_open(self.exit_spans, len(self.steps))

    def exit_close(self) -> None:
        """No longer (a death): later outline points are judged against the wall again."""
        _span_close(self.exit_spans, len(self.steps))

    @property
    def exit_is_open(self) -> bool:
        return bool(self.exit_spans) and self.exit_spans[-1][1] is None

    def landmark(self, lm: LandmarkSet, weight: float, p_unknown: float | None) -> None:
        ev = _Landmark(lm, weight, p_unknown)
        self.events.append((len(self.steps), ev))
        self._apply_event(ev)

    def carry(self, radius_m: float, psi_keep: float | None = None, psi_sigma_deg: float = CARRY_PSI_SIGMA_DEG) -> None:
        """The anchor moved by up to ``radius_m``; ``psi_keep`` < 1 also loses the heading (None: the
        CARRY_LOSES_HEADING switch decides, with CARRY_PSI_KEEP)."""
        if psi_keep is None:
            psi_keep = CARRY_PSI_KEEP if CARRY_LOSES_HEADING else 1.0
        ev = _Carry(radius_m, float(psi_keep), float(psi_sigma_deg))
        self.events.append((len(self.steps), ev))
        self._apply_event(ev)

    def field(self, fn: object, weight: float, yaw_deg: float) -> None:
        ev = _Field(fn, weight, yaw_deg)
        self.events.append((len(self.steps), ev))
        self._apply_event(ev)

    # ------------------------------------------------------------------ geometry
    @property
    def rel(self) -> tuple[float, float]:
        """Current point in the feeder's frame (breadcrumb integrated at turn scale k)."""
        return (self.x, self.y)

    def heading_offset_deg(self, yaw_deg: float) -> float:
        """Camera heading in map terms = psi of a hypothesis + this (yaw_deg = counts x deg/count)."""
        return self.k * yaw_deg

    # ------------------------------------------------------------------ internals
    def _apply_step(self, yaw_deg: float, intent_deg: float, dist_m: float) -> None:
        if self.yaw_anchor is None:
            self.yaw_anchor = yaw_deg
        self.yaw_now = yaw_deg
        h = math.radians(self.k * yaw_deg + intent_deg)
        sh, ch = math.sin(h), math.cos(h)
        self.x += sh * dist_m
        self.y -= ch * dist_m
        self.length += dist_m
        th = math.radians(self.k * (yaw_deg - self.yaw_anchor))  # d heading / d k since the anchor
        self.jx += dist_m * th * ch
        self.jy += dist_m * th * sh
        self._done_steps += 1
        if self.length >= self._next:
            exit_ok = _in_spans(self.exit_spans, self._done_steps)
            self._op("point", ((self.x, self.y), self.length, self.tolerance(), exit_ok))
            self._next = self.length + GRID_STEP_M
            if self.length - self._anchor_len >= REANCHOR_M:
                self._reanchor()

    def tolerance(self) -> float:
        g = self.grid
        base = g.base_tol + 0.5 * g.pos_step + g.drift_frac * max(self.length - self._anchor_len, 0.0)
        return base + self.sigma_k * math.hypot(self.jx, self.jy)

    @property
    def _anchor_len(self) -> float:
        return self._pending_anchor_len

    def _op(self, kind: str, args: tuple) -> None:
        if kind == "reanchor":
            self._pending_anchor_len = float(args[1])
        if self.defer:
            self._ops.append((kind, args))
        else:
            self._run(kind, args)

    def _run(self, kind: str, args: tuple) -> None:
        g = self.grid
        if kind == "point":
            g.add_point(args[0], args[1], tol_m=args[2], exit_ok=args[3])
        elif kind == "reanchor":
            g.reanchor(args[0], args[1], psi_sigma_deg=args[2], pos_sigma_m=args[3], jump_p=args[4])
        elif kind == "landmark":
            rel, length, ev, extra = args
            g.add_landmark(
                rel,
                length,
                ev.lm,
                ev.weight,
                p_unknown=ev.p_unknown,
                area_m2=self.occ.free_area_m2,
                extra_sigma_m=extra,
            )
        elif kind == "diffuse":
            g.diffuse(args[0])
        elif kind == "lose_heading":
            g.lose_heading(args[0], args[1])
        elif kind == "field":
            rel, ev, head = args
            g.apply_loglik(ev.weight * ev.fn(g, rel, head))  # type: ignore[operator]

    def flush(self, max_ops: int | None = None) -> int:
        """Run queued grid work (all of it, or up to ``max_ops`` operations). Returns ops left."""
        n = len(self._ops) if max_ops is None else min(max_ops, len(self._ops))
        todo, self._ops = self._ops[:n], self._ops[n:]
        for kind, args in todo:
            self._run(kind, args)
        return len(self._ops)

    @property
    def pending(self) -> int:
        return len(self._ops)

    def _reanchor(self, extra_pos_sigma: float = 0.0) -> None:
        turned = abs(self.k * (self.yaw_now - (self.yaw_anchor if self.yaw_anchor is not None else self.yaw_now)))
        walked = max(self.length - self._pending_anchor_len, 0.0)
        jump_p = HEADING_JUMP_P * min(walked / REANCHOR_M, 2.0) if HEADING_JUMPS else 0.0
        self._op(
            "reanchor",
            (
                (self.x, self.y),
                self.length,
                self.sigma_k * turned,
                math.hypot(self.sigma_k * math.hypot(self.jx, self.jy), extra_pos_sigma),
                jump_p,
            ),
        )
        self.jx = self.jy = 0.0
        self.yaw_anchor = self.yaw_now

    def _apply_event(self, ev: object) -> None:
        if isinstance(ev, _Landmark):
            self._op("landmark", ((self.x, self.y), self.length, ev, self.sigma_k * math.hypot(self.jx, self.jy)))
        elif isinstance(ev, _Carry):
            self._reanchor()
            if ev.radius_m > 0.0:
                self._op("diffuse", (ev.radius_m,))
            if ev.psi_keep < 1.0:
                self._op("lose_heading", (ev.psi_keep, ev.psi_sigma_deg))
        elif isinstance(ev, _Field):
            self._op("field", ((self.x, self.y), ev, self.heading_offset_deg(ev.yaw_deg)))

    # ------------------------------------------------------------------ rebuild
    def rebuild(self, k: float, sigma_k: float, *, start_step: int = 0, flush: bool = True) -> None:
        """Re-run the trial at a new turn scale (a few hundred ms for a long trial). ``start_step`` > 0
        starts a fresh (uniform) grid at that step and replays only the rest - the route before it is
        forgotten; ``flush=False`` leaves the replayed grid work queued (deferred feeders: ticks run it)."""
        steps, events = self.steps, self.events
        self.k, self.sigma_k = float(k), float(sigma_k)
        self._start()
        self._done_steps = start_step  # step numbers stay those of the whole trial (exit_spans)
        ei = 0
        while ei < len(events) and events[ei][0] < start_step:
            ei += 1  # events before the replayed tail belong to the forgotten part
        for i in range(start_step, len(steps)):
            yaw, intent, d = steps[i]
            while ei < len(events) and events[ei][0] <= i:
                self._apply_event(events[ei][1])
                ei += 1
            self._apply_step(yaw, intent, d)
        while ei < len(events):
            self._apply_event(events[ei][1])
            ei += 1
        self.steps, self.events = steps, events
        if flush:
            self.flush()

    def misfit(self, window_m: float) -> float:
        """Nats the best placement paid over the last ``window_m`` of route (processed points only)."""
        return self.grid.misfit_since(self.length - window_m)


EXTENT_ANGLES = np.radians(np.arange(0.0, 180.0, 5.0))
EXTENT_BASE_TOL_M = 4.0  # outline drawing error + standoff
EXTENT_DRIFT_FRAC = 0.04  # same drift model as the grid (DRIFT_FRAC)


def extent_fits(
    steps: list[tuple[float, float, float]],
    ks: np.ndarray,
    window_m: float,
    box: tuple[float, float],
    extra_tol_m: float = 0.0,
) -> np.ndarray:
    """For each turn scale in ``ks``: can the last ``window_m`` of route fit inside a ``box`` (w, h) - the
    map's walkable bounding box - under SOME rotation (5 deg steps), with the drift tolerance of that
    length? A necessary condition, independent of the grid's re-anchoring: a route whose recent stretch
    is longer in every direction than the map cannot be on the map, whatever the placement. Cheap: one
    vectorised integration of the window for all ks (~1 ms)."""
    acc, start = 0.0, len(steps)
    while start > 0 and acc < window_m:
        start -= 1
        acc += steps[start][2]
    if start >= len(steps):
        return np.ones(len(ks), dtype=bool)
    a = np.asarray(steps[start:], dtype=np.float64)
    yaw, intent, d = a[:, 0], a[:, 1], a[:, 2]
    keep = np.flatnonzero(np.diff(np.floor(np.cumsum(d)), prepend=-1.0) > 0)  # ~one sample per metre
    h = np.radians(np.asarray(ks, dtype=np.float64)[:, None] * yaw[None, :] + intent[None, :])
    x = np.cumsum(np.sin(h) * d, axis=1)[:, keep]
    y = np.cumsum(-np.cos(h) * d, axis=1)[:, keep]
    c, s = np.cos(EXTENT_ANGLES), np.sin(EXTENT_ANGLES)
    u = x[:, :, None] * c + y[:, :, None] * s  # (K, P, A)
    v = -x[:, :, None] * s + y[:, :, None] * c
    tol = EXTENT_BASE_TOL_M + EXTENT_DRIFT_FRAC * acc + extra_tol_m
    ok = (np.ptp(u, axis=1) <= box[0] + tol) & (np.ptp(v, axis=1) <= box[1] + tol)
    return ok.any(axis=1)


def bank_scales(k_center: float, sigma_k: float) -> tuple[list[float], float]:
    """Turn scales of a bank covering +-2 sigma (at most KBANK_MAX) and each slice's residual sigma."""
    if sigma_k <= KBANK_SINGLE_SIGMA:
        return [float(k_center)], float(sigma_k)
    half = KBANK_MAX // 2
    step = 2.0 * sigma_k / half
    return [float(k_center + i * step) for i in range(-half, half + 1)], step / math.sqrt(12.0)


class KBankFeeder:
    """The start-pose grid run at several turn scales at once (one GridFeeder per scale).

    A slice's weight = its grid's marginal likelihood (how well the route at that scale fits the
    outline) x the calibration prior x the turn-scale estimator's evidence (closures, flow). The
    read-outs come from the heaviest slice (its masses scaled by its weight - conservative), samples
    from all slices by weight. So an unsettled calibration (7-15 %) no longer has to be treated as
    random drift that washes the outline evidence out: the route's own fit to the map picks the scale.
    Grid work is queued and spread over ticks (KBANK_SLICES_PER_TICK)."""

    def __init__(self, occ: Occupancy, k_center: float, sigma_k: float) -> None:
        self.occ = occ
        self.k_center = float(k_center)
        self.prior_sigma = max(float(sigma_k), 1e-3)
        ks, residual = bank_scales(k_center, sigma_k)
        multi = len(ks) > 1
        self.slices = [GridFeeder(occ, None, k, residual, evidence=multi, defer=multi) for k in ks]
        self.extra: Callable[[np.ndarray], np.ndarray] | None = None  # turn-estimator log-lik at k
        self.steps: list[tuple[float, float, float]] = []
        self.exit_spans: list[list[int | None]] = []  # exit tail (GridFeeder.exit_spans), handed to refitted slices
        self._rr = 0

    # ------------------------------------------------------------------ input (broadcast)
    def step(self, yaw_deg: float, intent_deg: float, dist_m: float) -> None:
        self.steps.append((yaw_deg, intent_deg, dist_m))
        for f in self.slices:
            f.step(yaw_deg, intent_deg, dist_m)

    def landmark(self, lm: LandmarkSet, weight: float, p_unknown: float | None) -> None:
        for f in self.slices:
            f.landmark(lm, weight, p_unknown)
        self.flush_all()

    def carry(self, radius_m: float, psi_keep: float | None = None, psi_sigma_deg: float = CARRY_PSI_SIGMA_DEG) -> None:
        for f in self.slices:
            f.carry(radius_m, psi_keep, psi_sigma_deg)
        self.flush_all()

    def exit_open(self) -> None:
        _span_open(self.exit_spans, len(self.steps))
        for f in self.slices:
            f.exit_open()

    def exit_close(self) -> None:
        _span_close(self.exit_spans, len(self.steps))
        for f in self.slices:
            f.exit_close()

    @property
    def exit_is_open(self) -> bool:
        return bool(self.exit_spans) and self.exit_spans[-1][1] is None

    def field(self, fn: object, weight: float, yaw_deg: float) -> None:
        for f in self.slices:
            f.field(fn, weight, yaw_deg)
        self.flush_all()

    def tick(self) -> None:
        """Run the queued grid work of at most KBANK_SLICES_PER_TICK slices (round robin). A replayed
        backlog (``refit``) is worked off at KBANK_BACKLOG_OPS_PER_TICK operations per tick."""
        busy = [i for i, f in enumerate(self.slices) if f.pending]
        if not busy:
            return
        n = len(self.slices)
        start = self._rr % n
        order = sorted(busy, key=lambda i: (i - start) % n)[:KBANK_SLICES_PER_TICK]
        backlog = self.catching_up
        for i in order:
            self.slices[i].flush(1 if backlog else None)
        self._rr = order[-1] + 1
        if not backlog:
            self._prune()

    @property
    def catching_up(self) -> bool:
        """A refit's replayed grid work is still queued: read-outs are not trustworthy yet."""
        return any(f.pending > KBANK_BACKLOG_PENDING for f in self.slices)

    def misfit(self, window_m: float) -> float:
        """ABSOLUTE fit of the route to the outline: nats the best placement of the read-out slice paid
        over the last ``window_m`` of route (~0 when the route fits the map)."""
        return self.best.misfit(window_m)

    def misfit_by_slice(self, window_m: float) -> list[tuple[float, float]]:
        return [(f.k, f.misfit(window_m)) for f in self.slices]

    def refit(self, k_center: float, sigma_k: float, tail_m: float) -> None:
        """The route fits the map under none of this bank's turn scales: a NEW bank (another centre,
        wider) replays only the last ``tail_m`` of route from a uniform grid. Its grid work is queued
        and worked off over the following ticks (``catching_up``)."""
        steps = self.steps
        events = self.slices[0].events
        acc, start = 0.0, len(steps)
        while start > 0 and acc < tail_m:
            start -= 1
            acc += steps[start][2]
        ks, residual = bank_scales(k_center, sigma_k)
        multi = len(ks) > 1
        fresh = [GridFeeder(self.occ, None, k, residual, evidence=multi, defer=True) for k in ks]
        for f in fresh:
            f.steps = list(steps)
            f.events = list(events)
            f.exit_spans = [list(sp) for sp in self.exit_spans]
            f.rebuild(f.k, f.sigma_k, start_step=start, flush=False)
        self.slices = fresh
        self.k_center = float(k_center)
        self.prior_sigma = max(float(sigma_k), 1e-3)
        self._rr = 0

    def flush_all(self) -> None:
        for f in self.slices:
            f.flush()

    # ------------------------------------------------------------------ weights
    @property
    def ks(self) -> np.ndarray:
        return np.array([f.k for f in self.slices])

    def log_weights(self) -> np.ndarray:
        ks = self.ks
        lw = -0.5 * ((ks - self.k_center) / self.prior_sigma) ** 2
        if len(self.slices) > 1:
            lw = lw + np.array([f.grid.log_evidence for f in self.slices])
        if self.extra is not None:
            lw = lw + self.extra(ks)
        return lw - float(np.max(lw))

    def weights(self) -> np.ndarray:
        w = np.exp(self.log_weights())
        return w / float(np.sum(w))

    def _prune(self) -> None:
        if len(self.slices) <= 1 or self.length < KBANK_DROP_AFTER_M:
            return
        w = self.weights()
        keep = [f for f, wi in zip(self.slices, w, strict=True) if wi >= KBANK_DROP_W]
        if keep and len(keep) < len(self.slices):
            self.slices = keep

    @property
    def best(self) -> GridFeeder:
        return self.slices[int(np.argmax(self.log_weights()))] if len(self.slices) > 1 else self.slices[0]

    # ------------------------------------------------------------------ the GridFeeder face (heaviest slice)
    @property
    def grid(self) -> StartPoseGrid:
        return self.best.grid

    @property
    def rel(self) -> tuple[float, float]:
        return self.best.rel

    @property
    def x(self) -> float:
        return self.best.x

    @property
    def y(self) -> float:
        return self.best.y

    @property
    def k(self) -> float:
        return self.best.k

    @property
    def length(self) -> float:
        return self.slices[0].length

    def heading_offset_deg(self, yaw_deg: float) -> float:
        return self.best.heading_offset_deg(yaw_deg)

    # ------------------------------------------------------------------ read-outs over the bank
    def turn_summary(self) -> tuple[float, float]:
        """(k mean, k sigma) of the bank's own posterior (outline fit x prior x estimator)."""
        w = self.weights()
        ks = self.ks
        m = float(np.sum(w * ks))
        return m, math.sqrt(float(np.sum(w * (ks - m) ** 2)))

    def modes(self, n: int, radius_m: float, min_mass: float = 0.02) -> list[Mode]:
        """Heaviest clusters of the current position in the best slice. ``min_mass`` = 0 returns the
        best guesses even while no place stands out (the caller shows them as a rough estimate)."""
        f = self.best
        wb = float(self.weights()[self.slices.index(f)])
        found = f.grid.modes(f.rel, n=n, radius_m=radius_m, min_mass=min_mass)
        return [Mode(md.x, md.y, md.psi_deg, md.mass * wb, md.sigma_m) for md in found]

    def mass_near(self, xy: tuple[float, float], radius_m: float) -> float:
        w = self.weights()
        return float(
            sum(wi * f.grid.mass_near(f.rel, xy, radius_m) for f, wi in zip(self.slices, w, strict=True) if wi > 0.02)
        )

    def sample(self, m: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(x, y, psi, k) samples of the CURRENT pose from every slice by weight; psi belongs to k."""
        w = self.weights()
        counts = rng.multinomial(m, w)
        xs, ys, ps, ks = [], [], [], []
        for f, c in zip(self.slices, counts, strict=True):
            if c == 0:
                continue
            x, y, psi = f.grid.sample(int(c), rng, f.rel)
            xs.append(x)
            ys.append(y)
            ps.append(psi)
            ks.append(np.full(int(c), f.k))
        if not xs:
            z = np.zeros(0)
            return z, z, z, z
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(ps), np.concatenate(ks)

    def rebuild(self, k_center: float, sigma_k: float) -> None:
        """New bank around another turn scale; replays the trial (slow: only for big jumps)."""
        steps = self.steps
        events = self.slices[0].events
        fresh = KBankFeeder(self.occ, k_center, sigma_k)
        fresh.extra = self.extra
        for f in fresh.slices:
            f.steps = list(steps)
            f.events = list(events)
            f.rebuild(f.k, f.sigma_k)
        self.__dict__.update(fresh.__dict__)
        self.steps = steps

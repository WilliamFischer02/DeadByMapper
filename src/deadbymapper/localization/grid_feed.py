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
from dataclasses import dataclass

from .global_match import REANCHOR_M, StartPoseGrid
from .occupancy import Occupancy
from .path_matcher import LandmarkSet

GRID_STEP_M = 2.0


@dataclass(frozen=True, slots=True)
class _Landmark:
    lm: LandmarkSet
    weight: float
    p_unknown: float | None


@dataclass(frozen=True, slots=True)
class _Carry:
    radius_m: float


@dataclass(frozen=True, slots=True)
class _Field:
    """A generic per-hypothesis log-likelihood at the current point (exit gate on the outline...)."""

    fn: object  # Callable[[StartPoseGrid, tuple[float, float], float], ndarray]  (grid, point, heading_deg)
    weight: float
    yaw_deg: float  # camera yaw (k = 1) when it was observed


class GridFeeder:
    def __init__(self, occ: Occupancy, outside, k: float = 1.0, sigma_k: float = 0.0) -> None:
        self.occ = occ
        self.outside = outside
        self.k = float(k)
        self.sigma_k = float(sigma_k)
        self.steps: list[tuple[float, float, float]] = []  # (yaw deg at k=1, intent deg, metres)
        self.events: list[tuple[int, object]] = []  # (number of steps before it, event)
        self._start()

    def _start(self) -> None:
        self.grid = StartPoseGrid(self.occ, outside=self.outside)
        self.x = self.y = self.length = 0.0
        self.jx = self.jy = 0.0
        self.yaw_anchor: float | None = None
        self.yaw_now = 0.0
        self.grid.anchor_rel = (0.0, 0.0)
        self.grid.anchor_len = 0.0
        self._next = 0.0
        self._done_steps = 0

    # ------------------------------------------------------------------ live input
    def step(self, yaw_deg: float, intent_deg: float, dist_m: float) -> None:
        self.steps.append((yaw_deg, intent_deg, dist_m))
        self._apply_step(yaw_deg, intent_deg, dist_m)

    def landmark(self, lm: LandmarkSet, weight: float, p_unknown: float | None) -> None:
        ev = _Landmark(lm, weight, p_unknown)
        self.events.append((len(self.steps), ev))
        self._apply_event(ev)

    def carry(self, radius_m: float) -> None:
        ev = _Carry(radius_m)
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

    def tolerance(self) -> float:
        g = self.grid
        base = g.base_tol + 0.5 * g.pos_step + g.drift_frac * max(self.length - g.anchor_len, 0.0)
        return base + self.sigma_k * math.hypot(self.jx, self.jy)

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
            self.grid.add_point((self.x, self.y), self.length, tol_m=self.tolerance())
            self._next = self.length + GRID_STEP_M
            if self.length - self.grid.anchor_len >= REANCHOR_M:
                self._reanchor()

    def _reanchor(self, extra_pos_sigma: float = 0.0) -> None:
        turned = abs(self.k * (self.yaw_now - (self.yaw_anchor if self.yaw_anchor is not None else self.yaw_now)))
        self.grid.reanchor(
            (self.x, self.y),
            self.length,
            psi_sigma_deg=self.sigma_k * turned,
            pos_sigma_m=math.hypot(self.sigma_k * math.hypot(self.jx, self.jy), extra_pos_sigma),
        )
        self.jx = self.jy = 0.0
        self.yaw_anchor = self.yaw_now

    def _apply_event(self, ev: object) -> None:
        g = self.grid
        if isinstance(ev, _Landmark):
            g.add_landmark(
                (self.x, self.y),
                self.length,
                ev.lm,
                ev.weight,
                p_unknown=ev.p_unknown,
                area_m2=self.occ.free_area_m2,
                extra_sigma_m=self.sigma_k * math.hypot(self.jx, self.jy),
            )
        elif isinstance(ev, _Carry):
            self._reanchor()
            g.diffuse(ev.radius_m)
        elif isinstance(ev, _Field):
            g.apply_loglik(ev.weight * ev.fn(g, (self.x, self.y), self.heading_offset_deg(ev.yaw_deg)))  # type: ignore[operator]

    # ------------------------------------------------------------------ rebuild
    def rebuild(self, k: float, sigma_k: float) -> None:
        """Re-run the whole trial at a new turn scale (a few hundred ms for a long trial)."""
        steps, events = self.steps, self.events
        self.k, self.sigma_k = float(k), float(sigma_k)
        self._start()
        ei = 0
        for i, (yaw, intent, d) in enumerate(steps):
            while ei < len(events) and events[ei][0] <= i:
                self._apply_event(events[ei][1])
                ei += 1
            self._apply_step(yaw, intent, d)
        while ei < len(events):
            self._apply_event(events[ei][1])
            ei += 1
        self.steps, self.events = steps, events

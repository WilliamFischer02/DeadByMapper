"""Online estimate of the turn-rate scale ``k`` (true camera yaw / yaw from counts x deg-per-count).

The breadcrumb's shape depends on ``k``: a heading error of (k - 1) x (yaw turned) bends the whole
route. One trial of mouse-yaw learning leaves ~7-15 % relative uncertainty, which is enough to make
the outline match confidently WRONG (tools/bench_global.py --turn-sigma 0.15, before this module:
100 % false LOCKED on two of three maps). Two observable sources pin ``k`` down during a trial:

* **Loop closures from behaviour.** Two repairs of the same generator are the same point. The
  breadcrumb is integrated for a bank of ``k`` values at once (``K_N`` sin/cos per tick), so the gap
  between the two stops is known for every ``k``; the gap must be ~0 (+ standoff + speed drift).
  Which earlier stop is the same object is decided by a mixture: "same" (Gaussian on the gap) vs.
  "a different generator" (uniform over a disc) - so a wrong association costs little.
* **Optical-flow yaw rate** (``MotionObserved.yaw_rate_dps``), only when its gain relative to the true
  yaw is calibrated (flow under-reads yaw near scenery: the mouse-yaw learner measured a 0.73
  flow/closure ratio on real data). Uncalibrated flow is ignored, never trusted.

The posterior over ``k`` is a 1-D grid (prior = the learned calibration). Consumers: the outline grid
(tolerance and heading blur scale with ``sigma_k``), the particle filter (re-weights particles by their
own ``k``), and the trial-end report (``summary``) for the learner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]

K_N = 81
K_SPAN_SIGMAS = 4.0
STANDOFF_GAP_M = 2.0  # two repairs of one generator from different sides are up to ~2 m apart
SPEED_DRIFT_FRAC = 0.03  # gap growth per metre walked between the two stops (speed / stuck error)
ASSOC_GATE_M = 14.0  # ASSUMPTION: distinct generators stand further apart than this (not verified per map)
DIFF_MIN_GAP_M = 12.0  # ... so "a different generator" cannot explain a gap below ~12 m (soft edge 1 m)
P_SAME_PRIOR = 0.8  # ASSUMPTION: a repair that some plausible turn scale brings within the gate is a return
DIFFERENT_DISC_M = 40.0  # "a different generator" places the gap uniformly in this disc
MIN_CLOSURE_PATH_M = 30.0  # shorter loops carry no information about k
SAME_VISIT_M = 5.0  # a repair start this close (route length) to the previous one continues that visit
ASSOC_SIGMAS = 1.0  # only turn scales within 1 sigma of the estimate may make an association (no long shots)
FLOW_MIN_RATE_DPS = 25.0
FLOW_MAX_RATE_DPS = 300.0
FLOW_SIGMA_FRAC = 0.25  # one flow sample's relative noise
FLOW_SYS_FRAC = 0.04  # systematic floor: the calibrated gain itself is uncertain
FLOW_MAX_WEIGHT = 400.0  # cap on effective flow samples (correlated frames are not independent)
# Heading anchors (moon / sun, HeadingAnchorObserved): one sighting's bearing error. ASSUMPTION - the
# detector does not exist yet; a screen-x error of ~1 % of the width through a ~95 deg FOV plus an
# FOV-setting error of a few % at the screen edge.
ANCHOR_SIGMA_DEG = 3.0
ANCHOR_HIT = 0.9  # P(the sighting is the anchor) x its confidence; the rest is uniform over 360 deg
ANCHOR_MIN_TURN_DEG = 60.0  # sightings closer in camera yaw carry ~nothing about k (sigma_k ~ 4 deg / turn)


@dataclass(frozen=True, slots=True)
class TurnScaleSummary:
    k: float
    sigma: float
    closures: int
    flow_samples: int


class TurnScaleEstimator:
    def __init__(self, prior_sigma: float, *, flow_gain: float | None = None) -> None:
        sig = max(float(prior_sigma), 0.005)
        lo = max(0.4, 1.0 - K_SPAN_SIGMAS * sig)
        hi = min(1.9, 1.0 + K_SPAN_SIGMAS * sig)
        self.k = np.linspace(lo, hi, K_N)
        self.prior_sigma = sig
        self.logp = -0.5 * ((self.k - 1.0) / sig) ** 2
        self.flow_gain = flow_gain
        self._flow_num = 0.0
        self._flow_den = 0.0
        self._flow_n = 0
        self.closures = 0
        self.last_was_return = False  # the latest repair() was (probably) a generator repaired before
        self.closure_log: list[tuple[float, float, float, float]] = []  # (path m, gap at mean k, min gap, k there)
        self.anchor_closures = 0
        self.reset_path()

    def reset_path(self) -> None:
        """New trial: the breadcrumb bank restarts at the origin (the k posterior is kept)."""
        self.x = np.zeros(K_N)
        self.y = np.zeros(K_N)
        self.length = 0.0
        self.break_m = 0.0  # summed radii of carries so far (unknown displacements of the route)
        self.stops: list[tuple[F64, F64, float, float]] = []  # (x bank, y bank, path length, break_m)
        self._anchors: dict[str, tuple[float, float]] = {}  # anchor id -> (yaw deg, bearing) of the last sighting used

    # ------------------------------------------------------------------ inputs
    def add_break(self, radius_m: float) -> None:
        """The killer carried the player up to ``radius_m``: loops across it are looser."""
        self.break_m += max(float(radius_m), 0.0)

    def step(self, yaw_deg: float, intent_deg: float, dist_m: float) -> None:
        """One dead-reckoned step: camera yaw (counts x deg/count, unscaled) + key intent."""
        h = np.radians(self.k * yaw_deg + intent_deg)
        self.x += np.sin(h) * dist_m
        self.y -= np.cos(h) * dist_m
        self.length += dist_m

    def repair(self) -> bool:
        """The player started repairing a generator here. Returns True when it closed a loop."""
        closed = False
        self.last_was_return = False
        if self.stops and self.length - self.stops[-1][2] < SAME_VISIT_M:
            self.last_was_return = True
            return False  # resumed the same repair without walking off: the same visit, not a loop
        mu, sd = self.mean(), self.std()
        plausible = np.abs(self.k - mu) <= ASSOC_SIGMAS * sd + 1e-9
        for sx, sy, _slen, sbreak in self.stops:
            if self.break_m - sbreak <= ASSOC_GATE_M:
                gap0 = np.hypot(self.x - sx, self.y - sy)
                if float(np.min(gap0[plausible])) <= ASSOC_GATE_M:
                    self.last_was_return = True  # probably the same generator as before
        for sx, sy, slen, sbreak in self.stops:
            path = self.length - slen
            carried = self.break_m - sbreak
            if path < MIN_CLOSURE_PATH_M or carried > ASSOC_GATE_M:
                continue
            gap = np.hypot(self.x - sx, self.y - sy)
            if float(np.min(gap[plausible])) > ASSOC_GATE_M:
                continue  # no plausible turn scale brings us back there: a different generator
            sig = math.hypot(STANDOFF_GAP_M, SPEED_DRIFT_FRAC * path, 0.5 * carried)
            same = -0.5 * (gap / sig) ** 2 - math.log(2.0 * math.pi * sig * sig)
            # a different generator: anywhere in a disc, but not closer than generators stand apart
            diff = math.log(1.0 / (math.pi * DIFFERENT_DISC_M**2)) - np.logaddexp(0.0, -(gap - DIFF_MIN_GAP_M))
            ll = np.logaddexp(math.log(P_SAME_PRIOR) + same, math.log(1.0 - P_SAME_PRIOR) + diff)
            self.logp += ll - float(np.max(ll))
            self.logp -= float(np.max(self.logp))
            self.closures += 1
            i_min = int(np.argmin(np.where(plausible, gap, np.inf)))
            self.closure_log.append(
                (
                    round(path, 1),
                    round(float(gap[np.argmin(np.abs(self.k - mu))]), 1),
                    round(float(gap[i_min]), 1),
                    round(float(self.k[i_min]), 3),
                )
            )
            closed = True
        self.stops.append((self.x.copy(), self.y.copy(), self.length, self.break_m))
        return closed

    def anchor(self, anchor_id: str, yaw_deg: float, bearing_deg: float, confidence: float = 1.0) -> bool:
        """A far-away fixed feature (HeadingAnchorObserved) at ``bearing_deg`` from the camera's forward
        direction while the camera yaw (counts x deg/count, unscaled) is ``yaw_deg``. Its world azimuth
        psi + k x yaw + bearing never changes within the trial, so between two sightings
        k x (yaw_j - yaw_i) = bearing_i - bearing_j (mod 360): a heading loop closure. Consecutive accepted
        sightings of one anchor are compared (chain); the likelihood is a wrapped normal mixed with a
        uniform (a misdetection cannot veto the truth). Returns True when evidence was added."""
        ref = self._anchors.get(anchor_id)
        if ref is None:
            self._anchors[anchor_id] = (yaw_deg, bearing_deg)
            return False
        dyaw = yaw_deg - ref[0]
        if abs(dyaw) < ANCHOR_MIN_TURN_DEG:
            return False  # too little turned in between to say anything about k
        sig = ANCHOR_SIGMA_DEG * math.sqrt(2.0)
        r = (self.k * dyaw + bearing_deg - ref[1] + 180.0) % 360.0 - 180.0
        # wrapped normal ~ normal for sig << 360; the uniform covers a wrong detection
        hit = np.exp(-0.5 * (r / sig) ** 2) / (math.sqrt(2.0 * math.pi) * sig)
        p = ANCHOR_HIT * min(max(confidence, 0.0), 1.0)
        ll = np.log(p * hit + (1.0 - p) / 360.0)
        self.logp += ll - float(np.max(ll))
        self.logp -= float(np.max(self.logp))
        self._anchors[anchor_id] = (yaw_deg, bearing_deg)
        self.anchor_closures += 1
        return True

    def flow(self, yaw_rate_dps: float, count_rate_dps: float, quality: float = 1.0) -> None:
        """Measured camera yaw rate vs. the rate the counts predict at k = 1 (both deg/s)."""
        if self.flow_gain is None or quality < 0.5:
            return
        c = abs(count_rate_dps)
        if not (FLOW_MIN_RATE_DPS <= c <= FLOW_MAX_RATE_DPS):
            return
        m = yaw_rate_dps / self.flow_gain
        self._flow_num += m * count_rate_dps
        self._flow_den += count_rate_dps * count_rate_dps
        self._flow_n += 1

    # ------------------------------------------------------------------ read-out
    def _posterior_log(self) -> F64:
        lp = self.logp
        if self._flow_n >= 20 and self._flow_den > 0:
            k_flow = self._flow_num / self._flow_den
            n_eff = min(self._flow_n, FLOW_MAX_WEIGHT)
            s = math.hypot(FLOW_SIGMA_FRAC / math.sqrt(n_eff), FLOW_SYS_FRAC) * k_flow
            lp = lp - 0.5 * ((self.k - k_flow) / s) ** 2
        return lp

    def posterior(self) -> F64:
        lp = self._posterior_log()
        p = np.exp(lp - float(np.max(lp)))
        return p / float(np.sum(p))

    def mean(self) -> float:
        return float(np.sum(self.posterior() * self.k))

    def std(self) -> float:
        p = self.posterior()
        m = float(np.sum(p * self.k))
        step = float(self.k[1] - self.k[0])
        return math.sqrt(float(np.sum(p * (self.k - m) ** 2)) + (0.5 * step) ** 2)

    def loglik_at(self, k: F64) -> F64:
        """Evidence gathered so far (posterior / prior) at arbitrary k (particles' own scales)."""
        lp = self._posterior_log() + 0.5 * ((self.k - 1.0) / self.prior_sigma) ** 2
        lp = lp - float(np.max(lp))
        return np.interp(k, self.k, lp, left=float(lp[0]), right=float(lp[-1]))

    @property
    def informed(self) -> bool:
        return self.closures > 0 or self._flow_n >= 20 or self.anchor_closures > 0

    def summary(self) -> TurnScaleSummary:
        return TurnScaleSummary(self.mean(), self.std(), self.closures, self._flow_n)

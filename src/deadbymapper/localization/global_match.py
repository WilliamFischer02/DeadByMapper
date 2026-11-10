"""Global localization from the map outline (and optional landmarks) without a first fix.

``StartPoseGrid`` is a grid filter over the pose of an ANCHOR point of the breadcrumb: position
(x0, y0) on a coarse grid of walkable cells x heading offset psi. Between re-anchorings the anchor
does not move, so there is no prediction step: each new breadcrumb point ``p`` is mapped into the map
by every hypothesis, ``x0 + R(psi) (p - anchor)``, and costs log-likelihood when it lands outside
walkable space (bounds minus solid structures) by more than a tolerance that grows with the distance
walked since the anchor (dead-reckoning drift). One vectorised lookup per hypothesis per 2 m of route.

Every ``REANCHOR_M`` of route the grid is RE-ANCHORED at the current breadcrumb point: each hypothesis'
mass moves to the cell of its current position (psi is unchanged - it is the rotation between the
breadcrumb frame and the map), then is blurred by the drift expected over that stretch. So the
tolerance stays bounded while the evidence keeps accumulating over the whole trial.

Uses:
  * online (Localizer, maps with bounds but no landmark candidates): seeds / refreshes the particle
    filter and vetoes LOCKED while the outline leaves several poses plausible (mirror symmetry);
  * offline (map_layout learner): aligns a finished trial's route to the map, optionally also scoring
    its interaction stops against already-learned landmark candidates.

Rotation convention matches PathMatcher: map = anchor + [[c, -s], [s, c]] @ rel, psi clockwise deg.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .occupancy import Occupancy
from .path_matcher import LandmarkSet

F64 = NDArray[np.float64]

POS_STEP_M = 2.5
PSI_STEP_DEG = 4.0
BASE_TOL_M = 1.0  # outline / structure footprints are approximate
DRIFT_FRAC = 0.04  # tolerance growth per metre walked since the anchor (3 % yaw/speed error + slack)
OUTSIDE_COST_PER_M = 1.2  # nats per metre beyond the tolerance, per route point
OUTSIDE_COST_CAP = 4.0  # one point (a vault, a mis-drawn edge) can never veto a hypothesis alone
REANCHOR_M = 40.0  # re-anchor cadence: bounds the tolerance at ~BASE + cell + 1.6 m
SUPPORT_K = 6000  # read-outs (modes, confirmation) look at the heaviest K hypotheses only
LOGP_FLOOR = 40.0  # nats below the best: never quite zero, so a wrongly penalised truth can recover


@dataclass(frozen=True, slots=True)
class Mode:
    x: float
    y: float
    psi_deg: float
    mass: float
    sigma_m: float = 3.0


def outside_distance(occ: Occupancy) -> NDArray[np.float32]:
    """Distance (m) from each cell to the nearest walkable cell (0 inside walkable space)."""
    import cv2

    blocked = (~occ.walkable).astype(np.uint8)
    return cv2.distanceTransform(blocked, cv2.DIST_L2, 5).astype(np.float32) * occ.res


class StartPoseGrid:
    def __init__(
        self,
        occ: Occupancy,
        *,
        pos_step_m: float = POS_STEP_M,
        psi_step_deg: float = PSI_STEP_DEG,
        drift_frac: float = DRIFT_FRAC,
        base_tol_m: float = BASE_TOL_M,
        outside: NDArray[np.float32] | None = None,
    ) -> None:
        self.occ = occ
        self.outside = outside if outside is not None else outside_distance(occ)
        self.res = occ.res
        self.rows, self.cols = occ.rows, occ.cols
        w, h = occ.cols * occ.res, occ.rows * occ.res
        self.gcols = int(math.ceil(w / pos_step_m))
        self.grows = int(math.ceil(h / pos_step_m))
        gx, gy = np.meshgrid((np.arange(self.gcols) + 0.5) * pos_step_m, (np.arange(self.grows) + 0.5) * pos_step_m)
        gx, gy = gx.ravel(), gy.ravel()
        ok = occ.is_walkable(gx, gy)
        self.cell_of = np.full(gx.size, -1, dtype=np.int64)  # dense grid cell -> hypothesis row (or -1)
        self.cell_of[ok] = np.arange(int(ok.sum()))
        self.dense_idx = np.flatnonzero(ok)
        self.x0 = gx[ok]
        self.y0 = gy[ok]
        self.pos_step = pos_step_m
        self.psi = np.arange(0.0, 360.0, psi_step_deg)
        r = np.radians(self.psi)
        self.c = np.cos(r)
        self.s = np.sin(r)
        self.logp = np.zeros((self.x0.size, self.psi.size))
        self.drift_frac = drift_frac
        self.base_tol = base_tol_m
        self.n_points = 0
        self.anchor_rel = (0.0, 0.0)
        self.anchor_len = 0.0

    @property
    def n_hypotheses(self) -> int:
        return int(self.logp.size)

    # ------------------------------------------------------------------ updates
    def _outside_at(self, x: F64, y: F64) -> NDArray[np.float32]:
        ix = np.floor(x / self.res).astype(np.int64)
        iy = np.floor(y / self.res).astype(np.int64)
        valid = (ix >= 0) & (ix < self.cols) & (iy >= 0) & (iy < self.rows)
        out = np.empty(x.shape, dtype=np.float32)
        out[valid] = self.outside[iy[valid], ix[valid]]
        if not valid.all():  # beyond the grid: the edge cell's distance plus the gap to the grid
            xv, yv = x[~valid], y[~valid]
            ex = np.clip(ix[~valid], 0, self.cols - 1)
            ey = np.clip(iy[~valid], 0, self.rows - 1)
            gap = np.hypot(
                np.maximum(np.maximum(-xv, xv - self.cols * self.res), 0.0),
                np.maximum(np.maximum(-yv, yv - self.rows * self.res), 0.0),
            )
            out[~valid] = self.outside[ey, ex] + gap
        return out

    def map_points(self, rel: tuple[float, float]) -> tuple[F64, F64]:
        """Map-frame position of a breadcrumb point under every hypothesis -> (H, P) arrays."""
        px = rel[0] - self.anchor_rel[0]
        py = rel[1] - self.anchor_rel[1]
        ox = self.c * px - self.s * py  # (P,)
        oy = self.s * px + self.c * py
        return self.x0[:, None] + ox[None, :], self.y0[:, None] + oy[None, :]

    def _normalise(self) -> None:
        self.logp -= float(np.max(self.logp))
        np.maximum(self.logp, -LOGP_FLOOR, out=self.logp)

    def add_point(
        self, rel: tuple[float, float], path_len_m: float, weight: float = 1.0, *, tol_m: float | None = None
    ) -> None:
        x, y = self.map_points(rel)
        d = self._outside_at(x, y)
        if tol_m is not None:
            tol = tol_m
        else:
            tol = self.base_tol + 0.5 * self.pos_step + self.drift_frac * max(path_len_m - self.anchor_len, 0.0)
        cost = np.minimum(np.maximum(d - tol, 0.0) * OUTSIDE_COST_PER_M, OUTSIDE_COST_CAP)
        self.logp -= weight * cost
        self._normalise()
        self.n_points += 1

    def add_landmark(
        self,
        rel: tuple[float, float],
        path_len_m: float,
        lm: LandmarkSet,
        weight: float = 1.0,
        *,
        p_unknown: float | None = None,
        area_m2: float | None = None,
    ) -> None:
        """A stop at ``rel`` was an interaction with an object of this kind.

        Likelihood = (1 - p_unknown) * mean_k N(candidate k) + p_unknown / walkable area. ``p_unknown``
        is the chance the object stands at a spot the map does not list (learned maps are incomplete
        by nature). Without it, a floor 6 nats under the peak is used (authored, complete maps)."""
        x, y = self.map_points(rel)
        drift = self.drift_frac * max(path_len_m - self.anchor_len, 0.0)
        se2 = lm.sigmas**2 + lm.standoff_m**2 + drift**2 + (0.5 * self.pos_step) ** 2
        k = lm.centers.shape[0]
        best = np.full(x.shape, -np.inf)
        for j in range(k):  # K is small; avoids an (H, P, K) temporary
            v = -((x - lm.centers[j, 0]) ** 2 + (y - lm.centers[j, 1]) ** 2) / (2.0 * se2[j]) - math.log(
                2.0 * math.pi * se2[j]
            )
            best = np.logaddexp(best, v)
        if p_unknown is not None and area_m2:
            pu = min(max(p_unknown, 1e-3), 0.999)
            ll = np.logaddexp(best + math.log((1.0 - pu) / k), math.log(pu / area_m2))
        else:
            floor = float(np.max(-np.log(2.0 * math.pi * se2))) - 6.0  # a missing candidate costs <= 6 nats
            ll = np.logaddexp(best, floor)
        self.logp += weight * (ll - float(np.max(ll)))
        self._normalise()

    def reanchor(self, now_rel: tuple[float, float], now_len_m: float) -> None:
        """Move the anchor to the current breadcrumb point, carrying the posterior along."""
        p = self.posterior()
        x, y = self.map_points(now_rel)
        ix = np.floor(x / self.pos_step).astype(np.int64)
        iy = np.floor(y / self.pos_step).astype(np.int64)
        inside = (ix >= 0) & (ix < self.gcols) & (iy >= 0) & (iy < self.grows)
        dense = np.where(inside, iy * self.gcols + ix, 0)
        h_new = np.where(inside, self.cell_of[dense], -1)
        ok = h_new >= 0
        k = np.broadcast_to(np.arange(self.psi.size)[None, :], p.shape)
        flat = h_new[ok] * self.psi.size + k[ok]
        newp = np.bincount(flat, weights=p[ok], minlength=self.logp.size).reshape(self.logp.shape)
        # drift over the stretch since the last anchor: blur position (3-tap per axis) and psi (3-tap)
        walked = max(now_len_m - self.anchor_len, 0.0)
        if walked > 0.25 * REANCHOR_M:
            full = np.zeros((self.grows * self.gcols, self.psi.size))
            full[self.dense_idx] = newp
            full = full.reshape(self.grows, self.gcols, self.psi.size)
            for ax in (0, 1):  # zero-filled shifts: never leak mass across opposite map edges
                nb = np.zeros_like(full)
                lo = [slice(None)] * 3
                hi = [slice(None)] * 3
                lo[ax], hi[ax] = slice(1, None), slice(None, -1)
                nb[tuple(lo)] += full[tuple(hi)]
                nb[tuple(hi)] += full[tuple(lo)]
                full = 0.5 * full + 0.25 * nb
            full = 0.5 * full + 0.25 * (np.roll(full, 1, axis=2) + np.roll(full, -1, axis=2))  # psi is circular
            newp = full.reshape(-1, self.psi.size)[self.dense_idx]
        total = float(newp.sum())
        if total <= 0.0:  # every hypothesis left the map: start over rather than divide by zero
            self.logp[:] = 0.0
        else:
            self.logp = np.log(newp / total + 1e-300)
            self._normalise()
        self.anchor_rel = (float(now_rel[0]), float(now_rel[1]))
        self.anchor_len = float(now_len_m)

    # ------------------------------------------------------------------ read-out
    def posterior(self) -> F64:
        p = np.exp(self.logp - float(np.max(self.logp)))
        return p / float(np.sum(p))

    def _support(self, now_rel: tuple[float, float]) -> tuple[F64, F64, F64, NDArray[np.int64]]:
        """(x, y, p, flat index) of the heaviest SUPPORT_K hypotheses at the current position."""
        p = self.posterior().ravel()
        k = min(SUPPORT_K, p.size)
        idx = np.argpartition(-p, k - 1)[:k] if k < p.size else np.arange(p.size)
        h, j = np.divmod(idx, self.psi.size)
        px = now_rel[0] - self.anchor_rel[0]
        py = now_rel[1] - self.anchor_rel[1]
        x = self.x0[h] + self.c[j] * px - self.s[j] * py
        y = self.y0[h] + self.s[j] * px + self.c[j] * py
        return x, y, p[idx], idx

    def mass_near(self, now_rel: tuple[float, float], xy: tuple[float, float], radius_m: float) -> float:
        """Posterior mass whose current position is within ``radius_m`` of ``xy`` (support only, so a
        flat posterior reads low - conservative for the LOCKED veto)."""
        x, y, p, _ = self._support(now_rel)
        return float(np.sum(p[(x - xy[0]) ** 2 + (y - xy[1]) ** 2 <= radius_m * radius_m]))

    def modes(
        self, now_rel: tuple[float, float], n: int = 4, radius_m: float = 6.0, min_mass: float = 0.02
    ) -> list[Mode]:
        """Greedy clusters of the CURRENT position, heaviest first."""
        x, y, p, idx = self._support(now_rel)
        order = np.argsort(-p)
        x, y, p, idx = x[order], y[order], p[order], idx[order]
        psi = self.psi[idx % self.psi.size]
        alive = np.ones(p.size, dtype=bool)
        out: list[Mode] = []
        while len(out) < n and alive.any():
            i = int(np.flatnonzero(alive)[0])
            near = alive & ((x - x[i]) ** 2 + (y - y[i]) ** 2 <= radius_m * radius_m)
            m = float(np.sum(p[near]))
            if m < min_mass:
                break
            w = p[near]
            mx, my = float(np.average(x[near], weights=w)), float(np.average(y[near], weights=w))
            sig = math.sqrt(
                float(np.average((x[near] - mx) ** 2 + (y[near] - my) ** 2, weights=w)) + (0.5 * self.pos_step) ** 2
            )
            out.append(Mode(mx, my, float(psi[i]), m, sig))
            alive &= ~near
        return out

    def sample(self, m: int, rng: np.random.Generator, now_rel: tuple[float, float]) -> tuple[F64, F64, F64]:
        """Draw current (x, y, psi) samples from the posterior (jittered within a cell)."""
        p = self.posterior().ravel()
        idx = rng.choice(p.size, size=m, p=p)
        h, k = np.divmod(idx, self.psi.size)
        psi = (self.psi[k] + rng.uniform(-0.5, 0.5, m) * (self.psi[1] - self.psi[0])) % 360.0
        x0 = self.x0[h] + rng.uniform(-0.5, 0.5, m) * self.pos_step
        y0 = self.y0[h] + rng.uniform(-0.5, 0.5, m) * self.pos_step
        r = np.radians(psi)
        px = now_rel[0] - self.anchor_rel[0]
        py = now_rel[1] - self.anchor_rel[1]
        return x0 + np.cos(r) * px - np.sin(r) * py, y0 + np.sin(r) * px + np.cos(r) * py, psi

    def best(self) -> tuple[float, float, float, float]:
        """(anchor x0, y0, psi, posterior mass of that cell)."""
        p = self.posterior()
        h, k = np.unravel_index(int(np.argmax(p)), p.shape)
        return float(self.x0[h]), float(self.y0[h]), float(self.psi[k]), float(p[h, k])


def align_route(
    occ: Occupancy,
    route_xy: F64,
    route_len: F64,
    *,
    stops: list[tuple[tuple[float, float], float, LandmarkSet]] | None = None,
    step_m: float = 2.0,
    max_len_m: float | None = None,
    outside: NDArray[np.float32] | None = None,
    pos_step_m: float = POS_STEP_M,
    psi_step_deg: float = PSI_STEP_DEG,
) -> StartPoseGrid:
    """Offline: score a whole relative route against the map. The grid stays anchored at the route
    START (no re-anchoring), so ``best()``/``modes(start)`` give the trial's start pose; ``max_len_m``
    bounds the drift that anchoring accumulates."""
    g = StartPoseGrid(occ, outside=outside, pos_step_m=pos_step_m, psi_step_deg=psi_step_deg)
    g.anchor_rel = (float(route_xy[0, 0]), float(route_xy[0, 1])) if len(route_xy) else (0.0, 0.0)
    next_len = 0.0
    for (x, y), L in zip(route_xy, route_len, strict=True):
        if max_len_m is not None and max_len_m < L:
            break
        if next_len <= L:
            g.add_point((float(x), float(y)), float(L))
            next_len = L + step_m
    for rel, L, lm in stops or []:
        if max_len_m is None or max_len_m >= L:
            g.add_landmark(rel, L, lm)
    return g

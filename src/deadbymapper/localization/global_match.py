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
SNAP_CELLS = 1.5  # re-anchor targets up to 1.5 cells outside walkable space snap to the nearest walkable cell
PAD_M = 20.0  # outline lookups beyond the map: the cost saturates OUTSIDE_COST_CAP / 1.2 = 3.3 m past tolerance
# Round 4: the dead-reckoned heading is lost in JUMPS (heading audit: 10-25 deg within a minute, alternating at
# generator stops; ~150 deg across a carry), not by Gaussian drift. A Gaussian process model explains a jump by
# moving mass to a wrong placement. So psi gets a heavy-tailed process:
HEADING_JUMP_P = 0.15  # chance of a heading jump per REANCHOR_M of route (ASSUMPTION: 4-28 jumps per audited trial)
HEADING_JUMP_SIGMA_DEG = 15.0  # its size, N(0, 15 deg) (ASSUMPTION: the audit's 6-25 deg jumps)
# ... and at the end of a carry (the killer's walk turns the camera while the counts are zero) psi is mostly
# LOST: KEEP x N(0, CARRY_PSI_SIGMA_DEG) + (1 - KEEP) x uniform. Round 7, MEASURED (lane m12/camera,
# docs/research/2026-12-15/1_camera_and_falls.md A1-A3): the picture turns without counts in 10.8 % of carried
# frames, 47 deg median absolute over a carry (a lower bound), and the heading across carry + hook + unhook could
# not be measured once - it is UNKNOWN: keep 0 of it (round 4's 0.3 / 30 deg had no measurement behind it).
CARRY_PSI_KEEP = 0.0
CARRY_PSI_SIGMA_DEG = 30.0  # used only when a keep > 0 is passed (the disturbance hook)


@dataclass(frozen=True, slots=True)
class Mode:
    x: float
    y: float
    psi_deg: float
    mass: float
    sigma_m: float = 3.0


def _nearest_walkable(mask: NDArray[np.bool_], cell_of: NDArray[np.int64], max_cells: float) -> NDArray[np.int64]:
    """For every dense grid cell: the hypothesis row of the nearest walkable cell within ``max_cells``
    (itself when walkable), else -1."""
    import cv2

    src = (~mask).astype(np.uint8)  # zeros = walkable = the targets
    if not src.any():
        return cell_of.copy()
    dist, labels = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    zero_flat = np.flatnonzero(src.ravel() == 0)
    lut = np.full(int(labels.max()) + 1, -1, dtype=np.int64)
    lut[labels.ravel()[zero_flat]] = zero_flat
    nearest = lut[labels.ravel()]
    out = np.where(nearest >= 0, cell_of[np.clip(nearest, 0, None)], -1)
    out[dist.ravel() > max_cells] = -1
    return out


def psi_kernel_fft(n_psi: int, step_deg: float, sigma_deg: float) -> NDArray[np.complex128]:
    """rfft of a circular Gaussian of ``sigma_deg`` over ``n_psi`` heading bins (sums to 1)."""
    k = np.arange(n_psi)
    d = np.minimum(k, n_psi - k) * step_deg
    w = np.exp(-0.5 * (d / max(sigma_deg, 1e-6)) ** 2)
    return np.fft.rfft(w / w.sum())


def mix_psi(p: F64, kernel_fft: NDArray[np.complex128], weight: float) -> F64:
    """(1 - weight) x p + weight x (p circularly convolved over the LAST axis with the kernel) - a heavy-tailed
    heading kernel applied in one FFT pass (H x 90 bins: ~1 ms)."""
    if weight <= 0.0:
        return p
    conv = np.fft.irfft(np.fft.rfft(p, axis=-1) * kernel_fft, n=p.shape[-1], axis=-1)
    np.maximum(conv, 0.0, out=conv)
    return (1.0 - weight) * p + weight * conv


def _box_blur(a: F64, axis: int, half: int) -> F64:
    """Moving average of width 2 * half + 1 along ``axis`` (zero padded: mass may leave the grid)."""
    if half <= 0:
        return a
    pad = [(0, 0)] * a.ndim
    pad[axis] = (half + 1, half)
    c = np.cumsum(np.pad(a, pad), axis=axis)
    n = a.shape[axis]
    hi = np.take(c, np.arange(2 * half + 1, 2 * half + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return (hi - lo) / (2 * half + 1)


_PAD_CACHE: list[tuple[Occupancy, int, NDArray[np.float32]]] = []


def _padded_outside(occ: Occupancy, pad: int) -> NDArray[np.float32]:
    """Flat distance-outside-walkable field padded by ``pad`` cells (cached per occupancy grid)."""
    import cv2

    for o, p, field in _PAD_CACHE:
        if o is occ and p == pad:
            return field
    blocked = np.ones((occ.rows + 2 * pad, occ.cols + 2 * pad), dtype=np.uint8)
    blocked[pad : pad + occ.rows, pad : pad + occ.cols] = ~occ.walkable
    field = (cv2.distanceTransform(blocked, cv2.DIST_L2, 5).astype(np.float32) * np.float32(occ.res)).ravel()
    _PAD_CACHE.insert(0, (occ, pad, field))
    del _PAD_CACHE[4:]
    return field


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
        self.outside = outside  # (unused by the fast path; kept for callers that pass it)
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
        self.logp = np.zeros((self.x0.size, self.psi.size), dtype=np.float32)
        # Fast outline lookups: the distance-outside field padded by PAD_M (cost saturates long before),
        # indexed with float32 fine-cell coordinates - no bounds masks in the hot path.
        pad = int(math.ceil(PAD_M / occ.res))
        self._pad = pad
        self._wpad = occ.cols + 2 * pad
        self._hpad = occ.rows + 2 * pad
        self._out_flat = _padded_outside(occ, pad)
        self._bx = (self.x0 / occ.res + pad).astype(np.float32)
        self._by = (self.y0 / occ.res + pad).astype(np.float32)
        self.drift_frac = drift_frac
        self.base_tol = base_tol_m
        self.n_points = 0
        self.anchor_rel = (0.0, 0.0)
        self.anchor_len = 0.0
        # Batch alignment compares routes (turn scales, trials) by their marginal likelihood: the log of
        # the prior-weighted mean likelihood of every update, summed (off online: it costs one exp).
        self.track_evidence = False
        self.log_evidence = 0.0
        # ABSOLUTE fit (normalisation hides it): what the BEST placement pays for each outline point.
        # Before a point every hypothesis' logp <= 0 with the best at 0, so -max(logp + ll) is the cost
        # of the best-explaining hypothesis. A route that fits the map pays ~0; one that fits under no
        # placement keeps paying while normalisation still turns the least-bad edge-hugger into 100 %.
        self.misfit: list[tuple[float, float]] = []  # (route length m, nats) per outline point
        # Re-anchoring moves each hypothesis to the cell of its current point. A cell centre can be
        # just outside walkable space while the true point is inside (2.5 m cells along a wall): snap
        # such targets to the nearest walkable cell within SNAP_CELLS instead of deleting the mass.
        self._snap = _nearest_walkable(ok.reshape(self.grows, self.gcols), self.cell_of, SNAP_CELLS)

    @property
    def n_hypotheses(self) -> int:
        return int(self.logp.size)

    # ------------------------------------------------------------------ updates
    def map_points(self, rel: tuple[float, float]) -> tuple[F64, F64]:
        """Map-frame position of a breadcrumb point under every hypothesis -> (H, P) arrays."""
        px = rel[0] - self.anchor_rel[0]
        py = rel[1] - self.anchor_rel[1]
        ox = self.c * px - self.s * py  # (P,)
        oy = self.s * px + self.c * py
        return self.x0[:, None] + ox[None, :], self.y0[:, None] + oy[None, :]

    def _normalise(self) -> float:
        """Shift the best hypothesis to 0 (floor the rest); returns the max before the shift."""
        top = float(self.logp.max())
        self.logp -= np.float32(top)
        np.maximum(self.logp, -LOGP_FLOOR, out=self.logp)
        return top

    def _set_posterior(self, p: F64) -> None:
        with np.errstate(divide="ignore"):
            self.logp = np.log(p).astype(np.float32)
        self._normalise()

    def apply_loglik(self, ll: NDArray[np.floating]) -> float:
        """Multiply the posterior by a likelihood given as an (H, P) log array (any constant offset).
        Returns the best hypothesis' new log score (<= max(ll); the posterior's max was 0)."""
        if self.track_evidence:
            m = float(np.max(ll))
            p = np.exp(self.logp)  # max is 0 (normalised)
            self.log_evidence += m + math.log(float(np.sum(p * np.exp(ll - m))) / float(np.sum(p)) + 1e-300)
        self.logp += ll
        return self._normalise()

    def misfit_since(self, length_m: float) -> float:
        """Nats the best placement paid for the outline points at route length >= ``length_m``."""
        total = 0.0
        for length, nats in reversed(self.misfit):
            if length < length_m:
                break
            total += nats
        return total

    def outside_of(self, rel: tuple[float, float]) -> NDArray[np.float32]:
        """Distance (m) outside walkable space of a breadcrumb point under every hypothesis (H, P)."""
        return self.field_at(rel, self._out_flat)

    def padded(self, field: NDArray[np.float32], fill: float) -> NDArray[np.float32]:
        """A per-cell field of the occupancy grid in this grid's padded flat layout (for field_at)."""
        out = np.full((self._hpad, self._wpad), fill, dtype=np.float32)
        out[self._pad : self._pad + self.rows, self._pad : self._pad + self.cols] = field
        return out.ravel()

    def field_at(
        self,
        rel: tuple[float, float],
        flat_field: NDArray[np.float32],
        extra: tuple[F64, F64] | None = None,
    ) -> NDArray[np.float32]:
        """A padded per-cell field (``padded``) read at a breadcrumb point under every hypothesis; ``extra``
        adds a per-psi map-frame offset (P,) - e.g. a sighted object at a bearing and range."""
        px = rel[0] - self.anchor_rel[0]
        py = rel[1] - self.anchor_rel[1]
        inv = 1.0 / self.res
        oxm = self.c * px - self.s * py
        oym = self.s * px + self.c * py
        if extra is not None:
            oxm = oxm + extra[0]
            oym = oym + extra[1]
        ox = (oxm * inv).astype(np.float32)
        oy = (oym * inv).astype(np.float32)
        ix = (self._bx[:, None] + ox[None, :]).astype(np.int32)
        iy = (self._by[:, None] + oy[None, :]).astype(np.int32)
        np.clip(ix, 0, self._wpad - 1, out=ix)
        np.clip(iy, 0, self._hpad - 1, out=iy)
        iy *= self._wpad
        iy += ix
        return flat_field.take(iy)

    def add_point(
        self,
        rel: tuple[float, float],
        path_len_m: float,
        weight: float = 1.0,
        *,
        tol_m: float | None = None,
        exit_ok: bool = False,
    ) -> None:
        """``exit_ok``: this point may lie past the OUTER wall by up to ``exit_tail.EXIT_TAIL_M`` (an escape)."""
        if exit_ok:
            from .exit_tail import exit_outside_field

            d = self.field_at(rel, exit_outside_field(self.occ, self._pad, self._out_flat))
        else:
            d = self.outside_of(rel)
        if tol_m is not None:
            tol = tol_m
        else:
            tol = self.base_tol + 0.5 * self.pos_step + self.drift_frac * max(path_len_m - self.anchor_len, 0.0)
        d -= np.float32(tol)
        np.clip(d, 0.0, OUTSIDE_COST_CAP / OUTSIDE_COST_PER_M, out=d)
        d *= np.float32(-weight * OUTSIDE_COST_PER_M)
        top = self.apply_loglik(d)
        self.misfit.append((float(path_len_m), max(0.0, -top)))
        self.n_points += 1

    def diffuse(self, radius_m: float) -> None:
        """The anchor moved by an unknown amount up to ~``radius_m`` (carried by the killer): spread
        each hypothesis' mass over its neighbourhood (three box passes ~ a Gaussian of sigma
        radius / 2); psi is unchanged (the camera keeps its relation to the route frame)."""
        sigma_cells = 0.5 * radius_m / self.pos_step
        if sigma_cells < 0.5:
            return
        half = max(1, round(sigma_cells))  # 3 passes of width 2h+1: variance 3 * h (h+1) / 3 ~ sigma^2
        p = self.posterior()
        full = np.zeros((self.grows * self.gcols, self.psi.size))
        full[self.dense_idx] = p
        full = full.reshape(self.grows, self.gcols, self.psi.size)
        for _ in range(3):
            full = _box_blur(_box_blur(full, 0, half), 1, half)
        newp = full.reshape(-1, self.psi.size)[self.dense_idx]
        total = float(newp.sum())
        if total > 0.0:
            self._set_posterior(newp / total)

    def add_landmark(
        self,
        rel: tuple[float, float],
        path_len_m: float,
        lm: LandmarkSet,
        weight: float = 1.0,
        *,
        p_unknown: float | None = None,
        area_m2: float | None = None,
        extra_sigma_m: float = 0.0,
    ) -> None:
        """A stop at ``rel`` was an interaction with an object of this kind.

        Likelihood = (1 - p_unknown) * mean_k N(candidate k) + p_unknown / walkable area. ``p_unknown``
        is the chance the object stands at a spot the map does not list (learned maps are incomplete
        by nature). Without it, a floor 6 nats under the peak is used (authored, complete maps)."""
        x, y = self.map_points(rel)
        drift = self.drift_frac * max(path_len_m - self.anchor_len, 0.0)
        se2 = lm.sigmas**2 + lm.standoff_m**2 + drift**2 + extra_sigma_m**2 + (0.5 * self.pos_step) ** 2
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
        self.apply_loglik(weight * (ll - float(np.max(ll))))

    def lose_heading(self, keep: float = CARRY_PSI_KEEP, sigma_deg: float = CARRY_PSI_SIGMA_DEG) -> None:
        """The camera was turned by an unknown amount (a carry): psi becomes ``keep`` x (psi blurred by
        ``sigma_deg``) + (1 - keep) x uniform over psi - per position, so the position belief stays."""
        p = self.posterior()
        kf = psi_kernel_fft(self.psi.size, float(self.psi[1] - self.psi[0]), sigma_deg)
        newp = keep * mix_psi(p, kf, 1.0) + (1.0 - keep) * p.sum(axis=1, keepdims=True) / self.psi.size
        total = float(newp.sum())
        if total > 0.0:
            self._set_posterior(newp / total)

    def reanchor(
        self,
        now_rel: tuple[float, float],
        now_len_m: float,
        *,
        psi_sigma_deg: float = 0.0,
        pos_sigma_m: float = 0.0,
        jump_p: float = 0.0,
    ) -> None:
        """Move the anchor to the current breadcrumb point, carrying the posterior along.

        Drift over the stretch since the last anchor is a 3-tap blur of position and psi; a known
        extra uncertainty (an unsettled turn rate: heading error = sigma_k x yaw turned since the
        anchor) widens psi by ``psi_sigma_deg`` and position by ``pos_sigma_m``. ``jump_p``: the chance
        of a heading JUMP over the stretch (HEADING_JUMP_SIGMA_DEG), mixed into psi (heavy tail)."""
        p = self.posterior()
        x, y = self.map_points(now_rel)
        ix = np.floor(x / self.pos_step).astype(np.int64)
        iy = np.floor(y / self.pos_step).astype(np.int64)
        inside = (ix >= 0) & (ix < self.gcols) & (iy >= 0) & (iy < self.grows)
        dense = np.where(inside, iy * self.gcols + ix, 0)
        h_new = np.where(inside, self._snap[dense], -1)
        ok = h_new >= 0
        k = np.broadcast_to(np.arange(self.psi.size)[None, :], p.shape)
        flat = h_new[ok] * self.psi.size + k[ok]
        newp = np.bincount(flat, weights=p[ok], minlength=self.logp.size).reshape(self.logp.shape)
        walked = max(now_len_m - self.anchor_len, 0.0)
        psi_half = int(round(psi_sigma_deg / (self.psi[1] - self.psi[0]) / 1.4)) if psi_sigma_deg > 0 else 0
        pos_half = int(round(pos_sigma_m / self.pos_step / 1.4)) if pos_sigma_m > 0 else 0
        if walked > 0.25 * REANCHOR_M or psi_half or pos_half:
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
                if pos_half:
                    full = _box_blur(full, ax, pos_half)
            full = 0.5 * full + 0.25 * (np.roll(full, 1, axis=2) + np.roll(full, -1, axis=2))  # psi is circular
            if psi_half:  # one circular box pass of width 2h+1: sigma ~ 1.4 h cells (incl. the 3-tap)
                acc = full.copy()
                for d in range(1, psi_half + 1):
                    acc += np.roll(full, d, axis=2) + np.roll(full, -d, axis=2)
                full = acc / (2 * psi_half + 1)
            newp = full.reshape(-1, self.psi.size)[self.dense_idx]
        if jump_p > 0.0:
            kf = psi_kernel_fft(self.psi.size, float(self.psi[1] - self.psi[0]), HEADING_JUMP_SIGMA_DEG)
            newp = mix_psi(newp, kf, min(jump_p, 1.0))
        total = float(newp.sum())
        if self.track_evidence:
            self.log_evidence += math.log(max(total, 1e-300))  # mass whose anchor left the map
        if total <= 0.0:  # every hypothesis left the map: start over rather than divide by zero
            self.logp[:] = 0.0
        else:
            self._set_posterior(newp / total)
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

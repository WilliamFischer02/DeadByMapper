"""Optical-flow motion summary of the game picture: are we REALLY moving, and how fast is the camera
turning?

    MotionObserved(translating_prob, yaw_rate_dps, quality)

* ``translating_prob`` feeds the localizer's shared "stuck" gate: holding W into a wall (or being in
  an animation lock) must not move the dot.
* ``yaw_rate_dps`` lets the localizer refine the mouse turn rate live (degrees per count).

Method (the idea of localization/yaw_calibration.py, re-implemented small and cheap for 10 Hz live):

1. Grey frame at ``WORK_W`` px, re-projected onto a CYLINDER of focal ``f`` from the horizontal FOV
   (the game's FieldOfView setting is horizontal - measured by the localization lane). On the
   cylinder a pure camera yaw is an exact, uniform horizontal shift of ``f * dyaw`` px.
2. Yaw = phase correlation of the band ABOVE the own character (the character turns with the camera
   and would pull the estimate to zero). Sign: scene moving right = camera turning left; output is
   clockwise-positive (turning right), like headings.
3. Translation = what is left after removing that rotation: dense Farneback flow on the cylinder,
   initialised with the measured yaw shift, minus the global (yaw, pitch) motion. A camera that
   translates produces parallax: the ground near the character streams outwards / downwards, near
   walls slide. A camera that only rotates (or stands still, or pushes into a wall) leaves ~0.
   Masked out: the own character, the HUD (portraits, generator counter, perks, top bar).
4. ``translating_prob`` = logistic of the residual rate and the radial expansion rate, fitted on the
   user's recordings (labels: movement keys held vs. none, outside interactions); see
   docs/MAP_DETECTION.md for the ROC / AUC and the yaw validation against mouse counts.

Low texture (dark, fog, a wall filling the view) pulls the probability towards 0.5 and lowers
``quality``; consumers should weight by it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.events import MotionObserved

WORK_W = 160  # 1280 / 8: the area resize of the 720p analysis grey is an exact 8x8 box
HFOV_DEG = 95.0  # the game's default FieldOfView; the pipeline passes the player's setting
YAW_BAND = (0.07, 0.33)  # rows (fraction of height) of the band above the character used for yaw
# planar-frame boxes (x0, y0, x1, y1 as fractions) excluded from the translation statistics
MASK_BOXES = (
    (0.34, 0.22, 0.66, 1.00),  # own character (+ the heart, skill check, progress label on it)
    (0.00, 0.30, 0.13, 1.00),  # portraits, generator counter, items
    (0.80, 0.62, 1.00, 1.00),  # perks
    (0.00, 0.00, 1.00, 0.07),  # top bar (end-game collapse timer), score events
    (0.88, 0.07, 1.00, 0.62),  # score / bonus pop-ups at the right edge
)
# logistic weights (fitted on 2026-11-09_222643, see MAP_DETECTION.md); features are rates in
# cylinder px per second at WORK_W (resolution- and frame-rate-independent)
# Labels: a movement key held through the frame pair (positive) vs. none (negative), outside
# carried / hooked / downed spans. Train 2026-11-09_222643: AUC 0.957; held-out 2026-11-09_225642:
# AUC 0.946 (trial 1) and 0.971 (trial 2); at p >= 0.5 TPR 0.94 / 0.88, FPR 0.15 / 0.05.
W_RESID = 0.295
W_EXPANSION = 0.237
BIAS = -3.175
# Switch (ON since 2026-12-16): take ``translating_prob`` from the BodyMotion model
# (perception/body_motion.py: 12 rotation-compensated features + turn interactions, fitted on 14 trials,
# smoothed with tau 0.4 s and weighted by texture) instead of the two-feature logistic above. Held-out
# (17 trials, both machines): AUC 0.916 with the picture's own yaw as the turn (0.928 with mouse counts),
# eye check of 60 spans the old gate stopped: 46 were real movement; route length lost to the gate on the
# held-out laptop trials -6.0 % -> -0.8 % (docs/research/2026-12-16/odometry.md section 1). One flow per
# frame either way (the old one is not computed when this is on). Whole-pipeline replay of 225 s of a laptop
# trial, off / on: 278 / 51 changes between moving and standing, same finds, same cost (2.5 ms a frame).
BODY_MOTION_TRANSLATING = True
TEXTURE_FULL = 6.0  # mean |Laplacian| above which the picture is fully trustworthy


@dataclass(frozen=True, slots=True)
class FlowSample:
    """One analysed frame pair (diagnostics; ``MotionObserved`` is what goes on the bus)."""

    ts_ns: int
    dt_s: float
    yaw_deg: float  # camera yaw between the two frames, clockwise positive; NaN = unmeasured
    yaw_response: float  # phase-correlation peak (0..1); < ~0.1 = unreliable
    resid_rate: float  # median residual flow, cylinder px / s
    expansion_rate: float  # mean radial residual (outward +), cylinder px / s
    texture: float
    translating_prob: float
    quality: float


def _logistic(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


MIN_OVERLAP = 0.35  # a turn may shift the band by up to 65 % of its width between two analysed frames


def _profile(band: np.ndarray) -> np.ndarray:
    """Column signature of a band: mean horizontal gradient magnitude per column, zero-mean."""
    import cv2

    gx = np.abs(cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3)).mean(axis=0)
    return gx - gx.mean()


def coarse_shift(a: np.ndarray, b: np.ndarray, min_overlap: float = MIN_OVERLAP) -> tuple[int, float]:
    """Integer shift d (cur column x+d == prev column x) maximising the normalised correlation of
    the two column signatures over overlaps >= ``min_overlap`` of the width -> (d, ncc)."""
    pa, pb = _profile(a).astype(np.float64), _profile(b).astype(np.float64)
    w = len(pa)
    lim = int(w * (1.0 - min_overlap))
    # sums over every overlap at once (np.correlate 'full' gives sum_x pa[x] * pb[x + d])
    full = np.correlate(pb, pa, mode="full")  # index k <-> d = k - (w - 1)
    ca, cb = np.cumsum(np.r_[0.0, pa]), np.cumsum(np.r_[0.0, pb])
    ca2, cb2 = np.cumsum(np.r_[0.0, pa * pa]), np.cumsum(np.r_[0.0, pb * pb])
    best = (0, -1.0)
    for d in range(-lim, lim + 1):
        a0, a1 = max(0, -d), w - max(0, d)
        b0, b1 = max(0, d), w - max(0, -d)
        n = a1 - a0
        sa, sb = ca[a1] - ca[a0], cb[b1] - cb[b0]
        va = (ca2[a1] - ca2[a0]) - sa * sa / n
        vb = (cb2[b1] - cb2[b0]) - sb * sb / n
        if va <= 1e-9 or vb <= 1e-9:
            continue
        r = (full[d + w - 1] - sa * sb / n) / math.sqrt(va * vb)
        if r > best[1]:
            best = (d, float(r))
    return best


def yaw_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Horizontal shift (px, + = scene moved right) between two cylinder bands -> (shift, response).

    Phase correlation of the whole band is exact for small turns but loses the peak once the shift
    is a large part of the width (fast flicks at 10 Hz). A coarse search on column signatures then
    proposes the shift and phase correlation of the overlapping parts refines it; the stronger
    phase-correlation peak of the two wins (the coarse search never sets the answer by itself).
    """
    import cv2

    h, w = a.shape
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    # copies: cv2.phaseCorrelate was seen to alter non-contiguous input views in place
    (gx, _), gresp = cv2.phaseCorrelate(np.array(a, np.float32), np.array(b, np.float32), win)
    best = (float(gx), float(gresp))
    if gresp >= 0.5 and abs(gx) < 0.15 * w:
        return best  # clear small-shift peak: done (the common case, and the cheap one)
    d, ncc = coarse_shift(a, b)
    ov = w - abs(d)
    if ncc > 0.3 and abs(d) > 4 and ov >= 16:
        pa = a[:, :ov] if d >= 0 else a[:, -d:]
        pb = b[:, d : d + ov] if d >= 0 else b[:, :ov]
        win2 = cv2.createHanningWindow((ov, h), cv2.CV_32F)
        (dx, _), r = cv2.phaseCorrelate(np.ascontiguousarray(pa), np.ascontiguousarray(pb), win2)
        if abs(dx) < ov / 3:
            refined = (d + float(dx), float(r))
            # both agree: the stronger peak wins; they disagree: a clear signature match (ncc > 0.5)
            # refined over the overlap beats a whole-band peak that lost the overlap
            if abs(refined[0] - best[0]) <= 4.0:
                best = max(best, refined, key=lambda x: x[1])
            elif ncc > 0.5 and r >= 0.15:
                best = refined
    return best


class FlowMotionEstimator:
    def __init__(
        self,
        *,
        hfov_deg: float = HFOV_DEG,
        width: int = WORK_W,
        max_dt_s: float = 0.4,
        min_yaw_response: float = 0.5,
    ) -> None:
        self.hfov = float(hfov_deg)
        self.width = int(width)
        self.max_dt_ns = int(max_dt_s * 1e9)
        self.min_yaw_response = min_yaw_response
        self._prev: np.ndarray | None = None
        self._prev_ts: int | None = None
        self._shape: tuple[int, int] | None = None
        self.last: FlowSample | None = None
        self.samples = 0
        self._body = None  # body_motion.BodyMotionEstimator, made on first use (BODY_MOTION_TRANSLATING)

    # ------------------------------------------------------------------ geometry
    @property
    def focal_px(self) -> float:
        return self.width / 2.0 / math.tan(math.radians(self.hfov) / 2.0)

    def _prepare(self, h: int, w: int) -> None:
        f = self.focal_px
        phi_max = math.atan((w / 2.0 - 1.0) / f)
        wc = max(16, int(2 * phi_max * f))
        phi = np.linspace(-phi_max, phi_max, wc)
        rows = np.arange(h, dtype=np.float64) - (h - 1) / 2.0
        pp, yy = np.meshgrid(phi, rows)
        u = f * np.tan(pp)
        v = yy / np.cos(pp)
        self._mapx = (u + (w - 1) / 2.0).astype(np.float32)
        self._mapy = (v + (h - 1) / 2.0).astype(np.float32)
        valid = (self._mapy >= 0) & (self._mapy <= h - 1)
        xf, yf = self._mapx / (w - 1), self._mapy / (h - 1)
        keep = valid.copy()
        for x0, y0, x1, y1 in MASK_BOXES:
            keep &= ~((xf >= x0) & (xf <= x1) & (yf >= y0) & (yf <= y1))
        self._keep = keep
        # outward unit vectors from the focus of expansion (the character's chest, roughly)
        cy = 0.55 * (h - 1)
        cx = (wc - 1) / 2.0
        gy, gx = np.mgrid[0:h, 0:wc].astype(np.float32)
        dx, dy = gx - cx, gy - cy
        n = np.sqrt(dx * dx + dy * dy) + 1e-6
        self._rx, self._ry = (dx / n)[keep], (dy / n)[keep]
        r0, r1 = int(YAW_BAND[0] * h), int(YAW_BAND[1] * h)
        self._band = (r0, max(r0 + 8, r1))
        self._shape = (h, w)

    def to_cylinder(self, gray: np.ndarray) -> np.ndarray:
        import cv2

        return cv2.remap(gray, self._mapx, self._mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def reset(self) -> None:
        self._prev, self._prev_ts, self.last = None, None, None
        if self._body is not None:
            self._body.reset()

    def _update_body(self, frame: np.ndarray, ts_ns: int) -> MotionObserved | None:
        """``translating_prob`` from the BodyMotion model: no keys here, so the turn comes from the picture's
        own yaw and the probability is the smoothed picture belief (the keys decide nothing in this event)."""
        from .body_motion import TEXTURE_FULL, BodyMotionEstimator, KeyState

        if self._body is None or self._body.hfov != self.hfov:
            self._body = BodyMotionEstimator(self.hfov)
        s = self._body.update(frame, ts_ns, KeyState())
        if s is None or s.features is None:
            return None
        f = s.features
        ok_yaw = math.isfinite(f.yaw_deg) and f.yaw_resp >= self.min_yaw_response and f.dt_s > 0
        quality = min(1.0, f.texture / TEXTURE_FULL)
        self.last = FlowSample(
            ts_ns,
            f.dt_s,
            f.yaw_deg if ok_yaw else float("nan"),
            f.yaw_resp,
            f.resid,
            f.expansion,
            f.texture,
            s.translating,
            quality,
        )
        self.samples += 1
        return MotionObserved(
            ts_ns=ts_ns,
            translating_prob=round(s.translating, 4),
            yaw_rate_dps=f.yaw_deg / f.dt_s if ok_yaw else None,
            quality=round(quality, 3),
        )

    # ------------------------------------------------------------------ main
    def update(self, image_bgr: np.ndarray, ts_ns: int) -> MotionObserved | None:
        """One frame (BGR, or the pipeline's grey) -> MotionObserved (None for the first frame, or
        after a gap > ``max_dt_s``)."""
        import cv2

        if BODY_MOTION_TRANSLATING:
            return self._update_body(image_bgr, ts_ns)
        h0, w0 = image_bgr.shape[:2]
        h = max(16, round(h0 * self.width / w0))
        src = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
        gray = cv2.resize(src, (self.width, h), interpolation=cv2.INTER_AREA)
        if self._shape != (h, self.width):
            self._prepare(h, self.width)
        cyl = self.to_cylinder(gray)
        prev, prev_ts = self._prev, self._prev_ts
        self._prev, self._prev_ts = cyl, ts_ns
        if prev is None or prev_ts is None or not (0 < ts_ns - prev_ts <= self.max_dt_ns):
            return None
        dt = (ts_ns - prev_ts) / 1e9
        s = self.measure(prev, cyl, dt, ts_ns)
        self.last = s
        self.samples += 1
        yaw_rate = None if not math.isfinite(s.yaw_deg) else s.yaw_deg / dt
        return MotionObserved(
            ts_ns=ts_ns,
            translating_prob=round(s.translating_prob, 4),
            yaw_rate_dps=yaw_rate,
            quality=round(s.quality, 3),
        )

    def measure(self, prev: np.ndarray, cur: np.ndarray, dt: float, ts_ns: int = 0) -> FlowSample:
        import cv2

        r0, r1 = self._band
        sx, resp = yaw_shift(prev[r0:r1].astype(np.float32), cur[r0:r1].astype(np.float32))
        # the dense flow is always initialised with the best shift found (a weak peak is still a
        # better start than zero for a fast turn); a yaw RATE is only reported for a clear peak
        shift = sx if resp >= 0.1 else 0.0
        yaw_deg = -math.degrees(shift / self.focal_px) if resp >= self.min_yaw_response else float("nan")
        hh, ww = cur.shape
        init = np.zeros((hh, ww, 2), np.float32)
        init[..., 0] = shift
        flow = cv2.calcOpticalFlowFarneback(prev, cur, init, 0.5, 3, 13, 2, 5, 1.1, cv2.OPTFLOW_USE_INITIAL_FLOW)
        keep = self._keep
        u, v = flow[..., 0][keep], flow[..., 1][keep]
        ru, rv = u - float(np.median(u)), v - float(np.median(v))
        resid = float(np.median(np.hypot(ru, rv))) / dt
        expansion = float(np.mean(ru * self._rx + rv * self._ry)) / dt
        texture = float(np.mean(np.abs(cv2.Laplacian(cur, cv2.CV_32F))[keep]))
        quality = min(1.0, texture / TEXTURE_FULL) * (1.0 if resp >= self.min_yaw_response else 0.5)
        z = W_RESID * resid + W_EXPANSION * abs(expansion) + BIAS
        p = 0.5 + (_logistic(z) - 0.5) * quality
        return FlowSample(ts_ns, dt, yaw_deg, resp, resid, expansion, texture, p, quality)

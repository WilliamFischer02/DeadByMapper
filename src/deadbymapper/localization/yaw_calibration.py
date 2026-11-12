"""Mouse-yaw self-calibration from normal play: degrees of camera yaw per raw mouse count.

No ritual: we use the recorded game picture (learn mode) and the player's own mouse counts.

Method (pure functions, unit-tested on synthetic rotating images in tests/test_learned_localization.py):

1. **Cylindrical warp.** Each frame is reduced to grey at ``WORK_WIDTH`` px and re-projected onto a
   cylinder for a focal length ``f`` (px). On the cylinder a pure camera yaw ``d`` (rad) is an exact,
   uniform horizontal shift of ``f*d`` px, however large the turn. Only a band above the own
   character and clear of the HUD is used (``BAND``, rows relative to the image centre).
2. **Shift.** Phase correlation of consecutive warped bands gives the global shift; vertical strips
   are then correlated around it.
3. **Focal length from the data.** With the right ``f`` every strip moves by the same amount; with a
   wrong one the edges move more (f too large) or less (f too small) than the centre. The per-frame
   quadratic coefficient of strip shift vs. strip angle, divided by the mean shift, crosses zero at the
   true ``f``; we find it by bisection. This decides whether the game's FOV setting is horizontal or
   vertical (the two readings differ by the aspect ratio, 1.78x at 16:9).
4. **Latency + regression.** Cumulative mouse counts are shifted by the capture latency that maximises
   correlation; yaw per frame (deg) is regressed on the counts in each frame interval (Huber, through
   the origin) using only frames where no movement key is held (translation adds parallax flow).
5. **360-degree closure** (cross-check without any optics model): within a stationary window the
   orbiting camera returns to the identical pose after a full turn; ``input.calibration.
   counts_per_360_from_similarity`` (the spin-calibration maths) scores each long monotonic turn.

Known bias: DBD's survivor camera ORBITS the character (spring arm of a few metres), so a scene point
at distance D beyond the pivot moves by only ~D/(D+r) of the rotation. Flow-based yaw therefore
under-reads on near scenery; closure does not. Both are reported and closure wins when it exists.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]

WORK_WIDTH = 640
BAND = (-0.30, -0.08)  # rows used, as fractions of the height relative to the centre (- = above)
MAX_U_FRAC = 0.40  # columns used: |u| <= 40 % of the width (avoids the far-left HUD column)
N_STRIPS = 5
MIN_RESPONSE = 0.08  # phase-correlation peak below this = no usable texture


def prepare_gray(img: NDArray[np.uint8], width: int = WORK_WIDTH) -> NDArray[np.float32]:
    """BGR (or grey) frame -> float32 grey at ``width`` px wide (aspect kept)."""
    import cv2

    h0, w0 = img.shape[:2]
    h = max(8, round(h0 * width / w0))
    small = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
    if small.ndim == 3:
        small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return small.astype(np.float32)


@dataclass(frozen=True)
class CylMaps:
    f: float
    mapx: NDArray[np.float32]
    mapy: NDArray[np.float32]
    phi: F64  # (Wc,) angle of each output column (rad)


@lru_cache(maxsize=64)
def cylindrical_maps(f: float, width: int, height: int, band: tuple[float, float] = BAND) -> CylMaps:
    """Remap tables: cylinder (angle columns at f px/rad, height rows) <- planar image."""
    phi_max = math.atan(MAX_U_FRAC * width / f)
    wc = max(16, int(2 * phi_max * f))
    phi = np.linspace(-phi_max, phi_max, wc)
    cos_max = math.cos(phi_max)
    # rows of the cylinder, in px relative to the centre; every row must stay inside the image
    y_lo = max(band[0] * height, -(height / 2 - 1) * cos_max)
    y_hi = band[1] * height
    rows = np.arange(y_lo, y_hi, 1.0)
    pp, yy = np.meshgrid(phi, rows)
    u = f * np.tan(pp)
    v = yy / np.cos(pp)
    mapx = (u + (width - 1) / 2.0).astype(np.float32)
    mapy = (v + (height - 1) / 2.0).astype(np.float32)
    return CylMaps(f, mapx, mapy, phi)


def to_cylinder(gray: NDArray[np.float32], maps: CylMaps) -> NDArray[np.float32]:
    import cv2

    return cv2.remap(gray, maps.mapx, maps.mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


@dataclass(frozen=True, slots=True)
class CylShift:
    shift: float  # global shift, cylinder px (+ = scene moved right = camera turned LEFT); NaN = unusable
    response: float
    strip_phi: F64  # (J,) strip centre angles (rad)
    strip_shift: F64  # (J,) NaN = unusable


def _global_shift(prev: NDArray[np.float32], cur: NDArray[np.float32], prior_px: float | None) -> tuple[float, float]:
    """Coarse shift of the whole band. A prior (from the mouse counts) centres the search window, so
    turns larger than the correlation's capture range are still measured; the prior never sets the
    answer - the peak inside the re-centred window does, and the stronger peak of the two wins."""
    import cv2

    h, w = prev.shape
    win_full = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (gdx, _), gresp = cv2.phaseCorrelate(prev, cur, win_full)
    best = (float(gdx), float(gresp))
    if prior_px is not None and abs(prior_px) > 8.0:
        p = int(round(prior_px))
        ov = w - abs(p)
        if ov >= w // 3:
            # prev column x maps to cur column x + p
            if p >= 0:
                a, b = prev[:, :ov], cur[:, p : p + ov]
            else:
                a, b = prev[:, -p : -p + ov], cur[:, :ov]
            win = cv2.createHanningWindow((ov, h), cv2.CV_32F)
            (dx, _), r = cv2.phaseCorrelate(np.ascontiguousarray(a), np.ascontiguousarray(b), win)
            if r > best[1] and abs(dx) < ov / 3:
                best = (p + float(dx), float(r))
    return best


def cyl_shift(
    prev: NDArray[np.float32],
    cur: NDArray[np.float32],
    phi: F64,
    n_strips: int = N_STRIPS,
    prior_px: float | None = None,
) -> CylShift:
    import cv2

    h, w = prev.shape
    gdx, gresp = _global_shift(prev, cur, prior_px)
    g = int(round(gdx))
    ws = w // n_strips
    win = cv2.createHanningWindow((ws, h), cv2.CV_32F)
    sphi = np.zeros(n_strips)
    ssh = np.full(n_strips, np.nan)
    for j in range(n_strips):
        x0 = j * ws
        x1 = x0 + ws
        sphi[j] = float(np.mean(phi[x0:x1]))
        off = g
        for _ in range(2):  # second pass re-centres on the first-pass shift
            if x0 + off < 0 or x1 + off > w:
                break
            (dx, _), r = cv2.phaseCorrelate(prev[:, x0:x1], cur[:, x0 + off : x1 + off], win)
            if r < MIN_RESPONSE or abs(dx) >= ws / 3:
                ssh[j] = np.nan
                break
            ssh[j] = off + dx
            if abs(dx) < 1.0:
                break
            off = int(round(off + dx))
    ok = np.isfinite(ssh)
    shift = float(np.median(ssh[ok])) if ok.sum() >= 2 else (gdx if gresp >= MIN_RESPONSE else float("nan"))
    return CylShift(shift, float(gresp), sphi, ssh)


def expansion(strip_phi: F64, strip_shift: F64) -> float:
    """Slope of strip shift vs strip angle (px/rad): ~0 for pure yaw, > 0 when the view expands
    (camera moving forward), < 0 when it contracts (moving back)."""
    ok = np.isfinite(strip_shift)
    if ok.sum() < 3:
        return float("nan")
    p, s = strip_phi[ok], strip_shift[ok]
    p = p - p.mean()
    den = float(np.sum(p * p))
    return float(np.sum(p * (s - s.mean())) / den) if den > 0 else float("nan")


def curvature_ratio(strip_phi: F64, strip_shift: F64) -> float:
    """Quadratic coefficient of strip shift vs angle, over the mean shift (0 at the right focal)."""
    ok = np.isfinite(strip_shift)
    if ok.sum() < 4:
        return float("nan")
    p, s = strip_phi[ok], strip_shift[ok]
    a = np.vstack([np.ones_like(p), p, p * p]).T
    coef, *_ = np.linalg.lstsq(a, s, rcond=None)
    mean = float(np.mean(s))
    if abs(mean) < 1e-6:
        return float("nan")
    return float(coef[2] / mean)


def focal_curvature(
    pairs: list[tuple[NDArray[np.float32], NDArray[np.float32]]], f: float, *, min_turn_px: float = 4.0
) -> tuple[float, int]:
    """Median curvature ratio over frame pairs with a real turn, for focal length ``f``."""
    if not pairs:
        return float("nan"), 0
    h, w = pairs[0][0].shape
    maps = cylindrical_maps(float(f), w, h)
    vals = []
    for a, b in pairs:
        cs = cyl_shift(to_cylinder(a, maps), to_cylinder(b, maps), maps.phi)
        if not np.isfinite(cs.shift) or abs(cs.shift) < min_turn_px:
            continue
        r = curvature_ratio(cs.strip_phi, cs.strip_shift)
        if np.isfinite(r):
            vals.append(r)
    if len(vals) < 5:
        return float("nan"), len(vals)
    return float(np.median(vals)), len(vals)


def solve_focal(
    pairs: list[tuple[NDArray[np.float32], NDArray[np.float32]]],
    f_lo: float = 120.0,
    f_hi: float = 900.0,
    iters: int = 12,
) -> tuple[float | None, list[tuple[float, float, int]]]:
    """Bisection on the sign of the curvature ratio. Returns (focal px, trace of (f, ratio, n))."""
    trace: list[tuple[float, float, int]] = []
    r_lo, n_lo = focal_curvature(pairs, f_lo)
    r_hi, n_hi = focal_curvature(pairs, f_hi)
    trace += [(f_lo, r_lo, n_lo), (f_hi, r_hi, n_hi)]
    if not (np.isfinite(r_lo) and np.isfinite(r_hi)) or np.sign(r_lo) == np.sign(r_hi):
        return None, trace
    lo, hi = f_lo, f_hi
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        r, n = focal_curvature(pairs, mid)
        trace.append((mid, r, n))
        if not np.isfinite(r):
            return None, trace
        if np.sign(r) == np.sign(r_lo):
            lo, r_lo = mid, r
        else:
            hi = mid
    return math.sqrt(lo * hi), trace


def hfov_deg(f_px: float, width: int) -> float:
    return math.degrees(2.0 * math.atan(width / 2.0 / f_px))


def vfov_deg(f_px: float, height: int) -> float:
    return math.degrees(2.0 * math.atan(height / 2.0 / f_px))


def focal_from_hfov(hfov: float, width: int) -> float:
    return width / 2.0 / math.tan(math.radians(hfov) / 2.0)


def fov_axis(f_px: float, width: int, height: int, setting_deg: float, tol: float = 0.15) -> str:
    """Which axis the game's FOV setting describes, judged from the measured focal length."""
    fh = focal_from_hfov(setting_deg, width)
    fv = height / 2.0 / math.tan(math.radians(setting_deg) / 2.0)
    eh, ev = abs(math.log(f_px / fh)), abs(math.log(f_px / fv))
    if min(eh, ev) > tol:
        return ""
    return "horizontal" if eh < ev else "vertical"


# --------------------------------------------------------------------------- counts <-> frames
def counts_at(mouse_ts: NDArray[np.int64], mouse_cum: F64, ts: NDArray[np.int64] | F64) -> F64:
    """Cumulative yaw counts at arbitrary times (step-wise: counts arrive in batched reports)."""
    if len(mouse_ts) == 0:
        return np.zeros(np.shape(ts))
    idx = np.searchsorted(mouse_ts, np.asarray(ts), side="right") - 1
    out = np.where(idx >= 0, mouse_cum[np.clip(idx, 0, None)], 0.0)
    return out.astype(np.float64)


def best_latency(
    frame_ts: NDArray[np.int64],
    d_deg: F64,
    valid: NDArray[np.bool_],
    mouse_ts: NDArray[np.int64],
    mouse_cum: F64,
    lat_grid_ms: F64 | None = None,
) -> tuple[float, float]:
    """Capture latency (ms) maximising the correlation between measured yaw steps and count steps.
    ``d_deg[i]`` is the yaw between frame i-1 and frame i; ``valid`` marks usable steps."""
    grid = np.arange(-50.0, 251.0, 5.0) if lat_grid_ms is None else lat_grid_ms
    best = (0.0, -1.0)
    ok = valid & np.isfinite(d_deg)
    for lat in grid:
        c = counts_at(mouse_ts, mouse_cum, frame_ts - int(lat * 1e6))
        dc = np.diff(c, prepend=c[0])
        x, y = dc[ok], d_deg[ok]
        if len(x) < 10 or np.std(x) == 0 or np.std(y) == 0:
            continue
        r = float(np.corrcoef(x, y)[0, 1])
        if r > best[1]:
            best = (float(lat), r)
    return best


def ratio_slope(x: F64, y: F64, *, min_abs_x: float = 10.0) -> float:
    """Slope through the origin as the |x|-weighted median of y/x: robust to the lever-point outliers
    a least-squares fit is pulled by (camera not turning while counts arrive, failed matches)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.abs(x) >= min_abs_x
    if m.sum() == 0:
        return float("nan")
    r = y[m] / x[m]
    w = np.abs(x[m])
    order = np.argsort(r)
    cw = np.cumsum(w[order]) / np.sum(w)
    return float(r[order][min(int(np.searchsorted(cw, 0.5)), len(r) - 1)])


def robust_slope(x: F64, y: F64, *, iters: int = 30, k: float = 1.345) -> tuple[float, float]:
    """Huber IRLS slope through the origin; returns (slope, robust residual scale)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) == 0 or float(np.sum(x * x)) == 0.0:
        return float("nan"), float("nan")
    b = float(np.sum(x * y) / np.sum(x * x))
    scale = float("nan")
    for _ in range(iters):
        r = y - b * x
        scale = 1.4826 * float(np.median(np.abs(r))) + 1e-12
        u = np.abs(r) / (k * scale)
        w = np.where(u <= 1.0, 1.0, 1.0 / np.maximum(u, 1e-12))
        b_new = float(np.sum(w * x * y) / np.sum(w * x * x))
        if abs(b_new - b) <= 1e-12 * max(abs(b), 1.0):
            b = b_new
            break
        b = b_new
    return b, scale


def combine_estimates(values: list[float], sigmas: list[float] | None = None) -> tuple[float, float] | None:
    """Robust combination of independent estimates -> (value, 1-sigma). Weighted median when sigmas
    are given; uncertainty from the spread (MAD) with a floor from the individual sigmas."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return None
    if sigmas is not None:
        s = np.asarray(
            [sg for x, sg in zip(values, sigmas, strict=True) if x is not None and np.isfinite(x)], dtype=np.float64
        )
        s = np.where(np.isfinite(s) & (s > 0), s, np.nanmedian(s) if np.isfinite(np.nanmedian(s)) else 1.0)
        w = 1.0 / (s * s)
        order = np.argsort(v)
        cw = np.cumsum(w[order]) / np.sum(w)
        med = float(v[order][np.searchsorted(cw, 0.5)])
        floor = float(1.0 / math.sqrt(np.sum(w)))
    else:
        med = float(np.median(v))
        floor = 0.0
    if v.size == 1:
        return med, max(floor, abs(med) * 0.05) if sigmas is None else floor
    mad = 1.4826 * float(np.median(np.abs(v - med)))
    se = mad / math.sqrt(v.size) * 1.2533  # standard error of a median
    return med, max(se, floor)


# --------------------------------------------------------------------------- 360-degree closure
def closure_descriptor(band: NDArray[np.float32], size: tuple[int, int] = (96, 20)) -> F64:
    """Small zero-mean unit-norm thumbnail for NCC view comparisons."""
    import cv2

    t = cv2.resize(band, size, interpolation=cv2.INTER_AREA).astype(np.float64).ravel()
    t -= t.mean()
    n = float(np.linalg.norm(t))
    return t / n if n > 0 else t


def closure_from_turn(counts: F64, descs: F64) -> float | None:
    """One monotonic turn (counts relative to its first frame) -> counts per 360 via
    ``input.calibration.counts_per_360_from_similarity`` (the spin-calibration maths, reused)."""
    from ..input.calibration import counts_per_360_from_similarity

    if len(counts) < 10:
        return None
    sim = descs @ descs[0]
    return counts_per_360_from_similarity(np.abs(np.asarray(counts, dtype=np.float64) - counts[0]), sim)


def monotonic_turns(counts: F64, min_span: float, tol_frac: float = 0.03) -> list[tuple[int, int]]:
    """Index ranges [i, j) where cumulative counts move one way (back-steps < ``tol_frac`` of the span)
    over at least ``min_span`` counts."""
    out: list[tuple[int, int]] = []
    n = len(counts)
    i = 0
    while i < n - 1:
        j = i + 1
        direction = 0.0
        extreme = counts[i]
        while j < n:
            d = counts[j] - counts[i]
            if direction == 0.0 and abs(d) > 0:
                direction = math.copysign(1.0, d)
            if direction != 0.0:
                if direction * (counts[j] - extreme) > 0:
                    extreme = counts[j]
                elif direction * (extreme - counts[j]) > max(tol_frac * abs(extreme - counts[i]), 50.0):
                    break
            j += 1
        if abs(extreme - counts[i]) >= min_span:
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


# --------------------------------------------------------------------------- result
@dataclass
class YawCalibration:
    """Per-session estimate. ``deg_per_count`` is the preferred value (closure when available)."""

    deg_per_count: float | None
    sigma: float | None  # 1-sigma uncertainty of deg_per_count
    method: str  # "closure" | "flow" | "none"
    flow_deg_per_count: float | None = None
    flow_sigma: float | None = None
    closure_deg_per_count: float | None = None
    closure_sigma: float | None = None
    closure_n: int = 0
    focal_px: float | None = None  # at WORK_WIDTH
    hfov_deg: float | None = None
    fov_axis: str = ""  # "horizontal" | "vertical" | "" (which axis the game's FOV setting is)
    latency_ms: float | None = None
    corr: float | None = None
    frames_used: int = 0
    windows_used: int = 0
    window_estimates: list[float] = field(default_factory=list)
    rate_bins: list[tuple[float, float, int]] = field(default_factory=list)  # (counts/s, deg/count, n)
    notes: list[str] = field(default_factory=list)
    # one record per stationary own-camera window that turned enough (mouse_yaw.find_closures): times,
    # counts, pairs, value - so a closure that steers the live app can be audited from its evidence
    closures: list[dict[str, object]] = field(default_factory=list)

    def to_item(self) -> dict[str, object]:
        def r(v: float | None, nd: int = 6) -> float | None:
            return None if v is None or not np.isfinite(v) else round(float(v), nd)

        return {
            "kind": "yaw_estimate",
            "deg_per_count": r(self.deg_per_count),
            "sigma": r(self.sigma),
            "method": self.method,
            "flow_deg_per_count": r(self.flow_deg_per_count),
            "flow_sigma": r(self.flow_sigma),
            "closure_deg_per_count": r(self.closure_deg_per_count),
            "closure_sigma": r(self.closure_sigma),
            "closure_n": self.closure_n,
            "focal_px": r(self.focal_px, 2),
            "hfov_deg": r(self.hfov_deg, 2),
            "fov_axis": self.fov_axis,
            "latency_ms": r(self.latency_ms, 1),
            "corr": r(self.corr, 4),
            "frames_used": self.frames_used,
            "windows_used": self.windows_used,
            "window_estimates": [round(v, 6) for v in self.window_estimates],
            "rate_bins": [[round(a, 1), round(b, 6), int(n)] for a, b, n in self.rate_bins],
            "notes": self.notes,
            "closures": self.closures,
        }

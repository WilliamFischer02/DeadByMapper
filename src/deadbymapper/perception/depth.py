"""Depth map -> ground plane -> polar free-space profile around the camera ("what a car's surround view sees").

RESEARCH CODE (lane m14/depth, 2026-12-15): nothing in the live app calls this yet. It is pure numpy and takes a
depth map from any monocular model (``depth_model`` is not part of the app; see docs/research/2026-12-16/depth.md
for which models were measured, their licences and their cost). Fair play: the input is the player's own picture.

Pipeline per frame:

1. ``fit_ground``: RANSAC plane through the back-projected floor band (lower picture, left / right of the own
   character, HUD masked). Gives the camera height above the floor IN MODEL UNITS, the pitch and the roll.
2. Scale: DBD's camera rides at a fixed height above the floor while standing / walking / running (not while
   crouching), so ``metres = model units * cam_height_m / fit.height`` - the floor is the yardstick, whatever
   the model's own scale (relative models included). ``cam_height_m`` was measured from walked metres
   (keys x game speeds) against the depth change of tracked static points; see the research note.
3. ``free_space_profile``: per bearing bin (relative to the camera's forward direction, clockwise positive),
   the nearest point standing 0.35-2.5 m above the floor is an obstacle; the farthest floor point seen is free
   space. Bins hidden by the HUD / the own character, or with nothing inside ``max_range_m`` (fog, darkness,
   sky), are UNKNOWN - never "free".

Coordinates: camera x right, y down, z forward (OpenCV). The profile is measured from the CAMERA, which rides
``boom_m`` behind the character; ``LocalObstacles.boom_m`` carries that offset for consumers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]
B = NDArray[np.bool_]

# planar-frame boxes (x0, y0, x1, y1 as fractions of the 16:9 trial picture) that never show the world:
# the own character (+ progress label, skill check), portraits / items, perks, top bar, score pop-ups.
# motion_flow.MASK_BOXES plus the name column (kept in step by a test).
HIDDEN_BOXES: tuple[tuple[float, float, float, float], ...] = (
    (0.34, 0.22, 0.66, 1.00),
    (0.00, 0.30, 0.13, 1.00),
    (0.00, 0.30, 0.26, 0.72),  # portraits + name column at HUD 100 (black in stored video: a fake near wall)
    (0.80, 0.62, 1.00, 1.00),
    (0.00, 0.00, 1.00, 0.07),
    (0.88, 0.07, 1.00, 0.62),
)
CHARACTER_BOX = (0.42, 0.45, 0.58, 0.80)  # rows / columns that are the own character's back while running
FLOOR_ROWS = (0.55, 1.0)
OBSTACLE_BAND_M = (0.35, 2.5)  # height above the floor that blocks a survivor (pallet-high .. door-high)
FLOOR_BAND_M = 0.20
MIN_PIXELS_PER_BIN = 6

# MEASURED (research note, 31 desktop motion-stereo windows): the camera height that turns Depth Anything V2 Small's
# ground-normalised depth (1 / disparity at 280x504) into metres. The TRUE camera height (motion stereo) is ~1.7 m; the
# model's floor is biased, so this value belongs to that model and resolution only. On the laptop it was 1.05.
DEFAULT_CAM_HEIGHT_M = 1.44
# range noise of one obstacle range (1 sigma), relative: dav2s ground-normalised vs motion stereo, median |err| 21 % at
# 3-6 m and 26-32 % at 6-12 m (desktop / laptop). Per-frame scale error dominates (26 % median, p90 53 %).
SIGMA_REL_AT_5M = 0.25
SIGMA_REL_SLOPE_PER_M = 0.01


def focal_px(hfov_deg: float, width_px: int) -> float:
    return width_px / 2.0 / math.tan(math.radians(hfov_deg) / 2.0)


def usable_mask(h: int, w: int, boxes: tuple[tuple[float, float, float, float], ...] = HIDDEN_BOXES) -> B:
    """True where the picture can show the world (not HUD, not the own character)."""
    m = np.ones((h, w), bool)
    for x0, y0, x1, y1 in boxes:
        m[int(y0 * h) : int(math.ceil(y1 * h)), int(x0 * w) : int(math.ceil(x1 * w))] = False
    return m


def backproject(depth: F32, fx: float) -> F32:
    """(H, W, 3) camera-frame points of a depth map (z = depth along the optical axis), principal point centred."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    z = depth.astype(np.float32)
    return np.stack([(u - w / 2.0) / fx * z, (v - h / 2.0) / fx * z, z], -1)


@dataclass(frozen=True, slots=True)
class GroundFit:
    height: float  # camera height above the floor plane, model units
    normal: tuple[float, float, float]  # unit, pointing up (camera frame)
    pitch_deg: float  # > 0: the camera looks down
    roll_deg: float
    inlier_frac: float
    n_points: int


def fit_ground(
    depth: F32,
    fx: float,
    usable: B | None = None,
    *,
    rows: tuple[float, float] = FLOOR_ROWS,
    iters: int = 150,
    tau_rel: float = 0.04,
    min_inlier_frac: float = 0.35,
    max_tilt_deg: float = 50.0,
    max_points: int = 3000,
    seed: int = 0,
) -> GroundFit | None:
    """RANSAC + least-squares plane through the floor band. None when no plausible floor is there (a wall or a
    teammate filling the lower picture, a dark frame)."""
    h, w = depth.shape
    m = usable_mask(h, w) if usable is None else usable.copy()
    m[: int(rows[0] * h)] = False
    m[int(rows[1] * h) :] = False
    pts = backproject(depth, fx)[m]
    pts = pts[np.isfinite(pts).all(1) & (pts[:, 2] > 0)]
    if len(pts) < 200:
        return None
    rng = np.random.default_rng(seed)
    if len(pts) > max_points:
        pts = pts[rng.choice(len(pts), max_points, replace=False)]
    tau = tau_rel * float(np.median(pts[:, 2]))
    cosmax = math.cos(math.radians(max_tilt_deg))
    tri = rng.integers(0, len(pts), size=(iters, 3))
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    n = np.cross(b - a, c - a)
    nn = np.linalg.norm(n, axis=1)
    ok = nn > 1e-9
    n = n[ok] / nn[ok, None]
    a = a[ok]
    n = np.where(n[:, 1:2] > 0, -n, n)  # up = -y
    keep = -n[:, 1] >= cosmax
    if not keep.any():
        return None
    n, a = n[keep], a[keep]
    d = -np.einsum("ij,ij->i", n, a)
    resid = np.abs(pts @ n.T + d[None, :])  # (P, hypotheses)
    counts = (resid < tau).sum(0)
    best = int(np.argmax(counts))
    if counts[best] < min_inlier_frac * len(pts):
        return None
    q = pts[resid[:, best] < tau]
    cen = q.mean(0)
    _, _, vt = np.linalg.svd(q - cen, full_matrices=False)
    nrm = vt[2]
    if nrm[1] > 0:
        nrm = -nrm
    height = float(-nrm @ cen)
    if height <= 0:
        return None
    pitch = -math.degrees(math.asin(float(np.clip(nrm[2], -1.0, 1.0))))  # world up . camera forward = -sin(pitch)
    roll = math.degrees(math.atan2(float(nrm[0]), float(-nrm[1])))
    return GroundFit(
        height, (float(nrm[0]), float(nrm[1]), float(nrm[2])), pitch, roll, float(counts[best] / len(pts)), len(pts)
    )


@dataclass(frozen=True, slots=True)
class LocalObstacles:
    """One frame's free-space profile around the camera (proposed observation; not an Event yet).

    ``bearings_deg``: bin centres relative to the camera's forward direction, clockwise positive.
    ``ranges_m``: horizontal distance from the ORIGIN (``origin``: the camera, or the character's pivot) to the
    nearest obstacle in the bin (inf = none seen within
    ``max_range_m``). ``free_m``: the farthest floor seen in the bin (free space up to there). ``unknown``: the
    bin says nothing (hidden, fog, too few pixels). ``sigma_m``: 1-sigma range noise (relative model, measured).
    """

    ts_ns: int
    bearings_deg: tuple[float, ...]
    ranges_m: tuple[float, ...]
    free_m: tuple[float, ...]
    sigma_m: tuple[float, ...]
    unknown: tuple[bool, ...]
    boom_m: float  # camera -> own character, horizontal (nan when not measured)
    cam_height_m: float
    max_range_m: float
    ground_ok: bool
    scale: float = field(default=float("nan"))  # metres per model unit used
    origin: str = "camera"  # "camera" (learned-depth profile) or "character" (motion stereo: the pivot at ts_ns)


def sigma_for(r_m: F64) -> F64:
    rel = SIGMA_REL_AT_5M + SIGMA_REL_SLOPE_PER_M * (np.asarray(r_m) - 5.0)
    return np.maximum(rel, SIGMA_REL_AT_5M * 0.5) * np.asarray(r_m)


def free_space_profile(
    depth: F32,
    fx: float,
    fit: GroundFit | None,
    *,
    ts_ns: int = 0,
    cam_height_m: float = DEFAULT_CAM_HEIGHT_M,
    usable: B | None = None,
    bin_deg: float = 3.0,
    max_range_m: float = 12.0,
    obstacle_band_m: tuple[float, float] = OBSTACLE_BAND_M,
    obstacle_pct: float = 10.0,
) -> LocalObstacles:
    """Polar profile of one frame. Without a ground fit every bin is unknown (no scale, no up direction)."""
    h, w = depth.shape
    half = math.degrees(math.atan(w / 2.0 / fx))
    nb = max(1, int(math.ceil(2 * half / bin_deg)))
    edges = np.linspace(-half, half, nb + 1)
    centres = tuple(float(c) for c in 0.5 * (edges[:-1] + edges[1:]))
    inf = float("inf")
    if fit is None:
        return LocalObstacles(
            ts_ns,
            centres,
            (inf,) * nb,
            (0.0,) * nb,
            (0.0,) * nb,
            (True,) * nb,
            float("nan"),
            cam_height_m,
            max_range_m,
            False,
        )
    scale = cam_height_m / fit.height
    m = usable_mask(h, w) if usable is None else usable
    pts = backproject(depth, fx) * scale
    up = np.asarray(fit.normal, np.float32)
    hgt = pts @ up + cam_height_m  # height above the floor
    fwd = np.array([0.0, 0.0, 1.0], np.float32) - up * up[2]
    fwd /= max(1e-9, float(np.linalg.norm(fwd)))
    right = np.cross(up, fwd)  # camera frame: up = -y, fwd = +z -> right = +x
    if right[0] < 0:
        right = -right
    xf = pts @ fwd
    xr = pts @ right
    rng_h = np.hypot(xf, xr)
    bearing = np.degrees(np.arctan2(xr, xf))
    valid = m & np.isfinite(rng_h) & (xf > 0.2)
    b = np.clip(np.digitize(bearing, edges) - 1, 0, nb - 1)
    obst = valid & (hgt >= obstacle_band_m[0]) & (hgt <= obstacle_band_m[1]) & (rng_h <= max_range_m)
    floor = valid & (np.abs(hgt) <= FLOOR_BAND_M) & (rng_h <= max_range_m)
    ranges, free, unknown = [], [], []
    bo, ro = b[obst], rng_h[obst]
    bf, rf = b[floor], rng_h[floor]
    bv = b[valid]
    cnt_valid = np.bincount(bv, minlength=nb)
    for i in range(nb):
        r_o = ro[bo == i]
        r_f = rf[bf == i]
        r = float(np.percentile(r_o, obstacle_pct)) if len(r_o) >= MIN_PIXELS_PER_BIN else inf
        fr = float(np.percentile(r_f, 90)) if len(r_f) >= MIN_PIXELS_PER_BIN else 0.0
        if math.isfinite(r):
            fr = min(fr, r)
        ranges.append(r)
        free.append(fr)
        unknown.append(bool(cnt_valid[i] < MIN_PIXELS_PER_BIN or (not math.isfinite(r) and fr <= 0.0)))
    sig = tuple(float(s) if math.isfinite(s) else 0.0 for s in sigma_for(np.asarray(ranges)))
    cb = CHARACTER_BOX
    ch = rng_h[int(cb[1] * h) : int(cb[3] * h), int(cb[0] * w) : int(cb[2] * w)]
    boom = float(np.median(ch)) if ch.size else float("nan")
    return LocalObstacles(
        ts_ns, centres, tuple(ranges), tuple(free), sig, tuple(unknown), boom, cam_height_m, max_range_m, True, scale
    )

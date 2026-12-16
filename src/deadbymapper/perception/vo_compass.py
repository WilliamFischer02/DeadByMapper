"""Manhattan compass: the camera's yaw relative to the scene's dominant pair of horizontal wall directions.

    manhattan_yaw(gray, hfov_deg) -> ManhattanReading(yaw_deg mod 90, pitch_deg, score, ...)

DBD's maps are built from tiles on a square grid, rotated in 90-degree steps; walls, buildings, fences, pallets
and windows run mostly along the two grid directions. Their edges converge on vanishing points that depend only
on the camera's ROTATION, never on where the camera is - so unlike any flow or keypoint method the third-person
orbit of the camera around the character (CLAUDE.md "tracked far points") does not bias them. If the scene is
Manhattan, ``counted heading + manhattan yaw`` is the same number (mod 90) all trial long, and a jump in it is a
jump of the counted heading: a drift-free heading reference within one trial, ambiguous by 90 degrees (the dead
-reckoned heading is good to +-25 degrees within a minute, docs/LOCALIZATION.md "Heading audit", which resolves
the ambiguity as long as the reference is seen often).

Method (Coughlan & Yuille's "Manhattan world" vote, re-implemented small): strong-gradient pixels outside the HUD
and the character, each with its edge direction; the pitch is the angle whose vertical vanishing point the most
edges point at; then every yaw in [0, 90) is scored by the edges that point at one of its two horizontal vanishing
points (an edge counts for the best of the three directions only). Roll is assumed 0 (the game's camera does not
roll). Edges almost parallel to the horizon line agree with every yaw near the horizon and are weighted down.

Pure numpy / OpenCV, no learned weights; tests draw their own scenes. Measured on the owner's recordings in
docs/research/2026-12-16/odometry.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .body_motion import CHARACTER_BOX, HUD_BOXES, trial_box

WORK_W = 480
MAX_EDGES = 400
MIN_SEG_PX = 12.0  # line segments shorter than this (at WORK_W) are not used
TOL_DEG = 2.0  # a segment points at a vanishing point when its direction is within this of the line to it
MIN_SEGMENTS = 8
PITCH_RANGE = (-35.0, 35.0)  # camera pitch searched (positive = looking down)
PITCH_STEP = 1.0
YAW_STEP = 1.0
HORIZON_FLAT_DEG = 4.0  # edges this close to image-horizontal near the horizon carry no yaw information


@dataclass(frozen=True, slots=True)
class ManhattanReading:
    yaw_deg: float  # yaw of the scene's first horizontal axis relative to the camera's view direction, [0, 90)
    pitch_deg: float  # camera pitch, positive = looking down
    score: float  # share of the edge weight explained by the best yaw's two horizontal directions
    margin: float  # best yaw score / best score of yaws >= 15 deg away (1 = no preference)
    vertical: float  # share of the edge weight explained by the vertical vanishing point
    edges: int


def _mask(h: int, w: int) -> np.ndarray:
    keep = np.ones((h, w), bool)
    for x0, y0, x1, y1 in (CHARACTER_BOX, *HUD_BOXES):
        keep[int(y0 * h) : int(math.ceil(y1 * h)), int(x0 * w) : int(math.ceil(x1 * w))] = False
    return keep


_LSD: list = []


def edge_pixels(gray: np.ndarray, max_edges: int = MAX_EDGES) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Straight line segments outside the character and the HUD -> (midpoints (N, 2) in pixels, unit
    directions (N, 2), weights (N,) = length in pixels). Segments shorter than ``MIN_SEG_PX`` are dropped:
    foliage and texture make many short ones that point anywhere."""
    import cv2

    if not _LSD:
        _LSD.append(cv2.createLineSegmentDetector())
    h, w = gray.shape
    lines = _LSD[0].detect(gray)[0]
    empty = np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    if lines is None:
        return empty
    seg = lines.reshape(-1, 4).astype(np.float64)
    d = seg[:, 2:] - seg[:, :2]
    length = np.hypot(d[:, 0], d[:, 1])
    keep = _mask(h, w)
    ok = length >= MIN_SEG_PX
    for ex, ey in (
        (seg[:, 0], seg[:, 1]),
        (seg[:, 2], seg[:, 3]),
        ((seg[:, 0] + seg[:, 2]) / 2, (seg[:, 1] + seg[:, 3]) / 2),
    ):
        xi = np.clip(ex.astype(int), 0, w - 1)
        yi = np.clip(ey.astype(int), 0, h - 1)
        ok &= keep[yi, xi]
    if not ok.any():
        return empty
    seg, d, length = seg[ok], d[ok], length[ok]
    if len(length) > max_edges:
        top = np.argpartition(length, -max_edges)[-max_edges:]
        seg, d, length = seg[top], d[top], length[top]
    mid = (seg[:, :2] + seg[:, 2:]) / 2.0
    return mid, d / length[:, None], length


def _support(pts: np.ndarray, dirs: np.ndarray, vp: np.ndarray, tol: float) -> np.ndarray:
    """Per vanishing point (K, 3) and edge (N): 1 - (angle / tol)^2 when the edge points at it, else 0."""
    vx = vp[:, None, 0] - pts[None, :, 0] * vp[:, None, 2]
    vy = vp[:, None, 1] - pts[None, :, 1] * vp[:, None, 2]
    n = np.hypot(vx, vy) + 1e-12
    s = np.abs(dirs[None, :, 0] * vy - dirs[None, :, 1] * vx) / n  # |sin(angle)|
    t = math.sin(math.radians(tol))
    return np.clip(1.0 - (s / t) ** 2, 0.0, None)


def _vp(f: float, cx: float, cy: float, c: np.ndarray) -> np.ndarray:
    """Camera-frame directions (K, 3) -> homogeneous image points (K, 3)."""
    return np.stack([f * c[:, 0] + cx * c[:, 2], f * c[:, 1] + cy * c[:, 2], c[:, 2]], axis=1)


def manhattan_yaw(frame: np.ndarray, hfov_deg: float, *, width: int = WORK_W) -> ManhattanReading | None:
    """One frame (BGR or grey, letterboxed or not) -> the Manhattan reading, or None without edges."""
    import cv2

    h0, w0 = frame.shape[:2]
    r0, r1 = trial_box(h0, w0)
    src = frame[r0:r1]
    if src.ndim == 3:
        src = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    h = max(16, round((r1 - r0) * width / w0))
    gray = cv2.resize(src, (width, h), interpolation=cv2.INTER_AREA)
    pts, dirs, wts = edge_pixels(gray)
    return manhattan_from_segments(pts, dirs, wts, h, width, hfov_deg)


def manhattan_from_segments(
    pts: np.ndarray, dirs: np.ndarray, wts: np.ndarray, h: int, width: int, hfov_deg: float
) -> ManhattanReading | None:
    """The vote of ``manhattan_yaw`` on given segments (midpoints, unit directions, lengths) of a picture
    ``h`` x ``width`` px with horizontal field of view ``hfov_deg``."""
    if len(pts) < MIN_SEGMENTS:
        return None
    f = width / 2.0 / math.tan(math.radians(hfov_deg) / 2.0)
    cx, cy = (width - 1) / 2.0, (h - 1) / 2.0
    total = float(wts.sum())
    # 1. pitch from the vertical vanishing point: world down = (0, cos p, sin p) in camera coordinates
    pitches = np.arange(PITCH_RANGE[0], PITCH_RANGE[1] + 1e-9, PITCH_STEP)
    pr = np.radians(pitches)
    vdown = _vp(f, cx, cy, np.stack([np.zeros_like(pr), np.cos(pr), np.sin(pr)], axis=1))
    sv = _support(pts, dirs, vdown, TOL_DEG)
    k = int(np.argmax(sv @ wts))
    pitch = float(pitches[k])
    vsup = sv[k]
    # 2. yaw: horizontal world direction at yaw a: (sin a, -cos a sin p, cos a cos p)
    p = math.radians(pitch)
    yaws = np.arange(0.0, 180.0, YAW_STEP)
    a = np.radians(yaws)
    vh = _vp(f, cx, cy, np.stack([np.sin(a), -np.cos(a) * math.sin(p), np.cos(a) * math.cos(p)], axis=1))
    sh = _support(pts, dirs, vh, TOL_DEG)  # (180, N)
    # horizon-flat edges near the horizon row agree with every yaw: weight them down
    horizon_y = cy - f * math.tan(p)
    ang = np.degrees(np.abs(np.arctan2(dirs[:, 1], dirs[:, 0])))
    ang = np.minimum(ang, 180.0 - ang)
    flat = (ang < HORIZON_FLAT_DEG) & (np.abs(pts[:, 1] - horizon_y) < 0.15 * h)
    w_eff = wts * np.where(flat, 0.1, 1.0)
    n90 = int(round(90.0 / YAW_STEP))
    pair = np.maximum(sh[:n90], sh[n90 : 2 * n90])  # yaw a and a + 90
    pair = np.where(pair > vsup[None, :], pair, 0.0)  # an edge counts for its best direction only
    scores = pair @ w_eff
    j = int(np.argmax(scores))
    best = float(scores[j])
    dist = np.abs(((np.arange(n90) - j) + n90 / 2) % n90 - n90 / 2) * YAW_STEP
    far = scores[dist >= 15.0]
    other = float(far.max()) if far.size else 0.0
    return ManhattanReading(
        yaw_deg=float(yaws[j]),
        pitch_deg=pitch,
        score=best / max(float(w_eff.sum()), 1e-9),
        margin=best / max(other, 1e-9),
        vertical=float(vsup @ wts) / max(total, 1e-9),
        edges=len(pts),
    )


def circ_mean_mod(
    values_deg: np.ndarray, period: float = 90.0, weights: np.ndarray | None = None
) -> tuple[float, float]:
    """Circular mean and resultant length R (0..1) of angles with the given period."""
    v = np.asarray(values_deg, np.float64)
    w = np.ones_like(v) if weights is None else np.asarray(weights, np.float64)
    if v.size == 0 or w.sum() <= 0:
        return float("nan"), 0.0
    t = v * (2 * math.pi / period)
    c, s = float((w * np.cos(t)).sum() / w.sum()), float((w * np.sin(t)).sum() / w.sum())
    return (math.degrees(math.atan2(s, c)) * period / 360.0) % period, math.hypot(c, s)

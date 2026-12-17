"""Motion stereo with a KNOWN baseline: metric depth of tracked points from two frames of a straight run.

RESEARCH CODE (lane m14/depth, 2026-12-15). When the player holds only a movement key and the mouse is still, the camera
TRANSLATES by ``speed x dt`` (game speeds 4.0 / 2.26 / 1.13 m/s, keys from Raw Input) without rotating. Every tracked
static point then moves radially away from the focus of expansion (FOE); its depth follows from that motion and the
baseline - no learned model, no training data, a few ms of LK tracking. Measured on the owner's recordings (research
note docs/research/2026-12-16/depth.md): the FOE sits on the picture's centre column (median -0.4 px), and the floor
points triangulate to a camera height of ~1.7 m.

Camera frame: x right, y down, z forward; the camera looks down by ``pitch`` (from the FOE row) and moves along the
horizontal forward direction F = (0, -sin(pitch), cos(pitch)).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Foe:
    u: float  # px
    v: float
    residual_px: float  # median distance of the flow lines from the FOE
    outward_frac: float  # share of tracks that move AWAY from it (forward motion: ~1)


def focus_of_expansion(a: F64, b: F64, min_flow_px: float = 2.0) -> Foe | None:
    """Robust least-squares intersection of the flow lines (track start ``a`` -> end ``b``, (N, 2) px)."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    d = b - a
    length = np.linalg.norm(d, axis=1)
    ok = length > min_flow_px
    a, d, length = a[ok], d[ok], length[ok]
    if len(a) < 8:
        return None
    n = np.stack([-d[:, 1], d[:, 0]], 1) / length[:, None]
    c = (n * a).sum(1)
    w = np.ones(len(a))
    p = np.zeros(2)
    for _ in range(8):  # IRLS (Huber-like)
        p = np.linalg.lstsq(n * w[:, None], c * w, rcond=None)[0]
        r = np.abs(n @ p - c)
        s = 1.4826 * float(np.median(r)) + 1e-3
        w = 1.0 / np.maximum(1.0, r / (2.0 * s))
    out = ((a - p) * d).sum(1) > 0
    return Foe(float(p[0]), float(p[1]), float(np.median(np.abs(n @ p - c))), float(out.mean()))


def triangulate_forward(
    a: F64, b: F64, fx: float, cx: float, cy: float, baseline_m: float, pitch_deg: float
) -> tuple[F64, F64]:
    """Depth z (m, along the optical axis, at frame A) of each track for a camera that moved ``baseline_m`` along the
    horizontal forward direction. Returns (z, radial parallax px); z is nan where the parallax is below 1 px."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    th = math.radians(pitch_deg)
    s, c = math.sin(th), math.cos(th)
    xa, ya = (a[:, 0] - cx) / fx, (a[:, 1] - cy) / fx
    xb, yb = (b[:, 0] - cx) / fx, (b[:, 1] - cy) / fx
    # P_B = P_A - baseline * F  ->  x_B (Z - d c) = Z x_A ; y_B (Z - d c) = Z y_A + d s   (least squares in Z)
    av = np.stack([xb - xa, yb - ya], 1)
    bv = np.stack([xb * baseline_m * c, baseline_m * (s + yb * c)], 1)
    z = (av * bv).sum(1) / np.maximum((av * av).sum(1), 1e-12)
    foe = np.array([cx, cy - fx * math.tan(th)])
    parallax = np.linalg.norm(b - foe, axis=1) - np.linalg.norm(a - foe, axis=1)
    z = np.where(parallax >= 1.0, z, np.nan)
    return z, parallax


def camera_height_from_floor(
    a: F64, z: F64, fx: float, cx: float, cy: float, pitch_deg: float, floor_rows_px: float
) -> float | None:
    """Median height of the camera above the tracked points below ``floor_rows_px`` (the floor band)."""
    a = np.asarray(a, np.float64)
    th = math.radians(pitch_deg)
    sel = np.isfinite(z) & (a[:, 1] > floor_rows_px) & (z > 0.3)
    if sel.sum() < 6:
        return None
    x, y = (a[sel, 0] - cx) / fx * z[sel], (a[sel, 1] - cy) / fx * z[sel]
    up = np.array([0.0, -math.cos(th), -math.sin(th)])
    pts = np.stack([x, y, z[sel]], 1)
    return float(np.median(-(pts @ up)))

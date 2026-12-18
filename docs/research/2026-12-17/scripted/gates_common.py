"""FROZEN 2026-12-17, second freeze (the red-ring test of the first freeze rejected real switches on a red-lit map;
changed on development evidence only, before any held-out frame was read). Exit-gate switch auras: the research
reader (part B of docs/research/2026-12-17/scripted.md). NOT app code.

The game shows every survivor the two exit-gate switches through walls for some seconds after the last generator:
the switch box drawn WHITE, with its orange-red lamps on top, inside a dark round vignette. The reader looks for
exactly that and for nothing else:

* a compact WHITE blob (all channels bright, no colour): teammates' / the killer's / perk auras are coloured
  (yellow, red);
* orange-red LAMP pixels in a thin band right above it (the switch's own lamps);
* a DARK ring around it (the aura's vignette), darker than the blob by far;
* outside the HUD (portraits, perks, the top-right score feed, the name-column mask, bottom-left items) and outside
  the own character's box (her glowing Visual Terror Radius heart, her outline when hooked), and not touching the
  picture's edge (a cut icon has a biased centre).

It returns the blob's centre and size only; nothing else of the frame is kept. The time gate (only in the seconds
after the HUD says the gates are powered) is applied by the caller, so that the image test itself
can be scored outside it."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np

WORK_W = 1280
EXCLUDE = (
    (0.0, 0.25, 0.14, 1.0),  # portraits / name-column mask
    (0.0, 0.82, 0.30, 1.0),  # bottom-left items / map title
    (0.78, 0.70, 1.0, 1.0),  # perks
    (0.74, 0.0, 1.0, 0.16),  # score feed, match details
    (0.37, 0.30, 0.63, 1.0),  # own character
)
EDGE = 0.02  # a blob this close to the left / right edge is cut by it


@dataclass(frozen=True)
class Cand:
    x: float  # centre, px at WORK_W
    y: float
    w: int
    h: int
    fill: float
    white_v: float  # median brightness of the blob
    lamp_px: int  # orange-red pixels in the band above
    ring_v: float  # median brightness of the ring around
    outer_v: float  # median brightness further out
    orange_around: float  # share of lamp-coloured pixels beside / below the blob (a ring icon: a teammate's hook)
    red_around: float = 0.0  # share of reddish pixels beside / below (the hook icon's dark-red ring)
    ok: bool = False
    why: str = ""


def box16x9(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if w / h < 16 / 9 - 0.02:
        hh = round(w * 9 / 16)
        r0 = (h - hh) // 2
        img = img[r0 : r0 + hh]
    if img.shape[1] != WORK_W:
        img = cv2.resize(img, (WORK_W, round(img.shape[0] * WORK_W / img.shape[1])), interpolation=cv2.INTER_AREA)
    return img


def _ring(v: np.ndarray, cx: float, cy: float, r0: float, r1: float, blob: np.ndarray, x0: int, y0: int) -> float:
    H, W = v.shape
    R = int(math.ceil(r1)) + 1
    xa, xb, ya, yb = max(0, int(cx) - R), min(W, int(cx) + R + 1), max(0, int(cy) - R), min(H, int(cy) + R + 1)
    yy, xx = np.mgrid[ya:yb, xa:xb]
    d = np.hypot(xx - cx, yy - cy)
    m = (d >= r0) & (d <= r1)
    vals = v[ya:yb, xa:xb][m]
    return float(np.median(vals)) if vals.size >= 12 else float("nan")


def _orange_around(lamp: np.ndarray, cx: float, cy: float, D: float) -> float:
    """Share of lamp-coloured pixels in the annulus 0.55-1.3 D around the blob, top sector (+-50 deg) left out: the
    switch's lamps sit only on top; the hook / sacrifice icon of a teammate is a white skull INSIDE an orange ring."""
    H, W = lamp.shape
    R = int(math.ceil(1.3 * D)) + 1
    xa, xb, ya, yb = max(0, int(cx) - R), min(W, int(cx) + R + 1), max(0, int(cy) - R), min(H, int(cy) + R + 1)
    yy, xx = np.mgrid[ya:yb, xa:xb]
    d = np.hypot(xx - cx, yy - cy)
    ang = np.degrees(np.arctan2(xx - cx, cy - yy))  # 0 = up
    m = (d >= 0.55 * D) & (d <= 1.3 * D) & (np.abs(ang) > 50)
    vals = lamp[ya:yb, xa:xb][m]
    return float(vals.mean()) if vals.size else 0.0


def candidates(img_bgr: np.ndarray) -> list[Cand]:
    """Every white compact blob with its features (accepted or not). ``img_bgr``: the 16:9 trial picture at WORK_W."""
    b, g, r = (img_bgr[..., i].astype(np.int16) for i in range(3))
    mn = np.minimum(np.minimum(b, g), r)
    mx = np.maximum(np.maximum(b, g), r)
    v = mx.astype(np.float32)
    white = ((mn >= 170) & (mx - mn <= 45)).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    lamp = (r >= 170) & (r - g >= 60) & (r - b >= 80)
    reddish = (r >= 70) & (r - g >= 35) & (r - b >= 20)
    H, W = white.shape
    n, lab, st, _ce = cv2.connectedComponentsWithStats(white)
    out = []
    for i in range(1, n):
        x, y, w, h, a = (int(q) for q in st[i])
        if not (10 <= w <= 110 and 14 <= h <= 130 and a >= 80):
            continue
        cx, cy = x + w / 2.0, y + h / 2.0
        fill = a / float(w * h)
        blob = lab[y : y + h, x : x + w] == i
        wv = float(np.median(v[y : y + h, x : x + w][blob]))
        bh = max(2, int(0.45 * h))
        lx0, lx1 = max(0, x - int(0.15 * w)), min(W, x + w + int(0.15 * w))
        lamp_px = int(lamp[max(0, y - bh) : y + max(2, int(0.08 * h)), lx0:lx1].sum())
        D = max(w, h)
        ring_v = _ring(v, cx, cy, 0.62 * D, 0.85 * D, blob, x, y)
        outer_v = _ring(v, cx, cy, 1.3 * D, 1.6 * D, blob, x, y)
        out.append(
            Cand(
                cx,
                cy,
                w,
                h,
                round(fill, 3),
                wv,
                lamp_px,
                ring_v,
                outer_v,
                _orange_around(lamp, cx, cy, D),
                _orange_around(reddish, cx, cy, D),
            )
        )
    return [accept(c, W, H) for c in out]


def accept(c: Cand, W: int, H: int) -> Cand:
    why = []
    xf, yf = c.x / W, c.y / H
    if any(x0 <= xf <= x1 and y0 <= yf <= y1 for x0, y0, x1, y1 in EXCLUDE):
        why.append("hud/self")
    if c.x - c.w / 2 < EDGE * W or c.x + c.w / 2 > (1 - EDGE) * W:
        why.append("edge")
    if not (0.75 <= c.h / c.w <= 2.6):
        why.append("shape")
    if c.h < MIN_H:
        why.append("small")
    if c.fill < 0.5:
        why.append("fill")
    if c.lamp_px < LAMP_MIN:
        why.append("lamps")
    if not (c.ring_v <= RING_MAX_FRAC * c.white_v):
        why.append("ring")
    if c.orange_around > ORANGE_MAX:
        why.append("orange ring")
    if c.red_around > RED_MAX:
        why.append("red ring")
    ok = not why
    return Cand(**{**asdict(c), "ok": ok, "why": ",".join(why)})


LAMP_MIN = 3
MIN_H = 28  # px at WORK_W: switches measured 36-130 on development trials, the hook icon 16-19
RING_MAX_FRAC = 0.45
ORANGE_MAX = 0.02
# OFF: 96 of 96 red-ring rejects in the 101340 window were real switches (EYE, red-lit realm);
# MIN_H rejects the hook icon
RED_MAX = 9.0


def bearing_deg(x: float, hfov: float, w: int = WORK_W) -> float:
    """Horizontal angle of a picture column from the camera's forward direction, clockwise (pinhole, pitch ignored)."""
    f = w / 2.0 / math.tan(math.radians(hfov) / 2.0)
    return math.degrees(math.atan((x - (w - 1) / 2.0) / f))

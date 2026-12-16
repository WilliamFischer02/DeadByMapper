"""Cheap, template-free screen features (geometry + intensity statistics, no game art).

Everything works on a small grey analysis image (``ANALYSIS_H`` rows, aspect kept) computed once per
frame by :func:`analysis_gray`. The regions come from ``data/game/hud_regions.default.json`` (or a
per-PC calibration); every threshold below was measured on the user's own learn recording
2026-11-09_222643 (1920x1080 windowed fullscreen, HUD 100 %, UI 100 %, recorded at 1280x720) - see
docs/MAP_DETECTION.md "Perception on real frames" for the numbers.

Features
--------
* ``perk_cluster_score``  the four perk diamonds of the in-trial HUD (bottom-right), matched as
  synthetic rhombus OUTLINES on the gradient image at the four measured slot centres. Colour-free, so
  perk rarity / colour-blind modes do not matter. ~0.5 on the HUD, < 0.25 elsewhere.
* ``dark_fraction``       share of near-black pixels (loading screen, fades, letterbox).
* ``letterbox_score``     intro camera: pure-black bars top and bottom, a picture that starts right at them.
* ``loading_bar_score``   the loading screen's thin horizontal progress bar on black.
* ``band_texture``        the offering reveal's featureless smoke above and below the offerings.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..capture.regions import ASPECT_REF, HudLayout, Region, as_layout, is_reference_aspect

ANALYSIS_H = 360  # rows of the analysis image (1280x720 recordings -> 640x360)

# Perk slot centres (fraction of client width/height) and diamond half-diagonal (fraction of height),
# measured at 16:9, HUD scale 100 %. Order: top, left, right, bottom.
PERK_CENTRES = ((0.9023, 0.7611), (0.8656, 0.8292), (0.9398, 0.8292), (0.9023, 0.8958))
PERK_HALF_DIAG_H = 0.0400  # coloured fill extent (L1 radius); the dark stroke + shadow follow outside it


def analysis_gray(image_bgr: np.ndarray) -> np.ndarray:
    """Grey image ``ANALYSIS_H`` rows high (area-averaged; no-op when already that size)."""
    import cv2

    h, w = image_bgr.shape[:2]
    g = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    if h == ANALYSIS_H:
        return g
    s = ANALYSIS_H / h
    return cv2.resize(g, (max(8, round(w * s)), ANALYSIS_H), interpolation=cv2.INTER_AREA)


PERK_SCALE_H = 720  # the perk ROI is analysed at this frame height (1 px border strokes survive)


@lru_cache(maxsize=16)
def _l1_rings(half: float, pad: int, off_x: float, off_y: float) -> tuple[np.ndarray, int]:
    """Integer L1 ('diamond') distance of every pixel of a (2*(half+pad)+1)^2 patch from its centre."""
    n = int(np.ceil(half)) + pad
    yy, xx = np.mgrid[-n : n + 1, -n : n + 1].astype(np.float32)
    d = np.abs(xx - off_x) + np.abs(yy - off_y)
    return np.round(d).astype(np.int32), n


def diamond_profile_score(v: np.ndarray, cx: float, cy: float, half: float) -> float:
    """How much a coloured diamond with a dark border stroke sits at (cx, cy) with half-diagonal ``half``.

    ``v`` is the brightness channel (max of B, G, R), so the score does not depend on the perk's
    rarity colour. Diamond rings of constant L1 distance give a radial profile; a perk slot shows
    fill (bright) -> dark stroke (minimum near ``half``) -> background.
    """
    best = 0.0
    h, w = v.shape[:2]
    r = round(half)
    rings, n = _l1_rings(float(r), 9, 0.0, 0.0)
    flat = rings.ravel()
    cnts = np.maximum(np.bincount(flat, minlength=n + 10), 1)
    for k, (ox, oy) in enumerate(_OFFSETS):  # nearest offsets first; stop as soon as it is clear
        if k == 5 and best < 0.15:
            break  # nothing diamond-like within 1 px: a real slot scores >= 0.3 there (the stroke is ~6 px wide)
        ix, iy = round(cx) + ox, round(cy) + oy
        x0, y0 = ix - n, iy - n
        if x0 < 0 or y0 < 0 or x0 + 2 * n + 1 > w or y0 + 2 * n + 1 > h:
            continue
        patch = v[y0 : y0 + 2 * n + 1, x0 : x0 + 2 * n + 1]
        prof = np.bincount(flat, weights=patch.ravel().astype(np.float32), minlength=n + 10) / cnts
        fill = float(prof[max(r - 8, 1) : r].mean())
        border = float(prof[r + 2 : r + 8].mean())
        best = max(best, (fill - border) / max(fill, 25.0))
        if best >= 0.55:
            break
    return float(min(max(best, 0.0), 1.0))


_OFFSETS = sorted(((ox, oy) for ox in range(-2, 3) for oy in range(-2, 3)), key=lambda o: abs(o[0]) + abs(o[1]))


def perk_geometry(
    width: int, height: int, hud_scale: float | HudLayout = 1.0
) -> tuple[int, int, float, float, list[tuple[float, float]]]:
    """(x0, y0) of the bottom-right crop holding the cluster, the analysis scale ``s``, the diamond
    half-diagonal and the four slot centres (px of the scaled crop). ``hud_scale``: the HUD scale (16:9
    behaviour) or a :class:`HudLayout` (another aspect ratio; the cluster is anchored bottom-right, the
    diamonds keep their shape)."""
    lay = as_layout(hud_scale)
    w, h = width, height
    s = PERK_SCALE_H / h
    x0, y0 = int(w * lay.right(0.17)), int(h * lay.bottom(0.30))
    half = PERK_HALF_DIAG_H * PERK_SCALE_H * lay.unit_h
    centres = [((lay.x(fx, 1.0) * w - x0) * s, (lay.y(fy, 1.0) * h - y0) * s) for fx, fy in PERK_CENTRES]
    return x0, y0, s, half, centres


def perk_cluster_score(image_bgr: np.ndarray, hud_scale: float | HudLayout = 1.0) -> float:
    """Mean diamond score of the four perk slots (0..1); ~0.4-0.6 on the trial HUD, <0.2 elsewhere."""
    import cv2

    h, w = image_bgr.shape[:2]
    # crop the bottom-right corner that holds the cluster, then bring it to the analysis scale
    x0, y0, s, half, centres = perk_geometry(w, h, hud_scale)
    roi = image_bgr[y0:, x0:]
    if roi.ndim == 3:  # the brightest channel (ten times faster than ndarray.max(axis=2), bit-identical)
        b, g, r = cv2.split(roi)
        roi = cv2.max(cv2.max(b, g), r)
    if s != 1.0:
        roi = cv2.resize(roi, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return float(np.mean([diamond_profile_score(roi, cx, cy, half) for cx, cy in centres]))


def dark_fraction(gray: np.ndarray, level: int = 16) -> float:
    return float(np.count_nonzero(gray < level)) / gray.size


# Intro letterbox (measured on every recorded frame of ten learn sessions, 136 k frames, 8 intros incl. the
# night-sky intro of Trickster's Delusion; docs/MAP_DETECTION.md "Intro letterbox on dark maps"):
BAR_BLACK = 4  # a bar pixel is black at <= 4 (intro bars: 0, video ringing up to 5 on < 0.05 % of them)
BAR_LIT_MAX = 0.01  # share of bar pixels above BAR_BLACK: < 0.0005 on all 550 intro frames, >= 0.137 on the
#                     settings menu, whose dark-grey vignette (2-7) is the nearest barred non-intro screen
EDGE_BLACK = 8  # a picture pixel next to a bar is "not black" above this
EDGE_LIT_MIN = 0.12  # share of picture pixels above EDGE_BLACK next to EACH bar: >= 0.26 on every intro
#                      frame, 0.00 on a lit window centred on black (a browser overlay, a logo on a fade)
MID_MEAN_MIN = 18.0  # mean of the middle 70 % (a fade to black is darker)


def letterbox_score(gray: np.ndarray) -> float:
    """1.0 on the intro camera: pure-black bars top and bottom, a picture that starts right at them.

    The bars are 40 px of 720 (5.6 %); we test rows 0.5-4.5 % and 95.5-99.5 % for the bars and rows
    6-9 % / 91-94 % for the picture next to them. The test is the CONTRAST across the bar edge, not a
    brightness level: a night map's intro (dark sky under the top bar) has most picture pixels below 20
    there, but still >= 26 % above the black level, while the bars are exactly black. Screens with dark
    but not black edges (the settings menu's vignette) fail the bar test; a lit window or logo in the
    middle of a black frame fails the edge test.

    At another aspect ratio than 16:9 the bar height is not known (a fixed-aspect intro picture gives
    taller bars at 16:10: 10 % each for a 2:1 picture): :func:`letterbox_score_any` finds it.
    """
    h, w = gray.shape[:2]
    if not is_reference_aspect(w, h):
        return letterbox_score_any(gray)
    top = gray[int(0.005 * h) : int(0.045 * h)]
    bot = gray[int(0.955 * h) : int(0.995 * h)]
    for bar in (top, bot):
        if np.count_nonzero(bar > BAR_BLACK) > BAR_LIT_MAX * bar.size:
            return 0.0
    mid = gray[int(0.15 * h) : int(0.85 * h)]
    if float(mid.mean()) < MID_MEAN_MIN:
        return 0.0
    for edge in (gray[int(0.06 * h) : int(0.09 * h)], gray[int(0.91 * h) : int(0.94 * h)]):
        if np.count_nonzero(edge > EDGE_BLACK) < EDGE_LIT_MIN * edge.size:
            return 0.0
    return 1.0


BAR_MAX_FRAC = 0.2  # a bar higher than this is not a letterbox (a fade, a dark screen)
BAR_SYMMETRY = 0.02  # top and bottom bar heights agree within this fraction of the height
# Narrower than 16:9 the game draws its 3-D picture (and the trial HUD) in a centred 16:9 box: black bands
# above and below on EVERY trial frame (2560x1600, 2026-12-14_164517: 40 px of 800 each, the intro's 80).
# The intro's bars come on top of those bands; a bar must exceed the band by this much of the height.
INTRO_OVER_BAND = 0.025


def letterbox_score_any(gray: np.ndarray) -> float:
    """The same test with the bar height MEASURED (frames of another aspect ratio than 16:9): the bars
    run from the edge to the first row with more than ``BAR_LIT_MAX`` lit pixels; both must be at least
    4.5 % and at most ``BAR_MAX_FRAC`` high and agree within ``BAR_SYMMETRY``; then the 16:9 thresholds
    apply to the 3 % of rows just inside each bar.

    Narrower than 16:9 the game letterboxes its whole trial picture to 16:9 (bands of
    ``game_band_rows`` each): bars no higher than that band plus ``INTRO_OVER_BAND`` are the game's own
    picture box, not the intro. Verified at 1280x800 (2560x1600 client, 2026-12-14_164517): trial frames
    40 / 40 px, intro 80 / 80 px, menus 0. A game that did NOT letterbox at 16:10 would show the intro
    with 44 px bars and not be read as one: the trial then starts with the HUD after the loading screen."""
    h = gray.shape[0]
    lit = np.count_nonzero(gray > BAR_BLACK, axis=1) > BAR_LIT_MAX * gray.shape[1]
    lim = int(BAR_MAX_FRAC * h) + 1
    top_rows = np.flatnonzero(lit[:lim])
    bot_rows = np.flatnonzero(lit[::-1][:lim])
    if not len(top_rows) or not len(bot_rows):
        return 0.0
    tb, bb = int(top_rows[0]), int(bot_rows[0])
    if min(tb, bb) < int(0.045 * h) or abs(tb - bb) > BAR_SYMMETRY * h:
        return 0.0
    if min(tb, bb) <= game_band_rows(gray.shape[1], h) + INTRO_OVER_BAND * h:
        return 0.0  # the game's own 16:9 picture box (every trial frame at 16:10), not the intro
    mid = gray[tb + int(0.1 * h) : h - bb - int(0.1 * h)]
    if mid.size == 0 or float(mid.mean()) < MID_MEAN_MIN:
        return 0.0
    band = max(2, int(0.03 * h))
    for edge in (gray[tb + 1 : tb + 1 + band], gray[h - bb - 1 - band : h - bb - 1]):
        if edge.size == 0 or np.count_nonzero(edge > EDGE_BLACK) < EDGE_LIT_MIN * edge.size:
            return 0.0
    return 1.0


def game_band_rows(width: int, height: int) -> float:
    """Rows of the black band above (and below) the game's centred 16:9 picture at an aspect narrower
    than 16:9 (0 otherwise): 40 of 800 at 16:10."""
    a = width / height if height else ASPECT_REF
    return max(0.0, (1.0 - a / ASPECT_REF) / 2.0 * height)


def loading_bar_score(gray: np.ndarray, bar: Region) -> float:
    """Loading screen: black frame with a thin grey horizontal bar in ``bar``.

    Returns 0..1: how well one thin row band inside the region is lit across its width while the rows
    just above/below are black (measured bar: 450 x 10 px at 1280x720, grey ~90-130 on black).
    """
    h, w = gray.shape[:2]
    x, y, cw, ch = bar.to_pixels(w, h)
    roi = gray[y : y + ch, x : x + cw].astype(np.float32)
    if roi.size == 0 or roi.shape[0] < 3:
        return 0.0
    rows = roi.mean(axis=1)
    k = int(np.argmax(rows))
    lit = float(np.mean(roi[k] > 40))
    dark_rows = np.concatenate([roi[: max(k - 2, 0)], roi[k + 3 :]]) if roi.shape[0] > 5 else roi[:0]
    around = float(dark_rows.mean()) if dark_rows.size else 255.0
    if around > 25:
        return 0.0
    return lit


def band_texture(gray: np.ndarray) -> tuple[float, float]:
    """Mean |gradient| of the top 30 % and bottom 30 % of the frame.

    The offering reveal is a smoky, almost featureless backdrop above and below the offerings
    (measured top ~4.3, bottom ~2.3 on the 360-row analysis image; every other non-black frame of the
    reference session had > 8 in at least one band).
    """
    import cv2

    h = gray.shape[0]
    out = []
    for band in (gray[: int(0.3 * h)], gray[int(0.7 * h) :]):
        g = band.astype(np.float32)
        gm = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
        out.append(float(gm.mean()))
    return out[0], out[1]


@dataclass(frozen=True, slots=True)
class FrameFeatures:
    dark: float
    letterbox: float
    loading_bar: float
    mean: float
    smooth_bands: bool
    perks: float = -1.0  # -1: not computed (a cheaper feature already decided)


def offering_backdrop(gray: np.ndarray, dark: float, mean: float) -> bool:
    if dark >= 0.5 or mean <= 20:
        return False
    top, bot = band_texture(gray)
    return top < 8.0 and bot < 8.0


def cheap_features(gray: np.ndarray, regions: dict[str, Region], *, with_smooth: bool = True) -> FrameFeatures:
    bar = regions.get("loading_bar") or Region("loading_bar", 0.31, 0.875, 0.38, 0.04)
    dark = dark_fraction(gray)
    mean = float(gray.mean())
    smooth = offering_backdrop(gray, dark, mean) if with_smooth else False
    return FrameFeatures(
        dark=dark,
        letterbox=letterbox_score(gray),
        loading_bar=loading_bar_score(gray, bar),
        mean=mean,
        smooth_bands=smooth,
    )


def frame_features(
    image_bgr: np.ndarray, gray: np.ndarray, regions: dict[str, Region], hud_scale: float | HudLayout = 1.0
) -> FrameFeatures:
    f = cheap_features(gray, regions)
    return FrameFeatures(
        dark=f.dark,
        letterbox=f.letterbox,
        loading_bar=f.loading_bar,
        mean=f.mean,
        smooth_bands=f.smooth_bands,
        perks=perk_cluster_score(image_bgr, hud_scale),
    )

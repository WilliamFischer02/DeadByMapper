"""Learn capture and session handling (docs/LEARNING.md), out of app.py (m14/app-split).

The composition root (``app.App``) builds and wires this; everything here was App's own code before and
behaves the same (``tests/test_learn_capture_pin.py``).

Masks for stored video: the in-trial column of other players' names is blacked out in every stored frame.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

log = logging.getLogger(__name__)

STORED_VIDEO_MASK = ("survivor_names",)  # hud regions blacked out in stored learn video (other players' names)
# The same column as measured at 1920x1080 / HUD 100 %, a little padded: used when the regions file
# cannot be read, so stored video is never left unmasked.
DEFAULT_NAME_MASK = ((0.090, 0.370, 0.135, 0.340),)

Rects = tuple[tuple[float, float, float, float], ...]


# ---------------------------------------------------------------------- name masks (pure; any thread)
def mask_hud_scale() -> float | None:
    """The HUD scale the name mask is placed with: the game's setting, or None when it is unknown
    (unreadable, absent, out of range - a value of 0 in the file gave a mask of zero area, review 8b).
    Unknown means the WIDEST mask: the name column under every possible HUD scale."""
    try:
        from .gamelink.game_config import hud_scale, read_perception_settings

        hud = hud_scale(read_perception_settings())
    except Exception:
        log.warning("HUD scale unreadable - masking names at every HUD scale", exc_info=True)
        return None
    return hud


def mask_scales(hud: float | None) -> tuple[float, ...]:
    from .gamelink.game_config import HUD_SCALES_POSSIBLE

    return HUD_SCALES_POSSIBLE if hud is None else (hud,)


def bounding(rect_sets: list[Rects]) -> tuple:
    """Per position, the bounding box of the rectangles at that position in every set (one set: as is)."""
    if len(rect_sets) == 1:
        return tuple(rect_sets[0])
    out = []
    for rects in zip(*rect_sets, strict=True):
        x0, y0 = min(r[0] for r in rects), min(r[1] for r in rects)
        x1, y1 = max(r[0] + r[2] for r in rects), max(r[1] + r[3] for r in rects)
        out.append((x0, y0, x1 - x0, y1 - y0))
    return tuple(out)


def stored_video_mask() -> Rects:
    """Rectangles blacked out in stored learn video: the in-trial column of other players' names.
    No detector reads it (it is a ``never_ocr`` region), so nothing is lost by not keeping it.
    Never fails open: if the regions cannot be read, the measured default rectangle (HUD scale
    100 %) is used - video is not stored unmasked; an unknown HUD scale masks every scale's place."""
    hud = mask_hud_scale()
    try:
        from .capture.regions import load_regions

        regions = load_regions()
        sets = []
        for s in mask_scales(hud):
            rects = []
            for name in STORED_VIDEO_MASK:
                r = regions[name].scaled(s)
                if not (r.w > 0.01 and r.h > 0.01):
                    raise ValueError(f"{name}: empty mask at HUD scale {s}")
                rects.append((r.x, r.y, r.w, r.h))
            sets.append(tuple(rects))
        return bounding(sets)
    except Exception:
        log.exception("name regions unreadable - masking the default name column")
        return DEFAULT_NAME_MASK


def stored_video_mask_for() -> Callable[[int, int], Rects]:
    """The name mask per stored frame size. At 16:9 it is exactly ``stored_video_mask()``; at another
    aspect ratio, where the game's HUD layout is not known for certain, it is the union of the name
    column under EVERY candidate layout, padded - too much black is harmless, a name is not."""
    fallback = stored_video_mask()
    hud = mask_hud_scale()

    def rects(w: int, h: int) -> Rects:
        if h <= 0 or abs(w / h - 16 / 9) <= 0.01 * (16 / 9):
            return fallback
        from .capture.regions import privacy_mask_rects

        pad = 0.01
        out = []
        sets = [privacy_mask_rects(STORED_VIDEO_MASK, w, h, s) for s in mask_scales(hud)]
        for x, y, rw, rh in bounding(sets):
            x0, y0 = max(0.0, x - pad), max(0.0, y - pad)
            out.append((x0, y0, min(1.0, x + rw + pad) - x0, min(1.0, y + rh + pad) - y0))
        return tuple(out)

    return rects

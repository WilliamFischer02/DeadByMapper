"""HUD readers: generator counter, survivor portraits (own status + teammates), match result.

All measured on the user's learn recording 2026-11-09_222643 (1920x1080, HUD 100 %); see
docs/MAP_DETECTION.md "Perception on real frames" for what was and was not verified.

Generator counter
    ``gen_counter`` region -> :class:`~.digits.GlyphDigitReader`. The first value needs 2 agreeing
    reads, a drop 3 (it can never be undone); within a trial the counter can only go DOWN (a read
    above the current value is ignored), and each accepted change publishes ``GenCounterObserved``
    (+ a keep-alive every 15 s). Reaching 0 from above also yields ``TrialCue.EXIT_GATES_POWERED``
    (source "hud") - UNVERIFIED: the recording never showed a completed generator.

Portraits
    Slot 0 (top) is the player (verified: its icon followed the player's own downed -> carried -> hooked
    sequence twice). Each slot is classified from colour statistics of the portrait disc only (the name
    column is never looked at):
      face (skin-tone pixels)  -> healthy, or injured when red slash pixels are present;
      light glyph, no face     -> downed (wide), hooked (tall), carried (compact), dead (large skull).
    Glyph classes were separated on that one recording (glyph light-pixel fraction / bounding aspect:
    downed asp ~2.9; carried asp ~1.0, frac 0.043-0.056; hooked asp ~0.77, frac ~0.031; dead (skull)
    frac 0.061-0.070). Own-status changes need 3 agreeing reads and a plausible transition.
    Teammates (slots 1-3): a slot turning hooked -> ``TrialCue.SURVIVOR_HOOKED``; turning dead ->
    ``TrialCue.SURVIVOR_SACRIFICED`` - only what the HUD shows every player.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..capture.regions import HudLayout, Region, as_layout
from ..core.events import GenCounterObserved, PlayerStatus, PlayerStatusObserved, TrialCue, TrialCueObserved
from .digits import DigitRead, GlyphDigitReader

# ------------------------------------------------------------------ generator counter


GEN_ICON_PRESENT = 0.20  # light fraction of the generator icon: >= 0.31 while gens remain, ~0 after
GATES_ICON_PRESENT = 0.20  # light fraction of the exit-door icon box once the gates are powered


def light_fraction(crop_bgr: np.ndarray) -> float:
    """Fraction of light HUD-stroke pixels (top-hat > 40) in a small crop; robust to bright, broad
    backgrounds (snow, fog) because the top-hat keeps only structures smaller than the crop."""
    import cv2

    if crop_bgr.size == 0:
        return 0.0
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    k = max(3, (g.shape[0] // 2) | 1)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    return float(np.mean(th > 40))


class GenCounterReader:
    """Crop -> debounced, monotonic generator counter. ``update`` returns the events to publish.

    Gates powered (verified on 2026-11-09_225642, 3940.0 s): the digit AND the generator icon are
    replaced by an exit-door icon - there is never a "0". So with ``gen_icon`` / ``gates_icon``
    regions the reader also tracks the icon: generator icon gone + door icon present on ``agree + 1``
    reads -> remaining 0 (+ ``EXIT_GATES_POWERED``).
    """

    def __init__(
        self,
        region: Region,
        digits: GlyphDigitReader,
        *,
        agree: int = 2,
        keepalive_s: float = 15.0,
        gen_icon: Region | None = None,
        gates_icon: Region | None = None,
    ) -> None:
        self.region = region
        self.digits = digits
        self.agree = agree
        self.keepalive_ns = int(keepalive_s * 1e9)
        self.gen_icon = gen_icon
        self.gates_icon = gates_icon
        self.value: int | None = None
        self._cand: int | None = None
        self._hits = 0
        self._cand_ns = 0
        self._last_pub_ns = 0
        self.reads = 0
        self.unreadable = 0

    def reset(self) -> None:
        self.value, self._cand, self._hits = None, None, 0

    def _gates_shown(self, image_bgr: np.ndarray) -> bool:
        if self.gen_icon is None or self.gates_icon is None:
            return False
        return (
            light_fraction(self.gen_icon.crop(image_bgr)) < GEN_ICON_PRESENT
            and light_fraction(self.gates_icon.crop(image_bgr)) >= GATES_ICON_PRESENT
        )

    def update(self, image_bgr: np.ndarray, ts_ns: int) -> list[GenCounterObserved | TrialCueObserved]:
        self.reads += 1
        out: list[GenCounterObserved | TrialCueObserved] = []
        if self.value != 0 and self._gates_shown(image_bgr):
            r = DigitRead(0, 0.9, "icon")
        else:
            r = self.digits.read(self.region.crop(image_bgr))
        if r.value is None:
            self.unreadable += 1
        elif self.value is not None and r.value > self.value:
            pass  # gens never come back within a trial: a misread
        else:
            if r.value == self._cand:
                self._hits += 1
            else:
                self._cand, self._hits, self._cand_ns = r.value, 1, ts_ns
            # the first value needs `agree` reads; a DROP needs one more (it can never be undone)
            need = self.agree if self.value is None else self.agree + 1
            if self._hits >= need and self._cand != self.value:
                prev, self.value = self.value, self._cand
                # stamped with the first read showing the new value (closest to the real change)
                out.append(GenCounterObserved(ts_ns=self._cand_ns, remaining=int(self.value)))
                self._last_pub_ns = ts_ns
                if prev is not None and prev > 0 and self.value == 0:
                    out.append(
                        TrialCueObserved(
                            ts_ns=self._cand_ns,  # the first read showing the gates icon
                            cue=TrialCue.EXIT_GATES_POWERED,
                            confidence=0.7,
                            source="hud",
                            detail="counter 0" if r.source != "icon" else "exit icon",
                        )
                    )
        if self.value is not None and not out and ts_ns - self._last_pub_ns >= self.keepalive_ns:
            out.append(GenCounterObserved(ts_ns=ts_ns, remaining=int(self.value)))
            self._last_pub_ns = ts_ns
        return out


# ------------------------------------------------------------------ end-game collapse bar

COLLAPSE_BAR_MIN = 0.5  # measured: max 0.155 on 1537 trial frames without the bar, min 0.805 with it


def collapse_bar_score(crop_bgr: np.ndarray) -> float:
    """0..1: a thin, straight, light horizontal line across the ``collapse_bar`` crop.

    Per column: the brightest pixel in the band minus the brighter of the pixels 3 rows above and
    below (a thin light line stands out from both); the score is the fraction of columns with such
    a line (> 18 grey levels) times the fraction of those lines on the same row (+-1 px)."""
    import cv2

    if crop_bgr.size == 0 or crop_bgr.shape[0] < 9:
        return 0.0
    g = (cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr).astype(np.int16)
    d = 3
    line = g[d:-d] - np.maximum(g[: -2 * d], g[2 * d :])
    best = line.max(axis=0)
    rows = line.argmax(axis=0)
    good = best > 18
    if good.sum() <= 10:
        return 0.0
    rr = rows[good]
    straight = float(np.mean(np.abs(rr - np.median(rr)) <= 1))
    return float(np.mean(good)) * straight


class CollapseBarReader:
    """The End Game Collapse timer appears at the top of the screen when an exit gate is OPENED (or
    the killer closes the hatch) - for every player. Verified once: 2026-11-09_225642, bar from
    3976.5 s, ~20 s after a teammate started pulling a gate lever (3956 s). Published once per trial
    as ``TrialCue.EXIT_GATE_OPENED`` (source "hud", detail "collapse timer"; confidence 0.75 because
    the hatch case looks the same)."""

    def __init__(self, region: Region, *, agree: int = 3) -> None:
        self.region = region
        self.agree = agree
        self._hits = 0
        self._first_ns = 0
        self.seen = False
        self.last_score = 0.0
        self.seen_ns: int | None = None

    def reset(self) -> None:
        self._hits, self.seen, self.last_score = 0, False, 0.0
        self.seen_ns = None

    def update(self, image_bgr: np.ndarray, ts_ns: int) -> list[TrialCueObserved]:
        if self.seen:
            return []
        self.last_score = s = collapse_bar_score(self.region.crop(image_bgr))
        if s < COLLAPSE_BAR_MIN:
            self._hits = 0
            return []
        if self._hits == 0:
            self._first_ns = ts_ns
        self._hits += 1
        if self._hits < self.agree:
            return []
        self.seen = True
        self.seen_ns = self._first_ns
        return [
            TrialCueObserved(
                ts_ns=self._first_ns,
                cue=TrialCue.EXIT_GATE_OPENED,
                confidence=0.75,
                source="hud",
                detail="collapse timer",
            )
        ]


# ------------------------------------------------------------------ portraits

SLOT_X = 0.0688
SLOT_YS = (0.4194, 0.5014, 0.5833, 0.6653)
SLOT_R_H = 0.034  # half size of the portrait crop, fraction of client height (stays left of the names)

GLYPH_STATES = ("downed", "carried", "hooked", "dead")
REHOOK_S = 20.0  # 2026-11-09_225642: one teammate hook at 3992.1 s was reported again at 3998.3 s
MAX_HOOKS = 3  # a survivor is sacrificed on the third hook at the latest

# The slot's own portrait, learned at the start of the trial (everyone starts healthy). A read whose
# fine DETAIL (band-passed disc centre) correlates with it is the portrait - healthy or injured -
# whatever its colours say. Measured on 2026-11-11_174648 and _180136 (1280x720 recordings, eye-labelled
# reads): a teammate with white hair and pale skin (skin fraction 0.00-0.03) had its HAIR taken for the
# hooked / carried glyph on ~40 % of reads - 13 false hooks live. Portrait reads, healthy and injured:
# correlation min 0.48 (2nd percentile 0.53); status-glyph reads (downed, carried, hooked, skull; drawn
# over the game scene without a backdrop): max 0.25. Rejected descriptors: plain grey levels (the own
# carried glyph reached 0.48 against faces down to 0.43) and gradient magnitude (a carried glyph
# reached 0.46 against a dark-haired face - its outline is the face's outline). The skull is the most
# detailed glyph: 0.38 against one face (2026-11-10_165507 slot 2, 1029 s - at 0.37 the sacrifice was
# reported 134 s late), so a "dead" read needs a much closer match before the portrait overrules it.
FACE_NCC = 0.43
DEAD_FACE_NCC = 0.6
# THE switch for the portrait column's m21 reader (glyphs by shape, the own hook; docs/research/2026-12-18/hud.md).
# OFF: on the held-out half it removed 15 of 15 false and 14 of 15 missed teammate hooks and all 10 missed own
# hooks, but one pre-registered criterion read strictly (per-read recall of a teammate's "carried" read, 17/17 ->
# 16/17, n = 17) fails and it missed 2 of 36 teammate deaths (C2: ``DEAD_THEN_EMPTY``, lane m22/hud). Every caller
# that does not choose (``legacy=None``: the live app, --replay, tools/hud_probe.py) follows it; pipeline.py re-exports
# the name. trial_timeline digests follow ``PORTRAITS_M21_FROM`` instead (old sessions keep the v6 reader under
# version 6).
PORTRAITS_M21_LIVE = False
REF_WINDOW_S = 45.0  # the reference is taken in the first seconds of the trial only
REF_READS = 6  # consecutive reads that must agree with their median (3 s at the pipeline's 2 Hz)
REF_STABLE = 0.8
REF_MAX_GLYPH_READS = 2  # of the REF_READS: more and the "portrait" is probably a glyph
REF_MIN_GRAD = 1.5  # mean |band-pass|: a flat crop (HUD not drawn yet, a fade) is no reference
_DISC = 48  # descriptor resolution (px): the portrait crop's own size at 1280x720


def _disc_mask() -> np.ndarray:
    yy, xx = np.mgrid[:_DISC, :_DISC]
    return np.hypot(yy - (_DISC - 1) / 2, xx - (_DISC - 1) / 2) < 0.62 * _DISC / 2


_MASK = _disc_mask()


def disc_structure(crop_bgr: np.ndarray) -> np.ndarray | None:
    """Band-passed (difference of Gaussians) centre of the portrait disc as a flat float vector of fixed
    size: the fine detail of a face, not the outline it shares with a centred glyph."""
    import cv2

    if crop_bgr.size == 0 or crop_bgr.shape[0] < 8 or crop_bgr.shape[1] < 8:
        return None
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    g = cv2.resize(g, (_DISC, _DISC), interpolation=cv2.INTER_AREA).astype(np.float32)
    dog = cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 3.0)
    return dog[_MASK]


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    u, v = a - a.mean(), b - b.mean()
    den = float(np.sqrt((u * u).sum() * (v * v).sum()))
    return float((u * v).sum() / den) if den > 1e-6 else 0.0


@dataclass(frozen=True, slots=True)
class SlotReading:
    state: str  # "healthy" | "injured" | "downed" | "carried" | "hooked" | "dead" | "empty"
    skin: float
    red: float
    light: float
    aspect: float


def slot_crop(image_bgr: np.ndarray, slot: int, hud_scale: float | HudLayout = 1.0) -> np.ndarray:
    """The square portrait crop of ``slot`` (the column is anchored bottom-left; ``hud_scale`` is the HUD
    scale - the 16:9 behaviour - or a :class:`HudLayout` for another aspect ratio)."""
    lay = as_layout(hud_scale)
    h, w = image_bgr.shape[:2]
    cx = lay.x(SLOT_X, 0.0) * w
    cy = lay.y(SLOT_YS[slot], 1.0) * h
    r = SLOT_R_H * lay.unit_h * h
    return image_bgr[int(cy - r) : int(cy + r), int(cx - r) : int(cx + r)]


@dataclass(frozen=True, slots=True)
class GlyphShape:
    """The light strokes of the portrait disc as ONE shape (fractions of the crop size): the union of
    every light component inside the disc, after the progress pie's edge is taken away."""

    n: int  # light pixels kept
    aspect: float  # bbox width / height
    fill: float  # kept pixels / bbox area
    bh: float  # bbox height / crop height
    top: float  # bbox top / crop height


# m21/hud (docs/research/2026-12-18/hud.md). The v6 shape test looked at the LARGEST light component
# only. Two things break it on the owner's recordings (EYE, development half): the progress pie drawn
# over a carried / hooked icon has a white radial edge at 12 o'clock that joins the carried figure (a
# taller, emptier box: "hooked"), and a dim hook falls apart into fragments whose largest piece is
# compact ("carried"). And anything light that is no glyph (white hair) had to be SOME glyph. Here the
# shape is the union of the disc's light components with that edge removed, and a glyph is named only
# when the shape fits that glyph's measured box (union features, 1280-wide crops, 5th-95th percentile
# on the development half, n = 60-257 reads per glyph): downed aspect 2.1-2.9, top 0.55; hooked aspect
# 0.74-0.90, fill 0.19-0.25, height 0.40-0.49, top 0.29-0.37, with red blood; skull aspect 0.57-0.64,
# fill 0.33-0.40, height 0.53-0.57, top 0.24-0.29, with red (a second, front-facing skull: aspect 0.71-0.74,
# fill 0.56-0.59, height 0.55-0.57, top 0.29; two slots); escape door aspect 0.59-0.69, fill 0.21-0.33,
# height 0.55, top 0.24, NO red; carried aspect 1.0-1.12, fill 0.36-0.43, height 0.33-0.37, top 0.37-0.39.
# Everything else light is "unknown": no vote, never a hook. The escape door is named so that it is not
# taken for a carry and then a hook (four false teammate hooks on the development half); the tracker treats
# it like "unknown" (two of 590 white-hair reads fitted its box).
DISC_R = 0.40  # light pixels farther from the centre (fraction of crop height) are the frame / rings
PIE_EDGE_HALF_W = 0.07  # the pie's 12 o'clock edge: a column this close to the centre ...
PIE_EDGE_MAX_Y = 0.45  # ... in rows above this that hold nothing else
GLYPH_RED = 0.012  # red fraction: hook and skull carry blood, the escape door none
FACE_UNKNOWN = 0.25  # with a reference: a colour "face" this unlike the slot's portrait is no face
OWN_HOOK_AGREE = 6  # own hooked without a carry before it (the carry was missed): 3 s of hooked reads
DEAD_AGREE = 5  # a teammate's skull is for good: 2.5 s of skull reads, no escape-door read between them
# C2 (lane m22/hud, docs/research/2026-12-19/hud.md; chosen on development data - the 80 survivor trials recorded
# before 2026-12-18, every read of the trial span replayed): the skull shows for a few reads only and then the slot
# goes EMPTY - the HUD drops the dead survivor's row (2026-12-15_213836 slot 3: hooked, 4 skull reads, gone; EYE), or
# the trial ends seconds after a downed / hooked teammate dies (2 skull reads, then the HUD is gone). DEAD_THEN_EMPTY
# skulls followed by an empty slot, or by the end of the trial (``PortraitTracker.finish``), are the death.
# Development: 2 adds 3 deaths (two seen by eye, the third outside the safe windows) and nothing else; 1 also adds a
# single skull read at the very end of a trial (not checkable); 3 finds one of the three. Rejected: "m skulls among
# the last w reads" - (5, 7) took an escape door over a red scene for a death (2026-12-16_121600 slot 1, EYE).
DEAD_THEN_EMPTY = 2
_TEMPLATES: tuple[
    tuple[str, tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float], int], ...
] = (
    # name, aspect, fill, height, top, red (+1 needs red, -1 needs none, 0 either)
    ("downed", (1.9, 3.4), (0.20, 0.40), (0.14, 0.28), (0.45, 0.65), 0),
    ("hooked", (0.70, 0.95), (0.17, 0.28), (0.37, 0.52), (0.26, 0.40), 1),
    ("dead", (0.52, 0.72), (0.30, 0.50), (0.50, 0.60), (0.20, 0.31), 1),
    ("dead", (0.66, 0.80), (0.50, 0.70), (0.50, 0.62), (0.24, 0.34), 1),  # the front-facing skull
    ("escaped", (0.52, 0.75), (0.17, 0.33), (0.50, 0.60), (0.20, 0.31), -1),
    ("carried", (0.90, 1.20), (0.30, 0.46), (0.30, 0.42), (0.30, 0.42), 0),
)


def glyph_shape(crop_bgr: np.ndarray, light_m: np.ndarray | None = None) -> GlyphShape:
    import cv2

    h, w = crop_bgr.shape[:2]
    if light_m is None:
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        light_m = (hsv[..., 2] > 140) & (hsv[..., 1] < 70)
    lm = light_m.astype(np.uint8).copy()
    yy, xx = np.mgrid[:h, :w]
    cy, cx = (h - 1) / 2, (w - 1) / 2
    lm[np.hypot(yy - cy, xx - cx) > DISC_R * h] = 0
    band = np.abs(np.arange(w) - cx) <= PIE_EDGE_HALF_W * w
    for y in range(int(PIE_EDGE_MAX_Y * h)):
        if lm[y, ~band].any():
            break
        lm[y] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(lm)
    keep = np.isin(lab, [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 3])
    ys, xs = np.nonzero(keep)
    if len(xs) < 6:
        return GlyphShape(len(xs), 0.0, 0.0, 0.0, 0.0)
    bw, bh = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
    return GlyphShape(len(xs), bw / bh, len(xs) / (bw * bh), bh / h, float(ys.min()) / h)


def match_glyph(shape: GlyphShape, red: float) -> str | None:
    if shape.n < 6:
        return None
    for name, a, f, bh, top, need_red in _TEMPLATES:
        if not (a[0] <= shape.aspect <= a[1] and f[0] <= shape.fill <= f[1]):
            continue
        if not (bh[0] <= shape.bh <= bh[1] and top[0] <= shape.top <= top[1]):
            continue
        if (need_red > 0 and red < GLYPH_RED) or (need_red < 0 and red >= GLYPH_RED):
            continue
        return name
    return None


def portraits_legacy(legacy: bool | None = None) -> bool:
    """Which portrait reader a caller gets: ``legacy`` when it chooses, otherwise what ``PORTRAITS_M21_LIVE`` says
    (read at call time). True: the v6 reader."""
    return (not PORTRAITS_M21_LIVE) if legacy is None else bool(legacy)


def classify_slot(crop_bgr: np.ndarray, *, legacy: bool | None = None) -> SlotReading:
    """``legacy`` True: the v6 reader (trial_timeline v6 digests); False: the m21 reader - a glyph only when the
    shape fits it, a colour face only when no glyph fits, "unknown" for anything else light; None: the switch
    (``PORTRAITS_M21_LIVE``)."""
    if not portraits_legacy(legacy):
        return _classify_v7(crop_bgr)
    import cv2

    if crop_bgr.size == 0:
        return SlotReading("empty", 0, 0, 0, 0)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    skin = float(np.mean((hh >= 5) & (hh <= 22) & (ss > 50) & (ss < 170) & (vv > 90)))
    red = float(np.mean(((hh < 8) | (hh > 170)) & (ss > 140) & (vv > 100)))
    light_m = ((vv > 140) & (ss < 70)).astype(np.uint8)
    light = float(light_m.mean())
    aspect = fill = solidity = 0.0
    n, lab, st, _ = cv2.connectedComponentsWithStats(light_m)
    if n > 1:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        x0, y0 = int(st[k, cv2.CC_STAT_LEFT]), int(st[k, cv2.CC_STAT_TOP])
        bw, bh = int(st[k, cv2.CC_STAT_WIDTH]), int(st[k, cv2.CC_STAT_HEIGHT])
        aspect = bw / max(bh, 1)
        fill = float(st[k, cv2.CC_STAT_AREA]) / max(bw * bh, 1)
        comp = (lab[y0 : y0 + bh, x0 : x0 + bw] == k).astype(np.uint8)
        filled = comp.copy()
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(filled, contours, -1, 1, -1)
        solidity = float(comp.sum()) / max(float(filled.sum()), 1.0)  # < 1 when the glyph has holes
    if skin >= 0.035:
        state = "injured" if red >= 0.02 else "healthy"
    elif light >= 0.015:
        # glyph shapes measured on the reference session (largest light component, 720p crop):
        # downed 29x8 (wide); skull 16x17, fill ~0.48, holes (solidity <= 0.86); carried 17x17,
        # fill ~0.37, solid (>= 0.97); hooked 17x22 / 12x18, fill ~0.21
        if aspect >= 1.8:
            state = "downed"
        elif solidity < 0.92 and fill >= 0.40:
            state = "dead"
        elif fill < 0.30:
            state = "hooked"
        else:
            state = "carried"
    else:
        state = "empty"
    return SlotReading(state, skin, red, light, aspect)


def _classify_v7(crop_bgr: np.ndarray) -> SlotReading:
    import cv2

    if crop_bgr.size == 0:
        return SlotReading("empty", 0, 0, 0, 0)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    skin = float(np.mean((hh >= 5) & (hh <= 22) & (ss > 50) & (ss < 170) & (vv > 90)))
    red = float(np.mean(((hh < 8) | (hh > 170)) & (ss > 140) & (vv > 100)))
    light_m = (vv > 140) & (ss < 70)
    light = float(light_m.mean())
    shape = glyph_shape(crop_bgr, light_m)
    glyph = match_glyph(shape, red) if light >= 0.015 else None
    # The glyph comes FIRST: the own portrait's red / yellow rings, a warm scene behind an icon and the
    # hook's blood all pass the skin test (the player's own hook read as "injured", EYE, dev half). No
    # face read on the development half fitted a glyph box (n = 430 face reads, 595 white-hair reads; two of the
    # latter fit the escape door, which changes nothing).
    if glyph is not None:
        state = glyph
    elif skin >= 0.035:
        state = "injured" if red >= 0.02 else "healthy"
    elif light >= 0.015:
        state = "unknown"
    else:
        state = "empty"
    return SlotReading(state, skin, red, light, shape.aspect)


_STATUS = {
    "healthy": PlayerStatus.HEALTHY,
    "injured": PlayerStatus.INJURED,
    "downed": PlayerStatus.DOWNED,
    "carried": PlayerStatus.CARRIED,
    "hooked": PlayerStatus.HOOKED,
    "dead": PlayerStatus.DEAD,
}
# plausible next states of the player's own status (anything else is treated as a misread)
_NEXT = {
    None: set(_STATUS),
    "healthy": {"injured", "downed"},
    "injured": {"healthy", "downed"},
    "downed": {"injured", "healthy", "carried", "dead"},
    "carried": {"hooked", "injured", "downed"},
    "hooked": {"injured", "dead", "healthy"},
    "dead": set(),
}


class PortraitTracker:
    """Debounced per-slot states -> PlayerStatusObserved (slot 0) and TrialCueObserved (teammates)."""

    def __init__(
        self,
        *,
        agree: int = 3,
        hud_scale: float | HudLayout = 1.0,
        learn_refs: bool = True,
        legacy: bool | None = None,
    ) -> None:
        """``legacy`` True: the v6 reader, bit for bit (what trial_timeline v6 digests were made with); False: the
        m21 reader; None: the switch (``PORTRAITS_M21_LIVE``), decided once for the tracker's life."""
        self.agree = agree
        self.legacy = portraits_legacy(legacy)
        self.layout = as_layout(hud_scale)
        self.reset(learn_refs=learn_refs)

    @property
    def hud_scale(self) -> float:
        return self.layout.hud_scale

    def set_layout(self, layout: HudLayout) -> None:
        """The HUD layout changed (another aspect ratio, decided mid-trial): portraits learned through
        the old crop are not this slot's portrait - drop them (the colour test decides until a new one
        is learned, which happens only in the first seconds of a trial)."""
        if layout.geometry == self.layout.geometry:
            self.layout = layout
            return
        self.layout = layout
        self.refs = [None] * len(SLOT_YS)
        self._ref_buf = [[] for _ in SLOT_YS]

    def reset(self, *, learn_refs: bool = False) -> None:
        """``learn_refs``: this is the REAL start of a trial (everyone shows their portrait), so each
        slot's portrait may be learned. Anything else - the app or a replay started mid-trial, a trial
        restarted after misread end screens - may show a status ICON, and an icon over a warm, still
        scene passes the colour test as a face (fair-play review 7, FIX 1): the slot would then be
        stuck on healthy and lose every hook. Without references the colour test decides alone, and
        the down / carry rule and the cap still bound the hooks."""
        n = len(SLOT_YS)
        self.learn_refs = learn_refs
        self.states: list[str | None] = [None] * n
        self._cand: list[tuple[str | None, int]] = [(None, 0)] * n
        self.hooks = 0  # times the player was hooked this trial (hook stages)
        self._hook_ns = [-(10**18)] * n  # last SURVIVOR_HOOKED per teammate slot
        self.teammate_hooks = [0] * n  # SURVIVOR_HOOKED published per slot this trial
        self._went_down = [False] * n  # downed / carried since the slot's last hook
        self.refs: list[np.ndarray | None] = [None] * n  # each slot's own portrait (start of trial)
        self._ref_buf: list[list[np.ndarray]] = [[] for _ in range(n)]
        self._first_ns: int | None = None
        self._skull_ns: list[int | None] = [None] * n  # m21: the slot's last skull read

    def _face_score(self, slot: int, crop: np.ndarray, ts_ns: int, raw: str) -> float | None:
        """Correlation of this read with the slot's start-of-trial portrait (None: no reference yet).
        The reference is the median of REF_READS consecutive reads in the first REF_WINDOW_S that
        all agree with it - a fade, a flash or a glyph that changes never makes one. A STEADY glyph
        would, so a reference is never taken while the slot is known to show one (a tracker started
        mid-trial: 2026-11-11_180136 from 730 s learned the player's downed glyph as "the portrait"
        and then reported healthy against every downed read), nor from reads the colour test mostly
        calls glyphs (the white-haired portrait: at most ~40 % of its reads)."""
        g = disc_structure(crop)
        if g is None:
            return None
        ref = self.refs[slot]
        if ref is not None:
            return ncc(g, ref)
        if not self.learn_refs or self.states[slot] in GLYPH_STATES:
            self._ref_buf[slot] = []
            return None
        if self._first_ns is not None and ts_ns - self._first_ns <= REF_WINDOW_S * 1e9:
            buf = self._ref_buf[slot]
            buf.append((g, raw in GLYPH_STATES))
            del buf[:-REF_READS]
            if len(buf) == REF_READS and sum(gl for _g, gl in buf) <= REF_MAX_GLYPH_READS:
                med = np.median(np.stack([b for b, _gl in buf]), axis=0)
                if float(np.abs(med).mean()) >= REF_MIN_GRAD and all(ncc(b, med) >= REF_STABLE for b, _gl in buf):
                    self.refs[slot] = med
                    self._ref_buf[slot] = []
        return None

    def read_slot(self, image_bgr: np.ndarray, slot: int, ts_ns: int) -> SlotReading:
        crop = slot_crop(image_bgr, slot, self.layout)
        r = classify_slot(crop, legacy=self.legacy)  # tests replace classify_slot
        face = self._face_score(slot, crop, ts_ns, r.state)
        need = DEAD_FACE_NCC if r.state == "dead" else FACE_NCC
        if face is not None and face >= need and r.state not in ("healthy", "injured"):
            # the slot's own portrait is on screen: light hair / a pale face is not a status glyph
            r = SlotReading("injured" if r.red >= 0.02 else "healthy", r.skin, r.red, r.light, r.aspect)
        elif not self.legacy and face is not None and face < FACE_UNKNOWN and r.state in ("healthy", "injured"):
            # skin-coloured pixels that are not this slot's face: a ring or a warm scene around an icon
            # (dev half: true portraits >= 0.32 against their reference, such colour reads of glyphs <= 0.02)
            r = SlotReading("unknown", r.skin, r.red, r.light, r.aspect)
        return r

    def force_own(self, state: str) -> None:
        """A stronger source (progress label, result screen) fixed the player's own state."""
        self.states[0] = state
        self._cand[0] = (state, self.agree)

    def _skull_pending(self, slot: int) -> bool:
        """m21: a teammate whose last DEAD_THEN_EMPTY+ reads were skulls and who has no death yet (C2)."""
        cand, n = self._cand[slot]
        return (
            not self.legacy
            and slot > 0
            and cand == "dead"
            and n >= DEAD_THEN_EMPTY
            and self.states[slot] not in (None, "dead")
        )

    def _death(self, slot: int, ts_ns: int) -> TrialCueObserved:
        self.states[slot] = "dead"
        return TrialCueObserved(
            ts_ns=ts_ns, cue=TrialCue.SURVIVOR_SACRIFICED, confidence=0.6, source="hud", detail=f"slot {slot}"
        )

    def finish(self, ts_ns: int) -> list[TrialCueObserved]:
        """The trial ended (the pipeline's end of trial: scoreboard, or the player left). The last word for a
        teammate whose skull was showing when the HUD went away (m21 only; v6: nothing). Stamped at the slot's last
        skull read, inside the trial."""
        out: list[TrialCueObserved] = []
        for slot in range(1, len(SLOT_YS)):
            if self._skull_pending(slot):
                out.append(self._death(slot, self._skull_ns[slot] or ts_ns))
        return out

    def update(self, image_bgr: np.ndarray, ts_ns: int) -> list[PlayerStatusObserved | TrialCueObserved]:
        out: list[PlayerStatusObserved | TrialCueObserved] = []
        if self._first_ns is None:
            self._first_ns = ts_ns
        for slot in range(len(SLOT_YS)):
            r = self.read_slot(image_bgr, slot, ts_ns)
            if r.state == "empty":
                if self._skull_pending(slot):
                    out.append(self._death(slot, ts_ns))  # the skull, then the slot / the HUD went away
                continue
            if not self.legacy and slot and r.state == "dead":
                self._skull_ns[slot] = ts_ns
            if r.state == "unknown":
                self._cand[slot] = (None, 0)  # no vote, and it breaks the streak (v6 never returns it)
                continue
            cand, n = self._cand[slot]
            n = n + 1 if r.state == cand else 1
            self._cand[slot] = (r.state, n)
            if r.state == "escaped":
                continue  # breaks any other streak (the door over a red scene can fit the skull), changes nothing
            prev = self.states[slot]
            if n < self.agree or r.state == prev:
                continue
            if not self.legacy and slot and r.state == "dead" and n < DEAD_AGREE:
                continue
            if slot == 0:
                if r.state not in _NEXT.get(prev, set(_STATUS)):
                    # m21: the carry before the own hook can be missed (a misread, the progress label
                    # gone) - and then the hook was never accepted: injured while the hook showed for
                    # 48 s (2026-11-11_004523). A hook without a carry needs twice the agreement.
                    late_hook = r.state == "hooked" and prev in ("healthy", "injured", "downed")
                    if self.legacy or not late_hook or n < OWN_HOOK_AGREE:
                        continue
                self.states[0] = r.state
                if r.state == "hooked":
                    self.hooks += 1
                out.append(PlayerStatusObserved(ts_ns=ts_ns, status=_STATUS[r.state], confidence=0.7))
            else:
                if prev == "dead":
                    continue  # a dead teammate stays dead
                self.states[slot] = r.state
                # BEFORE the first-sighting check: a teammate first seen downed or carried (tracker
                # started mid-trial) and then hooked is a real hook (test pins the order).
                if r.state in ("downed", "carried"):
                    self._went_down[slot] = True
                if prev is None:
                    continue  # first sighting, not a change
                if r.state == "hooked":
                    # a flicker of the hooked icon (red burst, bright background) is not a new hook:
                    # unhook -> down -> carry -> hook again takes far longer than REHOOK_S
                    if ts_ns - self._hook_ns[slot] < REHOOK_S * 1e9:
                        continue
                    # Only the killer hooks, and only a survivor it carries: a hook that does not follow
                    # a downed / carried portrait since the slot's last hook is the hooked icon coming
                    # back after a misread (or a misread itself); a fourth hook cannot exist.
                    # Known loss: portraits are read on in_match frames only (pipeline.py). If an Esc
                    # menu or a fade hides BOTH the down and the carry, this hook is dropped - and a
                    # later read is "hooked == prev", which emits nothing. One missed hook per such gap.
                    if not self._went_down[slot] or self.teammate_hooks[slot] >= MAX_HOOKS:
                        continue
                    # m21: straight from the carry only. Dev half: 167 of 168 teammate hooks of this reader
                    # came from "carried"; the one from "downed" was a killer-power icon (a figure in a
                    # starburst) that fits the hook's box. A carry that is never read costs that hook.
                    if not self.legacy and prev != "carried":
                        continue
                    self._went_down[slot] = False
                    self.teammate_hooks[slot] += 1
                    self._hook_ns[slot] = ts_ns
                    out.append(
                        TrialCueObserved(
                            ts_ns=ts_ns,
                            cue=TrialCue.SURVIVOR_HOOKED,
                            confidence=0.6,
                            source="hud",
                            detail=f"slot {slot}",
                        )
                    )
                elif r.state == "dead":
                    out.append(
                        TrialCueObserved(
                            ts_ns=ts_ns,
                            cue=TrialCue.SURVIVOR_SACRIFICED,
                            confidence=0.6,
                            source="hud",
                            detail=f"slot {slot}",
                        )
                    )
        return out

"""Single-digit HUD reader (generator counter) without shipped templates.

Windows OCR does not read an isolated character (verified: the counter "5" alone returns nothing), but
it reads the same glyph reliably inside a line of text. So a digit is read once by OCR *in context*
(the binarised glyph pasted after a word rendered in code), and the glyph's normalised mask is cached
with its value: later frames showing the same glyph are recognised by mask overlap in microseconds.
The cache is harvested at RUNTIME from the player's own screen (no game art in the repo) and can be
exported for the knowledge base (``templates`` / ``load_templates``).

Unreadable crops (bright fog or fire behind the semi-transparent digit, motion blur) yield ``None`` -
the counter keeps its last value; a wrong read is worse than no read.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ocr import NullOcr, OcrBackend

MASK_W, MASK_H = 16, 24
MATCH_IOU = 0.80


@dataclass(frozen=True, slots=True)
class DigitRead:
    value: int | None
    confidence: float
    source: str  # "cache" | "ocr" | "none"


def glyph_mask(crop_bgr: np.ndarray) -> np.ndarray | None:
    """Binary MASK_H x MASK_W mask of the one light glyph in the crop, or None when unreadable."""
    import cv2

    if crop_bgr.size == 0:
        return None
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    h, w = g.shape
    if h < 8 or w < 5:
        return None
    k = max(3, (h // 3) | 1)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    if int(th.max()) < 25:  # no light stroke at all
        return None
    _, b = cv2.threshold(th, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n < 2:
        return None
    # the glyph: components that are tall (>= 45 % of the crop) - a digit is one stroke component
    tall = [i for i in range(1, n) if st[i, cv2.CC_STAT_HEIGHT] >= 0.45 * h and st[i, cv2.CC_STAT_AREA] >= 6]
    if len(tall) != 1:
        return None
    i = tall[0]
    x, y, bw, bh = (int(st[i, c]) for c in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
    # clutter test: other foreground blobs must be small compared with the glyph
    other = int(np.count_nonzero(b)) - int(st[i, cv2.CC_STAT_AREA])
    if other > 0.6 * st[i, cv2.CC_STAT_AREA]:
        return None
    fill = st[i, cv2.CC_STAT_AREA] / max(bw * bh, 1)
    if not 0.12 <= fill <= 0.75 or bh > 0.98 * h:
        return None
    glyph = (lab[y : y + bh, x : x + bw] == i).astype(np.uint8) * 255
    # keep the aspect: pad to MASK_W:MASK_H before resizing ("1" stays thin)
    tw = max(bw, round(bh * MASK_W / MASK_H))
    canvas = np.zeros((bh, tw), np.uint8)
    ox = (tw - bw) // 2
    canvas[:, ox : ox + bw] = glyph
    return (cv2.resize(canvas, (MASK_W, MASK_H), interpolation=cv2.INTER_AREA) > 96).astype(np.uint8)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero(a & b))
    union = int(np.count_nonzero(a | b))
    return inter / union if union else 0.0


def context_line(mask: np.ndarray, height: int = 48) -> np.ndarray:
    """Black-on-white BGR image 'LEFT <glyph>' for line OCR (word rendered in code, not game art)."""
    import cv2

    gh = height
    gw = max(4, round(gh * MASK_W / MASK_H))
    glyph = cv2.resize(mask.astype(np.uint8) * 255, (gw, gh), interpolation=cv2.INTER_NEAREST)
    glyph = 255 - glyph
    pad = 20
    tile = np.full((gh + 2 * pad, gw + 2 * pad), 255, np.uint8)
    tile[pad : pad + gh, pad : pad + gw] = glyph
    word = np.full((gh + 2 * pad, 6 * gh), 255, np.uint8)
    cv2.putText(word, "LEFT", (10, pad + gh - 4), cv2.FONT_HERSHEY_SIMPLEX, gh / 30.0, 0, max(2, gh // 14), cv2.LINE_AA)
    return cv2.cvtColor(np.hstack([word, tile]), cv2.COLOR_GRAY2BGR)


class GlyphDigitReader:
    def __init__(self, ocr: OcrBackend | None = None, *, max_per_digit: int = 6, valid: range = range(0, 10)) -> None:
        self.ocr: OcrBackend = ocr or NullOcr()
        self.max_per_digit = max_per_digit
        self.valid = valid
        self._cache: list[tuple[np.ndarray, int]] = []
        self._pending: list[tuple[np.ndarray, int]] = []
        self.ocr_calls = 0

    @property
    def templates(self) -> list[tuple[np.ndarray, int]]:
        return list(self._cache)

    def load_templates(self, items: list[tuple[np.ndarray, int]]) -> None:
        for m, d in items:
            self._remember(np.asarray(m, np.uint8), int(d))

    def _remember(self, mask: np.ndarray, digit: int) -> None:
        same = [i for i, (_m, d) in enumerate(self._cache) if d == digit]
        if len(same) >= self.max_per_digit:
            self._cache.pop(same[0])
        self._cache.append((mask, digit))

    def lookup(self, mask: np.ndarray) -> tuple[int | None, float]:
        best_d, best_s = None, 0.0
        for m, d in self._cache:
            s = mask_iou(mask, m)
            if s > best_s:
                best_d, best_s = d, s
        return (best_d, best_s) if best_s >= MATCH_IOU else (None, best_s)

    def read(self, crop_bgr: np.ndarray) -> DigitRead:
        mask = glyph_mask(crop_bgr)
        if mask is None:
            return DigitRead(None, 0.0, "none")
        d, s = self.lookup(mask)
        if d is not None:
            return DigitRead(d, s, "cache")
        if isinstance(self.ocr, NullOcr):
            return DigitRead(None, 0.0, "none")
        self.ocr_calls += 1
        try:
            lines = [r.text for r in self.ocr.read(context_line(mask))]
        except Exception:
            return DigitRead(None, 0.0, "none")
        digits = [t for line in lines for t in line.split() if t.isdigit() and len(t) == 1]
        if len(digits) != 1 or int(digits[0]) not in self.valid:
            return DigitRead(None, 0.0, "none")
        value = int(digits[0])
        # a glyph enters the cache only after two OCR reads of look-alike masks agree, so one bad read
        # (fog closing the loop of a 5 into a 6) cannot poison every later frame
        agree = [i for i, (m, d) in enumerate(self._pending) if d == value and mask_iou(mask, m) >= MATCH_IOU]
        if agree:
            self._pending.pop(agree[0])
            self._remember(mask, value)
        else:
            self._pending.append((mask, value))
            del self._pending[:-12]
        return DigitRead(value, 0.75, "ocr")

"""Privacy-safe text spotting: OCR a calibrated region, return ONLY whitelisted phrases.

Several HUD regions can show other players' names (``BEING HEALED BY <name>``, lobby plates, the tally
scoreboard). docs/FAIR_PLAY.md: names are never stored. So the only way perception code reads text is
through :class:`TextSpotter`, which

* refuses regions marked ``privacy: never_ocr`` in hud_regions.json,
* blacks out, inside every crop it reads, whatever part of the survivor name column falls into it
  (``NAME_REGIONS``) - under every HUD layout still possible for the frame (review 8b: at 4:3 / 5:4 the
  title box of one layout candidate lies over the name column of another),
* matches the OCR lines against a vocabulary of known UI phrases and returns just those phrases,
* drops the raw OCR text before returning (it is never logged, cached or attached to an event).

The single exception is :meth:`TextSpotter.lines` for the map-title region, whose content is the map
and realm name (public game data, no player names) - it is needed verbatim for fuzzy map matching.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..capture.regions import Region, candidate_layouts, load_regions
from ..config.paths import data_dir
from .ocr import NullOcr, OcrBackend

_NON_WORD = re.compile(r"[^A-Z0-9' ]+")


def normalise(text: str) -> str:
    """Uppercase, punctuation -> space, collapsed whitespace ("[SPACE] hide." -> "SPACE HIDE")."""
    return " ".join(_NON_WORD.sub(" ", text.upper().replace("’", "'")).split())


FUZZY_MIN_LEN = 5  # phrases this long tolerate one OCR slip ("REPAI", "EPAIR" -> REPAIR)
FUZZY_SCORE = 85.0


def _fuzzy_in(phrase: str, tokens: list[str]) -> bool:
    from rapidfuzz.fuzz import ratio

    n = len(phrase.split())
    return any(ratio(phrase, " ".join(tokens[i : i + n])) >= FUZZY_SCORE for i in range(len(tokens) - n + 1))


def find_phrases(lines: list[str], vocab: tuple[str, ...]) -> tuple[str, ...]:
    """Whitelisted phrases present (as whole words) in the OCR lines, longest first, no duplicates.

    Phrases of >= ``FUZZY_MIN_LEN`` characters also match a token window within one edit
    (rapidfuzz ratio >= 85); shorter ones must match exactly.
    """
    norm = [normalise(t) for t in lines]
    padded = f" {' | '.join(norm)} "
    found: list[str] = []
    for phrase in sorted(vocab, key=len, reverse=True):
        p = normalise(phrase)
        if not p or any(p in f for f in found):
            continue
        if f" {p} " in padded or (len(p) >= FUZZY_MIN_LEN and any(_fuzzy_in(p, line.split()) for line in norm)):
            found.append(p)
    return tuple(found)


def light_text_binarize(crop_bgr: np.ndarray) -> np.ndarray:
    """Light UI text on any background -> black text on white (top-hat + Otsu), as BGR."""
    import cv2

    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    k = max(3, g.shape[0] | 1)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    _, b = cv2.threshold(th, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    b = cv2.copyMakeBorder(255 - b, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)


@dataclass
class OcrStats:
    calls: int = 0
    total_ms: float = 0.0
    max_ms: float = 0.0
    by_region: dict[str, int] = field(default_factory=dict)

    def add(self, region: str, ms: float) -> None:
        self.calls += 1
        self.total_ms += ms
        self.max_ms = max(self.max_ms, ms)
        self.by_region[region] = self.by_region.get(region, 0) + 1

    @property
    def mean_ms(self) -> float:
        return self.total_ms / self.calls if self.calls else 0.0


# Name regions blacked out inside every OCR crop. ``own_name_plate`` (menus / tally, top right) is not
# here: in a trial that corner shows the MATCH DETAILS hint, which is read there as a whitelisted phrase.
NAME_REGIONS = ("survivor_names",)


class TextSpotter:
    def __init__(self, ocr: OcrBackend | None = None) -> None:
        self.ocr: OcrBackend = ocr or NullOcr()
        self.stats = OcrStats()
        # Where the name column may be. None: nobody said - every candidate layout of the frame's size,
        # from the shipped regions (the safe default for tools and tests). The screen classifier narrows
        # it to the decided layout (``forbid``) so a decided title is not cut by another model's column.
        self._forbidden: tuple[Region, ...] | None = None
        self._default_px: dict[tuple[int, int], tuple[tuple[int, int, int, int], ...]] = {}

    def forbid(self, regions: tuple[Region, ...] | None) -> None:
        """The placements of the name regions that are possible right now (None: back to all candidates)."""
        self._forbidden = None if regions is None else tuple(regions)

    def _name_rects(self, width: int, height: int) -> tuple[tuple[int, int, int, int], ...]:
        if self._forbidden is not None:
            return tuple(r.to_pixels(width, height) for r in self._forbidden)
        got = self._default_px.get((width, height))
        if got is None:
            base = load_regions()
            got = tuple(
                c.region(base[n]).to_pixels(width, height)
                for n in NAME_REGIONS
                if n in base
                for c in candidate_layouts(width, height)
            )
            self._default_px[(width, height)] = got
        return got

    def _crop(self, image_bgr: np.ndarray, region: Region) -> np.ndarray:
        """The region's pixels with every possible place of a player name blacked out (on a copy)."""
        h, w = image_bgr.shape[:2]
        x, y, cw, ch = region.to_pixels(w, h)
        crop = image_bgr[y : y + ch, x : x + cw]
        copied = False
        for nx, ny, nw, nh in self._name_rects(w, h):
            x0, y0 = max(x, nx), max(y, ny)
            x1, y1 = min(x + cw, nx + nw), min(y + ch, ny + nh)
            if x1 > x0 and y1 > y0:
                if not copied:
                    crop, copied = crop.copy(), True
                crop[y0 - y : y1 - y, x0 - x : x1 - x] = 0
        return crop

    @property
    def available(self) -> bool:
        return not isinstance(self.ocr, NullOcr)

    def _read(self, image_bgr: np.ndarray, region: Region, *, binarize: bool = False) -> list[str]:
        if region.never_ocr:
            raise PermissionError(f"region {region.name!r} holds player names and is never OCR'd")
        if not self.available:
            return []
        return self._read_crop(self._crop(image_bgr, region), region, binarize=binarize)

    def _read_crop(self, crop: np.ndarray, region: Region, *, binarize: bool = False) -> list[str]:
        if region.never_ocr:
            raise PermissionError(f"region {region.name!r} holds player names and is never OCR'd")
        if not self.available:
            return []
        if crop.size == 0:
            return []
        if binarize:
            crop = light_text_binarize(crop)
        t0 = time.perf_counter()
        try:
            res = self.ocr.read(crop)
        except Exception:  # an OCR hiccup must never take perception down
            res = []
        self.stats.add(region.name, (time.perf_counter() - t0) * 1000.0)
        return [r.text for r in res]

    def phrases(
        self, image_bgr: np.ndarray, region: Region, vocab: tuple[str, ...], *, binarize_fallback: bool = False
    ) -> tuple[str, ...]:
        """Whitelisted phrases visible in ``region`` (raw text never leaves this method).

        ``binarize_fallback``: when the plain read finds nothing, read again after isolating light
        strokes (helps short labels on a busy, bright background - HEAL read 9 -> 15 times in the
        reference session; plain reads are better for everything else, so they go first).
        """
        found = find_phrases(self._read(image_bgr, region), vocab)
        if not found and binarize_fallback:
            found = find_phrases(self._read(image_bgr, region, binarize=True), vocab)
        return found

    def masked_crop(self, image_bgr: np.ndarray, region: Region) -> np.ndarray:
        """The region's pixels with every possible place of a player name blacked out - a view or a copy:
        ``.copy()`` it to keep it. For readers that must read a moment LATER (perception/player_acts.py)."""
        if region.never_ocr:
            raise PermissionError(f"region {region.name!r} holds player names and is never OCR'd")
        return self._crop(image_bgr, region)

    def phrases_in_crop(
        self, crop_bgr: np.ndarray, region: Region, vocab: tuple[str, ...], *, binarize_fallback: bool = False
    ) -> tuple[str, ...]:
        """``phrases`` on a crop made by ``masked_crop`` (same region): the names are already blacked out."""
        found = find_phrases(self._read_crop(crop_bgr, region), vocab)
        if not found and binarize_fallback:
            found = find_phrases(self._read_crop(crop_bgr, region, binarize=True), vocab)
        return found

    def lines(self, image_bgr: np.ndarray, region: Region) -> list[str]:
        """Raw lines - ONLY for regions that cannot contain player names (map title)."""
        if region.name not in RAW_TEXT_REGIONS:
            raise PermissionError(f"raw OCR text is only returned for {sorted(RAW_TEXT_REGIONS)}")
        return self._read(image_bgr, region)


# "menu_map_title" (TAB / pause screen) is deliberately NOT here: it is uncalibrated, never seen in
# footage, and that screen also lists offerings and player names. Add it only after it is measured.
RAW_TEXT_REGIONS = frozenset({"intro_map_title"})


@dataclass(frozen=True, slots=True)
class UiStrings:
    """The verified on-screen strings of one language (data/game/prompts.<lang>.json)."""

    interactions: dict[str, str]  # progress-label phrase -> InteractionKind value
    prompts: dict[str, str]  # context-prompt phrase -> InteractionKind value (offer only)
    status_cues: dict[str, str]  # progress-label phrase -> own-status meaning
    screen: dict[str, tuple[str, str, str]]  # phrase -> (region, screen, status)

    def screen_vocab(self, region: str) -> tuple[str, ...]:
        return tuple(p for p, (r, _s, _st) in self.screen.items() if r == region)

    @property
    def progress_vocab(self) -> tuple[str, ...]:
        return tuple(self.interactions) + tuple(self.status_cues)


def load_ui_strings(lang: str = "en", path: Path | None = None, *, verified_only: bool = True) -> UiStrings:
    raw = json.loads((path or data_dir() / "game" / f"prompts.{lang}.json").read_text(encoding="utf-8"))

    def ok(e: dict) -> bool:
        return bool(e.get("verified")) or not verified_only

    inter = {
        normalise(e["keyword"]): e["kind"]
        for e in raw.get("entries", [])
        if ok(e) and e.get("where", "progress") == "progress" and not str(e["kind"]).startswith("ambiguous")
    }
    prompts = {
        normalise(e["keyword"]): e["kind"]
        for e in raw.get("entries", [])
        if ok(e) and e.get("where") == "prompt" and not str(e["kind"]).startswith("ambiguous")
    }
    cues = {normalise(e["keyword"]): e["status"] for e in raw.get("status_cues", []) if ok(e)}
    screen = {
        normalise(e["text"]): (e["region"], e.get("screen", ""), e.get("status", ""))
        for e in raw.get("screen_text", [])
        if ok(e)
    }
    return UiStrings(inter, prompts, cues, screen)

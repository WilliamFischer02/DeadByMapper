"""Interaction detection: progress-bar label text -> InteractionObserved start/stop events.

Verified on the user's learn recording 2026-11-09_222643 (1920x1080, HUD 100 %, English): while an
action is HAPPENING the game prints its label just above the action progress bar (``progress_label``
region, bottom centre): REPAIR, HEAL, UNHOOK, SEAL PORTAL; and for the player's own state RECOVER
(downed), WIGGLE (carried), BEING HEALED (+ a teammate's name). The context prompt below it ("[SPACE]
HIDE") only OFFERS an action and never produces an interaction event.

``ProgressReader`` OCRs the label region at <= ``hz`` (default 3 Hz, ~3-6 ms per read with Windows OCR)
through the privacy-safe ``TextSpotter`` (only whitelisted phrases come back - a teammate's name in
"BEING HEALED BY <name>" never leaves the OCR call). ``PromptInterpreter`` debounces reads into
start/stop events: 2 agreeing reads start, 3 misses stop (~1 s at 3 Hz).

Not done yet: the skill-check ring as a language-independent second signal (needs a ring detector
verified on frames), exit-gate / chest / totem labels (not seen in the recording yet).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..capture.regions import HudLayout, Region, as_layout
from ..config.paths import data_dir
from ..core.events import InteractionKind, InteractionObserved
from .screen_text import TextSpotter, UiStrings, normalise


@dataclass(frozen=True, slots=True)
class PromptEntry:
    keyword: str
    kind: str
    verified: bool
    where: str = "progress"


def load_prompts(lang: str = "en", path: Path | None = None) -> list[PromptEntry]:
    raw = json.loads((path or data_dir() / "game" / f"prompts.{lang}.json").read_text(encoding="utf-8"))
    return [
        PromptEntry(normalise(e["keyword"]), e["kind"], bool(e.get("verified")), e.get("where", "progress"))
        for e in raw["entries"]
    ]


class PromptInterpreter:
    """Debounces per-frame text reads into start/stop events."""

    def __init__(
        self, entries: list[PromptEntry], *, start_frames: int = 2, stop_frames: int = 3, verified_only: bool = False
    ) -> None:
        self.entries = [e for e in entries if (e.verified or not verified_only) and e.where == "progress"]
        self.start_frames, self.stop_frames = start_frames, stop_frames
        self.active: InteractionKind | None = None
        self.detail = ""
        self._cand: InteractionKind | None = None
        self._hits = 0
        self._misses = 0

    def classify(self, text: str) -> InteractionKind | None:
        padded = f" {normalise(text)} "
        for e in sorted(self.entries, key=lambda e: -len(e.keyword)):
            if f" {e.keyword} " in padded:
                if e.kind.startswith("ambiguous"):
                    return None
                return InteractionKind(e.kind)
        return None

    def reset(self) -> None:
        self.active, self._cand, self._hits, self._misses = None, None, 0, 0

    def end_now(self, ts_ns: int, *, keep_being_healed: bool = False) -> list[InteractionObserved]:
        """Something else owns the player now (downed, carried, hooked, dead): the running action is
        over at once - not after the label misses run out. ``keep_being_healed``: a teammate healing
        the downed player is not ended by the down itself."""
        if self.active is None or (keep_being_healed and self.detail == "being_healed"):
            return []
        out = [InteractionObserved(ts_ns=ts_ns, kind=self.active, active=False, detail=self.detail)]
        self.reset()
        return out

    def feed(
        self,
        texts: list[str],
        ts_ns: int,
        *,
        progress_visible: bool,
        detail: str = "",
        bar_visible: bool = False,
        status_cue: str = "",
    ) -> list[InteractionObserved]:
        """``progress_visible``: an interaction progress label/bar is on screen (the action is happening,
        not merely offered). A prompt alone only means 'near'; we emit on progress.

        ``bar_visible``: the progress BAR (language-free) is on screen. It never starts an interaction,
        but while it stays visible a running one does not count label misses (the label OCR drops out
        over bright floors and skill checks; verified 2026-11-09_225642, 3815-3869 s: one repair seen
        as seven).

        ``status_cue``: the label read is the player's OWN state ("downed" = RECOVER, "carried" =
        WIGGLE). The bar then belongs to that state: a running action ends on this read, and the bar
        can no longer keep it alive."""
        if status_cue in ("downed", "carried"):
            return self.end_now(ts_ns)
        kind = None
        if progress_visible:
            for t in texts:
                kind = self.classify(t)
                if kind:
                    break
        out: list[InteractionObserved] = []
        if kind is not None and kind == self._cand:
            self._hits += 1
        elif kind is not None:
            self._cand, self._hits = kind, 1
        if kind is None:
            if not (bar_visible and self.active is not None):
                self._misses += 1
        else:
            self._misses = 0
        if self.active is not None and kind is not None and kind != self.active and self._hits >= self.start_frames:
            out.append(InteractionObserved(ts_ns=ts_ns, kind=self.active, active=False, detail=self.detail))
            self.active = None
        if self.active is None and self._cand is not None and self._hits >= self.start_frames and kind is not None:
            self.active, self.detail = self._cand, detail
            out.append(InteractionObserved(ts_ns=ts_ns, kind=self.active, active=True, detail=detail))
        elif self.active is not None and self._misses >= self.stop_frames:
            out.append(InteractionObserved(ts_ns=ts_ns, kind=self.active, active=False, detail=self.detail))
            self.active, self._cand, self._hits = None, None, 0
        return out


BAR_TRACK = (0.430, 0.580, 0.8035, 0.8115)  # x0, x1, y0, y1 of the action progress-bar track
BAR_HAND = (0.404, 0.421, 0.790, 0.822)  # the white hand icon left of the bar
BAR_VISIBLE = 0.6  # 2026-11-09_225642: median 0.98 inside read interactions, 0.01 far from any


def progress_bar_boxes(
    width: int, height: int, hud_scale: float | HudLayout = 1.0
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Pixel (x0, x1, y0, y1) of the bar track and of the hand icon (bottom-centre anchored)."""
    lay = as_layout(hud_scale)
    h, w = height, width

    def ys(y: float) -> int:  # bottom-centre anchored: y scales towards the bottom edge
        return int(round(lay.y(y, 1.0) * h))

    def xs(x: float) -> int:  # centre anchored
        return int(round(lay.x(x, 0.5) * w))

    track = (xs(BAR_TRACK[0]), xs(BAR_TRACK[1]), ys(BAR_TRACK[2]), ys(BAR_TRACK[3]))
    hand = (xs(BAR_HAND[0]), xs(BAR_HAND[1]), ys(BAR_HAND[2]), ys(BAR_HAND[3]))
    return track, hand


def progress_bar_score(image_bgr: np.ndarray, hud_scale: float | HudLayout = 1.0) -> float:
    """0..1: is the action progress bar on screen? (language-free; the label above it is not read)

    Measured on 2026-11-09_225642 (1920x1080 game, 1280x720 recording, HUD 100 %): the bar is a
    flat, unsaturated track a few pixels tall with a white hand icon on its left. Per column of the
    track: the three track rows are flat (vertical std < 7), unsaturated, and differ from the rows just
    above / below; the score is the fraction of such columns, gated by the hand icon being present.
    ``hud_scale``: the HUD scale (16:9) or a :class:`HudLayout` (another aspect ratio).
    """
    import cv2

    h, w = image_bgr.shape[:2]
    (x0, x1, y0, y1), (hx0, hx1, hy0, hy1) = progress_bar_boxes(w, h, hud_scale)
    th = max(2, y1 - y0)
    if x1 - x0 < 10 or y0 - th < 0 or y1 + th > h:
        return 0.0
    band = image_bgr[y0 - th : y1 + th, x0:x1]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2].astype(np.float32)
    track = v[th : th + (y1 - y0)]
    flat = track.std(axis=0) < 7.0
    unsat = hsv[th : th + (y1 - y0), :, 1].mean(axis=0) < 70
    around = 0.5 * (v[:th].mean(axis=0) + v[-th:].mean(axis=0))
    tm = track.mean(axis=0)
    edge = np.abs(tm - around) > 6.0
    # the filled part is lighter and textured: brighter than its surroundings, light, unsaturated
    fill = (tm > around + 15.0) & (tm > 110.0) & (hsv[th : th + (y1 - y0), :, 1].mean(axis=0) < 110)
    cols = float(np.mean((flat & unsat & edge) | fill))
    hand = cv2.cvtColor(image_bgr[hy0:hy1, hx0:hx1], cv2.COLOR_BGR2HSV)
    if hand.size == 0:
        return 0.0
    white = float(np.mean((hand[..., 2] > 170) & (hand[..., 1] < 70)))
    return cols if white >= 0.12 else cols * 0.3


@dataclass(frozen=True, slots=True)
class ProgressRead:
    ts_ns: int
    phrases: tuple[str, ...]  # whitelisted phrases only
    status_cue: str  # "downed" | "carried" | "being_healed" | ""


class ProgressReader:
    """Label OCR at <= ``hz`` -> (InteractionObserved events, own-status cue)."""

    def __init__(
        self,
        region: Region,
        spotter: TextSpotter,
        strings: UiStrings,
        *,
        hz: float = 3.0,
        hud_scale: float | HudLayout = 1.0,
    ) -> None:
        self.region = region
        self.layout = as_layout(hud_scale)
        self.bar_score = 0.0
        self.spotter = spotter
        self.strings = strings
        self.period_ns = int(1e9 / hz)
        entries = [PromptEntry(k, v, True) for k, v in strings.interactions.items()]
        entries += [PromptEntry(k, "heal", True) for k, s in strings.status_cues.items() if s == "being_healed"]
        self.interp = PromptInterpreter(entries, start_frames=2, stop_frames=4)
        self._last_ns = -(10**18)
        self.last: ProgressRead | None = None

    def reset(self) -> None:
        self.interp.reset()
        self.last = None

    def due(self, ts_ns: int) -> bool:
        return ts_ns - self._last_ns >= self.period_ns

    def update(self, image_bgr: np.ndarray, ts_ns: int) -> tuple[list[InteractionObserved], str]:
        if not self.due(ts_ns):
            return [], ""
        self._last_ns = ts_ns
        phrases = self.spotter.phrases(image_bgr, self.region, self.strings.progress_vocab, binarize_fallback=True)
        cue = next((self.strings.status_cues[p] for p in phrases if p in self.strings.status_cues), "")
        self.last = ProgressRead(ts_ns, phrases, cue)
        detail = "being_healed" if cue == "being_healed" else ""
        bar = False
        if not phrases and self.interp.active is not None:
            self.bar_score = progress_bar_score(image_bgr, self.layout)
            bar = self.bar_score >= BAR_VISIBLE
        events = self.interp.feed(
            list(phrases), ts_ns, progress_visible=bool(phrases), detail=detail, bar_visible=bar, status_cue=cue
        )
        return events, cue

"""Screen-state classifier: frame -> ScreenReading / ScreenObserved.

Cascade, cheapest first (every threshold measured on the user's learn recording 2026-11-09_222643,
1920x1080, HUD/UI 100 %, English; numbers in docs/MAP_DETECTION.md):

1. loading screen   black frame + thin grey progress bar (``loading_bar`` region)          ~0.3 ms
2. intro camera     pure-black letterbox bars, picture right at their edge (map title shown) ~0.3 ms
3. in-trial HUD     the four perk diamonds bottom-right (colour-free rhombus profiles)      ~1-5 ms
4. offering reveal  featureless smoke above and below the offerings                         ~1 ms
5. text anchors     OCR of small calibrated button regions, at most once per ``ocr_period_s``:
                    PLAY / BACK -> menu, READY / CANCEL -> lobby, SPECTATE / CONTINUE /
                    MATCH RESULT -> tally. Only whitelisted words leave the OCR (screen_text.py).
Anything else is ``unknown`` (the state machine ignores it, so the state holds).

Intro: published as ``in_match_survivor`` (confidence 0.75) so that IN_MATCH starts with the intro
camera (the HUD only appears ~6 s later); ``ScreenReading.label`` keeps "intro" for the timeline.
Killer HUD: NOT verified (no killer trial recorded) - nothing here outputs ``in_match_killer``.
Menu overlay (pause/TAB mid-trial): the Esc settings screen was seen live on 2026-11-10 and reads as
``menu`` here - the state machine treats a menu during a trial as an overlay (MENU_ENDS_TRIAL_NS). The
flag itself is still NOT verified (TAB never opened in a recording) - ``menu_overlay``
stays False.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..capture.regions import Region, load_regions
from ..core.events import ScreenObserved
from .screen_features import FrameFeatures, analysis_gray, cheap_features, offering_backdrop, perk_cluster_score
from .screen_text import TextSpotter, UiStrings, load_ui_strings

PERKS_IN_MATCH = 0.35  # reference session: max 0.22 outside trials, min 0.42 on the HUD (mean 0.70)
LOADING_BAR = 0.75
LOADING_DARK = 0.85
FADE_DARK = 0.97
RESULT_HEADING = "MATCH RESULT"  # an outcome word (SACRIFICED / ESCAPED / DEAD) counts only under it

LABEL_TO_SCREEN = {
    "menu": "menu",
    "lobby": "lobby",
    "loading": "loading",
    "intro": "in_match_survivor",
    "in_match": "in_match_survivor",
    "tally": "tally",
    "unknown": "unknown",
}


@dataclass(frozen=True, slots=True)
class ScreenReading:
    ts_ns: int
    label: str  # "menu" | "lobby" | "loading" | "intro" | "in_match" | "tally" | "unknown"
    confidence: float
    features: FrameFeatures | None = None
    words: tuple[str, ...] = ()  # whitelisted UI words seen (from the last OCR anchor pass)
    reason: str = ""

    def to_event(self) -> ScreenObserved:
        conf = self.confidence * (0.75 if self.label == "intro" else 1.0)
        return ScreenObserved(ts_ns=self.ts_ns, screen=LABEL_TO_SCREEN[self.label], confidence=round(conf, 3))


@dataclass
class _Anchors:
    ts_ns: int = -(10**18)
    label: str = "unknown"
    words: tuple[str, ...] = ()
    status: str = ""  # "dead" / "escaped" from the match result
    seen_ns: int = -(10**18)  # when ``label`` was last actually read


class ScreenClassifier:
    def __init__(
        self,
        regions: dict[str, Region] | None = None,
        spotter: TextSpotter | None = None,
        strings: UiStrings | None = None,
        *,
        hud_scale: float = 1.0,
        ocr_period_s: float = 1.0,
        anchor_ttl_s: float = 2.5,
    ) -> None:
        self.regions = {k: v.scaled(hud_scale) for k, v in (regions or load_regions()).items()}
        self.spotter = spotter or TextSpotter()
        self.strings = strings or load_ui_strings("en")
        self.hud_scale = hud_scale
        self.ocr_period_ns = int(ocr_period_s * 1e9)
        self.anchor_ttl_ns = int(anchor_ttl_s * 1e9)
        self._anchors = _Anchors()

    # ------------------------------------------------------------------ public
    def classify(self, image_bgr: np.ndarray, ts_ns: int) -> ScreenObserved:
        return self.read(image_bgr, ts_ns).to_event()

    @property
    def last_result_status(self) -> str:
        """'dead' / 'escaped' when the last anchor pass saw the match-result line."""
        return self._anchors.status

    def read(self, image_bgr: np.ndarray, ts_ns: int, *, gray: np.ndarray | None = None) -> ScreenReading:
        g = gray if gray is not None else analysis_gray(image_bgr)
        f = cheap_features(g, self.regions, with_smooth=False)
        if f.loading_bar >= LOADING_BAR and f.dark >= LOADING_DARK:
            self._anchors = _Anchors()
            return ScreenReading(ts_ns, "loading", 0.9, f, reason="loading bar")
        if f.letterbox >= 1.0:
            self._anchors = _Anchors()
            return ScreenReading(ts_ns, "intro", 0.9, f, reason="letterbox")
        if f.dark < FADE_DARK:
            perks = perk_cluster_score(image_bgr, self.hud_scale)
            f = FrameFeatures(f.dark, f.letterbox, f.loading_bar, f.mean, f.smooth_bands, perks)
            if perks >= PERKS_IN_MATCH:
                self._anchors = _Anchors()
                conf = 0.6 + 0.4 * min(1.0, (perks - PERKS_IN_MATCH) / 0.25)
                return ScreenReading(ts_ns, "in_match", round(conf, 3), f, reason="perk diamonds")
        if offering_backdrop(g, f.dark, f.mean):
            return ScreenReading(ts_ns, "loading", 0.7, f, reason="offering reveal backdrop")
        if f.dark >= FADE_DARK:
            return ScreenReading(ts_ns, "unknown", 0.0, f, reason="fade")
        a = self._text_anchors(image_bgr, ts_ns)
        if a.label != "unknown":
            return ScreenReading(ts_ns, a.label, 0.85, f, a.words, reason="text: " + " ".join(a.words))
        return ScreenReading(ts_ns, "unknown", 0.0, f, a.words, reason="no anchor")

    # ------------------------------------------------------------------ text anchors
    def _text_anchors(self, image_bgr: np.ndarray, ts_ns: int) -> _Anchors:
        a = self._anchors
        if ts_ns - a.ts_ns < self.ocr_period_ns:
            return a
        if not self.spotter.available:
            return _Anchors(ts_ns=ts_ns)
        words: list[str] = []
        label, status = "unknown", ""
        # match_result first: the outcome word is only on screen for ~3 s and must not be skipped
        for region in ("match_result", "tally_buttons", "menu_button", "menu_back"):
            r = self.regions.get(region)
            if r is None:
                continue
            found = self.spotter.phrases(image_bgr, r, self.strings.screen_vocab(region))
            if region == "match_result" and RESULT_HEADING not in found:
                # An outcome word counts only under its heading, read in the SAME pass: DEAD is a
                # common word in that corner (the main menu's DEAD BY DAYLIGHT logo, perks such as
                # DEAD HARD) and would otherwise end a trial whose real result was missed as "dead"
                # (fair-play review 7, NOTE 4). Verified: every result screen of the recordings shows
                # the heading in the same read as the word (2026-11-10_155752, 2026-11-11_180136 ...).
                found = ()
            for w in found:
                words.append(w)
                _reg, screen, st = self.strings.screen[w]
                status = status or st
                if label == "unknown" or (screen == "tally" and label != "tally"):
                    label = screen or label
            if (label == "tally" and region == "tally_buttons") or (
                label in ("menu", "lobby") and region == "menu_button"
            ):
                break  # enough evidence; skip the remaining OCR calls
        if label == "unknown" and a.label != "unknown" and ts_ns - a.seen_ns < self.anchor_ttl_ns:
            # OCR flickers on animated buttons: keep the last anchor for a moment (not forever)
            self._anchors = _Anchors(ts_ns=ts_ns, label=a.label, words=a.words, status=a.status, seen_ns=a.seen_ns)
            return self._anchors
        self._anchors = _Anchors(ts_ns=ts_ns, label=label, words=tuple(words), status=status, seen_ns=ts_ns)
        return self._anchors

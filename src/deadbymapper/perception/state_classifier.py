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

Aspect ratio: the classifier configures itself from the first frame's size. At 16:9 it reads exactly
as before. At any other aspect ratio it holds the candidate HUD layouts (capture/regions.py) and a
:class:`~.hud_layout.LayoutArbiter`: while the layout is undecided (and on the periodic audit) the
loading bar and the perk diamonds are evaluated under EVERY candidate - a frame counts as loading /
in-match if any candidate reads - and the text anchors OCR the union of the candidate boxes, then
attribute a word found there to the candidates whose own box holds it. NOT verified on a real frame of
another aspect ratio (none recorded yet).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from ..capture.regions import (
    CalibrationStore,
    HudLayout,
    Region,
    candidate_layouts,
    load_regions,
    union_region,
)
from ..core.events import ScreenObserved
from .hud_layout import LayoutArbiter
from .screen_features import (
    FrameFeatures,
    analysis_gray,
    cheap_features,
    loading_bar_score,
    offering_backdrop,
    perk_cluster_score,
)
from .screen_text import NAME_REGIONS, TextSpotter, UiStrings, load_ui_strings

# (frame width, frame height) -> (the per-PC calibration store for this client, the client size)
StoreFactory = Callable[[int, int], tuple[CalibrationStore | None, tuple[int, int] | None]]
TEXT_REGIONS = ("match_result", "tally_buttons", "menu_button", "menu_back")
_NO_UNION: dict[str, Region] = {}

PERKS_IN_MATCH = 0.35  # reference session: max 0.22 outside trials, min 0.42 on the HUD (mean 0.70)
# Layout votes from the perks: a candidate reads only if it is also within this of the best candidate on
# the same frame (synthetic 16:10 scenes: the right model 0.94, a neighbouring one up to 0.36).
PERK_VOTE_MARGIN = 0.2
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
    layout: str = ""  # HUD layout model the frame was read with ("" before the first frame)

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
        store_factory: StoreFactory | None = None,
    ) -> None:
        self.base = dict(regions or load_regions())
        self.regions = {k: v.scaled(hud_scale) for k, v in self.base.items()}
        self.spotter = spotter or TextSpotter()
        self.strings = strings or load_ui_strings("en")
        self.hud_scale = hud_scale
        self.ocr_period_ns = int(ocr_period_s * 1e9)
        self.anchor_ttl_ns = int(anchor_ttl_s * 1e9)
        self.store_factory = store_factory
        self._anchors = _Anchors()
        # aspect-ratio handling (configured from the first frame; see the module docstring)
        self.layout = HudLayout.for_aspect("stretch", 16 / 9, hud_scale)
        self.arbiter: LayoutArbiter | None = None
        self.layout_version = 0  # bumped whenever ``layout`` / ``regions`` / ``union_regions`` change
        self.union_regions: dict[str, Region] = _NO_UNION  # empty unless undecided at another aspect ratio
        self._shape: tuple[int, int] | None = None
        self._cand_regions: dict[str, dict[str, Region]] = {}
        self._layouts: dict[str, HudLayout] = {}
        self._union_all: dict[str, Region] = {}
        self._seen_changes = -1

    # ------------------------------------------------------------------ layout
    def configure(self, width: int, height: int) -> None:
        """(Re)build the candidate layouts for frames of this size (called on the first frame and
        whenever the size changes)."""
        store, client = self.store_factory(width, height) if self.store_factory is not None else (None, None)
        calibrated = store.regions() if store is not None else {}
        base = {**self.base, **calibrated}
        # the pixels decide the aspect; the client size only names the calibration file
        cands = candidate_layouts(width, height, self.hud_scale)
        self.arbiter = LayoutArbiter(cands, store=store, client_size=client)
        self._layouts = {c.model: c for c in cands}
        self._cand_regions = {c.model: c.regions(base) for c in cands}
        self._union_all = (
            {k: union_region([self._cand_regions[c.model][k] for c in cands]) for k in base} if len(cands) > 1 else {}
        )
        self._shape = (height, width)
        self._seen_changes = -1
        self._sync_layout(force=True)

    def _sync_layout(self, *, force: bool = False) -> None:
        a = self.arbiter
        if a is None or (not force and a.changes == self._seen_changes):
            return
        self._seen_changes = a.changes
        lay = a.layout
        union = _NO_UNION if a.decided is not None or not self._union_all else self._union_all
        if force or lay is not self.layout or union is not self.union_regions:
            self.layout = lay
            self.regions = self._cand_regions[lay.model]
            self.union_regions = union
            self.layout_version += 1
        # OCR never reads a place where a player's name may be: the name column of the decided layout,
        # or of EVERY candidate while the layout is open (review 8b)
        models = [lay.model] if union is _NO_UNION else list(self._cand_regions)
        self.spotter.forbid(
            tuple(self._cand_regions[m][n] for m in models for n in NAME_REGIONS if n in self._cand_regions[m])
        )

    @property
    def layout_decided(self) -> bool:
        return self.arbiter is not None and self.arbiter.decided is not None

    def layout_status(self) -> str:
        return self.arbiter.status() if self.arbiter is not None else ""

    # ------------------------------------------------------------------ public
    def classify(self, image_bgr: np.ndarray, ts_ns: int) -> ScreenObserved:
        return self.read(image_bgr, ts_ns).to_event()

    @property
    def last_result_status(self) -> str:
        """'dead' / 'escaped' when the last anchor pass saw the match-result line."""
        return self._anchors.status

    def read(self, image_bgr: np.ndarray, ts_ns: int, *, gray: np.ndarray | None = None) -> ScreenReading:
        h, w = image_bgr.shape[:2]
        if self._shape != (h, w):
            self.configure(w, h)
        assert self.arbiter is not None
        every = self.arbiter.evaluate_all(ts_ns)  # undecided at another aspect ratio, or an audit frame
        if every:
            self.arbiter.audited(ts_ns)
        r = self._read(image_bgr, ts_ns, gray, every)
        self._sync_layout()
        return replace(r, layout=self.layout.model)

    def _read(self, image_bgr: np.ndarray, ts_ns: int, gray: np.ndarray | None, every: bool) -> ScreenReading:
        a = self.arbiter
        assert a is not None
        g = gray if gray is not None else analysis_gray(image_bgr)
        f = cheap_features(g, self.regions, with_smooth=False)
        if every and f.dark >= LOADING_DARK:
            scores = {self.layout.model: f.loading_bar}
            for m, regs in self._cand_regions.items():
                if m not in scores:
                    scores[m] = loading_bar_score(g, regs["loading_bar"])
            a.observe(ts_ns, "loading", [m for m, v in scores.items() if v >= LOADING_BAR])
            f = replace(f, loading_bar=max(scores.values()))
        if f.loading_bar >= LOADING_BAR and f.dark >= LOADING_DARK:
            self._anchors = _Anchors()
            return ScreenReading(ts_ns, "loading", 0.9, f, reason="loading bar")
        if f.letterbox >= 1.0:
            self._anchors = _Anchors()
            return ScreenReading(ts_ns, "intro", 0.9, f, reason="letterbox")
        if f.dark < FADE_DARK:
            if every:
                pscores = {m: perk_cluster_score(image_bgr, lay) for m, lay in self._layouts.items()}
                perks = max(pscores.values())
                a.observe(
                    ts_ns,
                    "perks",
                    [m for m, v in pscores.items() if v >= PERKS_IN_MATCH and v >= perks - PERK_VOTE_MARGIN],
                )
            else:
                perks = perk_cluster_score(image_bgr, self.layout)
            f = FrameFeatures(f.dark, f.letterbox, f.loading_bar, f.mean, f.smooth_bands, perks)
            if perks >= PERKS_IN_MATCH:
                self._anchors = _Anchors()
                conf = 0.6 + 0.4 * min(1.0, (perks - PERKS_IN_MATCH) / 0.25)
                return ScreenReading(ts_ns, "in_match", round(conf, 3), f, reason="perk diamonds")
        if offering_backdrop(g, f.dark, f.mean):
            return ScreenReading(ts_ns, "loading", 0.7, f, reason="offering reveal backdrop")
        if f.dark >= FADE_DARK:
            return ScreenReading(ts_ns, "unknown", 0.0, f, reason="fade")
        an = self._text_anchors(image_bgr, ts_ns)
        if an.label != "unknown":
            return ScreenReading(ts_ns, an.label, 0.85, f, an.words, reason="text: " + " ".join(an.words))
        return ScreenReading(ts_ns, "unknown", 0.0, f, an.words, reason="no anchor")

    # ------------------------------------------------------------------ text anchors
    def _text_anchors(self, image_bgr: np.ndarray, ts_ns: int) -> _Anchors:
        a = self._anchors
        if ts_ns - a.ts_ns < self.ocr_period_ns:
            return a
        if not self.spotter.available:
            return _Anchors(ts_ns=ts_ns)
        words: list[str] = []
        label, status = "unknown", ""
        # Undecided layout at another aspect ratio: read the union of the candidates' boxes (the word is
        # found whichever model is right), then attribute it (one region per pass, see _attribute).
        regions = self.union_regions or self.regions
        attributed = False
        # match_result first: the outcome word is only on screen for ~3 s and must not be skipped
        for region in TEXT_REGIONS:
            r = regions.get(region)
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
            if found and self.union_regions and not attributed:
                attributed = True
                self._attribute(image_bgr, ts_ns, region, found)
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

    def _attribute(self, image_bgr: np.ndarray, ts_ns: int, region: str, found: tuple[str, ...]) -> None:
        """A word read in the union box: which candidates' own box holds it? (at most one OCR call per
        candidate, once per anchor pass, only while the layout is undecided)"""
        assert self.arbiter is not None
        want = RESULT_HEADING if region == "match_result" else found[0]
        vocab = self.strings.screen_vocab(region)
        hits = [
            m for m, regs in self._cand_regions.items() if want in self.spotter.phrases(image_bgr, regs[region], vocab)
        ]
        self.arbiter.observe(ts_ns, "text", hits)

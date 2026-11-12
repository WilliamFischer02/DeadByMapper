"""Live perception on SYNTHETIC frames (drawn in code - no game art, no recordings in the repo).

The geometry (perk slots, portrait slots, regions) is the one measured on the user's own recording;
these tests pin the detectors' logic. Real-frame numbers live in docs/MAP_DETECTION.md.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from deadbymapper.capture.base import FrameMailbox
from deadbymapper.capture.frame import Frame
from deadbymapper.capture.regions import load_regions
from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock, MonotonicClock
from deadbymapper.core.events import (
    GenCounterObserved,
    InteractionKind,
    InteractionObserved,
    MapCandidate,
    MapIdentified,
    MatchState,
    MatchStateChanged,
    PlayerStatus,
    PlayerStatusObserved,
    ScreenObserved,
    TerrorRadiusObserved,
    TrialCue,
    TrialCueObserved,
    TrSource,
    to_record,
)
from deadbymapper.perception.digits import DigitRead, GlyphDigitReader, glyph_mask, mask_iou
from deadbymapper.perception.heart import VisualHeartReader, beat_rate_bpm
from deadbymapper.perception.hud_reader import SLOT_X, SLOT_YS, GenCounterReader, PortraitTracker, classify_slot
from deadbymapper.perception.map_identifier import MapIdentifier
from deadbymapper.perception.map_title import MapTitleReader
from deadbymapper.perception.ocr import OcrResult
from deadbymapper.perception.pipeline import PerceptionPipeline
from deadbymapper.perception.screen_features import (
    PERK_CENTRES,
    PERK_HALF_DIAG_H,
    analysis_gray,
    cheap_features,
    letterbox_score,
    perk_cluster_score,
)
from deadbymapper.perception.screen_text import TextSpotter, find_phrases, load_ui_strings
from deadbymapper.perception.service import PerceptionService
from deadbymapper.perception.state_classifier import ScreenClassifier
from deadbymapper.perception.state_machine import MatchStateMachine

cv2 = pytest.importorskip("cv2")

W, H = 1280, 720
AZAROV = "autohaven_wreckers.azarovs_resting_place"
S = 1_000_000_000

# marker colours (BGR) the fake OCR "reads" - stand-ins for text, drawn into the calibrated regions
MARK_PLAY = (255, 0, 255)
MARK_CONTINUE = (255, 255, 0)
MARK_TITLE = (0, 255, 255)
MARK_REPAIR = (0, 255, 0)
MARK_RESULT = (255, 0, 0)


class MarkerOcr:
    """Fake OCR: returns the text whose marker colour covers >= 20 % of the crop; a black-on-white
    'LEFT <glyph>' context line (digit reader) reads as ``digit_text``."""

    name = "fake"

    def __init__(self, texts: dict[tuple[int, int, int], list[str]] | None = None, digit_text: str = "LEFT 5"):
        self.texts = texts or {
            MARK_PLAY: ["PLAY"],
            MARK_CONTINUE: ["SPECTATE", "CONTINUE"],
            MARK_TITLE: ["AZAROV'S RESTING PLACE", "AUTOHAVEN WRECKERS"],
            MARK_REPAIR: ["REPAIR"],
            MARK_RESULT: ["MATCH RESULT", "SACRIFICED"],
        }
        self.digit_text = digit_text
        self.calls = 0

    def read(self, image_bgr: np.ndarray) -> list[OcrResult]:
        self.calls += 1
        for colour, lines in self.texts.items():
            near = np.abs(image_bgr.astype(np.int16) - np.array(colour, np.int16)).max(axis=2) < 60
            if np.mean(near) >= 0.2:  # tolerant: markers survive video compression in the learner test
                return [OcrResult(t, 1.0) for t in lines]
        g = image_bgr.mean(axis=2)
        if g.mean() > 200 and image_bgr.shape[1] > 3 * image_bgr.shape[0]:
            return [OcrResult(self.digit_text, 1.0)]
        return []


# --------------------------------------------------------------------------- synthetic frames
def _noise(seed: int = 0, lo: int = 25, hi: int = 90) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(lo, hi, (H // 8, W // 8, 3), dtype=np.uint8)
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_NEAREST)


def _fill_region(img: np.ndarray, name: str, colour) -> None:
    r = load_regions()[name]
    x, y, w, h = r.to_pixels(W, H)
    img[y : y + h, x : x + w] = colour


def _perks(img: np.ndarray) -> None:
    half = round(PERK_HALF_DIAG_H * H)
    for fx, fy in PERK_CENTRES:
        cx, cy = round(fx * W), round(fy * H)
        for r, colour in ((half + 9, (8, 8, 8)), (half, (150, 60, 140))):
            pts = np.array([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], np.int32)
            cv2.fillPoly(img, [pts], colour)
        cv2.line(img, (cx - 10, cy), (cx + 10, cy), (240, 240, 240), 3)  # an "icon"


def _portrait(img: np.ndarray, slot: int, state: str) -> None:
    cx, cy = round(SLOT_X * W), round(SLOT_YS[slot] * H)
    cv2.circle(img, (cx, cy), 26, (20, 20, 20), -1)
    if state in ("healthy", "injured"):
        cv2.circle(img, (cx, cy), 18, (120, 160, 210), -1)  # skin tone
        if state == "injured":
            for d in (-6, 0, 6):
                cv2.line(img, (cx - 12 + d, cy + 12), (cx + 8 + d, cy - 12), (0, 0, 230), 2)
    elif state == "downed":
        cv2.rectangle(img, (cx - 14, cy - 3), (cx + 14, cy + 4), (230, 230, 230), -1)
    elif state == "hooked":
        cv2.line(img, (cx, cy - 14), (cx, cy + 9), (230, 230, 230), 2)
        cv2.ellipse(img, (cx - 5, cy + 9), (5, 4), 0, 0, 180, (230, 230, 230), 1)
    elif state == "carried":
        cv2.circle(img, (cx, cy), 8, (230, 230, 230), -1)
    elif state == "dead":
        cv2.circle(img, (cx, cy), 9, (230, 230, 230), -1)
        cv2.circle(img, (cx - 3, cy - 2), 2, (20, 20, 20), -1)
        cv2.circle(img, (cx + 3, cy - 2), 2, (20, 20, 20), -1)


def _gen_digit(img: np.ndarray, digit: int) -> None:
    r = load_regions()["gen_counter"]
    x, y, w, h = r.to_pixels(W, H)
    img[y - 4 : y + h + 4, x - 4 : x + w + 4] = 30
    cv2.putText(img, str(digit), (x + 3, y + h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (170, 170, 170), 2, cv2.LINE_AA)


def hud_frame(seed: int = 0, *, digit: int = 5, own: str = "healthy", label=None, heart: float = 0.0) -> np.ndarray:
    img = _noise(seed)
    _perks(img)
    _gen_digit(img, digit)
    _portrait(img, 0, own)
    for s in (1, 2, 3):
        _portrait(img, s, "healthy")
    if label is not None:
        _fill_region(img, "progress_label", label)
    if heart > 0:
        cv2.ellipse(img, (640, 420), (round(14 * heart), round(17 * heart)), 0, 0, 360, (40, 40, 255), -1)
    return img


def menu_frame(seed: int = 0) -> np.ndarray:
    img = _noise(seed, 40, 120)
    _fill_region(img, "menu_button", MARK_PLAY)
    return img


def loading_frame() -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    r = load_regions()["loading_bar"]
    x, y, w, h = r.to_pixels(W, H)
    img[y + h // 2 - 3 : y + h // 2 + 3, x + 10 : x + w - 10] = 110
    cv2.putText(img, "|||", (600, 300), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 8)
    return img


def intro_frame(seed: int = 0) -> np.ndarray:
    img = _noise(seed, 40, 110)
    img[:40] = 0
    img[680:] = 0
    _fill_region(img, "intro_map_title", MARK_TITLE)
    return img


def offering_frame() -> np.ndarray:
    yy = np.linspace(30, 45, H, dtype=np.float32)[:, None]
    img = np.repeat(np.repeat(yy, W, axis=1)[:, :, None], 3, axis=2).astype(np.uint8)
    for k in range(3):  # three hexagon-ish badges in the centre band
        cv2.circle(img, (520 + 120 * k, 360), 45, (150, 150, 150), -1)
    return img


def tally_frame(seed: int = 0, *, result: bool = False) -> np.ndarray:
    img = _noise(seed, 30, 100)
    _fill_region(img, "tally_buttons", MARK_CONTINUE)
    if result:
        _fill_region(img, "match_result", MARK_RESULT)
    return img


# --------------------------------------------------------------------------- features
def test_perk_diamonds_separate_the_trial_hud_from_everything_else():
    assert perk_cluster_score(hud_frame()) > 0.6
    assert perk_cluster_score(_noise(3)) < 0.3
    assert perk_cluster_score(menu_frame()) < 0.3
    moved = np.roll(hud_frame(), -200, axis=1)  # diamonds somewhere else (e.g. a menu loadout)
    assert perk_cluster_score(moved) < 0.3
    # colour-free: a different rarity colour scores the same
    other = hud_frame()
    other[np.all(other == (150, 60, 140), axis=2)] = (40, 160, 60)
    assert perk_cluster_score(other) > 0.6


def test_cheap_features_find_loading_intro_and_offering():
    regs = load_regions()
    assert cheap_features(analysis_gray(loading_frame()), regs).loading_bar > 0.75
    assert cheap_features(analysis_gray(intro_frame()), regs).letterbox == 1.0
    assert cheap_features(analysis_gray(offering_frame()), regs).smooth_bands
    f = cheap_features(analysis_gray(hud_frame()), regs)
    assert f.letterbox == 0.0 and f.loading_bar < 0.5 and not f.smooth_bands


def _blocks(rows: int, lo: int, hi: int, seed: int, *, lit_share: float = 1.0) -> np.ndarray:
    """``rows`` x W grey picture of 8x8 blocks in [lo, hi); with ``lit_share`` < 1 the other blocks are 3."""
    rng = np.random.default_rng(seed)
    small = rng.integers(lo, hi, (rows // 8, W // 8)).astype(np.uint8)
    small[rng.random(small.shape) >= lit_share] = 3
    return cv2.resize(small, (W, rows), interpolation=cv2.INTER_NEAREST)


def dark_intro_frame(seed: int = 0) -> np.ndarray:
    """Night-map intro (Trickster's Delusion, 2026-11-10): black bars, a mostly near-black sky under the top
    bar (about a third of it just above the black level), a dim ground above the bottom bar."""
    g = np.zeros((H, W), np.uint8)
    g[40:240] = _blocks(200, 10, 16, seed, lit_share=0.35)  # dark sky
    g[240:480] = _blocks(240, 25, 60, seed + 1)  # the lit middle (character, buildings)
    g[480:680] = _blocks(200, 12, 30, seed + 2)  # dim ground
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def test_letterbox_finds_the_intro_of_a_dark_map():
    gray = analysis_gray(dark_intro_frame())
    h = gray.shape[0]
    # the case the old brightness test missed: most of the picture next to the bars is below 20
    edge = np.concatenate([gray[int(0.07 * h) : int(0.10 * h)], gray[int(0.90 * h) : int(0.93 * h)]])
    assert np.mean(edge > 20) < 0.5
    assert letterbox_score(gray) == 1.0
    clf = ScreenClassifier(spotter=TextSpotter(MarkerOcr()))
    assert clf.read(dark_intro_frame(1), S).label == "intro"


def _grey_bands_frame() -> np.ndarray:
    """The settings menu: a dark scene whose top and bottom fade to dark grey (2-7), never to black."""
    img = intro_frame(2)
    img[:40] = 6
    img[680:] = 5
    img[40:80] = 12
    img[640:680] = 10
    return img


def _window_on_black() -> np.ndarray:
    """A lit window centred on a black frame (a browser overlay, a logo on a fade): black edges."""
    img = np.zeros((H, W, 3), np.uint8)
    img[110:610, 240:1040] = _noise(4, 40, 110)[110:610, 240:1040]
    return img


@pytest.mark.parametrize(
    "make",
    [
        lambda: np.full((H, W, 3), 12, np.uint8),  # uniformly dark
        lambda: np.full((H, W, 3), 30, np.uint8),  # uniformly dim: no bars at all
        lambda: cv2.circle(np.zeros((H, W, 3), np.uint8), (640, 360), 60, (240, 240, 240), -1),  # small logo
        loading_frame,  # black with a thin bar
        _grey_bands_frame,  # dark grey bands instead of black bars
        _window_on_black,
        hud_frame,
        menu_frame,
        tally_frame,
    ],
    ids=["dark", "dim", "logo", "loading", "grey-bands", "window", "hud", "menu", "tally"],
)
def test_letterbox_rejects_screens_that_are_not_the_intro(make):
    img = make()
    assert letterbox_score(analysis_gray(img)) == 0.0
    clf = ScreenClassifier(spotter=TextSpotter(MarkerOcr()))
    assert clf.read(img, S).label != "intro"


def test_screen_classifier_cascade():
    clf = ScreenClassifier(spotter=TextSpotter(MarkerOcr()))
    assert clf.read(loading_frame(), 1).label == "loading"
    assert clf.read(intro_frame(), 2 * S).label == "intro"
    r = clf.read(hud_frame(), 3 * S)
    assert r.label == "in_match" and r.confidence >= 0.6
    assert clf.read(offering_frame(), 4 * S).label == "loading"
    assert clf.read(np.zeros((H, W, 3), np.uint8), 5 * S).label == "unknown"  # fade to black
    assert clf.read(menu_frame(), 6 * S).label == "menu"
    assert clf.read(tally_frame(), 8 * S).label == "tally"
    ev = clf.classify(intro_frame(), 9 * S)
    assert ev.screen == "in_match_survivor" and ev.confidence < 0.9  # intro counts as in-match, lower conf


def test_screen_classifier_without_ocr_never_claims_a_menu_or_a_trial_from_text():
    clf = ScreenClassifier(spotter=TextSpotter(None))
    assert clf.read(menu_frame(), 1).label == "unknown"
    assert clf.read(tally_frame(), 2 * S).label == "unknown"
    assert clf.read(hud_frame(), 3 * S).label == "in_match"


def test_text_anchors_are_rate_limited():
    ocr = MarkerOcr()
    clf = ScreenClassifier(spotter=TextSpotter(ocr), ocr_period_s=1.0)
    for i in range(10):  # 10 frames within 0.9 s -> one OCR pass
        clf.read(menu_frame(), i * S // 10)
    first = ocr.calls
    assert 1 <= first <= 4
    clf.read(menu_frame(), 2 * S)
    assert ocr.calls > first


# --------------------------------------------------------------------------- privacy-safe text
def test_text_spotter_returns_only_whitelisted_phrases_and_refuses_name_regions():
    regs = load_regions()

    class NameOcr:
        name = "fake"

        def read(self, image):
            return [OcrResult("BEING HEALED BY SomePlayer123", 1.0)]

    sp = TextSpotter(NameOcr())
    vocab = load_ui_strings().progress_vocab
    found = sp.phrases(np.zeros((H, W, 3), np.uint8), regs["progress_label"], vocab)
    assert found == ("BEING HEALED",)
    assert not any("PLAYER" in f for f in found)
    with pytest.raises(PermissionError):
        sp.phrases(np.zeros((H, W, 3), np.uint8), regs["survivor_names"], vocab)
    with pytest.raises(PermissionError):
        sp.lines(np.zeros((H, W, 3), np.uint8), regs["progress_label"])
    assert regs["survivor_names"].never_ocr and regs["own_name_plate"].never_ocr


def test_phrase_matching_tolerates_one_ocr_slip_only_on_long_words():
    vocab = load_ui_strings().progress_vocab
    assert find_phrases(["REPAI"], vocab) == ("REPAIR",)
    assert find_phrases(["EPAIR"], vocab) == ("REPAIR",)
    assert find_phrases(["HEALED BY X"], vocab) == ()  # HEAL is short: exact word only
    assert find_phrases(["YEAL"], vocab) == ()
    assert find_phrases(["[M1] SEAL PORTAL"], vocab) == ("SEAL PORTAL",)


def test_ui_strings_hold_only_verified_entries(tmp_path):
    path = Path(__file__).resolve().parent.parent / "data/game/prompts.en.json"
    raw = json.loads(path.read_text("utf-8"))
    st = load_ui_strings()
    assert "REPAIR" in st.interactions and "HIDE" in st.prompts and "WIGGLE" in st.status_cues
    assert st.screen["ESCAPED"][2] == "escaped" and st.interactions["CLEANSE TOTEM"] == "totem"
    # every entry carries the frame it was read on; an unverified one never reaches the readers
    for e in raw["entries"] + raw["status_cues"] + raw["screen_text"]:
        assert not e["verified"] or e.get("verified_on"), e
    raw["screen_text"].append({"text": "NOT SEEN", "region": "match_result", "screen": "tally", "verified": False})
    raw["entries"].append({"keyword": "UNSEEN", "kind": "chest", "where": "progress", "verified": False})
    p = tmp_path / "prompts.en.json"
    p.write_text(json.dumps(raw), "utf-8")
    st2 = load_ui_strings(path=p)
    assert "NOT SEEN" not in st2.screen and "UNSEEN" not in st2.interactions


# --------------------------------------------------------------------------- digits + counter
def _digit_crop(d: int, bg: int = 30, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((40, 34, 3), bg, np.uint8) + rng.integers(0, 6, (40, 34, 3), dtype=np.uint8)
    cv2.putText(img, str(d), (6, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (170, 170, 170), 2, cv2.LINE_AA)
    return img


def test_glyph_masks_tell_digits_apart_and_reject_clutter():
    m5, m3, m5b = glyph_mask(_digit_crop(5)), glyph_mask(_digit_crop(3)), glyph_mask(_digit_crop(5, seed=1))
    assert m5 is not None and m3 is not None and m5b is not None
    assert mask_iou(m5, m5b) > 0.8 and mask_iou(m5, m3) < 0.8
    clutter = np.random.default_rng(1).integers(0, 255, (40, 34, 3), dtype=np.uint8)
    assert glyph_mask(clutter) is None
    assert glyph_mask(np.full((40, 34, 3), 200, np.uint8)) is None


def test_digit_reader_learns_glyphs_after_two_agreeing_ocr_reads():
    ocr = MarkerOcr(digit_text="LEFT 5")
    rd = GlyphDigitReader(ocr)
    assert rd.read(_digit_crop(5)) == DigitRead(5, 0.75, "ocr")
    assert rd.read(_digit_crop(5, seed=2)).source == "ocr"  # second agreeing OCR read -> cached
    calls = ocr.calls
    r = rd.read(_digit_crop(5, seed=3))
    assert r.value == 5 and r.source == "cache" and ocr.calls == calls
    assert len(rd.templates) == 1


class _ScriptedDigits:
    def __init__(self, values):
        self.values = list(values)

    def read(self, crop):
        v = self.values.pop(0)
        return DigitRead(v, 0.9 if v is not None else 0.0, "cache" if v is not None else "none")


def test_gen_counter_is_debounced_monotonic_and_announces_powered_gates():
    reg = load_regions()["gen_counter"]
    gc = GenCounterReader(reg, _ScriptedDigits([5, None, 5, 6, 6, 6, 4, 4, 1, 1, 1, 0, 0, 0]))  # type: ignore[arg-type]
    img = np.zeros((H, W, 3), np.uint8)
    out = []
    for i in range(14):
        out += gc.update(img, i * S // 2)
    counts = [e.remaining for e in out if isinstance(e, GenCounterObserved)]
    assert counts == [5, 1, 0]  # 6 never accepted (gens do not come back), the 4s were a 2-read blip
    cues = [e for e in out if isinstance(e, TrialCueObserved)]
    assert len(cues) == 1 and cues[0].cue == TrialCue.EXIT_GATES_POWERED and cues[0].source == "hud"


# --------------------------------------------------------------------------- portraits
@pytest.mark.parametrize("state", ["healthy", "injured", "downed", "hooked", "carried", "dead"])
def test_portrait_slot_states(state):
    img = _noise(4)
    _portrait(img, 0, state)
    from deadbymapper.perception.hud_reader import slot_crop

    assert classify_slot(slot_crop(img, 0)).state == state


def test_portrait_tracker_follows_own_status_and_teammate_deaths():
    pt = PortraitTracker(agree=3)
    seq = ["healthy"] * 3 + ["downed"] * 3 + ["carried"] * 3 + ["hooked"] * 3 + ["injured"] * 3
    out = []
    for i, st in enumerate(seq):
        img = _noise(5)
        _portrait(img, 0, st)
        # a teammate is hooked only after a carry (a hook straight from a face is a misread)
        _portrait(img, 1, "dead" if i >= 12 else "hooked" if i >= 6 else "carried" if i >= 3 else "healthy")
        _portrait(img, 2, "healthy")
        _portrait(img, 3, "healthy")
        out += pt.update(img, i * S)
    own = [e.status for e in out if isinstance(e, PlayerStatusObserved)]
    assert own == [
        PlayerStatus.HEALTHY,
        PlayerStatus.DOWNED,
        PlayerStatus.CARRIED,
        PlayerStatus.HOOKED,
        PlayerStatus.INJURED,
    ]
    assert pt.hooks == 1
    cues = [e.cue for e in out if isinstance(e, TrialCueObserved)]
    assert cues == [TrialCue.SURVIVOR_HOOKED, TrialCue.SURVIVOR_SACRIFICED]


# --------------------------------------------------------------------------- heart
def test_beat_rate_from_a_pulsing_area_series():
    t = np.arange(0, 6.0, 1 / 15.0)
    area = 300 + 80 * np.maximum(0, np.sin(2 * np.pi * 1.5 * t)) ** 3
    bpm = beat_rate_bpm((t * 1e9).astype(np.float64), area)
    assert bpm is not None and abs(bpm - 90.0) < 5.0
    assert beat_rate_bpm((t * 1e9).astype(np.float64), np.full_like(t, 300.0)) is None


def test_visual_heart_reader_presence_and_bpm():
    rd = VisualHeartReader(load_regions()["heart_search"])
    out = []
    for k in range(int(7 * 15)):
        ts = int(k * S / 15)
        scale = 1.0 + 0.3 * max(0.0, np.sin(2 * np.pi * 1.5 * k / 15)) ** 3
        _smp, ev = rd.update(hud_frame(heart=scale), ts)
        out += ev
    assert out and all(isinstance(e, TerrorRadiusObserved) and e.source == TrSource.VISUAL_HEART for e in out)
    assert out[0].tier == 1 and out[0].confidence < 0.5  # presence-only tier, low confidence
    bpms = [e.bpm for e in out if e.bpm]
    assert bpms and abs(bpms[-1] - 90.0) < 8.0
    for k in range(30):
        _smp, ev = rd.update(hud_frame(), int((7 + k / 15) * S))
        out += ev
    assert out[-1].tier == 0 and out[-1].bpm is None


# --------------------------------------------------------------------------- map title
def test_map_title_reader_uses_the_realm_line_as_a_check(registry):
    reg = load_regions()["intro_map_title"]
    ok = MapTitleReader(reg, TextSpotter(MarkerOcr()), registry)
    cands = ok.update(intro_frame(), 1)
    assert cands and cands[0].map_id == AZAROV and cands[0].confidence > 0.95
    wrong = MapTitleReader(
        reg, TextSpotter(MarkerOcr({MARK_TITLE: ["AZAROV'S RESTING PLACE", "COLDWIND FARM"]})), registry
    )
    assert wrong.update(intro_frame(), 1) == []
    assert wrong.update(intro_frame(), 2) == []  # rate-limited, and still rejected later
    assert wrong.reads and wrong.reads[0].map_id is None


def test_a_title_is_the_whole_line_and_what_was_read_is_never_kept(registry):
    """Review 6b: the corner the title reader looks at is the chat on lobby and tally screens. Should a
    frame there ever be taken for the intro, a chat line that happens to contain a map name is never
    stored and cannot identify a map on one read - and a real title is stored as the registry spells
    it, not as it was read."""
    reg = load_regions()["intro_map_title"]

    def reader(*lines: str) -> MapTitleReader:
        return MapTitleReader(reg, TextSpotter(MarkerOcr({MARK_TITLE: list(lines)})), registry)

    for chat in (
        "xXSomePlayerXx: coal tower again",
        "gg wp ironworks of misery",
        "FATHER",
        "lol azarovs resting place",
    ):
        rd = reader(chat)
        cands = rd.update(intro_frame(), 1)
        # never enough to be believed on one read (a short prefix before a whole map name still scores
        # about 0.86: it would take two such lines on two frames taken for the intro)
        assert all(c.confidence < 0.97 for c in cands), chat
        assert all(c.raw_text != chat for c in cands)
        assert rd.reads and rd.reads[0].title != chat and rd.reads[0].realm == ""

    rd = reader("AZAR0V'S RESTING PEACE", "AUTOHAVEN WRECKER5")  # a real title, read with errors
    (cand,) = rd.update(intro_frame(), 1)
    assert cand.map_id == AZAROV and cand.confidence >= 0.9
    assert cand.raw_text == "Azarov's Resting Place"  # the map's own name, not the OCR line
    assert rd.reads[0].title == "Azarov's Resting Place" and rd.reads[0].realm == registry.get(AZAROV).realm

    whole = {m.map_id: m.score for m in registry.match_title("FATHER")}
    inside = {m.map_id: m.score for m in registry.match_text("FATHER")}
    chapel = "crotus_prenn_asylum.father_campbells_chapel"
    assert inside[chapel] >= 97 and whole.get(chapel, 0.0) < 60  # one word of a fading title is not the title


def test_weak_title_reads_do_not_stop_the_reader_before_the_title_is_there(registry):
    """Seen live on Gas Heaven (2026-11-11): the realm line and then the map name fade in. Reads the
    identifier does not believe (below 0.85) were counted as "agreeing reads"; after three of them the
    pipeline stopped reading, a second before the title was complete - no map for the trial."""
    gas = "autohaven_wreckers.gas_heaven"

    class FadingTitle(MarkerOcr):
        def __init__(self) -> None:
            super().__init__({MARK_TITLE: ["GAS HE"]})
            self.title_reads = 0

        def read(self, image_bgr: np.ndarray) -> list[OcrResult]:
            got = super().read(image_bgr)
            if got and got[0].text == "GAS HE":
                self.title_reads += 1
                if self.title_reads > 5:  # the title is complete from the sixth look on
                    return [OcrResult("GAS HEAVEN", 1.0), OcrResult("AUTOHAVEN WRECKERS", 1.0)]
            return got

    pipe = PerceptionPipeline(registry, FadingTitle(), flow_enabled=False, heart_enabled=False)
    cands: list[MapCandidate] = []
    for k in range(40):  # four seconds of intro at the live rate
        cands += [e for e in pipe.process(intro_frame(k % 3), int(k * S / 10)).events if isinstance(e, MapCandidate)]
    weak = [c for c in cands if c.confidence < 0.85]
    good = [c for c in cands if c.confidence >= 0.97]
    assert len(weak) >= 4 and all(c.map_id == gas for c in weak)  # a fragment: the right map, not believable
    assert len(good) == 3 and all(c.map_id == gas and c.raw_text == "Gas Heaven" for c in good)
    assert cands.index(good[0]) > cands.index(weak[-1])


def _vignette_frame(share: float) -> np.ndarray:
    """An intro-like frame whose bars are not black everywhere: ``share`` of each bar (8x8 blocks, spread
    evenly) is dark grey (6), the rest is 3 - as at the edge of the settings menu's vignette (measured
    there: 13.7 % and more of the bar pixels above 4)."""
    img = intro_frame(3)
    for rows in (slice(0, 40), slice(680, H)):
        small = np.full((5, W // 8), 3, np.uint8)
        n = round(share * small.size)
        if n:
            small.flat[np.linspace(0, small.size - 1, n).astype(int)] = 6
        img[rows] = cv2.cvtColor(cv2.resize(small, (W, 40), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    return img


def test_letterbox_bars_must_be_black_not_dark():
    assert letterbox_score(analysis_gray(_vignette_frame(0.0))) == 1.0  # bars at 3: black enough
    assert letterbox_score(analysis_gray(_vignette_frame(0.005))) == 1.0  # video ringing: a few stray blocks
    for share in (0.04, 0.14):  # above the 1 % limit, down to the nearest screen ever measured
        assert letterbox_score(analysis_gray(_vignette_frame(share))) == 0.0, share


def test_letterbox_needs_a_picture_right_at_both_bars():
    def frame(top_lit: float, bottom_lit: float) -> np.ndarray:
        g = np.zeros((H, W), np.uint8)
        g[40:240] = _blocks(200, 10, 16, 1, lit_share=top_lit)
        g[240:480] = _blocks(240, 25, 60, 2)
        g[480:680] = _blocks(200, 12, 30, 3, lit_share=bottom_lit)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    assert letterbox_score(analysis_gray(frame(0.30, 1.0))) == 1.0
    assert letterbox_score(analysis_gray(frame(0.05, 1.0))) == 0.0  # nothing under the top bar: a window on black
    assert letterbox_score(analysis_gray(frame(1.0, 0.05))) == 0.0  # ... or above the bottom bar


# --------------------------------------------------------------------------- pipeline end to end
def _trial_script():
    frames = []
    t = 0.0

    def add(img_fn, secs, step=0.1):
        nonlocal t
        for _ in range(int(secs / step)):
            frames.append((int(t * S), img_fn()))
            t += step

    add(menu_frame, 3.0)
    add(loading_frame, 2.0)
    add(intro_frame, 2.0)
    add(hud_frame, 3.0)
    add(lambda: hud_frame(label=MARK_REPAIR), 3.0)
    add(hud_frame, 3.0)
    add(lambda: tally_frame(result=True), 3.0)
    add(menu_frame, 2.0)
    return frames


def test_pipeline_drives_the_state_machine_and_map_identifier(registry):
    bus = EventBus(synchronous=True)
    clock = ManualClock()
    sm = MatchStateMachine(clock)
    sm.attach(bus)
    mi = MapIdentifier(registry, clock)
    mi.attach(bus)
    seen: list = []
    bus.subscribe(None, seen.append)
    bus.publish(MatchStateChanged(ts_ns=0, state=MatchState.MENU))
    sm.game_running = True
    pipe = PerceptionPipeline(registry, MarkerOcr())
    for ts, img in _trial_script():
        r = pipe.process(img, ts)
        bus.publish(r.reading.to_event())
        for e in r.events:
            bus.publish(e)
    states = [e for e in seen if isinstance(e, MatchStateChanged)]
    in_match = next(e for e in states if e.state == MatchState.IN_MATCH)
    assert in_match.ts_ns <= int(5.6 * S)  # within ~0.6 s of the intro starting at 5 s
    assert [e.state for e in states][-2:] == [MatchState.POST_MATCH, MatchState.MENU]
    ids = [e for e in seen if isinstance(e, MapIdentified)]
    assert ids and ids[0].map_id == AZAROV and ids[0].ts_ns <= int(6 * S)
    assert any(isinstance(e, MapCandidate) for e in seen)
    gens = [e for e in seen if isinstance(e, GenCounterObserved)]
    assert gens and gens[0].remaining == 5
    inter = [e for e in seen if isinstance(e, InteractionObserved)]
    assert [(e.kind, e.active) for e in inter] == [
        (InteractionKind.GENERATOR, True),
        (InteractionKind.GENERATOR, False),
    ]
    assert 10 * S <= inter[0].ts_ns <= int(11 * S)
    dead = [e for e in seen if isinstance(e, PlayerStatusObserved) and e.status == PlayerStatus.DEAD]
    assert len(dead) == 1
    assert not any(
        isinstance(e, ScreenObserved) and e.screen == "in_match_survivor" and e.ts_ns < int(4.95 * S) for e in seen
    )


@pytest.mark.parametrize(
    "lead_in, learns",
    [
        ([intro_frame(1)], True),  # the intro: a real trial start
        ([loading_frame()] * 2, True),  # intro missed, but the HUD follows a loading screen
        ([], False),  # the app / a replay started mid-trial: the HUD is the first thing seen
    ],
)
def test_portrait_references_are_learned_only_at_a_real_trial_start(registry, lead_in, learns):
    """Fair-play review 7, FIX 1: a reference learned mid-trial can be a status icon."""
    pipe = PerceptionPipeline(registry, MarkerOcr(), flow_enabled=False, heart_enabled=False)
    t = 0
    for img in [*lead_in, hud_frame(2), hud_frame(3)]:
        pipe.process(img, t)
        t += S // 2
    assert pipe.in_trial
    assert pipe.portraits.learn_refs is learns


def test_a_trial_end_forgets_the_portraits(registry):
    pipe = PerceptionPipeline(registry, MarkerOcr(), flow_enabled=False, heart_enabled=False)
    t = 0
    for img in [intro_frame(1), *[hud_frame(i) for i in range(12)], tally_frame(1), tally_frame(2)]:
        pipe.process(img, t)
        t += S // 2
    assert not pipe.in_trial
    assert pipe.portraits.refs == [None] * 4 and not pipe.portraits.learn_refs


@pytest.mark.parametrize(
    "lines, status",
    [
        (["MATCH RESULT", "DEAD"], "dead"),  # the result screen
        (["DEAD"], ""),  # DEAD BY DAYLIGHT logo, DEAD HARD ... without the heading: nothing
        (["SACRIFICED"], ""),
        (["MATCH RESULT", "ESCAPED"], "escaped"),
    ],
)
def test_an_outcome_word_counts_only_under_its_heading(lines, status):
    """Fair-play review 7, NOTE 4: after a missed result, DEAD elsewhere in that corner must not end the
    trial as a death."""
    ocr = MarkerOcr({MARK_RESULT: lines, MARK_CONTINUE: ["CONTINUE"]})
    sc = ScreenClassifier(spotter=TextSpotter(ocr))
    sc.read(tally_frame(4, result=True), 0)
    assert sc.last_result_status == status


def test_timeline_items_follow_the_frozen_schema(registry):
    from deadbymapper.perception.timeline import run_frames

    run = run_frames(iter(_trial_script()), PerceptionPipeline(registry, MarkerOcr()), min_trial_s=0.0)  # short script
    kinds = {i["kind"] for i in run.items}
    assert {"state", "trial", "gen_counter", "interaction", "status"} <= kinds
    trial = next(i for i in run.items if i["kind"] == "trial")
    assert set(trial) >= {"index", "start_ns", "end_ns", "role", "map_id", "map_text", "map_score", "outcome"}
    assert trial["map_id"] == AZAROV and trial["outcome"] == "dead" and trial["role"] == "survivor"
    inter = next(i for i in run.items if i["kind"] == "interaction")
    assert inter["what"] == "generator" and inter["t1_ns"] > inter["t0_ns"]
    states = [i["state"] for i in run.items if i["kind"] == "state"]
    assert states[:4] == ["menu", "loading", "intro", "in_match"] and "post_match" in states
    json.dumps(run.items)  # JSON-serialisable


# --------------------------------------------------------------------------- service
def test_perception_service_publishes_from_the_mailbox(registry):
    bus = EventBus(synchronous=True)
    seen: list = []
    bus.subscribe(None, seen.append)
    mb = FrameMailbox()
    svc = PerceptionService(bus, MonotonicClock(), mb, registry, analysis_hz=50.0, ocr_factory=MarkerOcr)
    svc.start()
    try:
        for i in range(10):
            mb.put(Frame(ts_ns=i * S // 20, image=hud_frame()))
            time.sleep(0.03)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and svc.frames < 3:
            time.sleep(0.02)
    finally:
        svc.stop()
    screens = [e for e in seen if isinstance(e, ScreenObserved)]
    assert screens and screens[-1].screen == "in_match_survivor"
    assert svc.errors == 0


def test_perception_service_degrades_without_ocr_and_survives_bad_frames(registry):
    from deadbymapper.core.events import ServiceHealth
    from deadbymapper.perception.ocr import NullOcr

    bus = EventBus(synchronous=True)
    seen: list = []
    bus.subscribe(ServiceHealth, seen.append)
    svc = PerceptionService(bus, ManualClock(), FrameMailbox(), registry, ocr_factory=NullOcr)
    svc.step(hud_frame(), 1)
    assert seen and seen[-1].status == "degraded"
    svc.step(np.zeros((3, 3), np.uint8), 2)  # garbage must not raise
    assert svc.errors == 1


# --------------------------------------------------------------------------- learner
def _make_video_session(root: Path) -> Path:
    from deadbymapper.recording.media import MediaRecorder

    d = root / "2026-11-09_000000"
    d.mkdir(parents=True)
    events = [MatchStateChanged(ts_ns=0, state=MatchState.MENU)]
    (d / "events.jsonl").write_text("\n".join(json.dumps(to_record(e)) for e in events) + "\n", encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({"learn": True, "game_settings": {"HudScaleFactor": "100"}}), "utf-8")
    mb = FrameMailbox()
    rec = MediaRecorder(EventBus(synchronous=True), MonotonicClock(), d, mb, fps=10.0, max_width=W)
    rec.start()
    try:
        for i, (ts, img) in enumerate(_trial_script()):
            mb.put(Frame(ts_ns=ts, image=img))
            deadline = time.monotonic() + 2.0
            while rec.stats().frames < i + 1 and time.monotonic() < deadline:
                time.sleep(0.002)
    finally:
        rec.stop()
    return d


def test_trial_timeline_learner_contract(tmp_path, monkeypatch):
    from deadbymapper.learning import digest as dg
    from deadbymapper.learning.labels import write_manual_labels
    from deadbymapper.learning.learners import all_learners
    from deadbymapper.learning.learners.trial_timeline import LEARNERS, TrialTimelineLearner
    from deadbymapper.learning.store import KnowledgeStore

    assert any(ln.name == "trial_timeline" for ln in all_learners())
    ln = LEARNERS[0]
    assert isinstance(ln, TrialTimelineLearner) and ln.needs_media
    monkeypatch.setattr(TrialTimelineLearner, "ocr_factory", staticmethod(MarkerOcr))
    monkeypatch.setattr(TrialTimelineLearner, "min_trial_s", 0.0)  # the drawn trial lasts seconds
    store = KnowledgeStore(tmp_path / "knowledge")
    sess = _make_video_session(tmp_path / "rec")
    # a developer labelled the trial's gen counter by hand: manual wins over detection
    write_manual_labels(store, sess.name, [{"kind": "gen_counter", "t_ns": int(7.5 * S), "remaining": 5}])
    rep = dg.digest_session(sess, store, [ln])
    assert rep.ok, rep.errors
    items = store.evidence_doc("trial_timeline", sess.name)["items"]
    gens = [i for i in items if i["kind"] == "gen_counter"]
    assert len(gens) == 1 and gens[0]["source"] == "manual"
    trial = next(i for i in items if i["kind"] == "trial")
    assert trial["map_id"] == AZAROV
    ev = next(i for i in items if i["kind"] == "eval")
    assert ev["gen_counter"]["matched"] == 1
    know = store.section("trial_timeline")
    assert know["trials"] == 1 and know["map_read_rate"] == 1.0 and AZAROV in know["maps"]
    metrics = rep.metrics["trial_timeline"]
    assert metrics["map_read_rate"] == 1.0 and metrics["gen_counter_recall"] == 1.0
    lines = ln.describe(know)
    assert lines and "1 trial" in lines[0]
    assert 0.0 < ln.level(know) <= 1.0


# --------------------------------------------------------------------------- real Windows OCR (no game art)
@pytest.mark.windows_only
def test_winrt_ocr_reads_rendered_ui_text_and_a_digit_in_context():
    from deadbymapper.perception.ocr import WinRtOcr

    try:
        ocr = WinRtOcr("en-US")
    except Exception as exc:  # no en-US OCR pack on this machine
        pytest.skip(f"Windows OCR unavailable: {exc}")
    img = np.full((70, 520, 3), 35, np.uint8)  # light caps on a dark scene, like the intro title
    cv2.putText(img, "AZAROV'S RESTING PLACE", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (235, 235, 235), 2, cv2.LINE_AA)
    cv2.putText(img, "AUTOHAVEN WRECKERS", (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1, cv2.LINE_AA)
    lines = [r.text.upper() for r in ocr.read(img)]
    assert any("RESTING" in ln for ln in lines) and any("WRECKERS" in ln for ln in lines)
    rd = GlyphDigitReader(ocr)
    assert rd.read(_digit_crop(3)).value == 3

"""HUD regions at other aspect ratios than 16:9 (capture/regions.py HudLayout, perception/hud_layout.py).

Two kinds of checks:

1. 16:9 is untouched: every region box, the portrait crops, the perk geometry and the progress-bar boxes
   are BIT-IDENTICAL to the values / formulas before aspect handling (pinned below, at 1280x720 and
   1920x1080, HUD 100 % and 85 %).
2. The selection works on SYNTHETIC 1280x800 (16:10) scenes drawn in code under each candidate rule.
   The scenes are placed with a first-principles pixel model (reference px of a 1920x1080 HUD scaled
   by h / 1080 or w / 1920 about the element's anchor) - independent of the fraction algebra under
   test. How the REAL game lays its HUD out at 16:10 is not known: no frame of it exists yet.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from deadbymapper.capture.regions import (
    CalibrationStore,
    HudLayout,
    calibration_file,
    candidate_layouts,
    is_reference_aspect,
    load_regions,
    privacy_mask_rects,
)
from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import GenCounterObserved, ServiceHealth
from deadbymapper.perception.hud_layout import AUDIT_REVERT, LayoutArbiter
from deadbymapper.perception.hud_reader import SLOT_R_H, SLOT_X, SLOT_YS, slot_crop
from deadbymapper.perception.ocr import OcrResult
from deadbymapper.perception.pipeline import PerceptionPipeline
from deadbymapper.perception.prompt_reader import BAR_HAND, BAR_TRACK, progress_bar_boxes
from deadbymapper.perception.screen_features import (
    PERK_CENTRES,
    PERK_HALF_DIAG_H,
    PERK_SCALE_H,
    analysis_gray,
    letterbox_score,
    perk_cluster_score,
    perk_geometry,
)
from deadbymapper.perception.screen_text import TextSpotter
from deadbymapper.perception.service import PerceptionService
from deadbymapper.perception.state_classifier import TEXT_REGIONS, ScreenClassifier

cv2 = pytest.importorskip("cv2")

S = 1_000_000_000

# --------------------------------------------------------------------------- 1. 16:9 is bit-identical
# Region.to_pixels of every default region BEFORE aspect handling (generated from commit 40d3ca9).
PINNED = {
    (1280, 720): {
        "intro_map_title": (38, 576, 512, 72),
        "match_details_hint": (1075, 36, 192, 32),
        "menu_map_title": (64, 36, 576, 86),
        "loading_bar": (397, 630, 486, 29),
        "loading_screen": (0, 540, 1280, 180),
        "menu_button": (934, 630, 192, 43),
        "menu_back": (51, 652, 128, 36),
        "tally_buttons": (870, 648, 384, 43),
        "match_result": (26, 50, 384, 173),  # m12/outcome: top moved 0.18 -> 0.07 (the 2026-12 banner)
        "own_name_plate": (858, 0, 371, 86),
        "survivor_status": (58, 274, 64, 230),
        "survivor_names": (122, 274, 153, 230),
        "gen_counter": (61, 531, 34, 41),
        "gen_icon": (102, 539, 26, 27),
        "gates_icon": (72, 535, 28, 30),
        "collapse_bar": (256, 13, 768, 24),
        "progress_label": (538, 551, 166, 26),
        "progress_bar": (538, 572, 217, 16),
        "interaction_prompt": (486, 619, 308, 29),
        "skill_check": (538, 274, 204, 172),
        "score_feed": (947, 68, 307, 123),
        "perks": (1062, 504, 192, 173),
        "heart_search": (384, 216, 512, 432),
        "character_chest": (589, 374, 102, 87),
        "flow_mask_character": (486, 252, 308, 468),
    },
    (1920, 1080): {
        "intro_map_title": (58, 864, 768, 108),
        "match_details_hint": (1613, 54, 288, 49),
        "menu_map_title": (96, 54, 864, 130),
        "loading_bar": (595, 945, 730, 43),
        "loading_screen": (0, 810, 1920, 270),
        "menu_button": (1402, 945, 288, 65),
        "menu_back": (77, 977, 192, 54),
        "tally_buttons": (1306, 972, 576, 65),
        "match_result": (38, 76, 576, 259),
        "own_name_plate": (1286, 0, 557, 130),
        "survivor_status": (86, 410, 96, 346),
        "survivor_names": (182, 410, 231, 346),
        "gen_counter": (92, 797, 50, 61),
        "gen_icon": (154, 808, 38, 41),
        "gates_icon": (108, 802, 42, 46),
        "collapse_bar": (384, 19, 1152, 37),
        "progress_label": (806, 826, 250, 39),
        "progress_bar": (806, 859, 327, 23),
        "interaction_prompt": (730, 929, 460, 43),
        "skill_check": (806, 410, 308, 260),
        "score_feed": (1421, 103, 461, 183),
        "perks": (1594, 756, 288, 259),
        "heart_search": (576, 324, 768, 648),
        "character_chest": (883, 562, 154, 129),
        "flow_mask_character": (730, 378, 460, 702),
    },
}
MODELS = ("stretch", "height", "width", "box")


@pytest.mark.parametrize("size", list(PINNED))
@pytest.mark.parametrize("model", MODELS)
def test_16x9_region_boxes_are_the_pinned_ones_under_every_model(size, model):
    w, h = size
    lay = HudLayout.for_frame(model, w, h, 1.0)
    assert lay.reference
    regs = load_regions()
    assert set(regs) == set(PINNED[size])
    for name, r in regs.items():
        assert lay.region(r).to_pixels(w, h) == PINNED[size][name], name
    assert [c.model for c in candidate_layouts(w, h)] == ["stretch"]  # one layout, nothing to decide


def _legacy_scaled(r, hud):  # Region.scaled before aspect handling (the formula, copied)
    anchors = {
        "top_left": (0.0, 0.0),
        "top_center": (0.5, 0.0),
        "top_right": (1.0, 0.0),
        "center": (0.5, 0.5),
        "bottom_left": (0.0, 1.0),
        "bottom_center": (0.5, 1.0),
        "bottom_right": (1.0, 1.0),
    }
    if hud == 1.0:
        return r.x, r.y, r.w, r.h
    ax, ay = anchors[r.anchor]
    return ax + (r.x - ax) * hud, ay + (r.y - ay) * hud, r.w * hud, r.h * hud


@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080), (1366, 768)])
@pytest.mark.parametrize("hud", [1.0, 0.85, 0.7])
@pytest.mark.parametrize("model", MODELS)
def test_16x9_geometry_is_bit_identical_to_the_old_formulas(size, hud, model):
    w, h = size
    lay = HudLayout.for_frame(model, w, h, hud)
    assert lay.reference and lay.unit_h == hud
    for name, r in load_regions().items():
        n = lay.region(r)
        assert (n.x, n.y, n.w, n.h) == _legacy_scaled(r, hud), name
    # portrait crops (old: cx = SLOT_X * hud * w, cy = (1 - (1 - y) * hud) * h, r = SLOT_R_H * hud * h)
    img = np.arange(h * w * 3, dtype=np.uint32).reshape(h, w, 3).astype(np.uint8)
    for slot, y in enumerate(SLOT_YS):
        cx, cy, rr = SLOT_X * hud * w, (1.0 - (1.0 - y) * hud) * h, SLOT_R_H * hud * h
        old = img[int(cy - rr) : int(cy + rr), int(cx - rr) : int(cx + rr)]
        assert np.array_equal(slot_crop(img, slot, lay), old)
        assert np.array_equal(slot_crop(img, slot, hud), old)
    # perk geometry (old: x0 = int(w * (1 - 0.17 hud)), centres (1 + (f - 1) hud) ...)
    x0, y0 = int(w * (1.0 - 0.17 * hud)), int(h * (1.0 - 0.30 * hud))
    s = PERK_SCALE_H / h
    old_c = [
        (((1.0 + (fx - 1.0) * hud) * w - x0) * s, ((1.0 + (fy - 1.0) * hud) * h - y0) * s) for fx, fy in PERK_CENTRES
    ]
    assert perk_geometry(w, h, lay) == (x0, y0, s, PERK_HALF_DIAG_H * PERK_SCALE_H * hud, old_c)

    # progress bar (old: ys = round((1 - (1 - y) hud) h), xs = round((0.5 + (x - 0.5) hud) w))
    def ys(y):
        return int(round((1.0 - (1.0 - y) * hud) * h))

    def xs(x):
        return int(round((0.5 + (x - 0.5) * hud) * w))

    old_bar = (
        (xs(BAR_TRACK[0]), xs(BAR_TRACK[1]), ys(BAR_TRACK[2]), ys(BAR_TRACK[3])),
        (xs(BAR_HAND[0]), xs(BAR_HAND[1]), ys(BAR_HAND[2]), ys(BAR_HAND[3])),
    )
    assert progress_bar_boxes(w, h, lay) == old_bar == progress_bar_boxes(w, h, hud)


def test_privacy_mask_at_16x9_is_todays_mask_and_at_16x10_covers_every_candidate():
    regs = load_regions()
    r = regs["survivor_names"].scaled(0.9)
    assert privacy_mask_rects(("survivor_names",), 1920, 1080, 0.9) == ((r.x, r.y, r.w, r.h),)
    ((mx, my, mw, mh),) = privacy_mask_rects(("survivor_names",), 2560, 1600, 1.0)
    for lay in candidate_layouts(2560, 1600):
        p = lay.region(regs["survivor_names"])
        assert mx <= p.x + 1e-12 and my <= p.y + 1e-12
        assert p.x + p.w <= mx + mw + 1e-12 and p.y + p.h <= my + mh + 1e-12


# --------------------------------------------------------------------------- 2. the 16:10 path
W, H = 1280, 800
REF_W, REF_H = 1920, 1080
ANCH = {"bottom_left": (0.0, 1.0), "bottom_right": (1.0, 1.0), "bottom_center": (0.5, 1.0), "top_left": (0.0, 0.0)}


def _canvas(model: str) -> tuple[float, float, float, float, float]:
    """(ox, oy, canvas w, canvas h, scale of reference px) of a 1920x1080-authored HUD at W x H."""
    if model == "height":
        return 0.0, 0.0, W, H, H / REF_H
    if model == "width":
        return 0.0, 0.0, W, H, W / REF_W
    if model == "box":
        s = W / REF_W
        return 0.0, (H - REF_H * s) / 2.0, W, REF_H * s, s
    raise ValueError(model)


def place(model: str, fx: float, fy: float, anchor: str) -> tuple[float, float]:
    """Pixel position of an authored 16:9 point (first principles: reference px about the anchor)."""
    ox, oy, cw, ch, s = _canvas(model)
    ax, ay = ANCH[anchor]
    return ox + ax * cw + (fx - ax) * REF_W * s, oy + ay * ch + (fy - ay) * REF_H * s


def box(model: str, name: str) -> tuple[int, int, int, int]:
    r = load_regions()[name]
    x0, y0 = place(model, r.x, r.y, r.anchor)
    x1, y1 = place(model, r.x + r.w, r.y + r.h, r.anchor)
    return round(x0), round(y0), round(x1 - x0), round(y1 - y0)


def test_layout_algebra_matches_the_pixel_model_at_16x10():
    regs = load_regions()
    for model in ("height", "width", "box"):
        lay = HudLayout.for_frame(model, W, H)
        for name in ("gen_counter", "menu_button", "loading_bar", "perks", "intro_map_title", "match_result"):
            got = lay.region(regs[name]).to_pixels(W, H)
            want = box(model, name)
            assert all(abs(a - b) <= 1 for a, b in zip(got, want, strict=True)), (model, name, got, want)
    # the heart search area is part of the 3-D picture: the same fractions under every model
    hs = {HudLayout.for_frame(m, W, H).region(regs["heart_search"]) for m in MODELS}
    assert len(hs) == 1


MARK_PLAY = (255, 0, 255)


class FakeOcr:
    """Reads PLAY when the crop holds the marker 'word' (``word_px`` marker pixels, 90 % of them at least:
    a word cut by the crop edge is not read; without ``word_px``: marker covers 20 % of the crop); the
    digit reader's black-on-white context line reads as 'LEFT 5'."""

    name = "fake"

    def __init__(self, word_px: int | None = None) -> None:
        self.calls = 0
        self.word_px = word_px

    def read(self, image_bgr: np.ndarray) -> list[OcrResult]:
        self.calls += 1
        near = np.abs(image_bgr.astype(np.int16) - np.array(MARK_PLAY, np.int16)).max(axis=2) < 60
        if (np.mean(near) >= 0.2) if self.word_px is None else (np.count_nonzero(near) >= 0.9 * self.word_px):
            return [OcrResult("PLAY", 1.0)]
        if image_bgr.mean() > 200 and image_bgr.shape[1] > 3 * image_bgr.shape[0]:
            return [OcrResult("LEFT 5", 1.0)]
        return []


def _noise(seed: int, lo: int = 25, hi: int = 90) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(lo, hi, (H // 8, W // 8, 3), dtype=np.uint8)
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_NEAREST)


def hud_scene(model: str, seed: int = 0, digit: int = 5) -> np.ndarray:
    img = _noise(seed)
    s = _canvas(model)[4]
    half = round(PERK_HALF_DIAG_H * REF_H * s)
    stroke = round(13.5 * s)
    for fx, fy in PERK_CENTRES:
        cx, cy = (round(v) for v in place(model, fx, fy, "bottom_right"))
        for r, colour in ((half + stroke, (8, 8, 8)), (half, (150, 60, 140))):
            pts = np.array([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], np.int32)
            cv2.fillPoly(img, [pts], colour)
        cv2.line(img, (cx - 10, cy), (cx + 10, cy), (240, 240, 240), 3)
    x, y, w, h = box(model, "gen_counter")
    img[y - 4 : y + h + 4, x - 4 : x + w + 4] = 30
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, str(digit), (x + 3, y + h - 6), font, h / 43.0, (170, 170, 170), 2, cv2.LINE_AA)
    for slot, sy in enumerate(SLOT_YS):
        cx, cy = (round(v) for v in place(model, SLOT_X, sy, "bottom_left"))
        cv2.circle(img, (cx, cy), round(39 * s), (20, 20, 20), -1)
        cv2.circle(img, (cx, cy), round(27 * s), (120, 160, 210), -1)  # a face (skin tone)
        if slot == 0:
            cv2.circle(img, (cx - 5, cy - 4), 3, (40, 40, 40), -1)
    return img


def loading_scene(model: str) -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    x, y, w, h = box(model, "loading_bar")
    img[y + h // 2 - 3 : y + h // 2 + 3, x + 10 : x + w - 10] = 110
    cv2.putText(img, "|||", (600, 300), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 8)
    return img


WORD_INSET = 0.2  # the 'word' fills the middle of the button box


def menu_scene(model: str, seed: int = 0) -> np.ndarray:
    img = _noise(seed, 40, 120)
    x, y, w, h = box(model, "menu_button")
    dx, dy = round(WORD_INSET * w), round(WORD_INSET * h)
    img[y + dy : y + h - dy, x + dx : x + w - dx] = MARK_PLAY
    return img


def word_px(model: str) -> int:
    img = menu_scene(model)
    return int(np.count_nonzero(np.all(img == MARK_PLAY, axis=2)))


@pytest.mark.parametrize("model", ["height", "width", "box"])
def test_perk_diamonds_read_only_under_the_layout_they_were_drawn_with(model):
    img = hud_scene(model)
    scores = {c.model: perk_cluster_score(img, c) for c in candidate_layouts(W, H)}
    assert scores[model] > 0.5, scores
    assert all(v < 0.35 for m, v in scores.items() if m != model), scores


@pytest.mark.parametrize("model", ["height", "width", "box"])
def test_the_pipeline_picks_the_drawn_layout_and_the_readers_read_it(registry, model, tmp_path):
    store = CalibrationStore(calibration_file(tmp_path, 2560, 1600, 1.0))
    pipe = PerceptionPipeline(
        registry,
        FakeOcr(),
        flow_enabled=False,
        heart_enabled=False,
        store_factory=lambda w, h: (store, (2560, 1600)),
    )
    t = 0
    labels = []
    for _k in range(4):  # a loading screen
        labels.append(pipe.process(loading_scene(model), t).reading.label)
        t += S // 4
    assert labels == ["loading"] * 4  # read from the start, whichever model is right
    gens: list[GenCounterObserved] = []
    for k in range(40):  # 8 s of HUD at 5 fps
        r = pipe.process(hud_scene(model, k % 3), t)
        labels.append(r.reading.label)
        gens += [e for e in r.events if isinstance(e, GenCounterObserved)]
        t += S // 5
    assert labels[4] == "in_match"  # the first HUD frame already counts: never "HUD absent" while undecided
    assert set(labels[4:]) == {"in_match"}
    assert pipe.classifier.arbiter.decided == model
    assert pipe.layout.model == model
    assert gens and gens[0].remaining == 5
    assert pipe.portraits.states[0] == "healthy"
    rec = json.loads(store.path.read_text(encoding="utf-8"))["layouts"]["trial"]
    assert rec["model"] == model and rec["decided"] and "perk diamonds" in rec["how"]
    assert rec["client"] == [2560, 1600] and rec["aspect"] == "16:10"
    assert f"'{model}' decided" in pipe.layout_status


def test_menu_words_vote_for_the_model_whose_box_holds_them(registry):
    # 'box' puts the button 30 px higher than the full-screen models: only its own box holds the word
    ocr = FakeOcr(word_px("box"))
    clf = ScreenClassifier(spotter=TextSpotter(ocr))
    for k in range(12):
        r = clf.read(menu_scene("box", k % 2), k * S)
        assert r.label == "menu"  # read through the union box from the first frame
    assert clf.arbiters["menu"].decided == "box"
    assert "menu / result words" in clf.arbiters["menu"].how
    assert clf.arbiter.decided is None  # menu words say nothing about the trial HUD
    calls = ocr.calls
    clf.read(menu_scene("box"), 20 * S)
    assert ocr.calls - calls <= len(TEXT_REGIONS)  # decided: a plain anchor pass, no attribution reads


def test_menu_words_that_every_full_screen_model_holds_decide_nothing(registry):
    clf = ScreenClassifier(spotter=TextSpotter(FakeOcr(word_px("width"))))
    for k in range(12):
        assert clf.read(menu_scene("width", k % 2), k * S).label == "menu"
    menu = clf.arbiters["menu"]
    assert menu.votes["box"] == 0 and menu.votes["width"] > 0
    # ... but the three full-screen models that read alike are EQUIVALENT for everything read: decided
    assert menu.decided in ("height", "width", "stretch") and set(menu.equivalent) == {"height", "width", "stretch"}


def test_a_saved_decision_is_used_at_once_and_reopened_when_the_frames_contradict_it(registry, tmp_path):
    path = calibration_file(tmp_path, 2560, 1600, 1.0)
    rec = {"model": "box", "decided": True, "how": "test"}
    path.write_text(json.dumps({"layouts": {"trial": rec, "menu": rec}}), encoding="utf-8")
    store = CalibrationStore(path)
    clf = ScreenClassifier(spotter=TextSpotter(FakeOcr()), store_factory=lambda w, h: (store, (2560, 1600)))
    clf.read(hud_scene("box"), 0)
    assert clf.arbiter.source == "saved" and clf.layout.model == "box"
    assert "decided on this PC" in clf.layout_status()
    # the game actually lays out by height: audits (one every 5 s) contradict 'box' and re-open it
    t = S
    for k in range(AUDIT_REVERT * 5 * 2 + 40):
        clf.read(hud_scene("height", k % 3), t)
        t += S // 2
    assert clf.arbiter.decided == "height"
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["layouts"]["trial"]["model"] == "height" and "layout" not in doc
    assert doc["layouts"]["menu"]["model"] == "box"  # the menus' own record is untouched


def test_counted_votes_are_believable_and_spread_in_time():
    cands = candidate_layouts(W, H)
    a = LayoutArbiter(cands)
    for k in range(50):  # one frame burst: one vote per kind per half second
        a.observe(k * 1_000_000, "perks", ["height"])
    assert a.votes["height"] == 1 and a.decided is None
    for k in range(20):  # every candidate reads: says nothing
        a.observe(S + k * S, "loading", [c.model for c in cands])
    assert sum(a.votes.values()) == 1
    for k in range(4):  # two models always agree: no decision between them
        a.observe(30 * S + k * S, "perks", ["height", "width"])
    assert a.decided is None


def test_calibrated_regions_win_and_are_used_as_measured(tmp_path):
    path = calibration_file(tmp_path, 2560, 1600, 1.0)
    path.write_text(
        json.dumps({"regions": {"gen_counter": {"x": 0.05, "y": 0.75, "w": 0.03, "h": 0.06}}}), encoding="utf-8"
    )
    store = CalibrationStore(path, readonly=True)
    clf = ScreenClassifier(spotter=TextSpotter(None), store_factory=lambda w, h: (store, (2560, 1600)))
    clf.read(_noise(0), 0)
    r = clf.regions["gen_counter"]
    assert (r.x, r.y, r.w, r.h) == (0.05, 0.75, 0.03, 0.06) and r.scope == "client"
    assert store.save_layout({"model": "height"}) is False  # read-only stores never write


def test_letterbox_with_taller_bars_at_16x10():
    g = _noise(3, 40, 110)
    # at 1280x800 the game draws its picture in a 16:9 box (40 px bands on every trial frame) and the
    # intro's bars come on top of them (80 px, 2026-12-14_164517): only the latter is the intro
    for bar, want in ((40, 0.0), (44, 0.0), (80, 1.0), (72, 1.0)):
        img = g.copy()
        img[:bar] = 0
        img[H - bar :] = 0
        assert letterbox_score(analysis_gray(img)) == want, bar
    lopsided = g.copy()
    lopsided[:80] = 0
    lopsided[H - 40 :] = 0
    assert letterbox_score(analysis_gray(lopsided)) == 0.0
    assert letterbox_score(analysis_gray(np.zeros((H, W, 3), np.uint8))) == 0.0
    assert letterbox_score(analysis_gray(hud_scene("height"))) == 0.0
    assert letterbox_score(analysis_gray(loading_scene("height"))) == 0.0


def test_service_health_says_which_layout_and_whether_it_is_decided(registry, tmp_path):
    bus = EventBus(synchronous=True)
    clock = ManualClock()
    seen: list[ServiceHealth] = []
    bus.subscribe(ServiceHealth, seen.append)
    svc = PerceptionService(
        bus,
        clock,
        mailbox=None,  # type: ignore[arg-type] - step() is driven directly
        registry=registry,
        ocr_factory=FakeOcr,
        heart_enabled=False,
        flow_enabled=False,
        calibration_dir=tmp_path,
    )
    svc.client_size = (2560, 1600)
    for k in range(40):
        clock.set_ns(k * S // 5)
        svc.step(hud_scene("height", k % 3), k * S // 5)
    details = [h.detail for h in seen if h.service == "perception"]
    assert any("not known yet" in d or "undecided" in d for d in details)
    assert "'height' decided" in details[-1]
    assert (tmp_path / "hud_2560x1600_100.json").is_file()


def test_reference_aspect_tolerance():
    assert is_reference_aspect(1366, 768) and is_reference_aspect(1600, 900)
    assert not is_reference_aspect(2560, 1600) and not is_reference_aspect(3440, 1440)
    assert [c.model for c in candidate_layouts(3440, 1440)] == ["height", "box", "stretch"]


def test_portraits_learned_through_another_crop_are_dropped_when_the_layout_changes():
    from deadbymapper.perception.hud_reader import PortraitTracker

    t = PortraitTracker()
    t.refs[1] = np.ones(10, np.float32)
    t.set_layout(HudLayout.for_frame("stretch", 1366, 768))  # still the 16:9 geometry: kept
    assert t.refs[1] is not None
    t.set_layout(HudLayout.for_frame("height", W, H))
    assert t.refs == [None] * len(SLOT_YS) and t.layout.model == "height"


# --------------------------------------------------------------------------- review 8b: names and OCR
class _SeesAll:
    """An OCR stand-in that reports whether any lit pixel reached it."""

    def __init__(self) -> None:
        self.crops: list[np.ndarray] = []

    def read(self, crop):
        from deadbymapper.perception.ocr import OcrResult

        self.crops.append(crop.copy())
        return [OcrResult("LIT" if crop.any() else "DARK", 1.0)]


def test_ocr_never_sees_a_place_where_a_name_may_be():
    """At 4:3 the title box of one layout candidate lies over the name column of another. While the
    layout is open, every possible place of the name column is black in every crop OCR gets; once the
    layout is decided only that layout's column is. At 16:9 nothing changes."""
    from deadbymapper.capture.regions import candidate_layouts, load_regions, union_region
    from deadbymapper.perception.screen_text import NAME_REGIONS, TextSpotter

    base = load_regions()
    w, h = 1280, 960
    cands = candidate_layouts(w, h)
    title = union_region([c.region(base["intro_map_title"]) for c in cands])
    names = [c.region(base[n]) for c in cands for n in NAME_REGIONS]
    # the premise: at this size the union title box does overlap a possible name column
    tx, ty, tw, th = title.to_pixels(w, h)
    assert any(
        min(tx + tw, x + cw) > max(tx, x) and min(ty + th, y + ch) > max(ty, y)
        for x, y, cw, ch in (r.to_pixels(w, h) for r in names)
    )
    # a frame that is lit ONLY where a name may be
    frame = np.zeros((h, w, 3), np.uint8)
    for r in names:
        x, y, cw, ch = r.to_pixels(w, h)
        frame[y : y + ch, x : x + cw] = 255
    ocr = _SeesAll()
    spotter = TextSpotter(ocr)
    assert spotter.lines(frame, title) == ["DARK"]  # default: every candidate's column is black
    assert frame[ty : ty + th, tx : tx + tw].any()  # the frame itself is untouched (blacked out on a copy)
    # decided layout: only its own column is black - light elsewhere in the crop is read again
    decided = cands[-1]
    spotter.forbid(tuple(decided.region(base[n]) for n in NAME_REGIONS))
    own = decided.region(base["intro_map_title"])
    seen = spotter.lines(frame, own)
    ox, oy, ow, oh = own.to_pixels(w, h)
    nx, ny, nw, nh = decided.region(base[NAME_REGIONS[0]]).to_pixels(w, h)
    crop = ocr.crops[-1]
    assert seen in (["DARK"], ["LIT"])
    x0, y0, x1, y1 = max(ox, nx), max(oy, ny), min(ox + ow, nx + nw), min(oy + oh, ny + nh)
    if x1 > x0 and y1 > y0:
        assert not crop[y0 - oy : y1 - oy, x0 - ox : x1 - ox].any()
    # 16:9: no text region overlaps the name column, so a crop reaches OCR exactly as it is
    w9, h9 = 1280, 720
    frame9 = np.full((h9, w9, 3), 200, np.uint8)
    spot9 = TextSpotter(_SeesAll())
    for name in ("intro_map_title", "progress_label", "match_details_hint", "menu_back"):
        if name in base and not base[name].never_ocr:
            spot9._read(frame9, base[name])
            assert spot9.ocr.crops[-1].min() == 200, name


def test_the_screen_classifier_tells_ocr_which_name_columns_are_possible():
    from deadbymapper.capture.regions import load_regions
    from deadbymapper.perception.screen_text import NAME_REGIONS, TextSpotter
    from deadbymapper.perception.state_classifier import ScreenClassifier

    spotter = TextSpotter()
    clf = ScreenClassifier(load_regions(), spotter)
    clf.configure(1280, 960)
    assert spotter._forbidden is not None and len(spotter._forbidden) == len(clf._cand_regions) * len(NAME_REGIONS)
    clf.configure(1280, 720)
    assert len(spotter._forbidden) == len(NAME_REGIONS)  # one layout at 16:9


# --------------------------------------------------------------------------- layout scope groups (16:10, 2026-12-14)
def test_regions_name_their_layout_group():
    regs = load_regions()
    menu = {k for k, r in regs.items() if r.group == "menu"}
    assert {"loading_bar", "menu_button", "menu_back", "tally_buttons", "match_result", "own_name_plate"} <= menu
    trial = {k for k, r in regs.items() if r.group == "trial"}
    assert {"gen_counter", "survivor_status", "survivor_names", "perks", "progress_label", "progress_bar"} <= trial
    assert regs["intro_map_title"].group == "trial"  # read live through the trial HUD's box (16:10 recording)
    assert regs["gen_counter"].scaled(0.8).group == "trial" and regs["menu_back"].scaled(0.8).group == "menu"


def test_old_single_layout_records_load_for_the_groups_their_evidence_speaks_for(tmp_path):
    path = calibration_file(tmp_path, 2560, 1600, 1.0)

    def store_with(rec):
        path.write_text(json.dumps({"regions": {}, "layout": rec}), encoding="utf-8")
        return CalibrationStore(path)

    perks = {"model": "box", "decided": True, "evidence": {"box": ["perks"]}}
    s = store_with(perks)
    assert s.layout("trial")["model"] == "box" and s.layout("menu") is None
    words = {"model": "height", "decided": True, "evidence": {"height": ["loading", "text"]}}
    s = store_with(words)
    assert s.layout("trial") is None and s.layout("menu")["model"] == "height"
    # no evidence, or evidence of both kinds (the one blended arbiter): it speaks for neither group -
    # an open group is the safe state (OCR keeps every candidate's name column blacked out)
    s = store_with({"model": "width", "decided": True})
    assert s.layout("trial") is None and s.layout("menu") is None
    s = store_with({"model": "height", "decided": True, "evidence": {"height": ["loading", "perks"]}})
    assert s.layout("trial") is None and s.layout("menu") is None
    # the next save writes per-group records, carrying the old one over where it applied
    s = store_with(perks)
    assert s.save_layout({"model": "height", "decided": True}, "menu")
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert "layout" not in doc and doc["regions"] == {}
    assert doc["layouts"]["trial"]["model"] == "box" and doc["layouts"]["menu"]["model"] == "height"
    assert CalibrationStore(path).layout("trial")["model"] == "box"


def test_models_that_always_read_together_are_equivalent_and_decide():
    cands = candidate_layouts(W, H)
    a = LayoutArbiter(cands, group="menu", prefer=("width",))
    for k in range(8):
        a.observe(k * S, "text", ["height", "width", "stretch"])
    assert a.decided == "width"  # the preferred one of the equivalent set
    assert a.equivalent == ("height", "width", "stretch")
    assert "equivalent" in a.status_part() and "menus 'width' decided" in a.status_part()
    rec = a.record()
    assert rec["group"] == "menu" and rec["equivalent"] == ["height", "width", "stretch"]
    # once two of them were seen reading apart, their tie is a real tie again
    b = LayoutArbiter(cands)
    b.observe(0, "perks", ["height"])
    for k in range(1, 8):
        b.observe(k * S, "perks", ["height", "width"])
    assert b.decided is None and b.equivalent == ()  # height 8 votes against width 7: not decided


def test_trial_hud_and_menus_are_decided_apart_and_each_reader_uses_its_own(registry, tmp_path):
    """The 16:10 finding: the menus follow a full-screen rule, the trial HUD a centred 16:9 box. Menu
    evidence must not vote for the trial HUD's layout (nor the perks for the menus'), and the HUD readers
    read with the trial HUD's layout while the menu regions follow the menus'."""
    store = CalibrationStore(calibration_file(tmp_path, 2560, 1600, 1.0))
    pipe = PerceptionPipeline(
        registry,
        FakeOcr(),
        flow_enabled=False,
        heart_enabled=False,
        store_factory=lambda w, h: (store, (2560, 1600)),
    )
    clf = pipe.classifier
    t = 0
    for _k in range(16):  # 4 s of loading screen drawn under 'width'
        assert pipe.process(loading_scene("width"), t).reading.label == "loading"
        t += S // 4
    menu = clf.arbiters["menu"]
    assert menu.votes["box"] == 0 and clf.arbiter.votes == {m: 0 for m in clf.arbiter.votes}
    gens: list[GenCounterObserved] = []
    for k in range(40):  # 8 s of trial HUD drawn in the box
        r = pipe.process(hud_scene("box", k % 3), t)
        assert r.reading.label == "in_match"
        gens += [e for e in r.events if isinstance(e, GenCounterObserved)]
        t += S // 5
    assert clf.arbiter.decided == "box" and pipe.layout.model == "box"
    assert menu.votes["box"] == 0 and clf.menu_layout.model != "box"
    assert pipe.regions["gen_counter"] == HudLayout.for_frame("box", W, H).region(load_regions()["gen_counter"])
    lb = clf.regions["loading_bar"]
    assert lb == HudLayout.for_frame(clf.menu_layout.model, W, H).region(load_regions()["loading_bar"])
    assert gens and gens[0].remaining == 5 and pipe.portraits.states[0] == "healthy"
    status = pipe.layout_status
    assert status.startswith("HUD layout at 16:10: trial HUD 'box' decided") and "; menus " in status
    doc = json.loads(store.path.read_text(encoding="utf-8"))
    assert doc["layouts"]["trial"]["model"] == "box"


def test_the_name_columns_ocr_may_not_see_follow_the_trial_hud_group():
    from deadbymapper.perception.screen_text import NAME_REGIONS

    spotter = TextSpotter()
    clf = ScreenClassifier(load_regions(), spotter)
    clf.configure(W, H)
    every = len(clf._cand_regions) * len(NAME_REGIONS)
    assert len(spotter._forbidden) == every
    # the menus decided: nothing changes for the names (they are on the trial HUD)
    for k in range(8):
        clf.arbiters["menu"].observe(k * S, "text", ["height", "width", "stretch"])
    clf._sync_layout()
    assert clf.arbiters["menu"].decided is not None and len(spotter._forbidden) == every
    # the trial HUD decided: only its own column
    for k in range(8):
        clf.arbiters["trial"].observe(k * S, "perks", ["box"])
    clf._sync_layout()
    want = HudLayout.for_frame("box", W, H).region(load_regions()["survivor_names"])
    assert spotter._forbidden == (want,)
    assert clf.union_regions == {}  # both groups decided: no union boxes left


def test_a_trial_hud_decided_among_equivalent_models_keeps_all_their_name_columns_dark():
    """Review 9: "box" decided but never told apart from "height" - the names may be where either puts
    the column (they differ at 16:10), so OCR must not see either place."""
    spotter = TextSpotter()
    clf = ScreenClassifier(load_regions(), spotter)
    clf.configure(W, H)
    for k in range(8):
        clf.arbiters["trial"].observe(k * S, "perks", ["box", "height"])
    clf._sync_layout()
    trial = clf.arbiters["trial"]
    assert trial.decided == "box" and set(trial.equivalent) == {"box", "height"}
    names = load_regions()["survivor_names"]
    want = {HudLayout.for_frame(m, W, H).region(names) for m in ("box", "height")}
    assert len(want) == 2 and set(spotter._forbidden) == want


def boxed(img: np.ndarray) -> np.ndarray:
    """The game's own 16:9 picture box at 16:10: black bands above and below (40 px of 800)."""
    out = img.copy()
    out[:40] = 0
    out[H - 40 :] = 0
    return out


def test_a_letterboxed_trial_hud_is_in_match_and_decided_within_seconds(registry, tmp_path):
    """Live at 2560x1600 every trial frame showed the game's 16:9 bands and was taken for the intro: no
    HUD reader ran and no perk vote came for 160 s. The bands are not the intro; the HUD decides in s."""
    pipe = PerceptionPipeline(registry, FakeOcr(), flow_enabled=False, heart_enabled=False)
    t = 0
    intro = boxed(_noise(5, 40, 110))
    intro[:80] = 0
    intro[H - 80 :] = 0
    for _k in range(10):  # 2 s of intro (80 px bars)
        assert pipe.process(intro, t).reading.label == "intro"
        t += S // 5
    labels, decided_at = [], None
    for k in range(50):  # 10 s of trial HUD in the box
        r = pipe.process(boxed(hud_scene("box", k % 3)), t)
        labels.append(r.reading.label)
        if decided_at is None and pipe.classifier.arbiter.decided:
            decided_at = k / 5
        t += S // 5
    assert set(labels) == {"in_match"}
    assert pipe.classifier.arbiter.decided == "box" and decided_at is not None and decided_at <= 5.0
    assert pipe.gens.value == 5


def test_the_title_is_read_through_each_candidate_box_while_the_layout_is_open():
    """The owner's first 16:10 trials in replay: through the union box the title scored about 0.7 and the
    trial had no map - the layout is decided from the HUD, which appears after the title. Each candidate's
    own box is read and the best read counts; at 16:9 and once decided there are no alternatives."""
    from deadbymapper.capture.regions import load_regions
    from deadbymapper.perception.map_title import MapTitleReader
    from deadbymapper.perception.ocr import OcrResult
    from deadbymapper.perception.screen_text import TextSpotter
    from deadbymapper.perception.state_classifier import ScreenClassifier
    from deadbymapper.world.map_registry import MapRegistry

    class ByHeight:
        """Reads the title cleanly only through a crop of one exact height (one candidate's box)."""

        def __init__(self) -> None:
            self.good_h = -1
            self.calls = 0

        def read(self, crop):
            self.calls += 1
            if crop.shape[0] == self.good_h:
                return [OcrResult("THE THOMPSON HOUSE", 1.0), OcrResult("COLDWIND FARM", 1.0)]
            return [OcrResult("THE THOMPSON HOUSE 4 LEAVE", 1.0)]

    ocr = ByHeight()
    spotter = TextSpotter(ocr)
    clf = ScreenClassifier(load_regions(), spotter)
    clf.configure(1280, 720)
    assert clf.alternatives("intro_map_title") == ()  # 16:9: one layout, nothing to try
    clf.configure(1280, 800)
    alts = clf.alternatives("intro_map_title")
    assert (
        len(alts) >= 3
        and alts[0] == clf.regions["intro_map_title"]
        and alts[-1] == clf.union_regions["intro_map_title"]
    )
    frame = np.zeros((800, 1280, 3), np.uint8)
    reader = MapTitleReader(alts[-1], spotter, MapRegistry.load())
    ocr.good_h = alts[1].to_pixels(1280, 800)[3]
    assert ocr.good_h not in (alts[0].to_pixels(1280, 800)[3], alts[-1].to_pixels(1280, 800)[3])
    weak = reader.update(frame, 1_000_000_000)  # the union alone: a longer line, a weaker match
    assert not weak or weak[0].confidence < 0.9
    reader.alt_regions = alts
    ocr.calls = 0
    good = reader.update(frame, 2_000_000_000)
    assert good and good[0].map_id == "coldwind_farm.thompson_house" and good[0].confidence >= 0.99
    assert ocr.calls == 2  # the first box, then the one that reads cleanly - and no further
    assert reader.reads[-1].map_id == "coldwind_farm.thompson_house"

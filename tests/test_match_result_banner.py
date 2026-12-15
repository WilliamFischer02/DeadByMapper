"""The match-result banner where it was MEASURED (m12/outcome): the region must hold the heading and the word.

Boxes are client fractions (x0, y0, x1, y1) read off the owner's recordings (no frames in git):
- 1920x1080, 2026-11: heading y 0.20-0.23, word 0.24-0.28, x 0.04-0.17;
- 2560x1600, 2026-12, a smaller banner: on the post-trial scene heading 0.085-0.105, word 0.115-0.136; in the
  letterboxed trial picture (an escape) heading 0.135-0.155, word 0.164-0.186; x 0.05-0.14.
Before the fix the region began at y 0.18: at 16:10 the heading was cut off and no laptop trial had an outcome.
"""

from __future__ import annotations

import numpy as np
import pytest

from deadbymapper.capture.regions import HudLayout, load_regions, union_region
from deadbymapper.perception.ocr import OcrResult
from deadbymapper.perception.screen_text import TextSpotter
from deadbymapper.perception.state_classifier import ScreenClassifier

cv2 = pytest.importorskip("cv2")

DESKTOP_NOV = [(0.04, 0.20, 0.17, 0.23), (0.04, 0.24, 0.17, 0.28)]
LAPTOP_POST = [(0.05, 0.085, 0.14, 0.105), (0.05, 0.115, 0.11, 0.136)]
LAPTOP_TRIAL = [(0.05, 0.135, 0.14, 0.155), (0.05, 0.164, 0.14, 0.186)]
MARGIN = 0.01  # OCR needs a little room around a line


def _holds(r, box) -> bool:
    x0, y0, x1, y1 = box
    return r.x <= x0 - MARGIN and r.y <= y0 - MARGIN and r.x + r.w >= x1 + MARGIN and r.y + r.h >= y1 + MARGIN


def test_16_9_region_holds_the_measured_banner():
    r = load_regions()["match_result"]
    assert all(_holds(r, b) for b in DESKTOP_NOV)


@pytest.mark.parametrize("model", ["width", "height", "stretch"])  # the menus' model and its equivalents
def test_16_10_region_holds_both_laptop_banners(model):
    r = HudLayout.for_aspect(model, 16 / 10).region(load_regions()["match_result"])
    assert all(_holds(r, b) for b in LAPTOP_POST + LAPTOP_TRIAL)


def test_16_10_union_while_undecided_holds_them_too():
    base = load_regions()["match_result"]
    u = union_region([HudLayout.for_aspect(m, 16 / 10).region(base) for m in ("height", "width", "box", "stretch")])
    assert all(_holds(u, b) for b in LAPTOP_POST + LAPTOP_TRIAL)


HEAD, WORD = (255, 255, 255), (0, 0, 255)


class BannerOcr:
    """Fake OCR: a line is read only when its whole drawn box is inside the crop (a cut heading reads nothing)."""

    name = "fake"

    def __init__(self, word: str) -> None:
        self.word = word

    def read(self, image_bgr: np.ndarray) -> list[OcrResult]:
        out = []
        for colour, text in ((HEAD, "MATCH RESULT"), (WORD, self.word)):
            m = np.all(image_bgr == np.array(colour, np.uint8), axis=2)
            if m.sum() >= getattr(self, f"n_{text[:5]}", 1):
                out.append(OcrResult(text, 1.0))
        return out


def _banner_frame(w: int, h: int, boxes, word_px: dict) -> np.ndarray:
    rng = np.random.default_rng(3)  # a busy scene, not a featureless backdrop
    img = cv2.resize(rng.integers(25, 90, (h // 8, w // 8, 3), dtype=np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    for box, colour in zip(boxes, (HEAD, WORD), strict=True):
        x0, y0, x1, y1 = (round(box[0] * w), round(box[1] * h), round(box[2] * w), round(box[3] * h))
        img[y0:y1, x0:x1] = colour
        word_px[colour] = (x1 - x0) * (y1 - y0)
    return img


@pytest.mark.parametrize(
    "size, boxes, word, status",
    [
        ((1280, 720), DESKTOP_NOV, "DEAD", "dead"),
        ((1280, 800), LAPTOP_POST, "SACRIFICED", "dead"),
        ((1280, 800), LAPTOP_TRIAL, "ESCAPED", "escaped"),
    ],
)
def test_the_outcome_is_read_where_the_banner_was_seen(size, boxes, word, status):
    px: dict = {}
    img = _banner_frame(*size, boxes, px)
    ocr = BannerOcr(word)
    ocr.n_MATCH = px[HEAD]  # the WHOLE heading must be in the crop
    setattr(ocr, f"n_{word[:5]}", px[WORD])
    sc = ScreenClassifier(spotter=TextSpotter(ocr))
    r = sc.read(img, 0)
    assert sc.last_result_status == status and r.label == "tally"


def test_without_the_heading_no_outcome_at_16_10():
    """The fair-play rule stays: DEAD alone (the main menu's logo) is no result, at 16:10 too."""
    px: dict = {}
    img = _banner_frame(1280, 800, LAPTOP_POST, px)
    img[np.all(img == np.array(HEAD, np.uint8), axis=2)] = 50  # no heading on screen
    ocr = BannerOcr("DEAD")
    ocr.n_MATCH = 10**9
    ocr.n_DEAD = px[WORD]
    sc = ScreenClassifier(spotter=TextSpotter(ocr))
    sc.read(img, 0)
    assert sc.last_result_status == ""

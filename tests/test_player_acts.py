"""Lane m12/places: the player's own pallet drops, vaults and basement exits from the score feed, the
press-time prompt and the key press (perception/player_acts.py).

Inputs are synthetic: drawn frames with a fake OCR, or read sequences built in code. No game art."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from deadbymapper.capture.regions import load_regions
from deadbymapper.perception.ocr import OcrResult
from deadbymapper.perception.player_acts import (
    ActKind,
    ActReader,
    FeedSample,
    PressRead,
    detect_acts,
    feed_onsets,
    group_presses,
    load_act_vocab,
    normalise_feed,
)
from deadbymapper.perception.screen_text import TextSpotter

S = 1_000_000_000


def _t(s: float) -> int:
    return int(round(s * S))


def _feed(spans: list[tuple[float, float, str]], t1: float, hz: float = 3.0) -> list[FeedSample]:
    """A 3 Hz feed read from 0 to ``t1``; each (start, end, phrase) span shows that phrase."""
    out = []
    n = int(t1 * hz)
    for k in range(n):
        t = k / hz
        out.append(FeedSample(_t(t), tuple(p for a, b, p in spans if a <= t <= b)))
    return out


# --------------------------------------------------------------------------- data
def test_vocabulary_is_the_verified_strings():
    prompt, feed = load_act_vocab()
    assert {"PULL DOWN", "VAULT", "FAST VAULT"} <= set(prompt)
    assert {"PALLET DROP", "KILLER STUN", "VAULT", "BASEMENT TIME"} <= set(feed)
    raw = json.loads((Path(__file__).resolve().parent.parent / "data/game/prompts.en.json").read_text("utf-8"))
    for e in raw["score_feed"]:
        assert e["verified"] and e.get("verified_on"), e


def test_score_feed_region_is_calibrated_top_right():
    r = load_regions()["score_feed"]
    assert r.calibrated and r.anchor == "top_right" and not r.never_ocr
    assert r.x >= 0.7 and r.y + r.h <= 0.4  # right edge, above the perks; never over the name column
    names = load_regions()["survivor_names"]
    assert r.x > names.x + names.w


def test_normalise_feed_joins_split_words():
    assert "KILLER STUN" in normalise_feed(["KILLER", "STUN"])
    assert "KILLER STUN" in normalise_feed(["STUN"])
    assert "PALLET DROP" in normalise_feed(["PALLET", "DROP"])
    assert "BASEMENT TIME" in normalise_feed(["BASEMENT"])
    assert normalise_feed(["GOOD SKILL CHECK"]) == frozenset({"GOOD SKILL CHECK"})


def test_feed_onsets_need_a_gap():
    feed = _feed([(10.0, 12.5, "VAULT"), (13.0, 14.0, "VAULT"), (20.0, 21.0, "VAULT")], 30)
    on = feed_onsets(feed, "VAULT")
    assert [round(t / S, 1) for t in on] == [10.0, 20.0]  # 13.0 is the same line coming back


def test_presses_close_together_are_one_act():
    g = group_presses([PressRead(_t(1.0)), PressRead(_t(1.3)), PressRead(_t(1.8)), PressRead(_t(3.0))])
    assert [len(x) for x in g] == [3, 1]


# --------------------------------------------------------------------------- rules
def test_pull_down_press_confirmed_by_the_feed_is_a_pallet_drop_at_the_press():
    feed = _feed([(20.6, 23.0, "PALLET DROP")], 40)
    acts = detect_acts(feed, [PressRead(_t(20.1), ("PULL DOWN",))])
    assert len(acts) == 1
    a = acts[0]
    assert a.kind == ActKind.PALLET_DROPPED and a.ts_ns == _t(20.1) and a.source == "prompt+feed"
    assert a.detail == "" and a.confidence >= 0.9 and a.confirmed_ns > a.ts_ns


def test_a_pallet_that_hits_the_killer_shows_killer_stun_instead():
    feed = _feed([(5.5, 8.0, "KILLER"), (5.5, 8.0, "STUN")], 20)
    acts = detect_acts(feed, [PressRead(_t(5.0), ("PULL DOWN",))])
    assert [(a.kind, a.detail) for a in acts] == [(ActKind.PALLET_DROPPED, "stun")]


def test_killer_stun_without_a_pull_down_is_not_a_pallet():
    """A carried player wiggling free also stuns the killer (2026-12-14_225434)."""
    feed = _feed([(5.5, 8.0, "KILLER STUN")], 20)
    assert detect_acts(feed, [PressRead(_t(5.0), ())]) == []
    assert detect_acts(feed, []) == []


def test_pull_down_press_without_a_feed_line_is_not_reported():
    """The press came, the pallet did not (the player was downed first; 2026-12-14_225434 at 452.8)."""
    assert detect_acts(_feed([], 20), [PressRead(_t(5.0), ("PULL DOWN",))]) == []


def test_one_feed_line_confirms_one_press_group():
    """Mashing the key through the drop animation: two groups 0.7 s apart, one PALLET DROP line."""
    feed = _feed([(11.2, 13.5, "PALLET DROP")], 30)
    acts = detect_acts(feed, [PressRead(_t(10.7), ("PULL DOWN",)), PressRead(_t(11.4), ("PULL DOWN",))])
    assert [a.ts_ns for a in acts] == [_t(10.7)]


def test_feed_line_without_a_prompt_read_is_still_a_drop_at_the_last_press():
    feed = _feed([(31.0, 33.0, "PALLET DROP")], 40)
    acts = detect_acts(feed, [PressRead(_t(29.0)), PressRead(_t(30.4))])
    assert len(acts) == 1 and acts[0].ts_ns == _t(30.4) and acts[0].source == "feed"
    assert acts[0].confidence < 0.9


def test_vault_press_fast_and_slow():
    feed = _feed([(11.6, 14.0, "VAULT")], 40)
    acts = detect_acts(feed, [PressRead(_t(10.0), ("FAST VAULT",)), PressRead(_t(25.0), ("VAULT",))])
    assert [(a.kind, a.detail, a.source) for a in acts] == [
        (ActKind.VAULTED, "fast", "prompt+feed"),
        (ActKind.VAULTED, "", "prompt"),
    ]
    assert acts[0].ts_ns == _t(10.0) and acts[0].confirmed_ns == feed_onsets(feed, "VAULT")[0]


def test_vault_feed_alone_is_timed_by_the_last_press_or_estimated():
    feed = _feed([(11.5, 13.0, "VAULT"), (31.5, 33.0, "VAULT")], 40)
    acts = detect_acts(feed, [PressRead(_t(10.2))])
    second = feed_onsets(feed, "VAULT")[1]
    assert [a.ts_ns for a in acts] == [_t(10.2), second - _t(1.4)]
    assert all(a.kind == ActKind.VAULTED and a.detail == "fast" and a.source == "feed" for a in acts)


def test_busy_presses_are_skill_checks():
    """A press while an action label shows (a skill check) is not the press of a pallet or a vault."""
    feed = _feed([(5.5, 7.0, "PALLET DROP")], 20)
    acts = detect_acts(feed, [PressRead(_t(5.0), (), busy=True)])
    onset = feed_onsets(feed, "PALLET DROP")[0]
    assert len(acts) == 1 and acts[0].source == "feed" and acts[0].ts_ns == onset - _t(0.5)
    # a busy press with VAULT on screen did not vault (2026-12-14_194422 271.2): nothing
    assert detect_acts(_feed([], 20), [PressRead(_t(5.0), ("VAULT",), busy=True)]) == []


def test_a_medkit_offer_does_not_hide_a_pull_down():
    """HEAL SELF (a medkit) shows in the label row next to PULL DOWN: the press still counts (194422 268.6)."""
    feed = _feed([(5.4, 7.0, "PALLET DROP")], 20)
    acts = detect_acts(feed, [PressRead(_t(5.0), ("PULL DOWN",), busy=True)])
    assert [(a.kind, a.ts_ns, a.source) for a in acts] == [(ActKind.PALLET_DROPPED, _t(5.0), "prompt+feed")]


def test_a_lone_drop_word_is_the_pallet_drop_line():
    """OCR returned DROP without PALLET (2026-12-14_201801 532.9); no other score line holds DROP."""
    assert "PALLET DROP" in normalise_feed(["DROP"])
    acts = detect_acts(_feed([(6.0, 8.0, "DROP")], 20), [PressRead(_t(5.0), ("PULL DOWN",))])
    assert [a.source for a in acts] == ["prompt+feed"]


def test_no_feed_line_but_the_pallet_now_offers_vault():
    """The prompt turns from PULL DOWN to VAULT ~1 s after a successful drop (2026-12-14_205553 402.5)."""
    acts = detect_acts(_feed([], 20), [PressRead(_t(5.0), ("PULL DOWN",), after=("VAULT",))])
    assert [(a.kind, a.ts_ns, a.source) for a in acts] == [(ActKind.PALLET_DROPPED, _t(5.0), "prompt")]
    assert acts[0].confidence < 0.9
    # pressed too early: PULL DOWN is still offered afterwards -> no drop (194422 263.1, 223818 871.3)
    assert detect_acts(_feed([], 20), [PressRead(_t(5.0), ("PULL DOWN",), after=("PULL DOWN", "VAULT"))]) == []
    # mashing on after a confirmed drop is not a second drop (231840 170.7 / 171.4)
    feed = _feed([(10.6, 13.0, "PALLET DROP")], 30)
    presses = [PressRead(_t(10.0), ("PULL DOWN",)), PressRead(_t(10.8), ("PULL DOWN",), after=("VAULT",))]
    assert [a.ts_ns for a in detect_acts(feed, presses)] == [_t(10.0)]


def test_a_vault_line_can_come_late():
    """Measured: the VAULT line 0.4-3.7 s after the press (183932 605.7: 3.6 s)."""
    feed = _feed([(13.7, 16.0, "VAULT")], 30)
    acts = detect_acts(feed, [PressRead(_t(10.0), ("VAULT",))])
    assert [(a.detail, a.source) for a in acts] == [("fast", "prompt+feed")]


def test_basement_time_marks_each_exit():
    feed = _feed([(100.0, 103.0, "BASEMENT TIME"), (300.0, 302.0, "BASEMENT")], 400)
    acts = detect_acts(feed, [])
    assert [(a.kind, round(a.ts_ns / S)) for a in acts] == [(ActKind.BASEMENT, 100), (ActKind.BASEMENT, 300)]


def test_a_chase_loop():
    """Drop, vault it, vault it back - the shape of most chases in the recordings."""
    spans = [(10.5, 13.0, "PALLET DROP"), (13.5, 15.5, "VAULT")]
    presses = [
        PressRead(_t(10.0), ("PULL DOWN",)),
        PressRead(_t(12.0), ("FAST VAULT",)),
        PressRead(_t(14.6), ("VAULT",)),
    ]
    acts = detect_acts(_feed(spans, 30), presses)
    assert [a.kind for a in acts] == [ActKind.PALLET_DROPPED, ActKind.VAULTED, ActKind.VAULTED]
    assert [a.detail for a in acts] == ["", "fast", ""]


# --------------------------------------------------------------------------- the reader on drawn frames
cv2 = pytest.importorskip("cv2")

MARK_FEED = (0, 200, 255)  # a drawn score line
MARK_PULL = (255, 0, 200)  # a drawn PULL DOWN prompt
MARK_VAULT = (200, 255, 0)  # a drawn VAULT prompt
NAME = (40, 220, 40)  # a drawn player name in the name column


class _FakeOcr:
    """Returns the text of whichever marker colour covers >= 20 % of the crop."""

    name = "fake"

    def __init__(self) -> None:
        self.calls = 0
        self.saw_name = False

    def read(self, image_bgr: np.ndarray) -> list[OcrResult]:
        self.calls += 1
        out = []
        marks = (
            (MARK_FEED, "PALLET DROP +200"),
            (MARK_PULL, "[SPACE] PULL DOWN"),
            (MARK_VAULT, "[SPACE] VAULT"),
            (NAME, "SOMEPLAYER"),
        )
        for colour, text in marks:
            near = np.abs(image_bgr.astype(np.int16) - np.array(colour, np.int16)).max(axis=2) < 40
            if np.mean(near) >= 0.2:
                out.append(OcrResult(text, 1.0))
                self.saw_name |= colour == NAME
        return out


def _frame(feed: bool = False, prompt: bool = False, vault: bool = False) -> np.ndarray:
    img = np.full((720, 1280, 3), 30, np.uint8)
    regs = load_regions()
    x, y, w, h = regs["survivor_names"].to_pixels(1280, 720)
    img[y : y + h, x : x + w] = NAME
    if feed:
        x, y, w, h = regs["score_feed"].to_pixels(1280, 720)
        img[y : y + h, x : x + w] = MARK_FEED
    if prompt:
        x, y, w, h = regs["interaction_prompt"].to_pixels(1280, 720)
        img[y : y + h, x : x + w] = MARK_PULL
    if vault:
        x, y, w, h = regs["interaction_prompt"].to_pixels(1280, 720)
        img[y : y + h, x : x + w] = MARK_VAULT
    return img


def test_reader_reads_the_prompt_before_the_press_and_the_feed_after():
    ocr = _FakeOcr()
    rd = ActReader(TextSpotter(ocr), load_regions())
    t = 0.0
    while t < 10.0:
        rd.on_frame(_frame(prompt=9.0 <= t < 10.0), _t(t))
        t += 1 / 15
    rd.on_press(_t(10.0))
    calls_after_press = ocr.calls
    while t < 13.0:
        rd.on_frame(_frame(feed=10.5 <= t < 12.5), _t(t))
        t += 1 / 15
    acts = rd.acts()
    assert [(a.kind, a.source) for a in acts] == [(ActKind.PALLET_DROPPED, "prompt+feed")]
    assert rd.presses[0].prompt == ("PULL DOWN",)
    assert not ocr.saw_name  # the name column never reaches the OCR
    # the feed is read at <= 3 Hz, the prompt only around the press (not on every frame)
    assert calls_after_press <= 10 * 3 + 1 + 3 * 2


def test_reader_without_a_prompt_on_screen_reads_nothing():
    rd = ActReader(TextSpotter(_FakeOcr()), load_regions())
    for k in range(30):
        rd.on_frame(_frame(), _t(k / 15))
    assert rd.on_press(_t(2.0)).prompt == ()
    assert rd.acts() == []


def test_reader_checks_the_prompt_again_after_a_pull_down():
    """No score line at all, but the fallen pallet offers VAULT a second later: a drop (source "prompt")."""
    ocr = _FakeOcr()
    rd = ActReader(TextSpotter(ocr), load_regions())
    t = 0.0
    while t < 13.0:
        rd.on_frame(_frame(prompt=9.0 <= t < 10.0, vault=10.8 <= t < 13.0), _t(t))
        if abs(t - 10.0) < 1e-6 or (t < 10.0 <= t + 1 / 15):
            rd.on_press(_t(10.0))
        t += 1 / 15
    assert rd.presses[0].after == ("VAULT",)
    assert [(a.kind, a.source) for a in rd.acts()] == [(ActKind.PALLET_DROPPED, "prompt")]
    assert not ocr.saw_name

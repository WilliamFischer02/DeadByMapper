"""Lane m12/places: the player's own pallet drops, vaults and basement exits from the score feed, the
press-time prompt and the key press (perception/player_acts.py).

Inputs are synthetic: drawn frames with a fake OCR, or read sequences built in code. No game art."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from deadbymapper.capture.regions import candidate_layouts, load_regions, union_region
from deadbymapper.perception.ocr import OcrResult
from deadbymapper.perception.player_acts import (
    ActKind,
    ActReader,
    ActStream,
    FeedSample,
    PressRead,
    detect_acts,
    feed_onsets,
    group_presses,
    load_act_vocab,
    normalise_feed,
)
from deadbymapper.perception.screen_text import TextSpotter, find_phrases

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
    assert "PALLET DROP" not in normalise_feed(["PALLET", "DROP"])  # never joined: the tracker has both words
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


TRACKER = "DROP 1 PALLET(S) WHILE IN CHASE"


def test_the_challenge_tracker_is_never_a_pallet_drop():
    """Review 11: the tracker under the feed holds DROP and PALLET. Neither the phrase finder nor
    normalise_feed may make PALLET DROP of it, and a DROP read does not even confirm a pull-down."""
    _, vocab = load_act_vocab()
    got = normalise_feed(find_phrases([TRACKER], vocab))
    assert "PALLET DROP" not in got and "DROP" not in vocab
    assert "PALLET DROP" in normalise_feed(find_phrases(["PALLET DROP", "+250"], vocab))
    feed = _feed([(6.0, 8.0, "DROP")], 20)
    assert detect_acts(feed, [PressRead(_t(5.0), ("PULL DOWN",))]) == []  # no VAULT after it either
    assert detect_acts(feed, []) == []


def test_a_press_group_is_at_most_two_seconds_long():
    g = group_presses([PressRead(_t(1.0 + 0.4 * k)) for k in range(10)])
    assert [len(x) for x in g] == [6, 4]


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


# --------------------------------------------------------------------------- streaming == batch
def _random_trial(seed: int, secs: float = 240.0) -> tuple[list[FeedSample], list[PressRead]]:
    """Chase-like random input: drops, vaults, mashing, lone DROP reads, basement lines, busy presses."""
    rng = random.Random(seed)
    spans: list[tuple[float, float, str]] = []
    presses: list[PressRead] = []
    t = 5.0
    while t < secs - 10:
        r = rng.random()
        if r < 0.25:  # a pull-down, maybe mashed, maybe scored, maybe re-read
            presses.append(PressRead(_t(t), ("PULL DOWN",), after=rng.choice([(), ("VAULT",), ("PULL DOWN",)])))
            if rng.random() < 0.5:
                presses.append(PressRead(_t(t + rng.uniform(0.2, 0.9)), rng.choice([(), ("PULL DOWN",)])))
            if rng.random() < 0.8:
                a = t + rng.uniform(0.3, 2.4)
                spans.append((a, a + rng.uniform(1.5, 3.5), rng.choice(["PALLET DROP", "DROP", "KILLER STUN"])))
        elif r < 0.5:
            presses.append(PressRead(_t(t), rng.choice([("VAULT",), ("FAST VAULT",), ()])))
            if rng.random() < 0.6:
                a = t + rng.uniform(0.4, 3.7)
                spans.append((a, a + rng.uniform(1.5, 3.0), "VAULT"))
        elif r < 0.6:
            spans.append((t, t + 2.5, rng.choice(["BASEMENT TIME", "PALLET DROP", "VAULT"])))
        elif r < 0.8:  # skill checks / wiggling
            for k in range(rng.randint(1, 8)):
                presses.append(PressRead(_t(t + 0.3 * k), (), busy=True))
        t += rng.uniform(0.5, 9.0)
    return _feed(spans, secs, hz=2.0), presses


@pytest.mark.parametrize("seed", range(40))
def test_streaming_emits_exactly_the_batch_acts_once(seed):
    feed, presses = _random_trial(seed)
    batch = detect_acts(feed, presses)
    st = ActStream()
    got = []
    fi = pi = 0
    now = 0
    end = max([x.ts_ns for x in feed] + [p.ts_ns for p in presses]) + _t(1)
    while now <= end:  # inputs arrive in time order, polled at 10 Hz
        while fi < len(feed) and feed[fi].ts_ns <= now:
            st.feed.append(feed[fi])
            fi += 1
        # a press is known with the next frame; its after-read is done 1.75 s later
        while pi < len(presses) and presses[pi].ts_ns + (_t(1.75) if presses[pi].after else 0) <= now:
            st.presses.append(presses[pi])
            pi += 1
        got += st.poll(now)
        now += _t(0.1)
    got += st.flush(now)
    key = lambda a: (a.ts_ns, str(a.kind), a.detail, a.source)  # noqa: E731
    assert sorted(got, key=key) == sorted(batch, key=key)
    assert len({(str(a.kind), a.ts_ns) for a in got}) == len(got)  # each once
    assert len(st.feed) == 0 and len(st.presses) == 0  # flushed: nothing of the trial stays


def test_streaming_keeps_a_bounded_history():
    st = ActStream()
    for k in range(3000):  # 25 minutes of 2 Hz reads, presses every 3 s
        t = _t(k * 0.5)
        st.feed.append(FeedSample(t, ("VAULT",) if k % 40 == 0 else ()))
        if k % 6 == 0:
            st.presses.append(PressRead(t, ("VAULT",)))
        st.poll(t)
    assert len(st.feed) <= 81 and len(st.presses) <= 14 and len(st._emitted) <= 64 + 20


# --------------------------------------------------------------------------- the reader on drawn frames
cv2 = pytest.importorskip("cv2")

MARK_PULL = (255, 0, 200)  # a drawn PULL DOWN prompt
MARK_VAULT = (200, 255, 0)  # a drawn VAULT prompt
NAME = (40, 220, 40)  # a drawn player name in the name column


class _ActOcr:
    """Fake OCR: white strokes -> a score line; marker colours -> prompts. Remembers any name pixel."""

    name = "fake"

    def __init__(self, feed_line: str = "PALLET DROP +200") -> None:
        self.feed_line = feed_line
        self.calls = 0
        self.saw_name = False

    def read(self, image_bgr: np.ndarray) -> list[OcrResult]:
        self.calls += 1
        px = image_bgr.reshape(-1, 3).astype(np.int16)
        if (np.abs(px - np.array(NAME, np.int16)).max(axis=1) < 12).any():
            self.saw_name = True
        if image_bgr.shape[2] == 3 and (image_bgr.min(axis=2) > 230).mean() >= 0.01:
            return [OcrResult(self.feed_line, 1.0)]
        for colour, text in ((MARK_PULL, "[SPACE] PULL DOWN"), (MARK_VAULT, "[SPACE] VAULT")):
            near = np.abs(image_bgr.astype(np.int16) - np.array(colour, np.int16)).max(axis=2) < 40
            if np.mean(near) >= 0.2:
                return [OcrResult(text, 1.0)]
        return []


def _draw_feed(img: np.ndarray, region, text: str = "PALLET DROP") -> None:
    x, y, w, h = region.to_pixels(img.shape[1], img.shape[0])
    cv2.putText(img, text, (x + w // 6, y + h // 3), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


def _frame(feed: bool = False, prompt: bool = False, vault: bool = False, w: int = 1280, h: int = 720) -> np.ndarray:
    img = np.full((h, w, 3), 30, np.uint8)
    regs = load_regions()
    x, y, rw, rh = regs["survivor_names"].to_pixels(w, h)
    img[y : y + rh, x : x + rw] = NAME
    if feed:
        _draw_feed(img, regs["score_feed"])
    for on, colour in ((prompt, MARK_PULL), (vault, MARK_VAULT)):
        if on:
            x, y, rw, rh = regs["interaction_prompt"].to_pixels(w, h)
            img[y : y + rh, x : x + rw] = colour
    return img


def _run(rd: ActReader, script, t0: float, t1: float, presses=(), fps: float = 10.0) -> list:
    acts = []
    t = t0
    pend = sorted(presses)
    while t < t1:
        ts = _t(t)
        rd.on_frame(script(t), ts)
        while pend and _t(pend[0]) <= ts:
            rd.on_press(_t(pend.pop(0)))
        acts += rd.poll(ts)
        t += 1 / fps
    return acts


def test_reader_reads_the_prompt_before_the_press_and_the_feed_after():
    ocr = _ActOcr()
    rd = ActReader(TextSpotter(ocr), load_regions())
    acts = _run(rd, lambda t: _frame(prompt=9.0 <= t < 10.0, feed=10.5 <= t < 12.5), 0.0, 20.0, presses=[10.0])
    assert [(a.kind, a.source, a.ts_ns) for a in acts] == [(ActKind.PALLET_DROPPED, "prompt+feed", _t(10.0))]
    assert rd.presses[0].prompt == ("PULL DOWN",)
    assert not ocr.saw_name  # the name column never reaches the OCR


def test_reader_reads_the_prompt_nearest_to_the_press_first():
    """A window's VAULT can show for only the last frames before the press (2026-11-11_174648 157.23)."""
    ocr = _ActOcr()
    rd = ActReader(TextSpotter(ocr), load_regions())
    acts = _run(rd, lambda t: _frame(vault=9.8 <= t < 10.0), 0.0, 20.0, presses=[10.0])
    assert rd.presses[0].prompt == ("VAULT",)
    assert [(a.kind, a.source) for a in acts] == [(ActKind.VAULTED, "prompt")]


def test_a_prompt_press_reads_the_feed_more_often_for_a_moment():
    rd = ActReader(TextSpotter(_ActOcr()), load_regions(), gate=False)
    _run(rd, lambda t: _frame(prompt=9.0 <= t < 10.0), 0.0, 20.0, presses=[10.0])
    times = [x.ts_ns / S for x in rd.feed]
    during = [t for t in times if 10.0 < t <= 14.5]
    assert len(during) >= 20  # ~5 Hz for 4.5 s
    assert len([t for t in times if 15.0 <= t < 20.0]) <= 11  # back to 2 Hz
    plain = ActReader(TextSpotter(_ActOcr()), load_regions(), gate=False)
    _run(plain, lambda t: _frame(), 0.0, 20.0, presses=[10.0])  # no prompt: no boost
    assert len([x for x in plain.feed if 10.0 < x.ts_ns / S <= 14.5]) <= 10


def test_reader_checks_the_prompt_again_after_a_pull_down():
    """No score line at all, but the fallen pallet offers VAULT a second later: a drop (source "prompt")."""
    ocr = _ActOcr()
    rd = ActReader(TextSpotter(ocr), load_regions())
    acts = _run(rd, lambda t: _frame(prompt=9.0 <= t < 10.0, vault=10.8 <= t < 13.0), 0.0, 20.0, presses=[10.0])
    assert rd.presses[0].after == ("VAULT",)
    assert [(a.kind, a.source) for a in acts] == [(ActKind.PALLET_DROPPED, "prompt")]


def test_reader_without_a_prompt_on_screen_reads_nothing():
    rd = ActReader(TextSpotter(_ActOcr()), load_regions())
    assert _run(rd, lambda t: _frame(), 0.0, 12.0, presses=[2.0]) == []
    assert rd.presses[0].prompt == ()


def test_the_gate_skips_the_ocr_when_the_feed_is_empty_or_unchanged():
    ocr = _ActOcr()
    rd = ActReader(TextSpotter(ocr), load_regions())
    _run(rd, lambda t: _frame(feed=5.0 <= t < 9.0), 0.0, 20.0)  # 2 Hz: 40 feed reads due
    c = rd.cost
    assert c.feed_ocr + c.feed_skipped_dark + c.feed_skipped_same == 40
    assert c.feed_ocr <= 2 and c.feed_skipped_dark >= 30 and c.feed_skipped_same >= 6
    assert ocr.calls == c.feed_ocr  # no prompt reads without a press
    # the reused read still makes the line one onset at 5.0 s
    (onset,) = feed_onsets(rd.feed, "PALLET DROP")
    assert _t(5.0) <= onset <= _t(5.5)
    ungated = ActReader(TextSpotter(_ActOcr()), load_regions(), gate=False)
    _run(ungated, lambda t: _frame(feed=5.0 <= t < 9.0), 0.0, 20.0)
    assert ungated.cost.feed_ocr == 40 and [x.phrases for x in ungated.feed] == [x.phrases for x in rd.feed]


def test_kept_crops_are_small_and_dropped_at_reset():
    rd = ActReader(TextSpotter(_ActOcr()), load_regions())
    _run(rd, lambda t: _frame(), 0.0, 5.0)
    assert 0 < len(rd._recent) <= 12
    assert all(c.size < 1280 * 720 * 3 // 50 for _, c in rd._recent)  # the prompt box, not the frame
    rd.reset()
    assert rd._recent == [] and rd.feed == [] and rd.presses == []


@pytest.mark.parametrize("size", [(1024, 768), (1280, 1024), (1280, 800)])
def test_the_score_feed_never_reads_a_name_column_while_the_layout_is_open(size):
    """Undecided layout: the feed is read through the UNION of the candidates' boxes - and every candidate's
    name column inside it is blacked out (the spotter's default: all candidates)."""
    w, h = size
    base = load_regions()
    cands = candidate_layouts(w, h)
    assert len(cands) > 1
    union = {k: union_region([c.region(base[k]) for c in cands]) for k in ("score_feed", "interaction_prompt")}
    img = np.full((h, w, 3), 30, np.uint8)
    for c in cands:  # a name wherever any candidate puts the column, white text all over the feed union
        x, y, rw, rh = c.region(base["survivor_names"]).to_pixels(w, h)
        img[y : y + rh, x : x + rw] = NAME
    _draw_feed(img, union["score_feed"])
    ocr = _ActOcr()
    rd = ActReader(TextSpotter(ocr), union)
    for k in range(10):
        rd.on_frame(img, _t(k * 0.6))
    rd.on_press(_t(6.0))
    assert ocr.calls >= 1 and not ocr.saw_name


# --------------------------------------------------------------------------- the whole pipeline
def test_the_pipeline_reads_acts_in_a_trial_only_and_forgets_them_after(registry):
    from deadbymapper.core.events import PlaceObserved
    from deadbymapper.perception.pipeline import PerceptionPipeline
    from test_perception_live import MarkerOcr, hud_frame, intro_frame, tally_frame

    class Ocr(MarkerOcr):
        def read(self, image_bgr):
            got = _ActOcr.read(self.acts, image_bgr)
            return got or super().read(image_bgr)

    ocr = Ocr()
    ocr.acts = _ActOcr()
    pipe = PerceptionPipeline(registry, ocr, flow_enabled=False, heart_enabled=False)
    regs = pipe.regions
    out = []

    def hud(t):
        img = hud_frame(int(t * 10) % 7)
        if 9.0 <= t < 10.0:
            x, y, rw, rh = regs["interaction_prompt"].to_pixels(img.shape[1], img.shape[0])
            img[y : y + rh, x : x + rw] = MARK_PULL
        if 10.6 <= t < 13.0:
            _draw_feed(img, regs["score_feed"])
        return img

    t = 0.0
    pipe.on_press(_t(0.5))  # before the trial: forgotten at the trial start
    while t < 30.0:
        img = intro_frame(1) if t < 2.0 else hud(t)
        if abs(t - 10.0) < 1e-6:
            pipe.on_press(_t(10.0))
        out += pipe.process(img, _t(t)).events
        t = round(t + 0.1, 3)
    places = [e for e in out if isinstance(e, PlaceObserved)]
    assert [(e.kind, e.act_ns, e.source) for e in places] == [("pallet_dropped", _t(10.0), "prompt+feed")]
    assert places[0].ts_ns >= _t(10.6)  # published when settled, placed at the press
    for k in range(4):
        out += pipe.process(tally_frame(k), _t(30.0 + 0.5 * k)).events
    assert not pipe.in_trial
    assert pipe.acts.feed == [] and pipe.acts.presses == [] and pipe.acts._recent == []
    assert not ocr.acts.saw_name


def test_presses_while_downed_are_not_acts(registry):
    from deadbymapper.perception.pipeline import PerceptionPipeline
    from test_perception_live import MarkerOcr, hud_frame, intro_frame

    pipe = PerceptionPipeline(registry, MarkerOcr(), flow_enabled=False, heart_enabled=False)
    pipe.process(intro_frame(1), 0)
    pipe.process(hud_frame(1), _t(2.0))
    pipe.portraits.states[0] = "downed"
    pipe.on_press(_t(2.05))
    pipe.process(hud_frame(2), _t(2.1))
    assert pipe.acts.presses == []
    pipe.portraits.states[0] = "healthy"
    pipe.on_press(_t(2.15))
    pipe.process(hud_frame(3), _t(2.2))
    assert [p.ts_ns for p in pipe.acts.presses] == [_t(2.15)]


def test_the_service_queues_presses_of_the_bound_key_only_and_ignores_auto_repeat(registry):
    from deadbymapper.capture.base import FrameMailbox
    from deadbymapper.core.bus import EventBus
    from deadbymapper.core.clock import ManualClock
    from deadbymapper.core.events import KeyEvent
    from deadbymapper.input.keymap import Action, KeyMap
    from deadbymapper.perception.ocr import NullOcr
    from deadbymapper.perception.service import PerceptionService

    km = KeyMap.load()
    km.bindings[Action.RUSH] = {0x46}  # the player bound vault / pallet to F: read from the KeyMap, not 0x20
    bus = EventBus(synchronous=True)
    svc = PerceptionService(bus, ManualClock(), FrameMailbox(), registry, ocr_factory=NullOcr, keymap=km)
    for ts, vk, down in [(1, 0x46, True), (2, 0x46, True), (3, 0x46, True), (4, 0x46, False), (5, 0x46, True)]:
        bus.publish(KeyEvent(ts_ns=ts, vk=vk, down=down))
    bus.publish(KeyEvent(ts_ns=6, vk=0x20, down=True))  # space is not the bound key here
    assert list(svc._presses) == [1, 5]
    svc.step(np.zeros((720, 1280, 3), np.uint8), 10)  # handed to the pipeline with the next frame
    assert not svc._presses and list(svc.pipeline._presses) == []  # not in a trial: dropped


def test_the_pipeline_points_the_act_reader_at_the_union_while_the_layout_is_open(registry):
    from deadbymapper.perception.pipeline import PerceptionPipeline
    from test_perception_live import MarkerOcr

    pipe = PerceptionPipeline(registry, MarkerOcr(), flow_enabled=False, heart_enabled=False)
    pipe.process(np.full((768, 1024, 3), 40, np.uint8), 0)  # 4:3: four candidate layouts, none decided
    union = pipe.classifier.union_regions
    assert union, "the layout should be open at 4:3"
    assert pipe.acts.feed_region == union["score_feed"]
    assert pipe.acts.prompt_region == union["interaction_prompt"]


def _feed_pipe(registry):
    from deadbymapper.perception.pipeline import PerceptionPipeline
    from test_perception_live import MarkerOcr

    class Ocr(MarkerOcr):
        def read(self, image_bgr):
            got = _ActOcr.read(self.acts, image_bgr)
            return got or super().read(image_bgr)

    ocr = Ocr()
    ocr.acts = _ActOcr()
    return PerceptionPipeline(registry, ocr, flow_enabled=False, heart_enabled=False)


def _with_feed(img, pipe):
    _draw_feed(img, pipe.regions["score_feed"])
    return img


def test_the_feed_is_not_read_in_a_trial_that_did_not_begin_on_screen(registry):
    """Review 11: SPECTATE from the scoreboard (or a late start) shows a trial HUD that may be another
    player's - no intro, no loading screen before it: the feed and the prompt stay closed."""
    from test_perception_live import hud_frame

    pipe = _feed_pipe(registry)
    for k in range(40):
        pipe.process(_with_feed(hud_frame(k % 5), pipe), _t(k * 0.25))
        pipe.on_press(_t(k * 0.25 + 0.1))
    assert pipe.in_trial and not pipe._acts_open
    assert pipe.acts.feed == [] and pipe.acts.presses == [] and pipe.acts._recent == []


def test_the_feed_is_read_in_trial_frames_only_and_never_after_the_own_death(registry):
    """Review 11 (a): menus / scoreboard (own name plate) are never read; after the player's own death the
    screen may follow another survivor - what was seen is settled, then nothing more is read."""
    from deadbymapper.core.events import PlaceObserved
    from test_perception_live import hud_frame, intro_frame, tally_frame

    pipe = _feed_pipe(registry)
    out = []
    pipe.process(intro_frame(1), 0)
    t = 0.5
    while t < 6.0:  # a scored pallet drop at 3 s
        img = hud_frame(int(t * 10) % 5)
        if 2.0 <= t < 3.0:
            x, y, rw, rh = pipe.regions["interaction_prompt"].to_pixels(img.shape[1], img.shape[0])
            img[y : y + rh, x : x + rw] = MARK_PULL
        if 3.5 <= t < 5.5:
            _with_feed(img, pipe)
        if abs(t - 3.0) < 1e-6:
            pipe.on_press(_t(3.0))
        out += pipe.process(img, _t(t)).events
        t = round(t + 0.1, 3)
    n_feed = len(pipe.acts.feed)
    assert n_feed > 0
    pipe.portraits.states[0] = "dead"  # the own portrait says dead
    out += pipe.process(_with_feed(hud_frame(1), pipe), _t(6.1)).events
    assert [(e.kind, e.act_ns) for e in out if isinstance(e, PlaceObserved)] == [("pallet_dropped", _t(3.0))]
    assert not pipe._acts_open and pipe.acts.feed == [] and pipe.acts._recent == []
    calls = pipe.acts.cost.feed_ocr
    for k in range(20):  # spectating someone else: their feed is not read
        pipe.portraits.states[0] = "dead"
        pipe.process(_with_feed(hud_frame(k % 5), pipe), _t(6.2 + 0.25 * k))
    assert pipe.acts.cost.feed_ocr == calls and pipe.acts.feed == []
    for k in range(4):  # the scoreboard, white text where the feed would be: never read
        pipe.process(_with_feed(tally_frame(k), pipe), _t(12.0 + 0.5 * k))
    assert pipe.acts.cost.feed_ocr == calls


def test_the_feed_box_leaves_the_key_hints_and_most_of_the_own_name_plate_out():
    """Review 11 (b), measured: the first feed line's text lies at y 0.10-0.135 (47 % of all feed stroke
    pixels above 0.120 on 390 frames), so blacking out own_name_plate (y < 0.120) would cut the main line.
    The box starts under the key hints (y 0.06-0.08); the remaining overlap (13 %) is carried by the rule
    above: in_match frames of a trial that began on screen, before the own death."""
    from deadbymapper.capture.regions import HudLayout

    base = load_regions()
    lay = HudLayout.for_frame("box", 1280, 720, 1.0)
    f = lay.region(base["score_feed"]).to_pixels(1280, 720)
    n = lay.region(base["own_name_plate"]).to_pixels(1280, 720)
    assert base["score_feed"].y >= 0.095
    ox = max(0, min(f[0] + f[2], n[0] + n[2]) - max(f[0], n[0]))
    oy = max(0, min(f[1] + f[3], n[1] + n[3]) - max(f[1], n[1]))
    assert ox * oy / (f[2] * f[3]) < 0.14


def test_nothing_is_read_for_acts_while_the_trial_layout_is_open(registry):
    """Review 11 (B): at 16:10, while undecided, the union of the feed boxes reaches the challenge tracker
    under the feed. No feed read, no prompt read, nothing queued until the trial layout is decided - and
    the tracker drawn there never becomes a pallet."""
    from deadbymapper.core.events import PlaceObserved
    from deadbymapper.perception.pipeline import PerceptionPipeline
    from test_hud_aspect import FakeOcr, H, W, _noise, boxed, hud_scene

    class Ocr(FakeOcr):
        def read(self, image_bgr):
            return _ActOcr.read(self.acts, image_bgr) or super().read(image_bgr)

    ocr = Ocr()
    ocr.acts = _ActOcr(feed_line=TRACKER)
    pipe = PerceptionPipeline(registry, ocr, flow_enabled=False, heart_enabled=False)

    def tracker(img):
        y = 40 + round(0.285 * (H - 80))  # under the feed in the trial's 16:9 picture
        cv2.putText(img, "DROP 1 PALLET", (round(0.76 * W), y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return img

    intro = boxed(_noise(5, 40, 110))
    intro[:80] = 0
    intro[H - 80 :] = 0
    t, out, open_seen, decided_seen = 0, [], 0, 0
    for _ in range(10):
        out += pipe.process(intro, t).events
        t += S // 5
    for k in range(60):
        img = tracker(boxed(hud_scene("box", k % 3)))
        x, y, rw, rh = pipe.regions["interaction_prompt"].to_pixels(W, H)
        img[y : y + rh, x : x + rw] = MARK_PULL
        pipe.on_press(t - S // 10)
        undecided = "score_feed" in pipe.classifier.union_regions
        out += pipe.process(img, t).events
        if undecided and "score_feed" in pipe.classifier.union_regions:
            open_seen += 1
            assert pipe.acts.feed == [] and pipe.acts.presses == [] and pipe.acts.cost.prompt_ocr == 0
            assert len(pipe._presses) == 0
        elif not undecided:
            decided_seen += 1
        t += S // 5
    assert open_seen >= 1 and decided_seen >= 10  # both phases happened
    assert len(pipe.acts.feed) > 0  # read once decided
    assert not any(isinstance(e, PlaceObserved) for e in out)


def test_a_menu_in_the_trial_closes_the_acts_unless_the_player_was_in_play(registry):
    """Review 11 (A): a scoreboard misread as the menu, then SPECTATE, would keep the acts open. After an
    in-trial menu they stay open only if the own status was last healthy / injured and generators were
    left; otherwise closed for this trial."""
    from test_perception_live import hud_frame, intro_frame, menu_frame

    for own, gens, stays in (("healthy", 3, True), ("injured", 1, True), ("hooked", 3, False), ("healthy", 0, False)):
        pipe = _feed_pipe(registry)
        pipe.process(intro_frame(1), 0)
        pipe.process(hud_frame(1), _t(0.5))
        assert pipe._acts_open
        pipe.portraits.states[0] = own
        pipe.gens.value = gens
        pipe.process(menu_frame(), _t(1.0))
        assert pipe.in_trial  # the Esc menu does not end the trial
        assert pipe._acts_open is stays, (own, gens)
        pipe.process(hud_frame(2), _t(1.5))
        assert pipe._acts_open is stays
        if not stays:
            assert pipe.acts.feed == [] and pipe.acts._recent == []

"""Checkpoints (perception/checkpoints.py): one per visit of the player to a generator / gate switch / hook."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from deadbymapper.capture.regions import load_regions
from deadbymapper.perception.checkpoints import (
    CheckpointKind,
    CheckpointTracker,
    OfferReader,
    load_offer_vocab,
)
from deadbymapper.perception.ocr import OcrResult
from deadbymapper.perception.screen_text import TextSpotter

S = 1_000_000_000
GEN = CheckpointKind.GENERATOR


def _t(s: float) -> int:
    return int(round(s * S))


def _run(tr: CheckpointTracker, script, t0: float, t1: float, hz: float = 4.0):
    """script(t) -> kwargs for update; returns the checkpoints emitted."""
    out = []
    t = t0
    while t < t1:
        out += tr.update(_t(t), **script(t))
        t = round(t + 1 / hz, 6)
    return out


def test_one_label_read_opens_a_visit_at_once():
    """A one-second touch in a chase reads REPAIR once (2026-12-14_204348 215.2): that is a checkpoint."""
    tr = CheckpointTracker()
    got = _run(tr, lambda t: {"label": ("REPAIR",) if abs(t - 5.0) < 0.1 else ()}, 0.0, 20.0)
    assert [(c.kind, c.ts_ns, c.source, c.confidence) for c in got] == [(GEN, _t(5.0), "label", 0.9)]


def test_an_offer_alone_is_a_checkpoint_with_lower_confidence():
    tr = CheckpointTracker()
    got = _run(tr, lambda t: {"offer": ("REPAIR",) if 3.0 <= t < 4.0 else ()}, 0.0, 20.0)
    assert [(c.kind, c.source, c.confidence) for c in got] == [(GEN, "offer", 0.75)]
    assert got[0].ts_ns == _t(3.0)


def test_a_long_repair_with_flickering_label_is_one_checkpoint():
    def script(t):
        if 10.0 <= t < 60.0:
            return {"label": ("REPAIR",) if int(t * 3) % 4 else (), "bar": not int(t * 3) % 4}
        return {}

    tr = CheckpointTracker()
    got = _run(tr, script, 0.0, 80.0)
    assert len(got) == 1 and got[0].ts_ns == _t(10.0)
    assert [(v.start_ns, v.why) for v in tr.closed] == [(_t(10.0), "gap")]


def test_the_bar_keeps_a_visit_alive_but_never_opens_one():
    """Snow behind the label: REPAIR unreadable for seconds while the bar shows (2026-12-14_204348 165-169)."""
    tr = CheckpointTracker()
    got = _run(
        tr,
        lambda t: {"label": ("REPAIR",) if t < 10.5 or 25.0 <= t < 26 else (), "bar": 10.5 <= t < 25.0},
        10.0,
        40.0,
    )
    assert len(got) == 1
    tr2 = CheckpointTracker()
    assert _run(tr2, lambda t: {"bar": True}, 0.0, 30.0) == []  # a CHAIN or a heal bar is no generator


def test_a_pause_longer_than_the_gap_is_a_new_visit_without_movement_keys():
    tr = CheckpointTracker(gap_s=6.0)
    got = _run(tr, lambda t: {"label": ("REPAIR",) if t < 5 or 13 <= t < 15 else ()}, 0.0, 30.0)
    assert [c.ts_ns for c in got] == [_t(0.0), _t(13.0)]
    assert [c.visit for c in got] == [0, 1]


def test_with_movement_keys_a_visit_ends_only_when_the_player_walked_away():
    def stay(t):  # a 10 s pause at the generator (no keys), then repairing again
        return {"label": ("REPAIR",) if t < 5 or 15 <= t < 17 else (), "moving": False}

    assert len(_run(CheckpointTracker(), stay, 0.0, 30.0)) == 1

    def leave(t):  # walking 4 s, then REPAIR again: another generator (or the same one again - not ours to say)
        return {"label": ("REPAIR",) if t < 5 or 12 <= t < 14 else (), "moving": 6 <= t < 10}

    got = _run(CheckpointTracker(), leave, 0.0, 30.0)
    assert [c.ts_ns for c in got] == [_t(0.0), _t(12.0)]
    assert all(c.revisit_of == -1 for c in got)

    def round_the_side(t):  # 2 s of walking round the generator to another side (204348 187-190)
        return {"label": ("REPAIR",) if t < 5 or 8 <= t < 10 else (), "moving": 5.5 <= t < 7.5}

    assert len(_run(CheckpointTracker(), round_the_side, 0.0, 30.0)) == 1


def test_being_downed_ends_the_visit():
    def script(t):
        if t < 5:
            return {"label": ("REPAIR",)}
        if t < 8:
            return {"own": "downed"}
        return {"label": ("REPAIR",) if t < 9 else ()}

    tr = CheckpointTracker(gap_s=20.0)
    got = _run(tr, script, 0.0, 15.0)
    assert len(got) == 2
    assert tr.closed[0].why == "away"


def test_a_counter_drop_as_the_repair_stops_ends_that_generator():
    """Completed at 20 s, the player walks 3 s to the next one: two checkpoints even inside the gap."""

    def script(t):
        return {"label": ("REPAIR",) if t < 20 or 23 <= t < 30 else (), "gens": 4 if t < 20.1 else 3}

    tr = CheckpointTracker(gap_s=6.0)
    got = _run(tr, script, 0.0, 40.0)
    assert [c.ts_ns for c in got] == [_t(0.0), _t(23.0)]
    assert tr.closed[0].why == "done"

    def teammate(t):  # a teammate's generator done while the player repairs on: the same visit
        return {"label": ("REPAIR",) if t < 30 else (), "gens": 4 if t < 15 else 3}

    assert len(_run(CheckpointTracker(), teammate, 0.0, 40.0)) == 1


def test_kinds_are_tracked_separately_and_counted_together():
    def script(t):
        if t < 3:
            return {"label": ("REPAIR",)}
        if 20 <= t < 23:
            return {"label": ("OPEN ESCAPE",)}
        if 40 <= t < 42:
            return {"label": ("UNHOOK",)}
        if 50 <= t < 51:
            return {"offer": ("OPEN ESCAPE",)}
        return {}

    got = _run(CheckpointTracker(), script, 0.0, 60.0)
    assert [(c.kind, c.visit, c.source) for c in got] == [
        (GEN, 0, "label"),
        (CheckpointKind.EXIT_GATE, 1, "label"),
        (CheckpointKind.HOOK, 2, "label"),
        (CheckpointKind.EXIT_GATE, 3, "offer"),
    ]


def test_heal_and_locker_words_are_no_checkpoints():
    script = lambda t: {"label": ("HEAL", "BEING HEALED"), "offer": ("HIDE", "PULL DOWN", "VAULT")}  # noqa: E731
    assert _run(CheckpointTracker(), script, 0.0, 10.0) == []


def test_the_offer_vocabulary_is_the_verified_checkpoint_offers():
    assert set(load_offer_vocab()) == {"REPAIR", "OPEN ESCAPE"}


# --------------------------------------------------------------------------- reading the offer row
NAME = (40, 220, 40)


class _OfferOcr:
    """Fake OCR: white strokes in a crop -> an offer line with a NAME in it (never returned by the spotter)."""

    name = "fake"

    def __init__(self, text: str = "M1 REPAIR somebody") -> None:
        self.text = text
        self.calls = 0
        self.saw_name = False

    def read(self, image_bgr: np.ndarray) -> list[OcrResult]:
        self.calls += 1
        px = image_bgr.reshape(-1, 3).astype(np.int16)
        if (np.abs(px - np.array(NAME, np.int16)).max(axis=1) < 12).any():
            self.saw_name = True
        white = (image_bgr.min(axis=2) > 230).mean() if image_bgr.ndim == 3 else 0.0
        if 0.01 <= white <= 0.3:  # light strokes on a dark row (a binarised crop is mostly white: not an offer)
            return [OcrResult(self.text, 1.0)]
        return []


def _frame(offer: bool, w: int = 1280, h: int = 720) -> np.ndarray:
    img = np.full((h, w, 3), 30, np.uint8)
    regs = load_regions()
    x, y, rw, rh = regs["survivor_names"].to_pixels(w, h)
    img[y : y + rh, x : x + rw] = NAME
    if offer:
        x, y, rw, rh = regs["interaction_prompt"].to_pixels(w, h)
        cv2.putText(img, "REPAIR", (x + rw // 3, y + 3 * rh // 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def test_the_offer_reader_is_rate_limited_gated_and_whitelisted():
    ocr = _OfferOcr()
    rd = OfferReader(TextSpotter(ocr), load_regions()["interaction_prompt"], hz=2.0)
    reads = []
    t = 0.0
    while t < 10.0:
        got = rd.read(_frame(offer=4.0 <= t < 6.0), _t(t))
        if got is not None:
            reads.append((round(t, 1), got))
        t = round(t + 0.1, 3)
    assert len(reads) == 20  # 2 Hz
    assert {g for _, g in reads} == {(), ("REPAIR",)}  # only the whitelisted phrase, never the name
    assert [t for t, g in reads if g] == [4.0, 4.5, 5.0, 5.5]
    assert ocr.calls == 1  # dark row: no OCR; the same offer again: the last read stands
    assert rd.cost.skipped_dark == 16 and rd.cost.skipped_same == 3
    assert not ocr.saw_name


# --------------------------------------------------------------------------- the pipeline
@pytest.fixture
def pipe_parts(registry):
    from deadbymapper.perception.pipeline import PerceptionPipeline
    from test_perception_live import MARK_REPAIR, MarkerOcr, hud_frame, intro_frame, tally_frame

    class Ocr(MarkerOcr):
        def read(self, image_bgr):
            return super().read(image_bgr) or _OfferOcr.read(self.offer, image_bgr)

    ocr = Ocr()
    ocr.offer = _OfferOcr()
    pipe = PerceptionPipeline(registry, ocr, flow_enabled=False, heart_enabled=False)
    return pipe, ocr, MARK_REPAIR, hud_frame, intro_frame, tally_frame


def _offer_on(img, regs):
    x, y, rw, rh = regs["interaction_prompt"].to_pixels(img.shape[1], img.shape[0])
    cv2.putText(img, "REPAIR", (x + rw // 3, y + 3 * rh // 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def test_the_pipeline_reports_each_visit_once_in_a_trial_that_began_on_screen(pipe_parts):
    pipe, ocr, MARK_REPAIR, hud_frame, intro_frame, tally_frame = pipe_parts
    cps = []
    t = 0.0
    while t < 60.0:
        if t < 2.0:
            img = intro_frame(1)
        else:
            img = hud_frame(int(t * 10) % 7, label=MARK_REPAIR if 10.0 <= t < 11.0 or 40.0 <= t < 50.0 else None)
            if 30.0 <= t < 31.5:  # standing next to a generator, not repairing
                img = _offer_on(img, pipe.regions)
        cps += pipe.process(img, _t(t)).checkpoints
        t = round(t + 0.1, 3)
    assert [(c.kind, c.source) for c in cps] == [(GEN, "label"), (GEN, "offer"), (GEN, "label")]
    assert _t(10.0) <= cps[0].ts_ns <= _t(10.4) and _t(30.0) <= cps[1].ts_ns <= _t(30.6)
    for k in range(4):
        pipe.process(tally_frame(k), _t(60.0 + 0.5 * k))
    assert not pipe.in_trial and not pipe.checkpoints.open_kinds
    assert not ocr.offer.saw_name


def test_no_checkpoints_in_a_trial_entered_from_the_scoreboard(pipe_parts):
    """SPECTATE: the HUD comes up without an intro or a loading screen - another player's camera and prompts."""
    pipe, _ocr, MARK_REPAIR, hud_frame, _intro, _tally = pipe_parts
    cps = []
    for k in range(100):
        cps += pipe.process(hud_frame(k % 7, label=MARK_REPAIR), _t(100.0 + 0.1 * k)).checkpoints
    assert pipe.in_trial and cps == []


def test_the_service_hands_the_movement_keys_to_the_pipeline(registry):
    from deadbymapper.capture.base import FrameMailbox
    from deadbymapper.core.bus import EventBus
    from deadbymapper.core.clock import ManualClock
    from deadbymapper.core.events import KeyEvent
    from deadbymapper.input.keymap import Action, KeyMap
    from deadbymapper.perception.ocr import NullOcr
    from deadbymapper.perception.service import PerceptionService

    km = KeyMap.load()
    km.bindings[Action.MOVE_FORWARD] = {0x45}  # E: read from the KeyMap, not a fixed W
    bus = EventBus(synchronous=True)
    svc = PerceptionService(bus, ManualClock(), FrameMailbox(), registry, ocr_factory=NullOcr, keymap=km)
    bus.publish(KeyEvent(ts_ns=1, vk=0x45, down=True))
    svc.step(np.zeros((720, 1280, 3), np.uint8), 10)
    assert svc.pipeline._moving is True
    bus.publish(KeyEvent(ts_ns=20, vk=0x45, down=False))
    bus.publish(KeyEvent(ts_ns=21, vk=0x57, down=True))  # W is not bound to movement here
    svc.step(np.zeros((720, 1280, 3), np.uint8), 30)
    assert svc.pipeline._moving is False


def test_the_offline_timeline_replays_the_recorded_movement_keys():
    from deadbymapper.core.events import KeyEvent
    from deadbymapper.learning.learners.trial_timeline import _with_movement

    class Session:
        def __init__(self, keys):
            self.keys = keys

        def events_of(self, cls):
            assert cls is KeyEvent
            return self.keys

    class Pipe:
        def __init__(self):
            self.moves = []

        def on_move(self, held):
            self.moves.append(held)

    frames = [(_t(t), None) for t in range(6)]
    keys = [KeyEvent(ts_ns=_t(1.5), vk=0x57, down=True), KeyEvent(ts_ns=_t(3.5), vk=0x57, down=False)]
    keys += [KeyEvent(ts_ns=_t(0.5), vk=0x70, down=True)]  # F1: not a movement key
    p = Pipe()
    assert [ts for ts, _ in _with_movement(Session(sorted(keys, key=lambda e: e.ts_ns)), p, iter(frames))] == [
        ts for ts, _ in frames
    ]
    assert p.moves == [False, False, True, True, False, False]
    p2 = Pipe()
    list(_with_movement(Session([]), p2, iter(frames)))
    assert p2.moves == []  # no keys recorded: movement unknown, the tracker falls back to the time gap


def test_offers_fading_out_after_a_done_generator_do_not_merge_the_next_one():
    """2026-11-11_172957: REPAIR stopped at 256.3 s, the counter dropped at 256.9 s, the REPAIR offer was still
    read until 257.5 s, the next generator's REPAIR came at 260 s - one visit before, two now."""

    def script(t):
        if t < 20.0:
            return {"label": ("REPAIR",), "gens": 5}
        if t < 21.5:
            return {"offer": ("REPAIR",), "gens": 4 if t >= 20.5 else 5}
        if 24.0 <= t < 30.0:
            return {"label": ("REPAIR",), "gens": 4}
        return {"gens": 4}

    tr = CheckpointTracker()
    got = _run(tr, script, 0.0, 40.0)
    assert [c.ts_ns for c in got] == [_t(0.0), _t(24.0)]
    assert tr.closed[0].why == "done"


def test_a_heal_bar_does_not_keep_a_generator_visit_alive():
    """2026-11-11_004523 895-906 s: the player healed beside a generator, then walked 3.7 s to another one."""

    def script(t):
        if t < 5.0:
            return {"label": ("REPAIR",), "moving": False}
        if t < 15.0:
            heal = int(t * 4) % 8 == 0  # HEAL read now and then, the bar always
            return {"label": ("HEAL",) if heal else (), "bar": not heal, "moving": 10.0 <= t < 14.0}
        return {"label": ("REPAIR",) if t < 20.0 else (), "moving": False}

    got = _run(CheckpointTracker(), script, 0.0, 30.0)
    assert [c.ts_ns for c in got] == [_t(0.0), _t(15.0)]

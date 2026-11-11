"""Vision lane, round three: interactions end when the player's own state takes the bar, the offline
trial segmentation follows the live Esc-menu rule, short fragments are not trials, the sky compass.

All frames are drawn in code (no game art, no recordings in the repo)."""

from __future__ import annotations

import numpy as np
import pytest

from deadbymapper.core.events import InteractionKind, InteractionObserved, PlayerStatus, PlayerStatusObserved
from deadbymapper.perception.pipeline import PerceptionPipeline
from deadbymapper.perception.prompt_reader import PromptEntry, PromptInterpreter
from deadbymapper.perception.state_machine import MENU_ENDS_TRIAL_NS
from deadbymapper.perception.timeline import MIN_TRIAL_S, run_frames
from test_perception_live import (
    MARK_CONTINUE,
    MARK_PLAY,
    MARK_REPAIR,
    MARK_RESULT,
    MARK_TITLE,
    MarkerOcr,
    hud_frame,
    intro_frame,
    loading_frame,
    menu_frame,
    tally_frame,
)
from test_perception_vision2 import _progress_bar

cv2 = pytest.importorskip("cv2")

S = 1_000_000_000
MARK_RECOVER = (0, 128, 255)


def _ocr() -> MarkerOcr:
    return MarkerOcr(
        {
            MARK_PLAY: ["PLAY"],
            MARK_CONTINUE: ["SPECTATE", "CONTINUE"],
            MARK_TITLE: ["AZAROV'S RESTING PLACE", "AUTOHAVEN WRECKERS"],
            MARK_REPAIR: ["REPAIR"],
            MARK_RESULT: ["MATCH RESULT", "SACRIFICED"],
            MARK_RECOVER: ["RECOVER"],
        }
    )


class _Script:
    def __init__(self) -> None:
        self.frames: list[tuple[int, np.ndarray]] = []
        self.t = 0.0

    def add(self, img_fn, secs: float, step: float = 0.1) -> float:
        """Append frames; returns the time of the first one."""
        first = self.t
        img = img_fn()  # the drawn frames are static: draw once
        for _ in range(int(round(secs / step))):
            self.frames.append((int(round(self.t * S)), img))
            self.t += step
        return first


# --------------------------------------------------------------------------- interactions
def test_a_status_cue_ends_the_running_action_on_that_read():
    it = PromptInterpreter([PromptEntry("REPAIR", "generator", True)], start_frames=2, stop_frames=4)
    ev = []
    ev += it.feed(["REPAIR"], 1, progress_visible=True)
    ev += it.feed(["REPAIR"], 2, progress_visible=True)
    assert it.active == InteractionKind.GENERATOR
    ev += it.feed(["RECOVER"], 3, progress_visible=True, status_cue="downed")
    assert it.active is None
    assert [(e.active, e.ts_ns) for e in ev] == [(True, 2), (False, 3)]
    # the RECOVER bar stays on screen: it neither keeps nor restarts anything
    for t in range(4, 10):
        ev += it.feed([], t, progress_visible=False, bar_visible=True)
    assert it.active is None and len(ev) == 2


def test_being_healed_while_downed_is_not_ended_by_the_down():
    it = PromptInterpreter([PromptEntry("BEING HEALED", "heal", True)], start_frames=2, stop_frames=4)
    it.feed(["BEING HEALED"], 1, progress_visible=True, detail="being_healed")
    it.feed(["BEING HEALED"], 2, progress_visible=True, detail="being_healed")
    assert it.active == InteractionKind.HEAL
    assert it.end_now(3, keep_being_healed=True) == [] and it.active == InteractionKind.HEAL
    assert [e.active for e in it.end_now(4)] == [False] and it.active is None


def test_pipeline_ends_a_repair_when_recover_takes_the_bar(registry):
    pipe = PerceptionPipeline(registry, _ocr())
    sc = _Script()
    sc.add(intro_frame, 1.0)
    sc.add(hud_frame, 2.0)
    sc.add(lambda: hud_frame(label=MARK_REPAIR), 3.0)

    def recover():
        img = hud_frame(own="downed", label=MARK_RECOVER)
        _progress_bar(img, 0.3)
        return img

    t_rec = sc.add(recover, 3.0)
    events = [e for ts, img in sc.frames for e in pipe.process(img, ts).events]
    inter = [e for e in events if isinstance(e, InteractionObserved)]
    assert [(e.kind, e.active) for e in inter] == [
        (InteractionKind.GENERATOR, True),
        (InteractionKind.GENERATOR, False),
    ]
    assert t_rec * S <= inter[1].ts_ns <= (t_rec + 0.34) * S  # the first RECOVER read, not 4 misses later
    downed = [e for e in events if isinstance(e, PlayerStatusObserved) and e.status == PlayerStatus.DOWNED]
    assert downed and downed[0].ts_ns >= inter[1].ts_ns


def test_pipeline_ends_a_repair_when_the_portrait_says_downed_and_the_label_is_unreadable(registry):
    """The bar alone keeps a running action alive through OCR dropouts; with the player's own portrait
    showing downed it must not keep a repair alive through the RECOVER bar."""
    pipe = PerceptionPipeline(registry, _ocr())
    sc = _Script()
    sc.add(intro_frame, 1.0)
    sc.add(hud_frame, 2.0)

    def repairing():
        img = hud_frame(label=MARK_REPAIR)
        _progress_bar(img, 0.5)
        return img

    def downed_bar_only():
        img = hud_frame(own="downed")
        _progress_bar(img, 0.2)
        return img

    sc.add(repairing, 3.0)
    t_down = sc.add(downed_bar_only, 6.0)
    events = [e for ts, img in sc.frames for e in pipe.process(img, ts).events]
    inter = [e for e in events if isinstance(e, InteractionObserved)]
    assert [e.active for e in inter] == [True, False]
    down = next(e for e in events if isinstance(e, PlayerStatusObserved) and e.status == PlayerStatus.DOWNED)
    assert inter[1].ts_ns == down.ts_ns and inter[1].ts_ns < (t_down + 2.0) * S
    assert pipe.progress.interp.active is None


# --------------------------------------------------------------------------- trial segmentation
def _trial_with_menu(menu_s: float, play_s: float = 50.0) -> tuple[_Script, float]:
    sc = _Script()
    sc.add(menu_frame, 2.0, 0.5)
    sc.add(loading_frame, 1.0, 0.5)
    sc.add(intro_frame, 2.0, 0.5)
    sc.add(hud_frame, 5.0, 0.5)
    t_menu = sc.add(menu_frame, menu_s, 0.5)
    sc.add(hud_frame, play_s, 0.5)
    sc.add(lambda: tally_frame(result=True), 3.0, 0.5)
    return sc, t_menu


def test_an_esc_menu_during_the_trial_does_not_split_it(registry):
    sc, _ = _trial_with_menu(6.0)
    pipe = PerceptionPipeline(registry, _ocr())
    run = run_frames(iter(sc.frames), pipe)
    trials = [i for i in run.items if i["kind"] == "trial"]
    assert len(trials) == 1 and pipe.trial_index == 0
    assert trials[0]["start_ns"] <= 3.5 * S and trials[0]["end_ns"] >= 62 * S
    assert trials[0]["map_id"] is not None and trials[0]["outcome"] == "dead"
    assert not any(i["kind"] == "trial_fragment" for i in run.items)


def test_a_menu_that_stays_ends_the_trial_where_it_began(registry):
    sc = _Script()
    sc.add(intro_frame, 2.0, 0.5)
    sc.add(hud_frame, 50.0, 0.5)
    t_menu = sc.add(menu_frame, MENU_ENDS_TRIAL_NS / S + 5.0, 0.5)
    pipe = PerceptionPipeline(registry, _ocr())
    run = run_frames(iter(sc.frames), pipe)
    assert not pipe.in_trial and pipe.trial_end_ns == int(t_menu * S)
    trials = [i for i in run.items if i["kind"] == "trial"]
    assert len(trials) == 1 and trials[0]["end_ns"] < t_menu * S  # never a menu frame


def test_a_trial_fragment_is_reported_but_is_not_a_trial(registry):
    sc = _Script()
    sc.add(intro_frame, 2.0, 0.5)
    sc.add(hud_frame, MIN_TRIAL_S - 20.0, 0.5)  # e.g. a session that rotated mid-trial
    sc.add(tally_frame, 3.0, 0.5)
    sc.add(loading_frame, 2.0, 0.5)
    sc.add(intro_frame, 2.0, 0.5)
    sc.add(hud_frame, MIN_TRIAL_S + 5.0, 0.5)
    sc.add(lambda: tally_frame(result=True), 3.0, 0.5)
    run = run_frames(iter(sc.frames), PerceptionPipeline(registry, _ocr()))
    trials = [i for i in run.items if i["kind"] == "trial"]
    frags = [i for i in run.items if i["kind"] == "trial_fragment"]
    assert len(frags) == 1 and frags[0]["end_ns"] - frags[0]["start_ns"] < MIN_TRIAL_S * S
    assert len(trials) == 1 and trials[0]["index"] == 0 and trials[0]["start_ns"] > frags[0]["end_ns"]


# --------------------------------------------------------------------------- exit-gate harvest
def test_still_windows_follow_the_gated_mouse_counts():
    from deadbymapper.learning.learners.gate_appearance import still_windows

    ts = np.array([0, 5 * S, 9 * S, 9 * S + 100_000_000], np.int64)
    yaw = np.array([0.0, 200.0, 202.0, 400.0])  # turns at 5 s and 9.1 s; 2 counts of jitter at 9 s
    pitch = np.zeros(4)
    w = still_windows(ts, yaw, pitch, 1 * S, 12 * S)
    assert w == [(1 * S, int(4.75 * S)), (5 * S, 9 * S), (int(9.25 * S), 12 * S)]
    assert still_windows(ts, yaw, pitch, 4 * S, int(5.5 * S)) == []  # nothing still for 1.5 s


def test_gate_harvest_is_taken_per_still_window_while_the_player_looks_around(tmp_path):
    """The camera turns twice while the switch is held: over the whole opening almost nothing stays
    put, inside each still window the whole static scene does."""
    from deadbymapper.core.events import MouseDelta
    from deadbymapper.learning.learner import LearnerContext
    from deadbymapper.learning.learners.gate_appearance import GateAppearanceLearner
    from deadbymapper.learning.store import KnowledgeStore
    from test_perception_vision2 import _gate_pattern, _scene

    pat = _gate_pattern()
    turns = [(16 * S, 120), (22 * S, -260)]  # (time, counts): the view shifts by counts / 2 px

    class LookingAround:
        id, has_video = "s1", True
        events = tuple(MouseDelta(ts_ns=t, dx=dx, dy=0) for t, dx in turns)

        def iter_frames(self, a, b, *, every_s=0.0):
            t, k = a, 0
            base = _scene(11, pattern=pat)
            while t <= b:
                shift = sum(dx for tt, dx in turns if tt <= t) // 2
                img = np.roll(base, -shift, axis=1)
                noise = np.random.default_rng(k).integers(-3, 4, img.shape)
                yield t, np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                t += int(every_s * S)
                k += 1

    store = KnowledgeStore(tmp_path / "k")
    timeline = [
        {"kind": "trial", "start_ns": 0, "end_ns": 100 * S, "map_id": "m"},
        {"kind": "interaction", "t0_ns": 10 * S, "t1_ns": 30 * S, "what": "exit_gate", "conf": 0.7},
    ]
    ctx = LearnerContext(store=store, session_evidence={"trial_timeline": timeline})
    items = GateAppearanceLearner().extract(LookingAround(), ctx)
    good = [i for i in items if i["file"]]
    assert len(items) == 3 and all(i["still"] for i in items)  # 12-16 s, 16-22 s, 22-29 s
    assert len(good) == 3 and min(i["points"] for i in good) >= 20
    assert all(i["t1_ns"] - i["t0_ns"] >= 1.5 * S for i in items)

"""Learn mode end to end at the composition root, and the trial-cue handling of the match model."""

from __future__ import annotations

import time

import numpy as np
import pytest

import deadbymapper.app as app_mod
from deadbymapper import learn_capture
from deadbymapper.app import App
from deadbymapper.capture.base import FrameMailbox
from deadbymapper.capture.frame import Frame
from deadbymapper.config.settings import Settings, load_settings
from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import (
    GameProcessChanged,
    GameWindowChanged,
    GenCounterObserved,
    InputFocusChanged,
    KeyEvent,
    MatchState,
    MatchStateChanged,
    PlayerStatus,
    PlayerStatusObserved,
    Role,
    ScreenObserved,
    Tick,
    TrialCue,
    TrialCueObserved,
    UserTrialControl,
    from_record,
    to_record,
)
from deadbymapper.core.lifecycle import Service
from deadbymapper.input.keymap import VK
from deadbymapper.learning.session import SessionData
from deadbymapper.world.map_registry import MapRegistry
from deadbymapper.world.match_model import MatchModel


def _wait_for(pred, timeout_s: float = 5.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if pred():
            return True
        time.sleep(0.02)
    return False


class _FakeCapture(Service):
    name = "capture.fake"

    def __init__(self, bus, clock) -> None:
        super().__init__(bus, clock)
        self.mailbox = FrameMailbox()


def _fake_live(self: App) -> None:
    self.capture = _FakeCapture(self.bus, self.clock)
    self.services.add(self.capture)


def _feed(app: App, n: int) -> None:
    for i in range(n):
        media = app.media
        before = media.stats().frames if media is not None else 0
        app.capture.mailbox.put(Frame(ts_ns=app.clock.now_ns(), image=np.full((90, 160, 3), 40 + i, np.uint8)))
        _wait_for(lambda m=media, b=before: m is None or m.stats().frames > b, 1.0)
        time.sleep(0.08)  # the recorder paces to 15 fps


# --------------------------------------------------------------------------- learn mode in the app
def test_learn_flag_toggles_persist_and_do_not_record_outside_live_mode():
    app = App("demo", Settings())
    app.start()
    try:
        assert app.snapshot().learn.enabled is False
        app.set_learn(True)
        view = app.snapshot().learn
        assert view.enabled is True and view.recording is False and app.media is None
        assert load_settings().learn.enabled is True
        app.set_learn(False)
        assert load_settings().learn.enabled is False
    finally:
        app.stop()


def test_learn_mode_on_a_full_drive_says_it_is_paused_instead_of_ready(monkeypatch):
    """2026-11-11: the owner's drive had 4.5 GB free, the recorder's floor is 5. Learn mode switched on
    would have read "Ready: recording starts with the game" all night and kept nothing."""
    import shutil
    from collections import namedtuple

    usage = namedtuple("usage", "total used free")
    free = [4_500_000_000]
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: usage(10**12, 10**12 - free[0], free[0]))
    monkeypatch.setattr(app_mod.App, "_build_live", _fake_live)
    app = App("live", Settings(), learn=True)
    app.digest.poll_s = 0.05
    app.start()
    try:
        view = app.snapshot().learn  # before the first frame: known from the moment learn mode starts
        assert view.enabled is True and view.recording is False
        assert view.paused == "disk" and view.free_gb == 4.5 and view.need_gb == 5.0
        _feed(app, 3)
        assert app.snapshot().learn.recording is False and not list(app.recorder.dir.glob("*.mp4"))
        # space is back while no frame arrives (the game is closed): the card must not stay on "paused"
        free[0] = 60_000_000_000
        app.media._disk_checked_t = 0.0  # as if five seconds had passed
        assert app.learn_view().paused == "" and app.media.disk_low is False
        _feed(app, 3)  # ... and recording starts by itself with the next picture
        assert _wait_for(lambda: app.snapshot().learn.recording)
        assert app.snapshot().learn.paused == ""
    finally:
        app.stop()
    off = App("demo", Settings())
    assert off.learn_view().paused == ""  # learn mode off: nothing is paused


def test_live_learn_mode_records_one_session_per_trial_and_digests_it(monkeypatch):
    monkeypatch.setattr(app_mod.App, "_build_live", _fake_live)
    app = App("live", Settings(), learn=True)
    app.digest.poll_s = 0.05
    app.start()
    try:
        assert app.media is not None and app.recorder is not None
        first = app.recorder.dir
        assert app.digest.active_session == first.name
        _feed(app, 4)
        assert _wait_for(lambda: app.snapshot().learn.recording)

        app.bus.publish(UserTrialControl(ts_ns=app.clock.now_ns(), action="start", role=Role.SURVIVOR))
        assert _wait_for(lambda: app.snapshot().match.match_state == MatchState.IN_MATCH)
        _feed(app, 4)
        time.sleep(1.1)  # session folders are named by the second
        app.bus.publish(UserTrialControl(ts_ns=app.clock.now_ns(), action="stop"))
        # back in the menus after a trial: the session is closed, a fresh one opens, the old one is digested
        assert _wait_for(lambda: app.recorder is not None and app.recorder.dir != first and app.media is not None)
        assert _wait_for(lambda: first.name in app.digest.store.ledger()["sessions"], 30.0)
        s = SessionData(first)
        try:
            assert s.meta["learn"] is True and len(s.frames_index) >= 6 and len(s.trials) == 1
        finally:
            s.close()
        # every learner runs on the session before the view refreshes: generous on a busy machine
        assert _wait_for(lambda: app.snapshot().learn.trials_learned == 1, 30.0)
        assert any("1 trials" in line for line in app.snapshot().learn.last_gain)

        app.set_learn(False)
        assert app.media is None and app.recorder is None and app.snapshot().learn.enabled is False
    finally:
        app.stop()


def test_a_new_session_is_protected_from_the_digest_before_its_folder_exists(monkeypatch):
    """The digest takes every session folder that is not the one being recorded. A new session was named as that one
    only after its video had started: on Linux CI the worker digested it at once, empty, and it counted as learned
    (Windows was saved by the open events file, ``digest.being_written``). The name is protected first."""
    from deadbymapper.config.paths import recordings_dir

    monkeypatch.setattr(app_mod.App, "_build_live", _fake_live)
    app = App("live", Settings(), learn=True)
    seen: list[tuple[str | None, str | None, bool]] = []
    real = learn_capture.SessionRecorder

    def spy(*args, **kwargs):
        name = kwargs.get("name")
        seen.append((name, app.digest.active_session, name is not None and (recordings_dir() / name).exists()))
        return real(*args, **kwargs)

    monkeypatch.setattr(learn_capture, "SessionRecorder", spy)
    app.start()
    try:
        first = app.recorder.dir.name
        time.sleep(1.1)  # session folders are named by the second
        app.learning._rotate()  # as after a trial: the next session
        assert [name for name, _p, _e in seen] == [first, app.recorder.dir.name] and app.recorder.dir.name != first
        for name, protected, existed in seen:
            assert protected == name and not existed  # named as "being recorded" while there is no folder yet
        assert app.digest.active_session == app.recorder.dir.name
    finally:
        app.stop()


def test_the_event_trail_thins_out_while_the_game_sends_no_picture(monkeypatch):
    """The app left open with the game closed wrote 32 clock ticks a second (6 MB an hour, 2026-12-18): no screen
    was seen, so nothing counted as idle. No new frame for a while, no trial, nobody walking: the events thin out.
    The picture's own rule is untouched - a detector that is broken still gets frames and keeps everything."""
    from deadbymapper.learn_capture import NO_PICTURE_NS

    monkeypatch.setattr(app_mod.App, "_build_live", _fake_live)
    app = App("live", Settings(), learn=True)
    app.start()
    try:
        media, rec = app.media, app.recorder
        assert media is not None and rec is not None and rec.idle is not None
        t0, s = app.clock.now_ns(), 1_000_000_000

        def tick(at_s: float) -> None:
            app.bus.publish(Tick(ts_ns=t0 + int(at_s * s)))
            assert _wait_for(lambda: app.learning.idle_checked_ns == t0 + int(at_s * s))

        tick(1)
        assert rec.idle() is False  # only just started: nothing is known yet
        tick(1 + NO_PICTURE_NS / s - 1)
        assert rec.idle() is False
        tick(3 + NO_PICTURE_NS / s)
        assert rec.idle() is True and media.idle is False  # no game: a thin trail of ticks, the picture rule as it was
        before = rec.thinned
        for i in range(30):
            app.bus.publish(Tick(ts_ns=t0 + (20 + NO_PICTURE_NS // s) * s + i * 1_000_000))
        assert _wait_for(lambda: rec.thinned >= before + 29)

        # the game starts: one new frame and everything is written again from the next check on
        app.capture.mailbox.put(Frame(ts_ns=app.clock.now_ns(), image=np.full((90, 160, 3), 40, np.uint8)))
        tick(40 + NO_PICTURE_NS / s)
        assert rec.idle() is False
        # that frame stays the newest one (the game was closed again): thin again after the same wait
        tick(42 + 2 * NO_PICTURE_NS / s)
        assert rec.idle() is True
        # a trial that the app believes in is never thinned, with or without a picture
        app.bus.publish(MatchStateChanged(ts_ns=t0 + 100 * s, state=MatchState.LOADING))
        assert _wait_for(lambda: rec.idle() is False)
        tick(200)
        assert rec.idle() is False
    finally:
        app.stop()


def test_menus_thin_out_to_an_idle_trail_only_while_detection_is_alive(monkeypatch):
    monkeypatch.setattr(app_mod.App, "_build_live", _fake_live)
    app = App("live", Settings(), learn=True)
    app.start()
    try:
        media = app.media
        assert media is not None and media.idle is False
        t0 = app.clock.now_ns()
        s = 1_000_000_000
        app.bus.publish(MatchStateChanged(ts_ns=t0, state=MatchState.MENU))
        # no screen observations at all (detector missing or broken): keep recording everything
        app.bus.publish(Tick(ts_ns=t0 + 60 * s))
        assert _wait_for(lambda: app.learning.idle_checked_ns == t0 + 60 * s) and media.idle is False
        # the classifier is alive and says we have been in the menus for a while: thin out
        app.bus.publish(ScreenObserved(ts_ns=t0 + 61 * s, screen="menu", confidence=0.9))
        app.bus.publish(Tick(ts_ns=t0 + 62 * s))
        assert _wait_for(lambda: media.idle is True)
        before = media.stats().audio_dropped
        media.audio_tap(np.zeros(480, np.float32), 48_000, t0 + 62 * s)  # no sound is kept while idle
        assert media.stats().audio_s == 0.0 and media.stats().audio_dropped == before
        # a trial loads: full rate again at once, before any tick
        app.bus.publish(MatchStateChanged(ts_ns=t0 + 70 * s, state=MatchState.LOADING))
        assert _wait_for(lambda: media.idle is False)
        app.bus.publish(Tick(ts_ns=t0 + 72 * s))
        assert _wait_for(lambda: app.learning.idle_checked_ns == t0 + 72 * s) and media.idle is False
    finally:
        app.stop()


# --------------------------------------------------------------------------- trial cues in the match model
def test_a_session_started_later_still_knows_the_game_was_running(monkeypatch):
    """Learn mode switched on (or a session rotated) while the app is already running: the session's
    first events say what was true when it began, so it can be replayed and learned from on its own."""
    from deadbymapper.recording.replayer import read_events

    monkeypatch.setattr(app_mod.App, "_build_live", _fake_live)
    app = App("live", Settings())
    app.start()
    try:
        t = app.clock.now_ns()
        app.bus.publish(GameProcessChanged(ts_ns=t, running=True, pid=7, exe="DeadByDaylight.exe"))
        app.bus.publish(GameWindowChanged(ts_ns=t, hwnd=5, client_rect=(0, 0, 1920, 1080), focused=True))
        assert _wait_for(lambda: app._win is not None and app.state_machine.state == MatchState.MENU)
        app.set_learn(True)
        assert app.recorder is not None
        session = app.recorder.dir
        app.set_learn(False)  # closes the session: the file is complete
        first = list(read_events(session, skip_types=()))[:3]
        assert [type(e).__name__ for e in first] == ["GameProcessChanged", "GameWindowChanged", "MatchStateChanged"]
        assert first[0].running is True and first[2].state == MatchState.MENU
    finally:
        app.stop()


def test_walking_keeps_the_recorder_at_full_rate_whatever_the_screen_says(monkeypatch):
    """A blind screen detector must not cost a trial: a movement key held for a second is walking, and
    while the player walks the recorder is not idle. Typing in a menu (taps) changes nothing."""
    monkeypatch.setattr(app_mod.App, "_build_live", _fake_live)
    app = App("live", Settings(), learn=True)
    app.start()
    try:
        media = app.media
        assert media is not None and app.recorder is not None and app.recorder.idle is not None
        t0 = app.clock.now_ns()
        s, ms = 1_000_000_000, 1_000_000
        w = VK["W"]

        def tick(at_s: int) -> None:
            app.bus.publish(ScreenObserved(ts_ns=t0 + at_s * s - ms, screen="menu", confidence=0.9))
            app.bus.publish(Tick(ts_ns=t0 + at_s * s))
            assert _wait_for(lambda: app.learning.idle_checked_ns == t0 + at_s * s)

        app.bus.publish(MatchStateChanged(ts_ns=t0, state=MatchState.MENU))
        tick(62)
        assert media.idle is True and app.recorder.idle() is True  # menu: picture and events thin out
        # typing a search word: six taps of W - nobody is walking
        for i in range(6):
            app.bus.publish(KeyEvent(ts_ns=t0 + 63 * s + i * 200 * ms, vk=w, down=True))
            app.bus.publish(KeyEvent(ts_ns=t0 + 63 * s + i * 200 * ms + 80 * ms, vk=w, down=False))
        # a press whose release is never seen because the game loses focus, and a tap long after it
        app.bus.publish(KeyEvent(ts_ns=t0 + 65 * s, vk=w, down=True))
        app.bus.publish(InputFocusChanged(ts_ns=t0 + 65 * s + 300 * ms, camera_control=False, reason="window focus"))
        app.bus.publish(KeyEvent(ts_ns=t0 + 72 * s, vk=w, down=True))
        app.bus.publish(KeyEvent(ts_ns=t0 + 72 * s + 80 * ms, vk=w, down=False))
        tick(74)
        assert media.idle is True
        # W held: the keyboard repeats the key while it is down
        for i in range(16):
            app.bus.publish(KeyEvent(ts_ns=t0 + 75 * s + i * 100 * ms, vk=w, down=True))
        assert _wait_for(lambda: media.idle is False)  # at once, not at the next tick
        app.bus.publish(KeyEvent(ts_ns=t0 + 77 * s, vk=w, down=False))
        tick(80)
        assert media.idle is False and app.recorder.idle() is False  # walked a moment ago
        tick(120)
        assert media.idle is True  # long after the last step: a menu again
        # W held under a sprint key: Windows repeats only the key pressed last, so W itself is silent
        app.bus.publish(KeyEvent(ts_ns=t0 + 121 * s, vk=w, down=True))
        for i in range(30):
            app.bus.publish(KeyEvent(ts_ns=t0 + 121 * s + (i + 1) * 100 * ms, vk=VK["LSHIFT"], down=True))
        tick(125)
        assert media.idle is False
        tick(160)
        assert media.idle is False  # still held, still walking
        app.bus.publish(KeyEvent(ts_ns=t0 + 161 * s, vk=w, down=False))
        tick(200)
        assert media.idle is True
        # a hold that nothing ever ends (no release, no focus report) cannot keep the recorder awake for ever
        app.bus.publish(KeyEvent(ts_ns=t0 + 201 * s, vk=w, down=True))
        tick(203)
        assert media.idle is False
        tick(201 + 121)
        tick(201 + 121 + 31)
        assert media.idle is True and not app.learning.move_held
    finally:
        app.stop()


def test_the_flow_yaw_does_not_touch_the_turn_scale_until_it_is_benched(monkeypatch):
    """Review 3: the flow gain is learned against the LEARNED turn rate, so live it can only ever confirm
    that rate (turn scale ~1.0) while narrowing the belief - the over-confidence that caused false
    LOCKED. Off until a false-LOCKED bench row covers it; the switch is the only thing in the way."""
    from deadbymapper.learning.learners import mouse_yaw

    monkeypatch.setattr(mouse_yaw, "learned_flow_gain", lambda store, gs: 0.8)
    monkeypatch.setattr(app_mod.App, "_build_live", _fake_live)
    app = App("live", Settings())
    assert app_mod.FLOW_TURN_SCALE_ENABLED is False
    assert app.localizer.turn.flow_gain is None
    monkeypatch.setattr(app_mod, "FLOW_TURN_SCALE_ENABLED", True)
    app._apply_turn_rate()
    assert app.localizer.turn.flow_gain == 0.8


def test_a_session_recorded_on_purpose_is_never_thinned_by_learn_mode(monkeypatch):
    """--record with learn mode on: picture and sound are added, but the session stays the player's own -
    every event, the whole menu trail, and a mark in its meta that keeps the tidy away from it."""
    import json

    monkeypatch.setattr(app_mod.App, "_build_live", _fake_live)
    app = App("live", Settings(), learn=True, record=True)
    app.start()
    try:
        assert app.recorder is not None and app.media is not None
        meta = json.loads((app.recorder.dir / "meta.json").read_text(encoding="utf-8"))
        assert meta["explicit_record"] is True and meta["learn"] is True
        assert app.recorder.idle is None  # events are not thinned
        assert app.media.idle_keep_segments is None  # no menu segment is ever dropped
    finally:
        app.stop()


def _model() -> tuple[MatchModel, EventBus]:
    bus = EventBus(synchronous=True)
    model = MatchModel(MapRegistry.load(), ManualClock())
    model.attach(bus)
    bus.publish(MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH, role=Role.SURVIVOR))
    return model, bus


def _loaded_model() -> tuple[MatchModel, EventBus]:
    """A trial that began on screen: the loading screen, then IN_MATCH at 0."""
    bus = EventBus(synchronous=True)
    model = MatchModel(MapRegistry.load(), ManualClock())
    model.attach(bus)
    bus.publish(MatchStateChanged(ts_ns=-40 * 1_000_000_000, state=MatchState.LOADING))
    bus.publish(MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH, role=Role.SURVIVOR))
    return model, bus


S = 1_000_000_000


def test_trial_cue_round_trips_through_the_record_format():
    e = TrialCueObserved(ts_ns=5, cue=TrialCue.EXIT_GATES_POWERED, confidence=0.8, source="hud", detail="x")
    assert from_record(to_record(e)) == e


def test_generators_count_down_from_five_on_audio_cues_and_power_the_gates():
    model, bus = _model()
    snap = model.snapshot()
    assert snap.gens_remaining == 5 and snap.gens_counter_seen is False and snap.gates_powered is False
    for i in range(5):
        bus.publish(TrialCueObserved(ts_ns=(20 + 30 * i) * S, cue=TrialCue.GENERATOR_COMPLETED))
    snap = model.snapshot()
    assert snap.gens_remaining == 0 and snap.gates_powered is True
    assert [c.cue for c in snap.cues] == ["generator_completed"] * 5
    bus.publish(TrialCueObserved(ts_ns=200 * S, cue=TrialCue.GENERATOR_COMPLETED))
    assert model.snapshot().gens_remaining == 0  # never below zero


def test_the_same_generator_heard_and_seen_is_counted_once_in_either_order():
    model, bus = _model()
    bus.publish(TrialCueObserved(ts_ns=20 * S, cue=TrialCue.GENERATOR_COMPLETED, source="audio"))
    bus.publish(GenCounterObserved(ts_ns=21 * S, remaining=4))  # the HUD confirms the same generator
    assert model.snapshot().gens_remaining == 4 and model.snapshot().gens_counter_seen is True
    bus.publish(GenCounterObserved(ts_ns=50 * S, remaining=3))  # HUD first this time ...
    bus.publish(TrialCueObserved(ts_ns=51 * S, cue=TrialCue.GENERATOR_COMPLETED, source="audio"))  # ... then heard
    assert model.snapshot().gens_remaining == 3
    bus.publish(TrialCueObserved(ts_ns=52 * S, cue=TrialCue.GENERATOR_COMPLETED, source="hud"))  # second sensor
    assert model.snapshot().gens_remaining == 3 and len(model.snapshot().cues) == 2


def test_a_wrong_generator_sound_cannot_change_a_count_the_hud_is_reading():
    """Seen on a real trial: the freshly learned generator sound fired although no generator was ever
    finished. While the HUD counter is readable it is the only authority."""
    from deadbymapper.core.events import InteractionKind, InteractionObserved, PoseEstimate, PoseStatus

    model, bus = _model()
    bus.publish(GenCounterObserved(ts_ns=5 * S, remaining=5))
    bus.publish(PoseEstimate(ts_ns=9 * S, status=PoseStatus.NO_MAP, x=3.0, y=4.0, heading_deg=0.0, relative=True))
    bus.publish(InteractionObserved(ts_ns=10 * S, kind=InteractionKind.GENERATOR, active=True))
    bus.publish(TrialCueObserved(ts_ns=20 * S, cue=TrialCue.GENERATOR_COMPLETED, source="audio"))
    bus.publish(TrialCueObserved(ts_ns=30 * S, cue=TrialCue.EXIT_GATES_POWERED, source="audio"))
    snap = model.snapshot()
    assert snap.gens_remaining == 5 and snap.gates_powered is False and snap.cues == ()
    assert snap.discovered[0].state == "touched"  # the generator being repaired was NOT marked done
    # the real completion, from the HUD, still counts - and is not swallowed by the ignored sound
    bus.publish(GenCounterObserved(ts_ns=31 * S, remaining=4))
    assert model.snapshot().gens_remaining == 4 and model.snapshot().discovered[0].state == "completed"


def test_hud_counter_corrects_a_missed_cue_and_gates_power_at_zero():
    model, bus = _model()
    bus.publish(GenCounterObserved(ts_ns=20 * S, remaining=2))  # two completions were never heard
    assert model.snapshot().gens_remaining == 2
    # the gates-powered moment as the HUD shows it (a sound alone cannot overrule a counter that is read)
    bus.publish(TrialCueObserved(ts_ns=90 * S, cue=TrialCue.EXIT_GATES_POWERED, source="hud"))
    snap = model.snapshot()
    assert snap.gens_remaining == 0 and snap.gates_powered is True


def test_sacrifices_outcome_and_reset_on_the_next_trial():
    model, bus = _model()
    bus.publish(TrialCueObserved(ts_ns=20 * S, cue=TrialCue.SURVIVOR_SACRIFICED))
    bus.publish(TrialCueObserved(ts_ns=40 * S, cue=TrialCue.SURVIVOR_SACRIFICED))
    bus.publish(PlayerStatusObserved(ts_ns=60 * S, status=PlayerStatus.DEAD))
    snap = model.snapshot()
    assert snap.survivors_lost == 2 and snap.outcome == "dead"
    bus.publish(MatchStateChanged(ts_ns=70 * S, state=MatchState.POST_MATCH))
    assert model.snapshot().outcome == "dead"  # still shown on the end screen
    # (without a lobby or loading screen between, this would be SPECTATE: tests/test_own_trial.py)
    bus.publish(MatchStateChanged(ts_ns=90 * S, state=MatchState.LOADING))
    bus.publish(MatchStateChanged(ts_ns=100 * S, state=MatchState.IN_MATCH, role=Role.SURVIVOR))
    snap = model.snapshot()
    assert (snap.survivors_lost, snap.outcome, snap.gens_remaining, snap.cues) == (0, "", 5, ())


def test_a_sacrifice_heard_long_before_the_hud_skull_is_one_death():
    """Measured: the sacrifice sound leads the HUD skull by ~9-11 s. Two sensors, one death."""
    model, bus = _model()
    bus.publish(TrialCueObserved(ts_ns=100 * S, cue=TrialCue.SURVIVOR_SACRIFICED, source="audio"))
    bus.publish(TrialCueObserved(ts_ns=110 * S, cue=TrialCue.SURVIVOR_SACRIFICED, source="hud"))
    assert model.snapshot().survivors_lost == 1
    # the HUD reporting a second skull 6 s later is a second survivor (same sensor: short window)
    bus.publish(TrialCueObserved(ts_ns=116 * S, cue=TrialCue.SURVIVOR_SACRIFICED, source="hud"))
    assert model.snapshot().survivors_lost == 2
    # ... and the audio for that one, arriving late, is not a third
    bus.publish(TrialCueObserved(ts_ns=118 * S, cue=TrialCue.SURVIVOR_SACRIFICED, source="audio"))
    assert model.snapshot().survivors_lost == 2
    # generators keep the short window across sensors: 10 s apart are two generators
    bus.publish(TrialCueObserved(ts_ns=200 * S, cue=TrialCue.GENERATOR_COMPLETED, source="audio"))
    bus.publish(TrialCueObserved(ts_ns=210 * S, cue=TrialCue.GENERATOR_COMPLETED, source="hud"))
    assert model.snapshot().gens_remaining == 3


def test_sounds_in_the_opening_seconds_of_a_trial_announce_nothing():
    """Five recorded trials of 2026-11-11, every one: 1-2 s after the trial began the learned detector
    reported a finished generator, an opened gate and a sacrifice (the sound the trial opens with). The
    HUD cannot be read yet during the fly-by, so nothing would overrule them - and nothing a trial sound
    announces can have happened this early."""
    model, bus = _loaded_model()  # loading screen, then the trial begins at 0
    bus.publish(TrialCueObserved(ts_ns=1 * S, cue=TrialCue.GENERATOR_COMPLETED, confidence=0.95, source="audio"))
    bus.publish(TrialCueObserved(ts_ns=1 * S, cue=TrialCue.EXIT_GATE_OPENED, confidence=0.6, source="audio"))
    bus.publish(TrialCueObserved(ts_ns=1 * S, cue=TrialCue.EXIT_GATES_POWERED, confidence=0.6, source="audio"))
    bus.publish(TrialCueObserved(ts_ns=2 * S, cue=TrialCue.SURVIVOR_SACRIFICED, confidence=0.6, source="audio"))
    snap = model.snapshot()
    assert (snap.gens_remaining, snap.gates_powered, snap.survivors_lost, snap.cues) == (5, False, 0, ())
    # the same sensor is heard again once the opening is over (no HUD in this test: it is all there is)
    bus.publish(TrialCueObserved(ts_ns=16 * S, cue=TrialCue.GENERATOR_COMPLETED, source="audio"))
    assert model.snapshot().gens_remaining == 4
    # the HUD and the simulator are not the fallible sensor: what they report counts at any time
    model, bus = _loaded_model()
    bus.publish(TrialCueObserved(ts_ns=2 * S, cue=TrialCue.SURVIVOR_SACRIFICED, source="hud"))
    bus.publish(TrialCueObserved(ts_ns=3 * S, cue=TrialCue.GENERATOR_COMPLETED, source="sim"))
    assert (model.snapshot().survivors_lost, model.snapshot().gens_remaining) == (1, 4)


def test_only_a_trial_that_follows_a_loading_screen_has_an_opening():
    """The Start button may be pressed in the middle of a trial, and a trial the app finds already
    running (started late, `--replay-from`, re-entered after a misread end screen) is not at its
    beginning either: no loading screen before it, no opening - its sounds count from the first second
    (review 7: armed on every entry, the guard dropped 15 s of real cues there)."""
    bus = EventBus(synchronous=True)
    model = MatchModel(MapRegistry.load(), ManualClock())
    model.attach(bus)
    bus.publish(MatchStateChanged(ts_ns=0, state=MatchState.LOADING))
    bus.publish(MatchStateChanged(ts_ns=1 * S, state=MatchState.IN_MATCH, role=Role.SURVIVOR, manual=True))
    bus.publish(TrialCueObserved(ts_ns=3 * S, cue=TrialCue.GENERATOR_COMPLETED, source="audio"))
    assert model.snapshot().gens_remaining == 4  # by hand: no opening, loading screen or not
    model, bus = _model()  # found in a trial: the state before it was not a loading screen
    bus.publish(TrialCueObserved(ts_ns=2 * S, cue=TrialCue.GENERATOR_COMPLETED, source="audio"))
    assert model.snapshot().gens_remaining == 4
    # a misread end screen in the middle of a trial, and back: still no opening
    bus.publish(MatchStateChanged(ts_ns=300 * S, state=MatchState.POST_MATCH))
    bus.publish(MatchStateChanged(ts_ns=302 * S, state=MatchState.IN_MATCH, role=Role.SURVIVOR))
    bus.publish(TrialCueObserved(ts_ns=304 * S, cue=TrialCue.SURVIVOR_SACRIFICED, source="audio"))
    assert model.snapshot().survivors_lost == 1


def test_only_the_status_column_itself_proves_the_hud_is_read():
    """Review 7: `downed` / `carried` also come from the progress label and `dead` / `escaped` from the
    result screen - other regions, read by OCR. One of those must not switch the sacrifice sound off:
    with a status column that cannot be read (a HUD scale or language never seen) no skull would ever
    arrive, and nobody would be counted as lost again."""
    for status in (PlayerStatus.DOWNED, PlayerStatus.CARRIED, PlayerStatus.DEAD, PlayerStatus.ESCAPED):
        model, bus = _model()
        bus.publish(PlayerStatusObserved(ts_ns=30 * S, status=status, confidence=0.85))  # not the column
        bus.publish(TrialCueObserved(ts_ns=100 * S, cue=TrialCue.SURVIVOR_SACRIFICED, source="audio"))
        assert model.snapshot().survivors_lost == 1, status
    for status in (PlayerStatus.HEALTHY, PlayerStatus.INJURED, PlayerStatus.HOOKED):
        model, bus = _model()
        bus.publish(PlayerStatusObserved(ts_ns=30 * S, status=status))  # only the column reports these
        bus.publish(TrialCueObserved(ts_ns=100 * S, cue=TrialCue.SURVIVOR_SACRIFICED, source="audio"))
        assert model.snapshot().survivors_lost == 0, status


def test_a_sacrifice_sound_cannot_lose_a_survivor_the_hud_still_shows():
    """Recorded 2026-11-11 (Treatment Theatre): two sacrifice sounds that no skull followed, three skulls
    of which the sound announced one - the pane showed four survivors lost when three were. While the
    status column of the HUD is read it is the only authority on who is gone, as the counter is on
    generators."""
    model, bus = _model()
    bus.publish(PlayerStatusObserved(ts_ns=8 * S, status=PlayerStatus.HEALTHY))  # the column is read
    bus.publish(TrialCueObserved(ts_ns=166 * S, cue=TrialCue.SURVIVOR_SACRIFICED, source="audio"))  # nobody died
    assert model.snapshot().survivors_lost == 0 and model.snapshot().cues == ()
    bus.publish(TrialCueObserved(ts_ns=376 * S, cue=TrialCue.SURVIVOR_SACRIFICED, source="audio"))  # true, 12 s early
    bus.publish(TrialCueObserved(ts_ns=388 * S, cue=TrialCue.SURVIVOR_SACRIFICED, source="hud"))
    assert model.snapshot().survivors_lost == 1
    bus.publish(TrialCueObserved(ts_ns=552 * S, cue=TrialCue.SURVIVOR_SACRIFICED, source="hud"))  # never heard
    bus.publish(TrialCueObserved(ts_ns=754 * S, cue=TrialCue.SURVIVOR_SACRIFICED, source="hud"))
    assert model.snapshot().survivors_lost == 3
    # a teammate's hook seen on the HUD proves the column is read just as well as the player's own status
    model, bus = _model()
    bus.publish(TrialCueObserved(ts_ns=30 * S, cue=TrialCue.SURVIVOR_HOOKED, source="hud"))
    bus.publish(TrialCueObserved(ts_ns=60 * S, cue=TrialCue.SURVIVOR_SACRIFICED, source="audio"))
    assert model.snapshot().survivors_lost == 0
    # ... and the next trial starts with a HUD that has yet to be seen
    bus.publish(MatchStateChanged(ts_ns=100 * S, state=MatchState.POST_MATCH))
    bus.publish(MatchStateChanged(ts_ns=150 * S, state=MatchState.LOADING))
    bus.publish(MatchStateChanged(ts_ns=200 * S, state=MatchState.IN_MATCH, role=Role.SURVIVOR))
    bus.publish(TrialCueObserved(ts_ns=260 * S, cue=TrialCue.SURVIVOR_SACRIFICED, source="audio"))
    assert model.snapshot().survivors_lost == 1


def test_terror_sources_are_fused_and_uncalibrated_ones_never_claim_a_distance():
    from deadbymapper.core.events import TerrorRadiusObserved, TrSource

    model, bus = _model()
    # the visual heart: presence only (tier 1, low confidence) with a beat rate
    bus.publish(TerrorRadiusObserved(ts_ns=10 * S, tier=1, bpm=104.0, confidence=0.35, source=TrSource.VISUAL_HEART))
    t = model.snapshot().terror
    assert t is not None and t.calibrated is False and (t.inner_m, t.outer_m) == (0.0, 32.0) and t.bpm == 104.0
    # the learned audio model grades it higher: the stronger tier wins, the heart keeps the beat
    bus.publish(TerrorRadiusObserved(ts_ns=10 * S + S // 2, tier=3, confidence=0.5, source=TrSource.AUDIO))
    t = model.snapshot().terror
    assert t is not None and t.tier == 3 and t.bpm == 104.0 and t.calibrated is False and t.outer_m == 32.0
    # one sensor going quiet does not hide what the other still perceives
    bus.publish(TerrorRadiusObserved(ts_ns=11 * S, tier=0, confidence=0.3, source=TrSource.VISUAL_HEART))
    assert model.snapshot().terror is not None and model.snapshot().terror.tier == 3
    bus.publish(TerrorRadiusObserved(ts_ns=12 * S, tier=0, confidence=0.5, source=TrSource.AUDIO))
    assert model.snapshot().terror is None
    # a stale "present" (sensor stopped reporting) expires instead of sticking
    bus.publish(TerrorRadiusObserved(ts_ns=20 * S, tier=2, confidence=0.5, source=TrSource.AUDIO))
    bus.publish(TerrorRadiusObserved(ts_ns=30 * S, tier=0, confidence=0.3, source=TrSource.VISUAL_HEART))
    assert model.snapshot().terror is None
    # a calibrated source (the simulator, a future fitted tier model) gets its distance band
    bus.publish(TerrorRadiusObserved(ts_ns=40 * S, tier=2, confidence=0.9, source=TrSource.SIM))
    t = model.snapshot().terror
    assert t is not None and t.calibrated is True and (round(t.inner_m, 1), round(t.outer_m, 1)) == (10.7, 21.3)


def test_generators_and_gates_are_logged_where_the_player_works_on_or_sees_them():
    from deadbymapper.core.events import (
        InteractionKind,
        InteractionObserved,
        ObjectSighted,
        PoseEstimate,
        PoseStatus,
    )

    model, bus = _model()

    def at(t: int, x: float, y: float, heading: float = 0.0) -> None:
        bus.publish(PoseEstimate(ts_ns=t * S, status=PoseStatus.NO_MAP, x=x, y=y, heading_deg=heading, relative=True))

    at(10, 12.0, -30.0)
    bus.publish(InteractionObserved(ts_ns=10 * S, kind=InteractionKind.GENERATOR, active=True))
    (gen,) = model.snapshot().discovered
    assert (gen.kind, gen.rx, gen.ry, gen.state, gen.visits) == ("generator", 12.0, -30.0, "touched", 1)
    # leaving and coming back to the same generator is one object, visited twice
    bus.publish(InteractionObserved(ts_ns=20 * S, kind=InteractionKind.GENERATOR, active=False))
    at(40, 13.5, -31.0)
    bus.publish(InteractionObserved(ts_ns=40 * S, kind=InteractionKind.GENERATOR, active=True))
    assert len(model.snapshot().discovered) == 1 and model.snapshot().discovered[0].visits == 2
    # the HUD count drops while the player is on it: that generator is done
    bus.publish(GenCounterObserved(ts_ns=41 * S, remaining=5))
    bus.publish(GenCounterObserved(ts_ns=60 * S, remaining=4))
    assert model.snapshot().discovered[0].state == "completed"
    # an exit gate recognised on screen 20 m straight ahead while facing east (route heading 90)
    at(70, 50.0, 0.0, heading=90.0)
    bus.publish(ObjectSighted(ts_ns=70 * S, kind="exit_gate", bearing_deg=0.0, range_m=20.0, confidence=0.8))
    gate = model.snapshot().discovered[1]
    assert (gate.kind, gate.state) == ("exit_gate", "seen") and abs(gate.rx - 70.0) < 1e-6 and abs(gate.ry) < 1e-6
    # ... and when the player later opens it, the sighting becomes a touched gate, not a second one
    at(120, 69.0, 1.0, heading=90.0)
    bus.publish(InteractionObserved(ts_ns=120 * S, kind=InteractionKind.EXIT_GATE, active=True))
    found = model.snapshot().discovered
    assert len(found) == 2 and found[1].state == "touched" and found[1].visits == 2
    # weak or range-less sightings are not logged; a new trial starts clean
    bus.publish(ObjectSighted(ts_ns=130 * S, kind="exit_gate", bearing_deg=90.0, range_m=None, confidence=0.9))
    bus.publish(ObjectSighted(ts_ns=131 * S, kind="exit_gate", bearing_deg=180.0, range_m=30.0, confidence=0.3))
    assert len(model.snapshot().discovered) == 2
    bus.publish(MatchStateChanged(ts_ns=200 * S, state=MatchState.POST_MATCH))
    assert len(model.snapshot().discovered) == 2  # still there for the review
    bus.publish(MatchStateChanged(ts_ns=250 * S, state=MatchState.LOADING))
    bus.publish(MatchStateChanged(ts_ns=300 * S, state=MatchState.IN_MATCH, role=Role.SURVIVOR))
    assert model.snapshot().discovered == ()


def test_a_find_is_pinned_where_the_player_was_and_does_not_follow_later_guesses():
    """The owner's trial on Toba Landing: the estimate changed placement 29 times; drawn through the
    final pose, three of five generators lay outside the map. A find is pinned through the pose of the
    moment it is made and stays there - until the player is back at it, or the first lock arrives."""
    from deadbymapper.core.events import InteractionKind, InteractionObserved, PoseEstimate, PoseStatus

    model, bus = _model()

    def pose(t: int, status: PoseStatus, x: float, y: float, rel: tuple[float, float], psi: float = 0.0) -> None:
        bus.publish(
            PoseEstimate(
                ts_ns=t * S, status=status, x=x, y=y, heading_deg=0.0, psi_deg=psi, rel_xy=rel, confidence=0.02
            )
        )

    def repair(t: int) -> None:
        bus.publish(InteractionObserved(ts_ns=t * S, kind=InteractionKind.GENERATOR, active=True))
        bus.publish(InteractionObserved(ts_ns=(t + 5) * S, kind=InteractionKind.GENERATOR, active=False))

    # found before the trial has any placement: no pin yet
    bus.publish(PoseEstimate(ts_ns=10 * S, status=PoseStatus.NO_FIX, x=5.0, y=0.0, heading_deg=0.0, relative=True))
    repair(10)
    (first,) = model.snapshot().discovered
    assert (first.mx, first.my, first.pin) == (None, None, 0)
    # the first estimate arrives 20 m further along the route: the early find is pinned through it
    pose(30, PoseStatus.SEARCHING, 60.0, 40.0, rel=(25.0, 0.0))
    (first,) = model.snapshot().discovered
    assert (first.mx, first.my, first.pin) == (40.0, 40.0, 1)
    # a second generator, found under the estimate: pinned where the player stands
    pose(60, PoseStatus.SEARCHING, 80.0, 70.0, rel=(45.0, 30.0))
    repair(60)
    second = model.snapshot().discovered[1]
    assert (second.mx, second.my, second.pin) == (80.0, 70.0, 1)
    # the estimate jumps to another placement (and would put both far outside the map): the pins stay
    pose(90, PoseStatus.SEARCHING, 5.0, 5.0, rel=(120.0, 90.0), psi=90.0)
    assert [(d.mx, d.my) for d in model.snapshot().discovered] == [(40.0, 40.0), (80.0, 70.0)]
    # back at the second generator under a different estimate: where the player stands now is the newest word
    pose(120, PoseStatus.SEARCHING, 72.0, 66.0, rel=(46.0, 31.0))
    repair(120)
    second = model.snapshot().discovered[1]
    assert (second.mx, second.my, second.visits) == (72.0, 66.0, 2)
    # a find pinned under an estimate is marked approximate for the pane, and is never snapped to a map spot
    from types import SimpleNamespace

    from deadbymapper.ui.bridge import discovered_view as view_of

    spot = SimpleNamespace(x=73.0, y=66.5, state="unknown")  # one of the map's own generator spots, 1 m away
    est = view_of(model.snapshot().discovered, model.snapshot().pose, gens=[spot])
    assert [i["approx"] for i in est["items"]] == [True, True]
    assert (est["items"][1]["x"], est["items"][1]["y"]) == (72.0, 66.0)  # not pulled onto the spot
    # the first lock: finds pinned under a mere estimate move once to where the lock says they are ...
    pose(200, PoseStatus.LOCKED, 50.0, 50.0, rel=(45.0, 30.0))
    locked = model.snapshot().discovered
    assert [(d.mx, d.my, d.pin) for d in locked] == [(10.0, 20.0, 2), (50.0, 50.0, 2)]
    # ... and nothing after that moves them, not even losing the lock again
    pose(260, PoseStatus.SEARCHING, 0.0, 0.0, rel=(0.0, 0.0), psi=180.0)
    pose(300, PoseStatus.LOCKED, 99.0, 99.0, rel=(0.0, 0.0))
    assert [(d.mx, d.my) for d in model.snapshot().discovered] == [(10.0, 20.0), (50.0, 50.0)]
    # the pane draws the pins, whatever the pose of the moment says
    from deadbymapper.ui.bridge import discovered_view

    view = discovered_view(model.snapshot().discovered, model.snapshot().pose)
    assert view["frame"] == "map" and [(i["x"], i["y"]) for i in view["items"]] == [(10.0, 20.0), (50.0, 50.0)]
    assert [i["approx"] for i in view["items"]] == [False, False]  # pinned under a lock: solid


def test_a_pin_is_never_drawn_outside_the_map():
    from deadbymapper.world.match_model import onto_map

    square = [(0.0, 0.0), (100.0, 0.0), (100.0, 80.0), (0.0, 80.0)]
    assert onto_map(40.0, 30.0, square) == (40.0, 30.0)  # inside: untouched
    x, y = onto_map(113.6, 27.6, square)  # 13.6 m beyond the east wall (Toba Landing, 2026-11-10)
    assert 98.0 <= x < 100.0 and abs(y - 27.6) < 1.5
    x, y = onto_map(40.3, 95.0, square)
    assert 78.0 <= y < 80.0 and abs(x - 40.3) < 1.5
    assert onto_map(500.0, 500.0, None) == (500.0, 500.0)  # no outline known: nothing to hold on to


def test_manual_labels_merge_per_owner_files(tmp_path):
    from deadbymapper.learning.labels import items_of, manual_labels, write_manual_labels
    from deadbymapper.learning.store import KnowledgeStore

    store = KnowledgeStore(tmp_path / "know")
    write_manual_labels(store, "s1", [{"kind": "gen_counter", "t_ns": 5, "remaining": 4}])
    write_manual_labels(store, "s1", [{"kind": "terror", "t_ns": 9, "present": None}], owner="audio")
    write_manual_labels(store, "s1", [{"kind": "alignment", "trial": 0, "psi_deg": 90.0}], owner="review")
    write_manual_labels(store, "s10", [{"kind": "gen_counter", "t_ns": 1, "remaining": 1}])  # another session
    labels = manual_labels(store, "s1")
    assert sorted(i["kind"] for i in labels) == ["alignment", "gen_counter", "terror"]
    assert all(i["source"] == "manual" for i in labels)
    write_manual_labels(store, "s1", [], owner="audio")  # one author clearing theirs leaves the others
    assert sorted(i["kind"] for i in manual_labels(store, "s1")) == ["alignment", "gen_counter"]
    assert items_of(manual_labels(store, "s1"), "gen_counter")[0]["remaining"] == 4


def test_killer_trials_do_not_assume_a_generator_count():
    bus = EventBus(synchronous=True)
    model = MatchModel(MapRegistry.load(), ManualClock())
    model.attach(bus)
    bus.publish(MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH, role=Role.KILLER))
    assert model.snapshot().gens_remaining is None


def test_stored_video_is_never_left_unmasked(monkeypatch):
    """If the regions file or the game's settings cannot be read, the default name column is masked."""
    import deadbymapper.capture.regions as regions_mod
    from deadbymapper.gamelink import game_config

    monkeypatch.setattr(game_config, "read_perception_settings", lambda *a, **k: {"HudScaleFactor": "100"})
    normal = learn_capture.stored_video_mask()
    assert len(normal) == 1 and 0.05 < normal[0][0] < 0.15  # the measured name column
    monkeypatch.setattr(game_config, "read_perception_settings", lambda *a, **k: (_ for _ in ()).throw(OSError("ini")))
    (wx, wy, ww, wh), (nx, ny, nw, nh) = learn_capture.stored_video_mask()[0], normal[0]
    assert wx <= nx and wy <= ny and wx + ww >= nx + nw and wy + wh >= ny + nh  # unreadable: every scale's place
    monkeypatch.setattr(regions_mod, "load_regions", lambda *a, **k: (_ for _ in ()).throw(ValueError("regions")))
    assert learn_capture.stored_video_mask() == learn_capture.DEFAULT_NAME_MASK
    x, y, w, h = learn_capture.DEFAULT_NAME_MASK[0]
    nx, ny, nw, nh = normal[0]
    assert x <= nx and y <= ny and x + w >= nx + nw and y + h >= ny + nh  # the fallback covers the real one


def test_turn_rate_changes_wait_for_the_trial_to_end_including_loading(monkeypatch):
    monkeypatch.setattr(app_mod.App, "_build_live", lambda self: None)
    app = App("live", Settings())
    app.start()
    try:
        app.set_turn_rate_override(0.05)
        assert _wait_for(lambda: app.snapshot().calibration.source == "settings")
        assert abs(app.localizer.dpc - 0.05) < 1e-12
        app.bus.publish(MatchStateChanged(ts_ns=app.clock.now_ns(), state=MatchState.LOADING))
        assert _wait_for(lambda: app.snapshot().match.match_state == MatchState.LOADING)
        app.set_turn_rate_override(0.09)  # typed in while a trial is loading: not applied mid-trial
        assert abs(app.localizer.dpc - 0.05) < 1e-12
        app.bus.publish(MatchStateChanged(ts_ns=app.clock.now_ns(), state=MatchState.MENU))
        app.bus.publish(MatchStateChanged(ts_ns=app.clock.now_ns(), state=MatchState.LOADING))  # the next trial
        assert _wait_for(lambda: abs(app.localizer.dpc - 0.09) < 1e-12)
        assert app.snapshot().calibration.counts_per_turn == pytest.approx(4000.0)
    finally:
        app.stop()


def test_stored_video_name_mask_follows_the_frame_aspect(tmp_path, monkeypatch):
    """16:9 frames get today's rectangle; at 16:10 the mask covers the name column under EVERY candidate
    HUD layout (the game's layout there is not known for certain) and is never smaller than needed."""
    import numpy as np

    from deadbymapper.capture.regions import candidate_layouts, load_regions
    from deadbymapper.recording.media import OFF_ASPECT_NAME_STRIP, MediaRecorder

    mask_for = learn_capture.stored_video_mask_for()
    base = learn_capture.stored_video_mask()
    assert mask_for(1280, 720) == base and mask_for(1920, 1080) == base
    wide = mask_for(1280, 800)
    names = load_regions()["survivor_names"]
    for layout in candidate_layouts(1280, 800, 1.0):
        r = layout.region(names)
        assert any(
            x <= r.x + 1e-9 and y <= r.y + 1e-9 and x + w >= r.x + r.w - 1e-9 and y + h >= r.y + r.h - 1e-9
            for x, y, w, h in wide
        ), layout

    # the recorder asks per frame size, once, and falls back to the fixed mask when the callable fails
    calls = []

    def failing(w, h):
        calls.append((w, h))
        raise RuntimeError("no regions")

    rec = MediaRecorder.__new__(MediaRecorder)
    rec.mask, rec.mask_for, rec._mask_by_size = base, failing, {}
    safe = (*base, OFF_ASPECT_NAME_STRIP)  # off 16:9 the fixed rectangle alone may miss the column
    assert rec._mask(1280, 800) == safe and rec._mask(1280, 800) == safe and calls == [(1280, 800)]
    rec.mask_for, rec._mask_by_size = mask_for, {}
    assert rec._mask(1280, 800) == wide
    assert np.all(np.array([w > 0 and h > 0 for _, _, w, h in wide]))


def test_a_hud_scale_changed_during_a_session_masks_the_new_place_too(tmp_path, monkeypatch):
    """Review 10c: the recorder read the HUD scale once, when the session opened; the name column moves with it."""
    from types import SimpleNamespace

    from deadbymapper import app as app_mod
    from deadbymapper.core.events import GameSettingsObserved
    from deadbymapper.recording.media import MediaRecorder

    app = app_mod.App.__new__(app_mod.App)
    app.mode, app._game_settings = "live", {}
    hud = {"v": 1.0}
    monkeypatch.setattr(learn_capture, "mask_hud_scale", lambda: hud["v"])
    rec = MediaRecorder(
        SimpleNamespace(subscribe=lambda *_a: None), None, tmp_path, SimpleNamespace(),
        mask=learn_capture.stored_video_mask(), mask_for=learn_capture.stored_video_mask_for(),
    )  # fmt: skip
    app.learning = learn_capture.LearnCapture.__new__(learn_capture.LearnCapture)
    app.learning.media = rec
    for size in ((1280, 720), (1280, 800)):
        hud["v"] = 1.0
        old = rec._mask(*size)
        hud["v"] = 0.7
        new = learn_capture.stored_video_mask_for()(*size)
        app._on_game_settings(GameSettingsObserved(ts_ns=1, values={}, changed=("HudScaleFactor",)))
        got = rec._mask(*size)
        assert set(old) <= set(got) and set(new) <= set(got) and set(new) != set(old)


def test_the_name_mask_never_opens(monkeypatch):
    """Review 8b: a HUD scale of 0 in the game's file gave a mask of zero area; a failing lookup at 21:9
    fell back to the 16:9 rectangle, which misses the column there."""
    from deadbymapper.gamelink import game_config
    from deadbymapper.recording import media
    from deadbymapper.recording.media import MediaRecorder

    for raw in ("0", "-50", "nan", "100000", "junk"):
        monkeypatch.setattr(game_config, "read_perception_settings", lambda raw=raw: {"HudScaleFactor": raw})
        assert learn_capture.mask_hud_scale() is None  # unknown: the widest mask (m14/integrity)
        mask = learn_capture.stored_video_mask()
        assert mask and all(w > 0.01 and h > 0.01 for _x, _y, w, h in mask), raw
        wide = learn_capture.stored_video_mask_for()(1280, 800)
        assert wide and all(w > 0.01 and h > 0.01 for _x, _y, w, h in wide), raw

    def failing(w, h):
        raise RuntimeError("no regions")

    rec = MediaRecorder.__new__(MediaRecorder)
    rec.mask, rec.mask_for, rec._mask_by_size = learn_capture.DEFAULT_NAME_MASK, failing, {}
    assert rec._mask(1280, 720) == learn_capture.DEFAULT_NAME_MASK  # 16:9: the measured rectangle is right
    assert rec._mask(1280, 536) == (*learn_capture.DEFAULT_NAME_MASK, media.OFF_ASPECT_NAME_STRIP)
    rec.mask_for, rec._mask_by_size = (lambda w, h: ((0.1, 0.4, 0.0, 0.0),)), {}
    assert rec._mask(1280, 800) == (*learn_capture.DEFAULT_NAME_MASK, media.OFF_ASPECT_NAME_STRIP)  # empty = failed

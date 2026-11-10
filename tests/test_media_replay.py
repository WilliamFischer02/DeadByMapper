"""Replaying a learn session feeds its recorded picture and sound through the live plumbing."""

from __future__ import annotations

import threading
import time

import pytest

from deadbymapper.app import App
from deadbymapper.config.settings import Settings
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import MatchState
from deadbymapper.recording.media_replay import ReplayTimebase, first_media_ns
from test_learning_core import make_session

pytest.importorskip("cv2")


def _wait_for(pred, timeout_s: float = 6.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_timebase_maps_recorded_time_onto_the_live_clock():
    clock = ManualClock(1_000)
    tb = ReplayTimebase(clock, start_rec_ns=5_000_000_000)
    clock.advance_s(2.0)
    tb.begin()
    assert tb.live(5_000_000_000) == clock.now_ns()
    assert tb.live(5_500_000_000) - clock.now_ns() == 500_000_000
    assert tb.wait_until(4_000_000_000, threading.Event()) is True  # already due
    stopped = threading.Event()
    stopped.set()
    assert tb.wait_until(9_000_000_000, stopped) is False


def test_replay_of_a_learn_session_plays_frames_and_audio(tmp_path):
    session = make_session(tmp_path, "2026-01-01_000000")
    assert first_media_ns(session) == 0
    app = App("replay", Settings(), replay_dir=session)
    app.start()
    try:
        assert app.capture is not None and app.audio is not None
        assert _wait_for(lambda: app.capture.frames_played >= 15)  # 20 recorded frames over ~2 s
        frame = app.capture.mailbox.latest()
        assert frame is not None and frame.image.shape == (90, 160, 3)
        assert abs(frame.ts_ns - app.clock.now_ns()) < 3_000_000_000  # stamped on the live clock
        assert _wait_for(lambda: app.audio.pipeline.stats().blocks >= 15)
        # recorded detections are not replayed when the media is: nothing derived the trial state yet
        assert app.snapshot().match.match_state in (MatchState.OFFLINE, MatchState.MENU)
    finally:
        app.stop()


def test_replay_can_start_late_and_events_only_sessions_still_replay(tmp_path):
    session = make_session(tmp_path, "late")
    app = App("replay", Settings(), replay_dir=session, replay_from_s=1.5)
    app.start()
    try:
        assert _wait_for(lambda: app.capture.frames_played >= 3)
        time.sleep(0.8)
        assert app.capture.frames_played <= 5  # only the frames from 1.5 s on
    finally:
        app.stop()

    plain = make_session(tmp_path, "plain", media=False)
    app = App("replay", Settings(), replay_dir=plain)
    app.start()
    try:
        assert app.capture is None
        # an events-only session replays its recorded observations (map pick) as before
        assert _wait_for(lambda: app.snapshot().match.map is not None, 4.0)
    finally:
        app.stop()

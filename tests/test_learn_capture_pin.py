"""Today's learn capture and session handling, pinned before it moves out of app.py (m14/app-split).

What a player's run leaves on disk and says on the bus: two trials with menus between them (a session per
trial), learn mode switched off and on in the middle of a session, the app closing in the middle of a trial,
a full drive, the background recorder (``--recorder``) and a replay (which records nothing). Per session:
its files, the order of the events that make it replayable and learnable, its meta; and the learn health
lines in order. The expected values were taken from the code BEFORE the move and must not change with it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import deadbymapper.app as app_mod
from deadbymapper import __version__
from deadbymapper.app import App
from deadbymapper.capture.base import FrameMailbox
from deadbymapper.capture.frame import Frame
from deadbymapper.config.paths import recordings_dir
from deadbymapper.config.settings import Settings, load_settings, settings_path
from deadbymapper.core.events import (
    GameProcessChanged,
    GameWindowChanged,
    MatchState,
    Role,
    ServiceHealth,
    UserTrialControl,
)
from deadbymapper.core.lifecycle import Service

# the events a session's replay and the learners depend on (the rest is timing: ticks, health, ...)
KEPT = {"GameProcessChanged", "GameWindowChanged", "GameSettingsObserved", "MatchStateChanged", "UserTrialControl"}
VOLATILE_META = {"game_settings", "os_pointer", "started_unix", "start_ns", "version", "notes_written"}


def _wait_for(pred, timeout_s: float = 10.0) -> bool:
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


def _sessions() -> list[Path]:
    root = recordings_dir()
    return sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []


def _session_trace(d: Path) -> dict:
    events = []
    for line in (d / "events.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        kind = rec.get("type") or rec.get("_type") or rec.get("kind")
        if kind in KEPT:
            what = kind
            if kind == "MatchStateChanged":
                what += ":" + str(rec.get("state")) + (":manual" if rec.get("manual") else "")
            if kind == "UserTrialControl":
                what += ":" + str(rec.get("action"))
            if not events or events[-1] != what:
                events.append(what)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return {
        "files": sorted(p.name for p in d.iterdir() if p.is_file()),
        "events": events,
        "meta": {k: v for k, v in sorted(meta.items()) if k not in VOLATILE_META},
    }


def _health(app: App) -> list[tuple[str, str, str]]:
    seen: list[tuple[str, str, str]] = []
    app.bus.subscribe(ServiceHealth, lambda e: seen.append((e.service, e.status, e.detail)))
    return seen


def _learn_health(seen: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    for h in seen:
        if h[0] == "learn.capture" and (not out or out[-1] != h):
            out.append(h)
    return out


def _state(app: App, state: MatchState) -> bool:
    return _wait_for(lambda: app.state_machine.state == state)


def _next_second() -> None:
    time.sleep(1.1)  # session folders are named by the second


def _settings() -> Settings:
    s = Settings()
    s.learn.auto_digest = False  # nothing digests in the middle of the pinned run
    return s


def test_two_trials_learn_off_and_on_and_closing_in_a_trial(monkeypatch):
    monkeypatch.setattr(app_mod.App, "_build_live", _fake_live)
    app = App("live", _settings(), learn=True)
    requests: list[str | None] = []
    real_request = app.digest.request
    app.digest.request = lambda: requests.append(app.digest.active_session) or real_request()  # type: ignore[method-assign]
    seen = _health(app)
    app.start()
    try:
        t = app.clock.now_ns()
        app.bus.publish(GameProcessChanged(ts_ns=t, running=True, pid=7, exe="DeadByDaylight.exe"))
        app.bus.publish(GameWindowChanged(ts_ns=t, hwnd=5, client_rect=(0, 0, 1920, 1080), focused=True))
        assert _state(app, MatchState.MENU)
        first = app.recorder.dir
        _next_second()
        for _trial in range(2):  # a trial, back to the menus: the session rotates
            before = app.recorder.dir
            app.bus.publish(UserTrialControl(ts_ns=app.clock.now_ns(), action="start", role=Role.SURVIVOR))
            assert _state(app, MatchState.IN_MATCH)
            app.bus.publish(UserTrialControl(ts_ns=app.clock.now_ns(), action="stop"))
            assert _wait_for(
                lambda b=before: app.recorder is not None and app.recorder.dir != b and app.media is not None
            )
            _next_second()
        app.set_learn(False)  # in the middle of a session
        assert app.media is None and app.recorder is None and load_settings().learn.enabled is False
        _next_second()
        app.set_learn(True)
        assert app.media is not None and load_settings().learn.enabled is True
        _next_second()
        app.bus.publish(UserTrialControl(ts_ns=app.clock.now_ns(), action="start", role=Role.SURVIVOR))
        assert _state(app, MatchState.IN_MATCH)
        assert app.digest.active_session == app.recorder.dir.name
    finally:
        app.stop()  # in the middle of a trial
    sessions = _sessions()
    assert sessions[0] == first
    trace = [_session_trace(d) for d in sessions]
    assert trace == EXPECTED_TWO_TRIALS
    # each closed session is handed to the digest, after it stopped being the active one
    assert requests == [None] * len(sessions)
    assert _learn_health(seen) == EXPECTED_TWO_TRIALS_HEALTH


def test_a_full_drive_records_nothing_and_says_so(monkeypatch):
    import shutil
    from collections import namedtuple

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: usage(10**12, 10**12 - 4_500_000_000, 4_500_000_000))
    monkeypatch.setattr(app_mod.App, "_build_live", _fake_live)
    app = App("live", _settings(), learn=True)
    seen = _health(app)
    app.start()
    try:
        for i in range(4):
            app.capture.mailbox.put(Frame(ts_ns=app.clock.now_ns(), image=np.full((90, 160, 3), 40 + i, np.uint8)))
            time.sleep(0.1)
        view = app.learn_view()
        assert (view.enabled, view.recording, view.paused, view.free_gb, view.need_gb) == (
            True,
            False,
            "disk",
            4.5,
            5.0,
        )
    finally:
        app.stop()
    assert [_session_trace(d) for d in _sessions()] == EXPECTED_FULL_DRIVE
    assert _learn_health(seen) == EXPECTED_FULL_DRIVE_HEALTH


def test_the_background_recorder_records_and_never_writes_settings(monkeypatch):
    monkeypatch.setattr(app_mod.App, "_build_live", _fake_live)
    app = App("live", _settings(), recorder=True)
    gate = {"open": True}
    app.record_gate = lambda: gate["open"]
    seen = _health(app)
    app.start()
    try:
        assert app.learn and app.media is not None and app.digest not in app.services._services
        t = app.clock.now_ns()
        app.bus.publish(GameProcessChanged(ts_ns=t, running=True, pid=7, exe="DeadByDaylight.exe"))
        assert _state(app, MatchState.MENU)
        _next_second()
        app.bus.publish(UserTrialControl(ts_ns=app.clock.now_ns(), action="start", role=Role.SURVIVOR))
        assert _state(app, MatchState.IN_MATCH)
        gate["open"] = False  # it hands over: the trial's session closes and no new one opens
        app.bus.publish(UserTrialControl(ts_ns=app.clock.now_ns(), action="stop"))
        assert _wait_for(lambda: app.media is None)
        app.end_recording()
        assert app.media is None and app.recorder is None
    finally:
        app.stop()
    assert not settings_path().exists()  # the recorder never writes the player's settings
    assert [_session_trace(d) for d in _sessions()] == EXPECTED_RECORDER
    assert _learn_health(seen) == EXPECTED_RECORDER_HEALTH


def test_a_replay_records_nothing(monkeypatch):
    monkeypatch.setattr(app_mod.App, "_build_live", _fake_live)
    app = App("live", _settings(), learn=True)
    app.start()
    try:
        t = app.clock.now_ns()
        app.bus.publish(GameProcessChanged(ts_ns=t, running=True, pid=7, exe="DeadByDaylight.exe"))
        assert _state(app, MatchState.MENU)
    finally:
        app.stop()
    recorded = _sessions()
    assert len(recorded) == 1
    _next_second()
    replay = App("replay", _settings(), replay_dir=recorded[0], learn=True)
    replay.start()
    try:
        assert _wait_for(lambda: replay.state_machine.state == MatchState.MENU)
        assert replay.media is None and replay.recorder is None and not replay.learn_view().recording
    finally:
        replay.stop()
    assert _sessions() == recorded  # nothing new on disk


# taken from the code before the move (round 14, d9fbc25)
EXPECTED_FULL_DRIVE = [
    {
        "files": ["audio.idx", "events.jsonl", "frames.idx", "meta.json"],
        "events": [],
        "meta": {
            "app_version": __version__,
            "app_build": "",
            "learn": True,
            "media": {
                "video_fps": 15.0,
                "video_width": 1280,
                "audio": "mono pcm16 at the source rate",
                "audio_source": "process",
            },
            "mode": "live",
            "notes": "mode=live",
            "record_schema": 1,
        },
    }
]

EXPECTED_FULL_DRIVE_HEALTH = [
    ("learn.capture", "ok", "Learn mode: waiting for the game picture and sound"),
    ("learn.capture", "degraded", "Learn mode paused: less than 5 GB free on the drive"),
    ("learn.capture", "down", "stopped"),
]

EXPECTED_RECORDER = [
    {
        "files": ["audio.idx", "events.jsonl", "frames.idx", "meta.json"],
        "events": [
            "GameProcessChanged",
            "MatchStateChanged:menu",
            "UserTrialControl:start",
            "MatchStateChanged:in_match:manual",
            "UserTrialControl:stop",
            "MatchStateChanged:menu",
        ],
        "meta": {
            "app_version": __version__,
            "app_build": "",
            "learn": True,
            "media": {
                "video_fps": 15.0,
                "video_width": 1280,
                "audio": "mono pcm16 at the source rate",
                "audio_source": "process",
            },
            "mode": "live",
            "notes": "mode=live",
            "record_schema": 1,
            "recorder": True,
        },
    }
]

EXPECTED_RECORDER_HEALTH = [
    ("learn.capture", "ok", "Learn mode: waiting for the game picture and sound"),
    ("learn.capture", "down", "stopped"),
]

EXPECTED_TWO_TRIALS = [
    {
        "files": ["audio.idx", "events.jsonl", "frames.idx", "meta.json"],
        "events": [
            "GameProcessChanged",
            "GameWindowChanged",
            "MatchStateChanged:menu",
            "UserTrialControl:start",
            "MatchStateChanged:in_match:manual",
            "UserTrialControl:stop",
            "MatchStateChanged:menu",
        ],
        "meta": {
            "app_version": __version__,
            "app_build": "",
            "learn": True,
            "media": {
                "video_fps": 15.0,
                "video_width": 1280,
                "audio": "mono pcm16 at the source rate",
                "audio_source": "process",
            },
            "mode": "live",
            "notes": "mode=live",
            "record_schema": 1,
        },
    },
    {
        "files": ["audio.idx", "events.jsonl", "frames.idx", "meta.json"],
        "events": [
            "GameProcessChanged",
            "GameWindowChanged",
            "MatchStateChanged:menu",
            "UserTrialControl:start",
            "MatchStateChanged:in_match:manual",
            "UserTrialControl:stop",
            "MatchStateChanged:menu",
        ],
        "meta": {
            "app_version": __version__,
            "app_build": "",
            "learn": True,
            "media": {
                "video_fps": 15.0,
                "video_width": 1280,
                "audio": "mono pcm16 at the source rate",
                "audio_source": "process",
            },
            "mode": "live",
            "notes": "mode=live",
            "record_schema": 1,
        },
    },
    {
        "files": ["audio.idx", "events.jsonl", "frames.idx", "meta.json"],
        "events": ["GameProcessChanged", "GameWindowChanged", "MatchStateChanged:menu"],
        "meta": {
            "app_version": __version__,
            "app_build": "",
            "learn": True,
            "media": {
                "video_fps": 15.0,
                "video_width": 1280,
                "audio": "mono pcm16 at the source rate",
                "audio_source": "process",
            },
            "mode": "live",
            "notes": "mode=live",
            "record_schema": 1,
        },
    },
    {
        "files": ["audio.idx", "events.jsonl", "frames.idx", "meta.json"],
        "events": [
            "GameProcessChanged",
            "GameWindowChanged",
            "MatchStateChanged:menu",
            "UserTrialControl:start",
            "MatchStateChanged:in_match:manual",
        ],
        "meta": {
            "app_version": __version__,
            "app_build": "",
            "learn": True,
            "media": {
                "video_fps": 15.0,
                "video_width": 1280,
                "audio": "mono pcm16 at the source rate",
                "audio_source": "process",
            },
            "mode": "live",
            "notes": "mode=live",
            "record_schema": 1,
        },
    },
]

EXPECTED_TWO_TRIALS_HEALTH = [
    ("learn.capture", "ok", "Learn mode: waiting for the game picture and sound"),
    ("learn.capture", "down", "stopped"),
    ("learn.capture", "ok", "Learn mode: waiting for the game picture and sound"),
    ("learn.capture", "down", "stopped"),
    ("learn.capture", "ok", "Learn mode: waiting for the game picture and sound"),
    ("learn.capture", "down", "stopped"),
    ("learn.capture", "ok", "Learn mode: waiting for the game picture and sound"),
    ("learn.capture", "down", "stopped"),
]
